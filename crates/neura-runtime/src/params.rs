//! Bounded, copied safetensors weight files. This is not a training checkpoint.
use std::collections::{BTreeMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use candle_core::{DType, Device, Tensor, safetensors};
use serde_json::{Value, json};

pub(crate) const MAX_FILE_BYTES: u64 = 64 * 1024 * 1024;
pub(crate) const MAX_TENSORS: usize = 1024;
const MAX_HEADER_BYTES: u64 = 1024 * 1024;
static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

#[derive(Debug)]
pub(crate) struct FileError {
    pub code: &'static str,
    pub message: String,
    pub actual: Value,
}

fn error(path: &Path, code: &'static str, message: impl Into<String>) -> FileError {
    FileError {
        code,
        message: message.into(),
        actual: json!({"path":path.to_string_lossy()}),
    }
}

fn io_error(path: &Path, problem: std::io::Error) -> FileError {
    error(
        path,
        "NR-PARAMS-001",
        format!("Weight file I/O failed: {problem}"),
    )
}

fn format_error(path: &Path, problem: impl std::fmt::Display) -> FileError {
    error(
        path,
        "NR-PARAMS-002",
        format!("Invalid safetensors weight file: {problem}"),
    )
}

struct OwnedTemp {
    path: PathBuf,
    committed: bool,
}

impl Drop for OwnedTemp {
    fn drop(&mut self) {
        if !self.committed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

fn weight_header(path: &Path, tensors: &BTreeMap<String, Tensor>) -> Result<Vec<u8>, FileError> {
    #[derive(serde::Serialize)]
    struct TensorInfo<'a> {
        dtype: &'static str,
        shape: &'a [usize],
        data_offsets: [u64; 2],
    }

    struct Header(Vec<u8>);
    impl Write for Header {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if bytes.len() > MAX_HEADER_BYTES as usize - self.0.len() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "Serialized weight header exceeds 1 MiB",
                ));
            }
            self.0.extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    // All stored tensors are f32, so lexical key ordering matches Candle's
    // dtype-alignment/key ordering, including the TensorInfo field order.
    let mut offset = 0;
    let metadata: BTreeMap<_, _> = tensors
        .iter()
        .map(|(key, tensor)| {
            let start = offset;
            offset += tensor.elem_count() as u64 * 4;
            (
                key,
                TensorInfo {
                    dtype: "F32",
                    shape: tensor.dims(),
                    data_offsets: [start, offset],
                },
            )
        })
        .collect();
    let mut header = Header(Vec::new());
    serde_json::to_writer(&mut header, &metadata).map_err(|problem| {
        error(
            path,
            "NR-PARAMS-004",
            format!("Cannot encode bounded weight header: {problem}"),
        )
    })?;
    let padded = header.0.len().next_multiple_of(8);
    if padded > MAX_HEADER_BYTES as usize {
        return Err(error(
            path,
            "NR-PARAMS-004",
            "Serialized weight header exceeds 1 MiB",
        ));
    }
    header.0.resize(padded, b' ');
    Ok(header.0)
}

fn write_weights(
    path: &Path,
    file: &mut File,
    tensors: &BTreeMap<String, Tensor>,
    header: &[u8],
) -> Result<(), FileError> {
    file.write_all(&(header.len() as u64).to_le_bytes())
        .and_then(|()| file.write_all(header))
        .map_err(|problem| io_error(path, problem))?;
    // One logical-sized codec Vec at a time, as already reserved by the
    // interpreter. A full encoded-file Vec would add another payload copy.
    let mut encoded = [0u8; 16 * 1024];
    for tensor in tensors.values() {
        let values = tensor
            .flatten_all()
            .and_then(|tensor| tensor.to_vec1::<f32>())
            .map_err(|problem| {
                error(
                    path,
                    "NR-PARAMS-001",
                    format!("Weight serialization failed: {problem}"),
                )
            })?;
        for chunk in values.chunks(encoded.len() / 4) {
            for (value, bytes) in chunk.iter().zip(encoded.as_chunks_mut::<4>().0) {
                bytes.copy_from_slice(&value.to_bits().to_le_bytes());
            }
            file.write_all(&encoded[..chunk.len() * 4])
                .map_err(|problem| io_error(path, problem))?;
        }
    }
    Ok(())
}

fn publish_weights(path: &Path, mut temporary: OwnedTemp, mut file: File) -> Result<(), FileError> {
    let written = file
        .metadata()
        .map_err(|problem| io_error(path, problem))?
        .len();
    if written > MAX_FILE_BYTES {
        return Err(error(
            path,
            "NR-PARAMS-004",
            "Serialized weight file exceeds 64 MiB",
        ));
    }
    let mut prefix = [0u8; 8];
    file.seek(SeekFrom::Start(0))
        .and_then(|_| file.read_exact(&mut prefix))
        .map_err(|problem| io_error(path, problem))?;
    if !(2..=MAX_HEADER_BYTES).contains(&u64::from_le_bytes(prefix)) {
        return Err(error(
            path,
            "NR-PARAMS-004",
            "Serialized weight header exceeds 1 MiB",
        ));
    }
    file.sync_all().map_err(|problem| io_error(path, problem))?;
    drop(file);
    crate::io::atomic_replace(&temporary.path, path).map_err(|problem| io_error(path, problem))?;
    temporary.committed = true;
    Ok(())
}

pub(crate) fn save(path: &Path, values: &[(String, Tensor)]) -> Result<(), FileError> {
    let bytes = values
        .iter()
        .try_fold(0u64, |total, (_, tensor)| {
            if tensor.dtype() != DType::F32 {
                return None;
            }
            total.checked_add((tensor.elem_count() as u64).checked_mul(4)?)
        })
        .ok_or_else(|| {
            error(
                path,
                "NR-PARAMS-004",
                "Weight payload size overflow or non-f32 tensor",
            )
        })?;
    if bytes > MAX_FILE_BYTES - MAX_HEADER_BYTES - 8 {
        return Err(error(
            path,
            "NR-PARAMS-004",
            "Weight payload exceeds the 64 MiB file budget",
        ));
    }
    // Transfer once before touching the file, so device-copy errors remain
    // diagnostics and retries of publication never repeat GPU transfers.
    // The streaming codec below only flattens already owned CPU tensors.
    let tensors: BTreeMap<_, _> = values
        .iter()
        .map(|(key, tensor)| {
            let tensor = tensor.detach();
            let host_source = if tensor.device().is_cpu() {
                Ok(tensor)
            } else {
                tensor.force_contiguous()
            };
            host_source
                .and_then(|tensor| tensor.to_device(&Device::Cpu))
                .map(|tensor| (key.clone(), tensor))
                .map_err(|problem| {
                    error(
                        path,
                        "NR-PARAMS-001",
                        format!("Weight transfer for serialization failed: {problem}"),
                    )
                })
        })
        .collect::<Result<_, _>>()?;
    let header = weight_header(path, &tensors)?;
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let name = path.file_name().ok_or_else(|| {
        io_error(
            path,
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "weight path needs a file name",
            ),
        )
    })?;
    let mut owned = None;
    for _ in 0..64 {
        let temporary = parent.join(format!(
            ".{}.neura-{}-{}.tmp",
            name.to_string_lossy(),
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&temporary)
        {
            Ok(file) => {
                owned = Some((
                    OwnedTemp {
                        path: temporary,
                        committed: false,
                    },
                    file,
                ));
                break;
            }
            Err(problem) if problem.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(problem) => return Err(io_error(path, problem)),
        }
    }
    let (temporary, mut file) = owned.ok_or_else(|| {
        error(
            path,
            "NR-PARAMS-001",
            "Cannot reserve a unique temporary weight file",
        )
    })?;
    // Write through the reserved handle. There is no dependency-owned inner
    // tempfile/persist operation outside our bounded atomic_replace retry.
    write_weights(path, &mut file, &tensors, &header)?;
    publish_weights(path, temporary, file)
}

fn validate_header(
    path: &Path,
    bytes: &[u8],
    file_len: u64,
    expected: &[(String, Tensor)],
) -> Result<(), FileError> {
    let json: Value =
        serde_json::from_slice(bytes).map_err(|problem| format_error(path, problem))?;
    let header = json
        .as_object()
        .ok_or_else(|| format_error(path, "header must be an object"))?;
    let expected_keys: HashSet<_> = expected.iter().map(|(key, _)| key.as_str()).collect();
    let actual_keys: HashSet<_> = header
        .keys()
        .map(String::as_str)
        .filter(|key| *key != "__metadata__")
        .collect();
    if expected_keys != actual_keys {
        return Err(error(
            path,
            "NR-PARAMS-003",
            "Weight keys and tensor/tuple structure must exactly match the prototype",
        ));
    }
    let payload = file_len
        .checked_sub(8 + bytes.len() as u64)
        .ok_or_else(|| format_error(path, "header exceeds the file length"))?;
    for (key, prototype) in expected {
        let item = &header[key];
        let shape = item["shape"]
            .as_array()
            .ok_or_else(|| format_error(path, "tensor shape must be an integer array"))?;
        let shape: Vec<usize> = shape
            .iter()
            .map(|dim| {
                dim.as_u64()
                    .and_then(|dim| usize::try_from(dim).ok())
                    .ok_or_else(|| {
                        format_error(
                            path,
                            "tensor dimension is not a supported nonnegative integer",
                        )
                    })
            })
            .collect::<Result<_, _>>()?;
        if item["dtype"].as_str() != Some("F32") || shape != prototype.dims() {
            return Err(error(
                path,
                "NR-PARAMS-003",
                format!("Tensor {key} must match the prototype f32 dtype and shape"),
            ));
        }
        let offsets = item["data_offsets"]
            .as_array()
            .filter(|offsets| offsets.len() == 2)
            .ok_or_else(|| format_error(path, "data_offsets must contain two integers"))?;
        let start = offsets[0]
            .as_u64()
            .ok_or_else(|| format_error(path, "invalid data offset"))?;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| format_error(path, "invalid data offset"))?;
        let byte_count = (prototype.elem_count() as u64)
            .checked_mul(4)
            .ok_or_else(|| format_error(path, "tensor size overflows"))?;
        if end < start || end > payload || end - start != byte_count {
            return Err(format_error(
                path,
                "tensor offsets do not match the shape or file size",
            ));
        }
    }
    Ok(())
}

pub(crate) fn load(path: &Path, expected: &[(String, Tensor)]) -> Result<Vec<Tensor>, FileError> {
    let mut file = File::open(path).map_err(|problem| io_error(path, problem))?;
    let metadata = file.metadata().map_err(|problem| io_error(path, problem))?;
    if !metadata.is_file() || metadata.len() > MAX_FILE_BYTES {
        return Err(error(
            path,
            "NR-PARAMS-004",
            "Weight input must be a regular file at most 64 MiB",
        ));
    }
    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix)
        .map_err(|problem| format_error(path, problem))?;
    let header_len = u64::from_le_bytes(prefix);
    if !(2..=MAX_HEADER_BYTES).contains(&header_len)
        || header_len > metadata.len().saturating_sub(8)
    {
        return Err(format_error(
            path,
            "invalid or oversized safetensors header length",
        ));
    }
    let mut header = vec![0u8; header_len as usize];
    file.read_exact(&mut header)
        .map_err(|problem| format_error(path, problem))?;
    validate_header(path, &header, metadata.len(), expected)?;
    drop(header);
    file.seek(SeekFrom::Start(0))
        .map_err(|problem| io_error(path, problem))?;
    let mut bytes = vec![0u8; metadata.len() as usize];
    file.read_exact(&mut bytes)
        .map_err(|problem| format_error(path, problem))?;
    let mut trailing = [0u8; 1];
    if file
        .read(&mut trailing)
        .map_err(|problem| io_error(path, problem))?
        != 0
    {
        return Err(format_error(path, "weight file changed size while reading"));
    }
    // Recheck the actual buffer too: another writer can change an already open
    // file without changing its length between the initial metadata read and this copy.
    let prefix: [u8; 8] = bytes
        .get(..8)
        .and_then(|slice| slice.try_into().ok())
        .ok_or_else(|| format_error(path, "missing safetensors header length"))?;
    let header_len = u64::from_le_bytes(prefix);
    if !(2..=MAX_HEADER_BYTES).contains(&header_len)
        || header_len > bytes.len().saturating_sub(8) as u64
    {
        return Err(format_error(
            path,
            "invalid or oversized safetensors header length",
        ));
    }
    validate_header(
        path,
        &bytes[8..8 + header_len as usize],
        bytes.len() as u64,
        expected,
    )?;
    let stored = safetensors::SliceSafetensors::new(&bytes)
        .map_err(|problem| format_error(path, problem))?;
    // Every key, dtype and shape was validated before any tensor allocation. The
    // safetensors decoder now validates the entire offset table before copying values.
    expected
        .iter()
        .map(|(key, _)| {
            stored
                .load(key, &Device::Cpu)
                .map(|tensor| tensor.detach())
                .map_err(|problem| format_error(path, problem))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{collections::HashMap, fs};

    struct Fixture(PathBuf);

    impl Fixture {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "neura-streamed-weights-{}-{}-{}",
                std::process::id(),
                NEXT_TEMP.fetch_add(1, Ordering::Relaxed),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }

        fn destination(&self) -> PathBuf {
            self.0.join("weights.safetensors")
        }

        #[cfg(windows)]
        fn reader_without_delete_sharing(path: &Path) -> File {
            use std::os::windows::fs::OpenOptionsExt;
            OpenOptions::new()
                .read(true)
                .share_mode(3) // READ | WRITE, deliberately without DELETE.
                .open(path)
                .unwrap()
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            // No recursion or symlink following: every regular child is an
            // experiment file in this fixture's unique temporary directory.
            if let Ok(entries) = fs::read_dir(&self.0) {
                for entry in entries.flatten() {
                    if entry.file_type().is_ok_and(|kind| kind.is_file()) {
                        let _ = fs::remove_file(entry.path());
                    }
                }
            }
            let _ = fs::remove_dir(&self.0);
        }
    }

    #[test]
    fn streamed_weights_match_candle_bytes_for_shapes_views_and_key_order() {
        let fixture = Fixture::new();
        let mut values = vec![
            (
                "z".into(),
                Tensor::new(&[-0.0f32, f32::from_bits(0x7fc0_1234)], &Device::Cpu).unwrap(),
            ),
            (
                "view".into(),
                Tensor::new(&[[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]], &Device::Cpu)
                    .unwrap()
                    .transpose(0, 1)
                    .unwrap(),
            ),
            (
                "scalar".into(),
                Tensor::new(f32::INFINITY, &Device::Cpu).unwrap(),
            ),
            (
                "empty".into(),
                Tensor::zeros((0, 2), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "escaped\"\\é".into(),
                Tensor::new(&[1.25f32], &Device::Cpu).unwrap(),
            ),
        ];
        let reference = fixture.0.join("candle.safetensors");
        let tensors: HashMap<_, _> = values.iter().cloned().collect();
        safetensors::save(&tensors, &reference).unwrap();
        save(&fixture.destination(), &values).unwrap();
        let expected = fs::read(&reference).unwrap();
        assert_eq!(fs::read(fixture.destination()).unwrap(), expected);
        values.reverse();
        save(&fixture.destination(), &values).unwrap();
        assert_eq!(fs::read(fixture.destination()).unwrap(), expected);
        let loaded = load(&fixture.destination(), &values).unwrap();
        for ((_, expected), actual) in values.iter().zip(loaded) {
            let bits = |tensor: &Tensor| {
                tensor
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(expected), bits(&actual));
        }
    }

    #[test]
    fn oversized_streamed_header_refuses_before_touching_previous_weights() {
        let fixture = Fixture::new();
        fs::write(fixture.destination(), b"previous weights").unwrap();
        let values = vec![(
            "\"".repeat(MAX_HEADER_BYTES as usize),
            Tensor::new(1.0f32, &Device::Cpu).unwrap(),
        )];
        let error = save(&fixture.destination(), &values).unwrap_err();
        assert_eq!(error.code, "NR-PARAMS-004");
        assert_eq!(
            fs::read(fixture.destination()).unwrap(),
            b"previous weights"
        );
        assert_eq!(fs::read_dir(&fixture.0).unwrap().count(), 1);
    }

    #[test]
    #[cfg(windows)]
    fn reserved_temp_reader_can_span_streaming_and_single_publication() {
        let fixture = Fixture::new();
        let destination = fixture.destination();
        fs::write(&destination, b"previous weights").unwrap();
        let tensors: BTreeMap<_, _> = [(
            "weight".into(),
            Tensor::new(&[1.0f32, 2.0], &Device::Cpu).unwrap(),
        )]
        .into_iter()
        .collect();
        let header = weight_header(&destination, &tensors).unwrap();
        let temporary = OwnedTemp {
            path: fixture.0.join("reserved.tmp"),
            committed: false,
        };
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&temporary.path)
            .unwrap();
        let reader = Fixture::reader_without_delete_sharing(&temporary.path);
        // This is the original failing window: the reserved path is readable
        // but cannot be replaced. Writing its owned handle must still work.
        write_weights(&destination, &mut file, &tensors, &header).unwrap();
        assert_eq!(fs::read(&destination).unwrap(), b"previous weights");
        let released = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(100));
            drop(reader);
        });
        let result = publish_weights(&destination, temporary, file);
        released.join().unwrap();
        result.unwrap();
        assert!(!fixture.0.join("reserved.tmp").exists());
        assert_eq!(fs::read_dir(&fixture.0).unwrap().count(), 1);
        let expected: Vec<_> = tensors.into_iter().collect();
        assert_eq!(
            load(&destination, &expected).unwrap()[0]
                .to_vec1::<f32>()
                .unwrap(),
            [1.0, 2.0]
        );
    }

    #[test]
    #[cfg(windows)]
    fn persistent_destination_reader_is_bounded_and_cleans_only_owned_temp() {
        let fixture = Fixture::new();
        let destination = fixture.destination();
        fs::write(&destination, b"previous weights").unwrap();
        let reader = Fixture::reader_without_delete_sharing(&destination);
        let values = vec![(
            "weight".into(),
            Tensor::new(&[3.0f32, 4.0], &Device::Cpu).unwrap(),
        )];
        let started = std::time::Instant::now();
        let error = save(&destination, &values).unwrap_err();
        assert_eq!(error.code, "NR-PARAMS-001");
        assert!(started.elapsed() >= std::time::Duration::from_millis(1275));
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
        assert_eq!(fs::read(&destination).unwrap(), b"previous weights");
        assert_eq!(fs::read_dir(&fixture.0).unwrap().count(), 1);
        drop(reader);
        save(&destination, &values).unwrap();
        assert_eq!(
            load(&destination, &values).unwrap()[0]
                .to_vec1::<f32>()
                .unwrap(),
            [3.0, 4.0]
        );
    }
}
