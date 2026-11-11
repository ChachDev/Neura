//! Bounded, copied safetensors weight files. This is not a training checkpoint.
use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use candle_core::{DType, Device, Tensor, safetensors};
use serde_json::{Value, json};

pub(crate) const MAX_FILE_BYTES: u64 = 64 * 1024 * 1024;
pub(crate) const MAX_TENSORS: usize = 1024;
const MAX_HEADER_BYTES: u64 = 1024 * 1024;
static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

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
    // Transfer explicitly at this I/O boundary. Candle's safetensors View
    // unwraps a device-to-host copy internally; keeping only CPU tensors here
    // lets a failed CUDA transfer return a diagnostic before touching the file.
    let tensors: HashMap<_, _> = values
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
    let (mut temporary, file) = owned.ok_or_else(|| {
        error(
            path,
            "NR-PARAMS-001",
            "Cannot reserve a unique temporary weight file",
        )
    })?;
    // The dependency atomically replaces this reserved path. Windows requires
    // the reservation handle to be closed before that replacement.
    drop(file);
    // Candle's serializer sorts same-dtype keys; physical map insertion order is irrelevant.
    safetensors::save(&tensors, &temporary.path).map_err(|problem| {
        error(
            path,
            "NR-PARAMS-001",
            format!("Weight serialization failed: {problem}"),
        )
    })?;
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&temporary.path)
        .map_err(|problem| io_error(path, problem))?;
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
    file.read_exact(&mut prefix)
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
