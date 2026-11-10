//! Versioned, bounded, atomic checkpoints. The interpreter owns the state schema.
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::{File, OpenOptions},
    io::{Read, Write},
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

pub(crate) const MAX_BYTES: usize = 64 * 1024 * 1024;
static NEXT: AtomicU64 = AtomicU64::new(0);

pub(crate) fn fingerprint(path: &Path) -> Result<String, String> {
    let mut file = File::open(path).map_err(|e| format!("Cannot open fingerprint input: {e}"))?;
    if !file.metadata().map_err(|e| e.to_string())?.is_file() {
        return Err("Fingerprint input must be a regular file".into());
    }
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 65536];
    loop {
        let count = file.read(&mut buffer).map_err(|e| e.to_string())?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    Ok(format!("sha256:{:x}", hash.finalize()))
}

fn digest(payload: &Value) -> Result<String, String> {
    let bytes = serde_json::to_vec(payload).map_err(|e| e.to_string())?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}

pub(crate) fn save(path: &Path, payload: Value) -> Result<(), String> {
    let envelope = json!({"format":"neura.checkpoint","version":1,"rng_algorithm":crate::RANDN_ALGORITHM,"sha256":digest(&payload)?,"state":payload});
    let bytes = serde_json::to_vec(&envelope).map_err(|e| e.to_string())?;
    if bytes.len() > MAX_BYTES {
        return Err("Checkpoint exceeds the 64 MiB file limit".into());
    }
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let filename = path.file_name().ok_or("Checkpoint needs a filename")?;
    let mut reserved = None;
    for _ in 0..64 {
        let temporary = parent.join(format!(
            ".{}.checkpoint-{}-{}.tmp",
            filename.to_string_lossy(),
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
        {
            Ok(file) => {
                reserved = Some((temporary, file));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e.to_string()),
        }
    }
    let (temporary, mut file) = reserved.ok_or("Cannot reserve checkpoint temporary file")?;
    let result = (|| {
        file.write_all(&bytes).map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
        drop(file);
        crate::io::atomic_replace(&temporary, path).map_err(|e| e.to_string())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result
}

pub(crate) fn load(path: &Path) -> Result<Value, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let metadata = file.metadata().map_err(|e| e.to_string())?;
    if !metadata.is_file() || metadata.len() > MAX_BYTES as u64 {
        return Err("Checkpoint must be a regular file at most 64 MiB".into());
    }
    let mut bytes = Vec::new();
    file.take(MAX_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() > MAX_BYTES {
        return Err("Checkpoint grew beyond the file limit".into());
    }
    let mut envelope: Value =
        serde_json::from_slice(&bytes).map_err(|e| format!("Invalid checkpoint JSON: {e}"))?;
    if envelope.as_object().is_none_or(|v| v.len() != 5)
        || envelope["format"] != "neura.checkpoint"
        || envelope["version"] != 1
        || envelope["rng_algorithm"] != crate::RANDN_ALGORITHM
    {
        return Err("Unsupported checkpoint format/version/RNG algorithm".into());
    }
    if envelope["sha256"].as_str() != Some(digest(&envelope["state"])?.as_str()) {
        return Err("Checkpoint checksum mismatch".into());
    }
    Ok(envelope["state"].take())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checkpoint_roundtrip_replacement_and_corruption() {
        let path = std::env::temp_dir().join(format!(
            "neura-checkpoint-test-{}-{}.json",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let first = json!({"step":1,"weights":[1,2]});
        save(&path, first.clone()).unwrap();
        assert_eq!(load(&path).unwrap(), first);
        let second = json!({"step":2,"weights":[3,4]});
        save(&path, second.clone()).unwrap();
        assert_eq!(load(&path).unwrap(), second);
        let mut envelope: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        envelope["state"]["step"] = json!(3);
        std::fs::write(&path, serde_json::to_vec(&envelope).unwrap()).unwrap();
        assert!(load(&path).unwrap_err().contains("checksum"));
        let _ = std::fs::remove_file(path);
    }
}
