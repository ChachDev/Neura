//! Version 2 checkpoints: small atomic manifest and immutable, hashed tensor shards.
//! Transfer and decoding use at most one tensor plus a 4 MiB shard, never an
//! encoded copy of the complete optimizer state. Old JSON checkpoints remain v1.
use super::*;
use serde::{
    Deserialize, Serialize,
    de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor},
};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    sync::atomic::{AtomicU64, Ordering},
};

const CHUNK_BYTES: usize = 4 * 1024 * 1024;
const MAX_MANIFEST: u64 = 8 * 1024 * 1024;
const MAX_PAYLOAD: u64 = 8 * 1024 * 1024 * 1024;
const MAX_NODES: usize = 16_384;
static NEXT: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", deny_unknown_fields)]
enum Node {
    Unit,
    Bool(bool),
    Int(i64),
    Float(u32),
    Str(String),
    Tuple(Vec<Node>),
    List(Vec<Node>),
    Tensor(TensorNode),
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TensorNode {
    dtype: String,
    shape: Vec<usize>,
    shards: Vec<Shard>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Shard {
    sha256: String,
    bytes: usize,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    format: String,
    version: u32,
    rng_algorithm: String,
    sha256: String,
    state: Node,
}

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[derive(Default)]
struct MetadataBudget {
    values: usize,
    nodes: usize,
}

struct MetadataGuard<'a> {
    budget: &'a mut MetadataBudget,
    depth: usize,
}

impl<'de> DeserializeSeed<'de> for MetadataGuard<'_> {
    type Value = ();
    fn deserialize<D: de::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        self.budget.values += 1;
        if self.depth > 96 || self.budget.values > 1_000_000 {
            return Err(de::Error::custom(
                "Checkpoint metadata exceeds depth/value budget",
            ));
        }
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for MetadataGuard<'_> {
    type Value = ();
    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("bounded checkpoint metadata")
    }
    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }
    fn visit_bool<E: de::Error>(self, _: bool) -> Result<(), E> {
        Ok(())
    }
    fn visit_i64<E: de::Error>(self, _: i64) -> Result<(), E> {
        Ok(())
    }
    fn visit_u64<E: de::Error>(self, _: u64) -> Result<(), E> {
        Ok(())
    }
    fn visit_f64<E: de::Error>(self, _: f64) -> Result<(), E> {
        Ok(())
    }
    fn visit_str<E: de::Error>(self, _: &str) -> Result<(), E> {
        Ok(())
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<(), A::Error> {
        while sequence
            .next_element_seed(MetadataGuard {
                budget: self.budget,
                depth: self.depth + 1,
            })?
            .is_some()
        {}
        Ok(())
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while let Some(key) = map.next_key::<String>()? {
            // Every Node has one kind field. Count before building any Vec<Node>;
            // unknown metadata will also be rejected by the typed second pass.
            if key == "kind" {
                self.budget.nodes += 1;
                if self.budget.nodes > MAX_NODES {
                    return Err(de::Error::custom("Binary checkpoint exceeds 16384 nodes"));
                }
            }
            map.next_value_seed(MetadataGuard {
                budget: self.budget,
                depth: self.depth + 1,
            })?;
        }
        Ok(())
    }
}

fn preflight_metadata(bytes: &[u8]) -> Result<(), String> {
    let mut deserializer = serde_json::Deserializer::from_slice(bytes);
    MetadataGuard {
        budget: &mut MetadataBudget::default(),
        depth: 0,
    }
    .deserialize(&mut deserializer)
    .map_err(|e| e.to_string())?;
    deserializer.end().map_err(|e| e.to_string())
}

fn blobs(path: &Path) -> Result<PathBuf, String> {
    let name = path.file_name().ok_or("Checkpoint needs a filename")?;
    Ok(path.with_file_name(format!(".{}.blobs", name.to_string_lossy())))
}

fn regular(path: &Path) -> Result<u64, String> {
    let meta = fs::symlink_metadata(path).map_err(|e| e.to_string())?;
    if !meta.is_file() || meta.file_type().is_symlink() {
        return Err("Checkpoint manifest/shard must be a regular non-symlink file".into());
    }
    Ok(meta.len())
}

fn blob_directory(path: &Path, create: bool) -> Result<(), String> {
    if create {
        match fs::create_dir(path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e.to_string()),
        }
    }
    let meta = fs::symlink_metadata(path).map_err(|e| e.to_string())?;
    if !meta.is_dir() || meta.file_type().is_symlink() {
        return Err("Checkpoint shard storage must be a non-symlink directory".into());
    }
    Ok(())
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let name = path.file_name().ok_or("Checkpoint needs a filename")?;
    let mut reservation = None;
    for _ in 0..64 {
        let temp = path.with_file_name(format!(
            ".{}.{}-{}.tmp",
            name.to_string_lossy(),
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        match OpenOptions::new().write(true).create_new(true).open(&temp) {
            Ok(file) => {
                reservation = Some((temp, file));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e.to_string()),
        }
    }
    let (temp, mut file) = reservation.ok_or("Cannot reserve checkpoint temporary file")?;
    let result = (|| {
        file.write_all(bytes).map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
        drop(file);
        crate::io::atomic_replace(&temp, path).map_err(|e| e.to_string())?;
        // Directory synchronization is supported on Unix. Windows rename still
        // publishes one complete manifest; power-loss durability is OS-specific.
        #[cfg(unix)]
        File::open(path.parent().unwrap_or_else(|| Path::new(".")))
            .and_then(|directory| directory.sync_all())
            .map_err(|e| e.to_string())?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

fn read_shard(directory: &Path, shard: &Shard) -> Result<Vec<u8>, String> {
    if shard.sha256.len() != 64
        || !shard
            .sha256
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        || shard.bytes == 0
        || shard.bytes > CHUNK_BYTES
    {
        return Err("Invalid checkpoint shard descriptor".into());
    }
    let path = directory.join(format!("{}.bin", shard.sha256));
    if regular(&path)? != shard.bytes as u64 {
        return Err("Checkpoint shard size mismatch".into());
    }
    let mut bytes = Vec::with_capacity(shard.bytes);
    File::open(path)
        .map_err(|e| e.to_string())?
        .take(shard.bytes as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() != shard.bytes || sha(&bytes) != shard.sha256 {
        return Err("Checkpoint shard checksum mismatch".into());
    }
    Ok(bytes)
}

fn publish_shard(directory: &Path, bytes: &[u8]) -> Result<Shard, String> {
    let shard = Shard {
        sha256: sha(bytes),
        bytes: bytes.len(),
    };
    let path = directory.join(format!("{}.bin", shard.sha256));
    match fs::symlink_metadata(&path) {
        Ok(_) => {
            read_shard(directory, &shard)?;
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => atomic_write(&path, bytes)?,
        Err(e) => return Err(e.to_string()),
    }
    Ok(shard)
}

#[derive(Default)]
struct Budget {
    nodes: usize,
    bytes: u64,
    text_bytes: usize,
}

impl Budget {
    fn node(&mut self, depth: usize) -> Result<(), String> {
        self.nodes += 1;
        if depth > MAX_VALUE_DEPTH || self.nodes > MAX_NODES {
            return Err("Binary checkpoint exceeds depth 32 or 16384 nodes".into());
        }
        Ok(())
    }
    fn tensor(&mut self, count: usize, width: usize) -> Result<(), String> {
        self.bytes = count
            .checked_mul(width)
            .and_then(|n| self.bytes.checked_add(n as u64))
            .filter(|n| *n <= MAX_PAYLOAD)
            .ok_or("Binary checkpoint payload exceeds 8 GiB")?;
        Ok(())
    }
}

fn describe(value: &Value, depth: usize, budget: &mut Budget) -> Result<Node, String> {
    budget.node(depth)?;
    Ok(match value {
        Value::Unit => Node::Unit,
        Value::Bool(v) => Node::Bool(*v),
        Value::Int(v) => Node::Int(*v),
        Value::Float(v) if v.is_finite() => Node::Float(v.to_bits()),
        Value::Str(v) => {
            budget.text_bytes = budget
                .text_bytes
                .checked_add(v.len())
                .filter(|n| *n <= 1024 * 1024)
                .ok_or("Binary checkpoint strings exceed 1 MiB")?;
            Node::Str(v.to_string())
        }
        Value::Tuple(items) | Value::List(items) => {
            if items.len() > MAX_NODES.saturating_sub(budget.nodes) {
                return Err("Binary checkpoint exceeds node budget".into());
            }
            let nodes = items
                .iter()
                .map(|v| describe(v, depth + 1, budget))
                .collect::<Result<_, _>>()?;
            if matches!(value, Value::Tuple(_)) {
                Node::Tuple(nodes)
            } else {
                Node::List(nodes)
            }
        }
        Value::Tensor(t) if matches!(t.dtype(), DType::F32 | DType::I64) => {
            let width = if t.dtype() == DType::F32 { 4 } else { 8 };
            budget.tensor(t.elem_count(), width)?;
            let bytes = t.elem_count() * width;
            Node::Tensor(TensorNode {
                dtype: if width == 4 { "f32" } else { "i64" }.into(),
                shape: t.dims().to_vec(),
                shards: (0..bytes)
                    .step_by(CHUNK_BYTES)
                    .map(|offset| Shard {
                        sha256: "0".repeat(64),
                        bytes: (bytes - offset).min(CHUNK_BYTES),
                    })
                    .collect(),
            })
        }
        _ => {
            return Err(
                "Binary checkpoint supports finite scalars, strings, tensors, tuples and lists"
                    .into(),
            );
        }
    })
}

fn compatible(
    node: &Node,
    prototype: &Value,
    depth: usize,
    budget: &mut Budget,
) -> Result<(), String> {
    budget.node(depth)?;
    let mismatch =
        || "Binary checkpoint schema, tensor shape/dtype or string identity mismatch".to_string();
    match (node, prototype) {
        (Node::Unit, Value::Unit)
        | (Node::Bool(_), Value::Bool(_))
        | (Node::Int(_), Value::Int(_)) => {}
        (Node::Float(bits), Value::Float(_)) if f32::from_bits(*bits).is_finite() => {}
        (Node::Str(actual), Value::Str(expected)) if actual == expected.as_ref() => {}
        (Node::Tuple(children), Value::Tuple(items))
        | (Node::List(children), Value::List(items))
            if children.len() == items.len() =>
        {
            for (child, prototype) in children.iter().zip(items.iter()) {
                compatible(child, prototype, depth + 1, budget)?;
            }
        }
        (Node::Tensor(node), Value::Tensor(t)) => {
            let width = match (node.dtype.as_str(), t.dtype()) {
                ("f32", DType::F32) => 4,
                ("i64", DType::I64) => 8,
                _ => return Err(mismatch()),
            };
            if node.shape != t.dims() {
                return Err(mismatch());
            }
            budget.tensor(t.elem_count(), width)?;
            let bytes = t.elem_count() * width;
            if node.shards.len() != bytes.div_ceil(CHUNK_BYTES) {
                return Err(mismatch());
            }
            for (index, shard) in node.shards.iter().enumerate() {
                if shard.bytes != (bytes - index * CHUNK_BYTES).min(CHUNK_BYTES) {
                    return Err(mismatch());
                }
            }
        }
        _ => return Err(mismatch()),
    }
    Ok(())
}

impl Interpreter<'_, '_> {
    pub(super) fn binary_checkpoint(
        &mut self,
        path: &Path,
        value: &Value,
        save: bool,
        span: Span,
    ) -> Result<Value, Diagnostic> {
        let mut description = describe(value, 0, &mut Budget::default())
            .map_err(|e| self.checkpoint_error(span, e))?;
        self.reserve_checkpoint_tree(value, span)?;
        // In addition to the host/device boundary reservation, account for the
        // bounded byte shard and typed scratch copy. Views may need a contiguous
        // source on serialization. Charge full tensors conservatively.
        let mut pending = vec![value];
        while let Some(value) = pending.pop() {
            match value {
                Value::Tuple(items) | Value::List(items) => pending.extend(items.iter()),
                Value::Tensor(t) => {
                    for _ in 0..2 {
                        if t.dtype() == DType::I64 {
                            self.integer_allocation(t.dims(), span)?;
                        } else {
                            self.allocation(t.dims(), span)?;
                        }
                    }
                }
                _ => {}
            }
        }
        let directory = blobs(path).map_err(|e| self.checkpoint_error(span, e))?;
        if save {
            // Bound the manifest before creating any files. Placeholder digests
            // have exactly the same encoded size as the final digests.
            let estimate = serde_json::to_vec(&description)
                .map_err(|e| self.checkpoint_error(span, e.to_string()))?;
            if estimate.len() as u64 + 1024 > MAX_MANIFEST {
                return Err(self.checkpoint_error(span, "Binary checkpoint manifest exceeds 8 MiB"));
            }
            blob_directory(&directory, true).map_err(|e| self.checkpoint_error(span, e))?;
            self.write_binary_tree(&mut description, value, &directory, span)?;
            let bytes = serde_json::to_vec(&description)
                .map_err(|e| self.checkpoint_error(span, e.to_string()))?;
            let manifest = Manifest {
                format: "neura.checkpoint.sharded".into(),
                version: 2,
                rng_algorithm: crate::RANDN_ALGORITHM.into(),
                sha256: sha(&bytes),
                state: description,
            };
            let bytes = serde_json::to_vec(&manifest)
                .map_err(|e| self.checkpoint_error(span, e.to_string()))?;
            preflight_metadata(&bytes).map_err(|e| self.checkpoint_error(span, e))?;
            atomic_write(path, &bytes).map_err(|e| self.checkpoint_error(span, e))?;
            Ok(Value::Unit)
        } else {
            if regular(path).map_err(|e| self.checkpoint_error(span, e))? > MAX_MANIFEST {
                return Err(self.checkpoint_error(span, "Binary checkpoint manifest exceeds 8 MiB"));
            }
            let mut bytes = Vec::new();
            File::open(path)
                .and_then(|file| file.take(MAX_MANIFEST + 1).read_to_end(&mut bytes))
                .map_err(|e| self.checkpoint_error(span, e.to_string()))?;
            if bytes.len() as u64 > MAX_MANIFEST {
                return Err(self.checkpoint_error(span, "Checkpoint manifest grew beyond limit"));
            }
            preflight_metadata(&bytes).map_err(|e| self.checkpoint_error(span, e))?;
            let manifest: Manifest = serde_json::from_slice(&bytes)
                .map_err(|e| self.checkpoint_error(span, e.to_string()))?;
            if manifest.format != "neura.checkpoint.sharded"
                || manifest.version != 2
                || manifest.rng_algorithm != crate::RANDN_ALGORITHM
            {
                return Err(
                    self.checkpoint_error(span, "Unsupported binary checkpoint format/version/RNG")
                );
            }
            let state_bytes = serde_json::to_vec(&manifest.state)
                .map_err(|e| self.checkpoint_error(span, e.to_string()))?;
            if sha(&state_bytes) != manifest.sha256 {
                return Err(self.checkpoint_error(span, "Checkpoint manifest checksum mismatch"));
            }
            compatible(&manifest.state, value, 0, &mut Budget::default())
                .map_err(|e| self.checkpoint_error(span, e))?;
            blob_directory(&directory, false).map_err(|e| self.checkpoint_error(span, e))?;
            self.read_binary_tree(&manifest.state, value, &directory, span)
        }
    }

    fn write_binary_tree(
        &self,
        node: &mut Node,
        value: &Value,
        directory: &Path,
        span: Span,
    ) -> Result<(), Diagnostic> {
        match (node, value) {
            (Node::Tuple(nodes), Value::Tuple(items)) | (Node::List(nodes), Value::List(items)) => {
                for (node, value) in nodes.iter_mut().zip(items.iter()) {
                    self.write_binary_tree(node, value, directory, span)?;
                }
            }
            (Node::Tensor(node), Value::Tensor(t)) => {
                let width = if t.dtype() == DType::F32 { 4 } else { 8 };
                let flat = self.backend(span, t.detach().flatten_all())?;
                for (index, shard) in node.shards.iter_mut().enumerate() {
                    let chunk = self.backend(
                        span,
                        flat.narrow(0, index * (CHUNK_BYTES / width), shard.bytes / width),
                    )?;
                    // Candle to_vec1 downloads the underlying CUDA storage,
                    // including elements outside a narrow view. Materialize
                    // exactly this shard, avoiding a full-tensor download for
                    // every chunk. contiguous()/copy() may retain that storage.
                    let chunk = if chunk.device().is_cpu() {
                        chunk
                    } else {
                        self.backend(span, chunk.force_contiguous())?
                    };
                    let bytes = if width == 4 {
                        let values = self.backend(span, chunk.to_vec1::<f32>())?;
                        if values.iter().any(|v| !v.is_finite()) {
                            return Err(self.checkpoint_error(
                                span,
                                "Cannot checkpoint non-finite tensor values",
                            ));
                        }
                        values
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect::<Vec<_>>()
                    } else {
                        self.backend(span, chunk.to_vec1::<i64>())?
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect::<Vec<_>>()
                    };
                    *shard = publish_shard(directory, &bytes)
                        .map_err(|e| self.checkpoint_error(span, e))?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn read_binary_tree(
        &self,
        node: &Node,
        prototype: &Value,
        directory: &Path,
        span: Span,
    ) -> Result<Value, Diagnostic> {
        Ok(match node {
            Node::Unit => Value::Unit,
            Node::Bool(v) => Value::Bool(*v),
            Node::Int(v) => Value::Int(*v),
            Node::Float(bits) => Value::Float(f32::from_bits(*bits)),
            Node::Str(v) => Value::Str(v.as_str().into()),
            Node::Tuple(children) | Node::List(children) => {
                let items = match prototype {
                    Value::Tuple(items) | Value::List(items) => items,
                    _ => unreachable!("validated schema"),
                };
                let values = children
                    .iter()
                    .zip(items.iter())
                    .map(|(node, prototype)| {
                        self.read_binary_tree(node, prototype, directory, span)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                if matches!(node, Node::Tuple(_)) {
                    Value::Tuple(values.into())
                } else {
                    Value::List(values.into())
                }
            }
            Node::Tensor(node) => {
                let Value::Tensor(t) = prototype else {
                    unreachable!("validated schema")
                };
                let tensor = if node.dtype == "f32" {
                    let mut values = Vec::with_capacity(t.elem_count());
                    for shard in &node.shards {
                        let bytes = read_shard(directory, shard)
                            .map_err(|e| self.checkpoint_error(span, e))?;
                        for bytes in bytes.as_chunks::<4>().0 {
                            let v = f32::from_le_bytes(*bytes);
                            if !v.is_finite() {
                                return Err(self.checkpoint_error(
                                    span,
                                    "Checkpoint contains non-finite tensor values",
                                ));
                            }
                            values.push(v);
                        }
                    }
                    self.backend(
                        span,
                        Tensor::from_vec(values, node.shape.clone(), &self.device),
                    )?
                } else {
                    let mut values = Vec::with_capacity(t.elem_count());
                    for shard in &node.shards {
                        let bytes = read_shard(directory, shard)
                            .map_err(|e| self.checkpoint_error(span, e))?;
                        values.extend(
                            bytes
                                .as_chunks::<8>()
                                .0
                                .iter()
                                .map(|bytes| i64::from_le_bytes(*bytes)),
                        );
                    }
                    self.backend(
                        span,
                        Tensor::from_vec(values, node.shape.clone(), &self.device),
                    )?
                };
                Value::Tensor(tensor)
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn metadata_preflight_rejects_node_explosion_before_tree_deserialization() {
        let children = std::iter::repeat_n("{\"kind\":\"Unit\"}", MAX_NODES + 1)
            .collect::<Vec<_>>()
            .join(",");
        let input = format!("{{\"kind\":\"Tuple\",\"value\":[{children}]}}");
        assert!(
            preflight_metadata(input.as_bytes())
                .unwrap_err()
                .contains("16384")
        );
        assert!(
            preflight_metadata(b"{\"kind\":\"Tuple\",\"value\":[{\"kind\":\"Int\",\"value\":1}]}")
                .is_ok()
        );
    }
}
