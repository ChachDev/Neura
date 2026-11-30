//! Version 2 checkpoints: small atomic manifest and immutable, hashed tensor shards.
//! Transfer and decoding use at most one tensor plus a 4 MiB shard, never an
//! encoded copy of the complete optimizer state. Old JSON checkpoints remain v1.
use super::{
    Value,
    graph::Context,
    kernel::{DType, HostData, TensorSpec},
};
use std::path::{Path, PathBuf};
const MAX_VALUE_DEPTH: usize = 32;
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
    if !meta.is_file() || is_link(&meta) {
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
    if !meta.is_dir() || is_link(&meta) {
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

struct Budget {
    payload_limit: u64,
    nodes: usize,
    bytes: u64,
    text_bytes: usize,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            payload_limit: MAX_PAYLOAD,
            nodes: 0,
            bytes: 0,
            text_bytes: 0,
        }
    }
}
#[derive(Clone, Copy)]
struct CheckpointLimits {
    payload: u64,
    manifest: u64,
}
impl Default for CheckpointLimits {
    fn default() -> Self {
        Self {
            payload: MAX_PAYLOAD,
            manifest: MAX_MANIFEST,
        }
    }
}
impl CheckpointLimits {
    fn for_context(context: &Context) -> Self {
        let payload = context
            .limits()
            .max_live_bytes
            .clamp(MAX_PAYLOAD, 1024 * 1024 * 1024 * 1024);
        let manifest = (MAX_MANIFEST * payload.div_ceil(MAX_PAYLOAD)).min(64 * 1024 * 1024);
        Self { payload, manifest }
    }
}
impl Budget {
    fn with_limit(payload_limit: u64) -> Self {
        Self {
            payload_limit,
            ..Self::default()
        }
    }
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
            .filter(|n| *n <= self.payload_limit)
            .ok_or("Binary checkpoint payload exceeds configured checkpoint limit")?;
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
            budget.tensor(t.elements(), width)?;
            let bytes = t.elements() * width;
            Node::Tensor(TensorNode {
                dtype: if width == 4 { "f32" } else { "i64" }.into(),
                shape: t.shape().to_vec(),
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
            if node.shape != t.shape() {
                return Err(mismatch());
            }
            budget.tensor(t.elements(), width)?;
            let bytes = t.elements() * width;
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

fn is_link(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        meta.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    {
        meta.file_type().is_symlink()
    }
}

#[cfg(test)]
pub(crate) fn save(path: &str, value: &Value) -> Result<(), String> {
    let mut limits = CheckpointLimits::default();
    let mut found = false;
    let mut pending = vec![value];
    while let Some(value) = pending.pop() {
        match value {
            Value::Tensor(t) => {
                let next = CheckpointLimits::for_context(t.context());
                if !found || next.payload < limits.payload {
                    limits = next;
                }
                found = true;
            }
            Value::Tuple(xs) | Value::List(xs) => pending.extend(xs.iter()),
            _ => {}
        }
    }
    save_with_limits(path, value, limits)
}
pub(crate) fn save_with_context(
    path: &str,
    value: &Value,
    context: &Context,
) -> Result<(), String> {
    save_with_limits(path, value, CheckpointLimits::for_context(context))
}
fn save_with_limits(path: &str, value: &Value, limits: CheckpointLimits) -> Result<(), String> {
    let path = Path::new(path);
    match fs::symlink_metadata(path) {
        Ok(_) => {
            regular(path)?;
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.to_string()),
    }
    let mut description = describe(value, 0, &mut Budget::with_limit(limits.payload))?;
    let estimate = serde_json::to_vec(&description).map_err(|e| e.to_string())?;
    if estimate.len() as u64 + 1024 > limits.manifest {
        return Err("Binary checkpoint manifest exceeds configured limit".into());
    }
    let directory = blobs(path)?;
    blob_directory(&directory, true)?;
    write_tree(&mut description, value, &directory)?;
    let state_bytes = serde_json::to_vec(&description).map_err(|e| e.to_string())?;
    let manifest = Manifest {
        format: "neura.checkpoint.sharded".into(),
        version: 2,
        rng_algorithm: crate::RANDN_ALGORITHM.into(),
        sha256: sha(&state_bytes),
        state: description,
    };
    let bytes = serde_json::to_vec(&manifest).map_err(|e| e.to_string())?;
    if bytes.len() as u64 > limits.manifest {
        return Err("Binary checkpoint manifest exceeds configured limit".into());
    }
    preflight_metadata(&bytes)?;
    atomic_write(path, &bytes)
}
pub(crate) fn load(path: &str, prototype: &Value, context: &Context) -> Result<Value, String> {
    let limits = CheckpointLimits::for_context(context);
    let (manifest, directory) = read_manifest_with_limits(Path::new(path), limits)?;
    compatible(
        &manifest.state,
        prototype,
        0,
        &mut Budget::with_limit(limits.payload),
    )?;
    validate_resource_limits(&manifest.state, context)?;
    read_tree(&manifest.state, &directory, context)
}
/// Metadata and shard checks are identical to typed load; no prototype buffers
/// are allocated. The caller must validate the returned state type/identity.
pub(crate) fn load_untyped(path: &str, context: &Context) -> Result<Value, String> {
    let limits = CheckpointLimits::for_context(context);
    let (manifest, directory) = read_manifest_with_limits(Path::new(path), limits)?;
    validate_resource_limits(&manifest.state, context)?;
    read_tree(&manifest.state, &directory, context)
}
#[cfg(test)]
fn read_manifest(path: &Path) -> Result<(Manifest, PathBuf), String> {
    read_manifest_with_limits(path, CheckpointLimits::default())
}
fn read_manifest_with_limits(
    path: &Path,
    limits: CheckpointLimits,
) -> Result<(Manifest, PathBuf), String> {
    if regular(path)? > limits.manifest {
        return Err("Binary checkpoint manifest exceeds configured limit".into());
    }
    let mut bytes = Vec::new();
    File::open(path)
        .and_then(|file| file.take(limits.manifest + 1).read_to_end(&mut bytes))
        .map_err(|e| e.to_string())?;
    if bytes.len() as u64 > limits.manifest {
        return Err("Checkpoint manifest grew beyond limit".into());
    }
    preflight_metadata(&bytes)?;
    let manifest: Manifest = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    if manifest.format != "neura.checkpoint.sharded"
        || manifest.version != 2
        || manifest.rng_algorithm != crate::RANDN_ALGORITHM
    {
        return Err("Unsupported binary checkpoint format/version/RNG".into());
    }
    let state_bytes = serde_json::to_vec(&manifest.state).map_err(|e| e.to_string())?;
    if sha(&state_bytes) != manifest.sha256 {
        return Err("Checkpoint manifest checksum mismatch".into());
    }
    validate_node(&manifest.state, 0, &mut Budget::with_limit(limits.payload))?;
    let directory = blobs(path)?;
    blob_directory(&directory, false)?;
    Ok((manifest, directory))
}
/// Check the whole allocation plan before reading the first tensor shard.
fn validate_resource_limits(node: &Node, context: &Context) -> Result<(), String> {
    let limits = context.limits();
    let mut pending = vec![node];
    let mut total_elements = context.usage().0;
    let mut total_bytes = context.stats().live_bytes;
    while let Some(node) = pending.pop() {
        match node {
            Node::Tuple(nodes) | Node::List(nodes) => pending.extend(nodes),
            Node::Tensor(node) => {
                let spec = TensorSpec {
                    shape: node.shape.clone(),
                    dtype: if node.dtype == "f32" {
                        DType::F32
                    } else {
                        DType::I64
                    },
                };
                let n = spec.elements()?;
                if n > limits.max_tensor_elements {
                    return Err("Checkpoint tensor exceeds per-tensor element budget".into());
                }
                total_elements = total_elements
                    .checked_add(n as u64)
                    .filter(|&n| n <= limits.max_total_elements)
                    .ok_or("Checkpoint tensors exceed total element budget")?;
                total_bytes = total_bytes
                    .checked_add(spec.bytes()? as u64)
                    .filter(|&n| n <= limits.max_live_bytes)
                    .ok_or("Checkpoint tensors exceed live memory budget")?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn validate_node(node: &Node, depth: usize, budget: &mut Budget) -> Result<(), String> {
    budget.node(depth)?;
    match node {
        Node::Float(bits) if !f32::from_bits(*bits).is_finite() => {
            return Err("Checkpoint contains non-finite scalar".into());
        }
        Node::Str(s) => {
            budget.text_bytes = budget
                .text_bytes
                .checked_add(s.len())
                .filter(|&n| n <= 1024 * 1024)
                .ok_or("Binary checkpoint strings exceed 1 MiB")?;
        }
        Node::Tuple(children) | Node::List(children) => {
            for node in children {
                validate_node(node, depth + 1, budget)?;
            }
        }
        Node::Tensor(node) => {
            let dtype = match node.dtype.as_str() {
                "f32" => DType::F32,
                "i64" => DType::I64,
                _ => return Err("Unknown checkpoint tensor dtype".into()),
            };
            let spec = TensorSpec {
                shape: node.shape.clone(),
                dtype,
            };
            let count = spec.elements()?;
            let width = dtype.bytes();
            budget.tensor(count, width)?;
            let bytes = spec.bytes()?;
            if node.shards.len() != bytes.div_ceil(CHUNK_BYTES) {
                return Err("Invalid checkpoint shard count".into());
            }
            for (i, shard) in node.shards.iter().enumerate() {
                if shard.bytes != (bytes - i * CHUNK_BYTES).min(CHUNK_BYTES)
                    || shard.sha256.len() != 64
                    || !shard
                        .sha256
                        .bytes()
                        .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
                {
                    return Err("Invalid checkpoint shard descriptor".into());
                }
            }
        }
        _ => {}
    }
    Ok(())
}
fn write_tree(node: &mut Node, value: &Value, directory: &Path) -> Result<(), String> {
    match (node, value) {
        (Node::Tuple(nodes), Value::Tuple(items)) | (Node::List(nodes), Value::List(items)) => {
            for (node, value) in nodes.iter_mut().zip(items.iter()) {
                write_tree(node, value, directory)?;
            }
        }
        (Node::Tensor(node), Value::Tensor(t)) => {
            t.context().backend().synchronize()?;
            let width = t.dtype().bytes();
            for (i, shard) in node.shards.iter_mut().enumerate() {
                let data = t.read_range(i * (CHUNK_BYTES / width), shard.bytes / width)?;
                let bytes = match data {
                    HostData::F32(v) => {
                        if v.iter().any(|v| !v.is_finite()) {
                            return Err("Cannot checkpoint non-finite tensor values".into());
                        }
                        v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()
                    }
                    HostData::I64(v) => v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
                };
                *shard = publish_shard(directory, &bytes)?;
            }
        }
        _ => {}
    }
    Ok(())
}
/// One verified 4 MiB shard at a time. Upload consumes the same byte stream,
/// without constructing a whole host copy of the tensor or optimizer state.
struct ShardReader<'a> {
    directory: &'a Path,
    shards: &'a [Shard],
    index: usize,
    bytes: Vec<u8>,
    position: usize,
    f32_values: bool,
}
impl Read for ShardReader<'_> {
    fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
        if output.is_empty() {
            return Ok(0);
        }
        if self.position == self.bytes.len() {
            let Some(shard) = self.shards.get(self.index) else {
                return Ok(0);
            };
            let bytes = read_shard(self.directory, shard).map_err(std::io::Error::other)?;
            if self.f32_values
                && bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .any(|v| !f32::from_le_bytes(*v).is_finite())
            {
                return Err(std::io::Error::other(
                    "Checkpoint contains non-finite tensor values",
                ));
            }
            self.bytes = bytes;
            self.position = 0;
            self.index += 1;
        }
        let count = output.len().min(self.bytes.len() - self.position);
        output[..count].copy_from_slice(&self.bytes[self.position..self.position + count]);
        self.position += count;
        Ok(count)
    }
}
fn read_tree(node: &Node, directory: &Path, context: &Context) -> Result<Value, String> {
    Ok(match node {
        Node::Unit => Value::Unit,
        Node::Bool(v) => Value::Bool(*v),
        Node::Int(v) => Value::Int(*v),
        Node::Float(bits) => Value::Float(f32::from_bits(*bits)),
        Node::Str(v) => Value::Str(v.as_str().into()),
        Node::Tuple(nodes) | Node::List(nodes) => {
            let values = nodes
                .iter()
                .map(|node| read_tree(node, directory, context))
                .collect::<Result<Vec<_>, _>>()?;
            if matches!(node, Node::Tuple(_)) {
                Value::Tuple(values.into())
            } else {
                Value::List(values.into())
            }
        }
        Node::Tensor(node) => {
            let dtype = if node.dtype == "f32" {
                DType::F32
            } else {
                DType::I64
            };
            let spec = TensorSpec {
                shape: node.shape.clone(),
                dtype,
            };
            let mut reader = ShardReader {
                directory,
                shards: &node.shards,
                index: 0,
                bytes: Vec::new(),
                position: 0,
                f32_values: dtype == DType::F32,
            };
            let tensor = context.from_reader(spec, &mut reader)?;
            let mut extra = [0];
            if reader.read(&mut extra).map_err(|e| e.to_string())? != 0 {
                return Err("Unexpected trailing checkpoint shard data".into());
            }
            Value::Tensor(tensor)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::super::{graph::Limits, kernel::Backend, reference::ReferenceBackend};
    use super::*;
    use std::sync::Arc;
    struct Temp(PathBuf);
    impl Temp {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "neura-portable-checkpoint-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
        fn file(&self) -> String {
            self.0.join("state.nckpt").to_string_lossy().into_owned()
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    fn context() -> Context {
        Context::new(Arc::new(ReferenceBackend::default()))
    }
    #[test]
    fn typed_and_untyped_checkpoint_preserve_exact_integer_and_float_values() {
        let temp = Temp::new();
        let c = context();
        let ids = vec![i64::MIN, 9_007_199_254_740_999, i64::MAX];
        let state = Value::Tuple(
            vec![
                Value::Str("portable-test-v1".into()),
                Value::Int(42),
                Value::Tensor(c.from_f32(vec![2], vec![0.25, -0.5]).unwrap()),
                Value::Tensor(c.from_i64(vec![3], ids.clone()).unwrap()),
            ]
            .into(),
        );
        save(&temp.file(), &state).unwrap();
        let before = c.stats().host_download_bytes;
        let loaded = load(&temp.file(), &state, &c).unwrap();
        assert_eq!(c.stats().host_download_bytes, before);
        let Value::Tuple(v) = loaded else {
            panic!("tuple")
        };
        assert_eq!(
            v[2].tensor().unwrap().read().unwrap(),
            HostData::F32(vec![0.25, -0.5])
        );
        assert_eq!(v[3].tensor().unwrap().read().unwrap(), HostData::I64(ids));
        let wrong = Value::Tuple(
            vec![
                Value::Str("other-v1".into()),
                Value::Int(0),
                state.get(2).unwrap(),
                state.get(3).unwrap(),
            ]
            .into(),
        );
        assert!(load(&temp.file(), &wrong, &c).is_err());
        let Value::Tuple(untyped) = load_untyped(&temp.file(), &c).unwrap() else {
            panic!("tuple")
        };
        assert_eq!(untyped[1].int().unwrap(), 42);
    }
    #[test]
    fn prototype_free_loading_fits_when_duplicate_buffers_do_not() {
        let temp = Temp::new();
        let backend = Arc::new(ReferenceBackend::new(6000));
        let c = Context::new(backend.clone()).with_limits(Limits {
            max_live_bytes: 6000,
            ..Limits::default()
        });
        {
            let source = context();
            let value = Value::Tensor(source.fill(vec![1000], 0.75).unwrap());
            save(&temp.file(), &value).unwrap();
        }
        assert_eq!(backend.stats().live_bytes, 0);
        let loaded = load_untyped(&temp.file(), &c).unwrap();
        assert_eq!(backend.stats().live_bytes, 4000);
        assert!(load(&temp.file(), &loaded, &c).is_err());
        assert_eq!(backend.stats().live_bytes, 4000);
    }
    #[test]
    fn corrupt_shards_fail_and_failed_save_preserves_published_manifest() {
        let temp = Temp::new();
        let c = context();
        let value = Value::Tensor(c.from_f32(vec![2], vec![1.0, 2.0]).unwrap());
        save(&temp.file(), &value).unwrap();
        let path = PathBuf::from(temp.file());
        let manifest = fs::read(&path).unwrap();
        let invalid = Value::Tensor(c.from_f32(vec![2], vec![f32::NAN, 1.0]).unwrap());
        assert!(save(&temp.file(), &invalid).is_err());
        assert_eq!(fs::read(&path).unwrap(), manifest);
        let (m, dir) = read_manifest(&path).unwrap();
        let Node::Tensor(t) = m.state else {
            panic!("tensor")
        };
        let shard = dir.join(format!("{}.bin", t.shards[0].sha256));
        let mut bytes = fs::read(&shard).unwrap();
        bytes[0] ^= 1;
        fs::write(shard, bytes).unwrap();
        let before = c.stats().live_bytes;
        assert!(load(&temp.file(), &value, &c).is_err());
        assert_eq!(c.stats().live_bytes, before);
    }
    #[test]
    fn multi_shard_tensor_streams_each_value_once() {
        let temp = Temp::new();
        let c = context();
        let n = CHUNK_BYTES / 4 + 3;
        let value = Value::Tensor(c.fill(vec![n], 0.125).unwrap());
        let before = c.stats().host_download_bytes;
        save(&temp.file(), &value).unwrap();
        assert_eq!(c.stats().host_download_bytes - before, (n * 4) as u64);
        let (manifest, _) = read_manifest(Path::new(&temp.file())).unwrap();
        let Node::Tensor(t) = manifest.state else {
            panic!("tensor")
        };
        assert_eq!(t.shards.len(), 2);
        let loaded = load_untyped(&temp.file(), &c).unwrap();
        assert_eq!(
            loaded.tensor().unwrap().read_range(n - 3, 3).unwrap(),
            HostData::F32(vec![0.125; 3])
        );
    }
    #[test]
    fn metadata_bounds_and_nonfinite_scalar_are_rejected_before_loading() {
        let temp = Temp::new();
        let c = context();
        save(&temp.file(), &Value::Int(1)).unwrap();
        let path = PathBuf::from(temp.file());
        let mut manifest: Manifest = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        manifest.state = Node::Float(f32::NAN.to_bits());
        manifest.sha256 = sha(&serde_json::to_vec(&manifest.state).unwrap());
        fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        assert!(load_untyped(&temp.file(), &c).is_err());
        assert_eq!(c.stats().live_bytes, 0);
    }
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn large_checkpoint_metadata_needs_explicit_limits_before_any_payload_io() {
        let temp = Temp::new();
        let payload = MAX_PAYLOAD as usize + 4;
        let state = Node::Tensor(TensorNode {
            dtype: "f32".into(),
            shape: vec![payload / 4],
            shards: (0..payload)
                .step_by(CHUNK_BYTES)
                .map(|offset| Shard {
                    sha256: "0".repeat(64),
                    bytes: (payload - offset).min(CHUNK_BYTES),
                })
                .collect(),
        });
        assert!(validate_node(&state, 0, &mut Budget::default()).is_err());
        validate_node(&state, 0, &mut Budget::with_limit(16 * 1024 * 1024 * 1024)).unwrap();
        let manifest = Manifest {
            format: "neura.checkpoint.sharded".into(),
            version: 2,
            rng_algorithm: crate::RANDN_ALGORITHM.into(),
            sha256: sha(&serde_json::to_vec(&state).unwrap()),
            state,
        };
        let path = PathBuf::from(temp.file());
        fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        let c = context();
        let error = load_untyped(&temp.file(), &c).unwrap_err();
        assert!(error.contains("checkpoint limit"), "{error}");
        assert_eq!(c.stats().allocations, 0);
        // A large explicit profile accepts the manifest, but a smaller tensor
        // budget still fails before the first (deliberately absent) shard read.
        blob_directory(&blobs(&path).unwrap(), true).unwrap();
        let large = c.with_limits(Limits {
            max_live_bytes: 16 * 1024 * 1024 * 1024,
            ..Limits::default()
        });
        read_manifest_with_limits(&path, CheckpointLimits::for_context(&large)).unwrap();
        let error = load_untyped(&temp.file(), &large).unwrap_err();
        assert!(error.contains("per-tensor element budget"), "{error}");
        assert_eq!(large.stats().allocations, 0);
        assert_eq!(large.stats().host_upload_bytes, 0);
        let maximal = c.with_limits(Limits {
            max_live_bytes: u64::MAX,
            ..Limits::default()
        });
        let bounded = CheckpointLimits::for_context(&maximal);
        assert_eq!(bounded.payload, 1024 * 1024 * 1024 * 1024);
        assert_eq!(bounded.manifest, 64 * 1024 * 1024);
    }

    #[test]
    fn all_tensor_resources_are_checked_before_reading_first_shard() {
        let temp = Temp::new();
        let source = context();
        let value = Value::Tuple(
            vec![
                Value::Tensor(source.fill(vec![8], 1.0).unwrap()),
                Value::Tensor(source.fill(vec![8], 2.0).unwrap()),
            ]
            .into(),
        );
        save(&temp.file(), &value).unwrap();
        let target = context().with_limits(Limits {
            max_live_bytes: 48,
            ..Limits::default()
        });
        let error = load_untyped(&temp.file(), &target).unwrap_err();
        assert!(error.contains("live memory budget"), "{error}");
        assert_eq!(target.stats().allocations, 0);
        assert_eq!(target.stats().host_upload_bytes, 0);
    }
}
