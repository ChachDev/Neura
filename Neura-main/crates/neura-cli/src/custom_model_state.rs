//! Read-only validation of native Neura state and its inference-weight copy.
//! All state creation remains in the ordinary `.nr` program via `save_state`.
use super::super::*;
use serde::de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor};
use std::fmt;

const MAX_ELEMENTS: usize = 4_194_304;
const MAX_RANK: usize = 16;
const MAX_DEPTH: usize = 16;
const MAX_LEAVES: usize = 1024;
const MAX_HEADER_BYTES: usize = 1024 * 1024;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Contract {
    pub schema_version: u32,
    pub metadata: [i64; 6],
    pub parameters_are_tuple: bool,
    pub parameter_shapes: Vec<Vec<usize>>,
    pub lr: f32,
    pub batch: usize,
    pub accumulation_steps: usize,
    pub default_epochs: usize,
    pub validation_cap: f32,
    pub columns: [String; 2],
    pub train_rows: usize,
}

fn invalid(message: impl Into<String>) -> Failure {
    problem("NR-MODEL-001", message)
}

fn count(shape: &[usize]) -> Result<usize> {
    if shape.len() > MAX_RANK {
        return Err(invalid("Native tensor rank exceeds 16"));
    }
    shape
        .iter()
        .try_fold(1usize, |total, dim| total.checked_mul(*dim))
        .filter(|total| *total <= MAX_ELEMENTS)
        .ok_or_else(|| invalid("Native tensor shape exceeds 4194304 elements"))
}

pub(super) fn validate_contract(contract: &Contract) -> Result<()> {
    let metadata = contract.metadata;
    if contract.schema_version != 1
        || metadata[0] != 1
        || metadata[1] <= 0
        || metadata[2] <= 0
        || metadata[3..] != [1, 1, 0]
    {
        return Err(invalid("Unsupported custom model contract or metadata"));
    }
    if contract.parameter_shapes.is_empty()
        || (!contract.parameters_are_tuple && contract.parameter_shapes.len() != 1)
    {
        return Err(invalid(
            "Parameters must be a Tensor or a nonempty flat tuple of Tensors",
        ));
    }
    let mut parameters = 0usize;
    for shape in &contract.parameter_shapes {
        let elements = count(shape)?;
        if elements == 0 {
            return Err(invalid("Custom model parameter tensors must be nonempty"));
        }
        parameters = parameters
            .checked_add(elements)
            .ok_or_else(|| invalid("Parameter element count overflow"))?;
    }
    // Probe contains p, the two AdamW moment trees, lr, and validation cap.
    if parameters
        .checked_mul(3)
        .and_then(|n| n.checked_add(2))
        .is_none_or(|n| n > MAX_ELEMENTS)
        || contract
            .parameter_shapes
            .len()
            .checked_mul(3)
            .and_then(|n| n.checked_add(13))
            .is_none_or(|n| n > MAX_LEAVES)
    {
        return Err(invalid(
            "Model state exceeds the native aggregate element or leaf budget",
        ));
    }
    if !contract.lr.is_finite()
        || contract.lr <= 0.0
        || !contract.validation_cap.is_finite()
        || contract.validation_cap <= 0.0
        || contract.batch == 0
        || contract.batch > i64::MAX as usize
        || contract.accumulation_steps == 0
        || contract.accumulation_steps > i64::MAX as usize
        || !(1..=10_000).contains(&contract.default_epochs)
        || contract.train_rows == 0
        || contract.train_rows > i64::MAX as usize
        || contract.columns.iter().any(|column| column.is_empty())
    {
        return Err(invalid(
            "Invalid custom model recipe, columns, or nonempty training data",
        ));
    }
    updates_per_epoch(contract)?;
    Ok(())
}

pub(super) fn updates_per_epoch(contract: &Contract) -> Result<usize> {
    if contract.train_rows == 0 || contract.batch == 0 || contract.accumulation_steps == 0 {
        return Err(invalid(
            "Rows, batch size, and accumulation steps must be positive",
        ));
    }
    let batches = (contract.train_rows - 1) / contract.batch + 1;
    let updates = (batches - 1) / contract.accumulation_steps + 1;
    if updates > i64::MAX as usize {
        return Err(invalid("Optimizer update count exceeds native i64"));
    }
    Ok(updates)
}

#[derive(Debug)]
struct NativeTensor {
    shape: Vec<usize>,
    bits: Vec<u32>,
}
#[derive(Debug)]
enum NativeNode {
    Tensor(NativeTensor),
    Int(i64),
    Tuple(Vec<NativeNode>),
}

#[derive(Default)]
struct Budget {
    elements: usize,
    leaves: usize,
}
struct NodeSeed<'a> {
    budget: &'a mut Budget,
    depth: usize,
}
impl<'de> DeserializeSeed<'de> for NodeSeed<'_> {
    type Value = NativeNode;
    fn deserialize<D: de::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<NativeNode, D::Error> {
        if self.depth > MAX_DEPTH {
            return Err(de::Error::custom("Native state nesting exceeds depth 16"));
        }
        struct NodeVisitor<'a>(NodeSeed<'a>);
        impl<'de> Visitor<'de> for NodeVisitor<'_> {
            type Value = NativeNode;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a strict native Neura state node")
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<NativeNode, A::Error> {
                let mut kind = None::<String>;
                let mut shape = None;
                let mut bits = None;
                let mut value = None;
                let mut items = None;
                while let Some(field) = map.next_key::<String>()? {
                    match field.as_str() {
                        "kind" if kind.is_none() => {
                            kind = Some(map.next_value()?);
                        }
                        "shape" if shape.is_none() => {
                            shape = Some(map.next_value::<BoundedShape>()?.0);
                        }
                        "bits" if bits.is_none() => {
                            bits = Some(map.next_value_seed(BitsSeed(self.0.budget))?);
                        }
                        "value" if value.is_none() => {
                            value = Some(map.next_value::<i64>()?);
                        }
                        "items" if items.is_none() => {
                            items = Some(map.next_value_seed(ItemsSeed {
                                budget: self.0.budget,
                                depth: self.0.depth + 1,
                            })?);
                        }
                        "kind" | "shape" | "bits" | "value" | "items" => {
                            return Err(de::Error::custom(format!(
                                "Duplicate native state field {field:?}"
                            )));
                        }
                        _ => {
                            return Err(de::Error::unknown_field(
                                &field,
                                &["kind", "shape", "bits", "value", "items"],
                            ));
                        }
                    }
                }
                let node = match kind.as_deref() {
                    Some("tensor") if value.is_none() && items.is_none() => {
                        let shape = shape.ok_or_else(|| de::Error::missing_field("shape"))?;
                        let bits = bits.ok_or_else(|| de::Error::missing_field("bits"))?;
                        let elements = shape.iter().try_fold(1usize, |n, dim| n.checked_mul(*dim))
                            .filter(|n| *n <= MAX_ELEMENTS)
                            .ok_or_else(|| de::Error::custom("Native tensor shape product overflow or element budget exceeded"))?;
                        if bits.len() != elements {
                            return Err(de::Error::custom(
                                "Native tensor bits do not match its shape",
                            ));
                        }
                        NativeNode::Tensor(NativeTensor { shape, bits })
                    }
                    Some("i64") if shape.is_none() && bits.is_none() && items.is_none() => {
                        NativeNode::Int(value.ok_or_else(|| de::Error::missing_field("value"))?)
                    }
                    Some("tuple") if shape.is_none() && bits.is_none() && value.is_none() => {
                        NativeNode::Tuple(items.ok_or_else(|| de::Error::missing_field("items"))?)
                    }
                    None => return Err(de::Error::missing_field("kind")),
                    _ => {
                        return Err(de::Error::custom(
                            "Unknown native node kind or fields incompatible with its kind",
                        ));
                    }
                };
                if !matches!(node, NativeNode::Tuple(_)) {
                    self.0.budget.leaves += 1;
                    if self.0.budget.leaves > MAX_LEAVES {
                        return Err(de::Error::custom("Native state exceeds 1024 leaves"));
                    }
                }
                Ok(node)
            }
        }
        deserializer.deserialize_map(NodeVisitor(self))
    }
}
impl<'de> Deserialize<'de> for NativeNode {
    fn deserialize<D: de::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        NodeSeed {
            budget: &mut Budget::default(),
            depth: 0,
        }
        .deserialize(deserializer)
    }
}

struct BoundedShape(Vec<usize>);
impl<'de> Deserialize<'de> for BoundedShape {
    fn deserialize<D: de::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct ShapeVisitor;
        impl<'de> Visitor<'de> for ShapeVisitor {
            type Value = BoundedShape;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("at most 16 native tensor dimensions")
            }
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut sequence: A,
            ) -> std::result::Result<BoundedShape, A::Error> {
                let mut shape = Vec::new();
                while let Some(dim) = sequence.next_element::<usize>()? {
                    if shape.len() == MAX_RANK {
                        return Err(de::Error::custom("Native tensor rank exceeds 16"));
                    }
                    shape.push(dim);
                }
                Ok(BoundedShape(shape))
            }
        }
        deserializer.deserialize_seq(ShapeVisitor)
    }
}
struct BitsSeed<'a>(&'a mut Budget);
impl<'de> DeserializeSeed<'de> for BitsSeed<'_> {
    type Value = Vec<u32>;
    fn deserialize<D: de::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        struct BitsVisitor<'a>(&'a mut Budget);
        impl Visitor<'_> for BitsVisitor<'_> {
            type Value = Vec<u32>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("eight lowercase hex digits per finite native f32")
            }
            fn visit_str<E: de::Error>(self, value: &str) -> std::result::Result<Vec<u32>, E> {
                let elements = value.len() / 8;
                if !value.len().is_multiple_of(8)
                    || self
                        .0
                        .elements
                        .checked_add(elements)
                        .is_none_or(|n| n > MAX_ELEMENTS)
                {
                    return Err(E::custom(
                        "Native tensor bits exceed the aggregate element budget or have invalid length",
                    ));
                }
                self.0.elements += elements;
                let mut bits = Vec::with_capacity(elements);
                for word in value.as_bytes().as_chunks::<8>().0 {
                    let mut number = 0u32;
                    for byte in word {
                        let digit = match byte {
                            b'0'..=b'9' => byte - b'0',
                            b'a'..=b'f' => byte - b'a' + 10,
                            _ => return Err(E::custom("Native state bits require lowercase hex")),
                        };
                        number = (number << 4) | u32::from(digit);
                    }
                    if !f32::from_bits(number).is_finite() {
                        return Err(E::custom("Native state contains a nonfinite f32"));
                    }
                    bits.push(number);
                }
                Ok(bits)
            }
        }
        deserializer.deserialize_str(BitsVisitor(self.0))
    }
}
struct ItemsSeed<'a> {
    budget: &'a mut Budget,
    depth: usize,
}
impl<'de> DeserializeSeed<'de> for ItemsSeed<'_> {
    type Value = Vec<NativeNode>;
    fn deserialize<D: de::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        struct ItemsVisitor<'a>(ItemsSeed<'a>);
        impl<'de> Visitor<'de> for ItemsVisitor<'_> {
            type Value = Vec<NativeNode>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a nonempty bounded native tuple")
            }
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut sequence: A,
            ) -> std::result::Result<Vec<NativeNode>, A::Error> {
                let mut items = Vec::new();
                while let Some(item) = sequence.next_element_seed(NodeSeed {
                    budget: self.0.budget,
                    depth: self.0.depth,
                })? {
                    if items.len() == MAX_LEAVES {
                        return Err(de::Error::custom("Native tuple exceeds 1024 children"));
                    }
                    items.push(item);
                }
                if items.is_empty() {
                    return Err(de::Error::custom("Native tuples must be nonempty"));
                }
                Ok(items)
            }
        }
        deserializer.deserialize_seq(ItemsVisitor(self))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NativeEnvelope {
    format: String,
    version: u32,
    payload: NativeNode,
}
fn read_native(path: &Path) -> Result<NativeNode> {
    let bytes = read_regular(path, MAX_WEIGHT_BYTES)?;
    let envelope: NativeEnvelope = serde_json::from_slice(&bytes)
        .map_err(|error| invalid(format!("Invalid native state {}: {error}", path.display())))?;
    if envelope.format != "neura-state" || envelope.version != 1 {
        return Err(invalid("Unsupported native state format or version"));
    }
    Ok(envelope.payload)
}
fn tuple(node: &NativeNode, length: usize) -> Result<&[NativeNode]> {
    match node {
        NativeNode::Tuple(items) if items.len() == length => Ok(items),
        _ => Err(invalid(format!(
            "Native state requires an exact tuple of {length} items"
        ))),
    }
}
fn integer(node: &NativeNode) -> Result<i64> {
    match node {
        NativeNode::Int(n) => Ok(*n),
        _ => Err(invalid("Native state requires an i64 leaf")),
    }
}
fn positive_integer(node: &NativeNode) -> Result<usize> {
    let n = integer(node)?;
    usize::try_from(n)
        .ok()
        .filter(|n| *n > 0)
        .ok_or_else(|| invalid("Native recipe requires a positive integer"))
}
fn metadata(node: &NativeNode) -> Result<[i64; 6]> {
    let items = tuple(node, 6)?;
    let mut result = [0; 6];
    for (destination, item) in result.iter_mut().zip(items) {
        *destination = integer(item)?;
    }
    Ok(result)
}
fn scalar_vector(node: &NativeNode) -> Result<f32> {
    match node {
        NativeNode::Tensor(tensor) if tensor.shape == [1] && tensor.bits.len() == 1 => {
            Ok(f32::from_bits(tensor.bits[0]))
        }
        _ => Err(invalid("Native recipe scalar must be a Tensor[f32, 1]")),
    }
}
fn parameters(node: &NativeNode) -> Result<(bool, Vec<&NativeTensor>)> {
    match node {
        NativeNode::Tensor(tensor) => Ok((false, vec![tensor])),
        NativeNode::Tuple(items) if !items.is_empty() => {
            let tensors = items
                .iter()
                .map(|item| match item {
                    NativeNode::Tensor(tensor) => Ok(tensor),
                    _ => Err(invalid("Native parameters require a flat tuple of Tensors")),
                })
                .collect::<Result<Vec<_>>>()?;
            Ok((true, tensors))
        }
        _ => Err(invalid(
            "Native parameters require a Tensor or nonempty flat tuple",
        )),
    }
}
fn matching_parameters<'a>(
    node: &'a NativeNode,
    contract: &Contract,
) -> Result<Vec<&'a NativeTensor>> {
    let (is_tuple, tensors) = parameters(node)?;
    if is_tuple != contract.parameters_are_tuple
        || tensors.len() != contract.parameter_shapes.len()
        || tensors
            .iter()
            .zip(&contract.parameter_shapes)
            .any(|(tensor, shape)| tensor.shape != *shape)
    {
        return Err(invalid(
            "Native parameter or optimizer tree differs from the recorded model contract",
        ));
    }
    Ok(tensors)
}
fn expected_updates(contract: &Contract, epochs: usize) -> Result<usize> {
    epochs
        .checked_mul(updates_per_epoch(contract)?)
        .filter(|n| *n <= i64::MAX as usize)
        .ok_or_else(|| invalid("Total optimizer updates overflow native i64"))
}

pub(super) fn inspect_probe(
    path: &Path,
    columns: [String; 2],
    train_rows: usize,
) -> Result<Contract> {
    let probe = read_native(path)?;
    let items = tuple(&probe, 9)?;
    let (parameters_are_tuple, tensors) = parameters(&items[1])?;
    let contract = Contract {
        schema_version: 1,
        metadata: metadata(&items[0])?,
        parameters_are_tuple,
        parameter_shapes: tensors.iter().map(|tensor| tensor.shape.clone()).collect(),
        lr: scalar_vector(&items[4])?,
        batch: positive_integer(&items[5])?,
        accumulation_steps: positive_integer(&items[6])?,
        default_epochs: positive_integer(&items[7])?,
        validation_cap: scalar_vector(&items[8])?,
        columns,
        train_rows,
    };
    validate_contract(&contract)?;
    if integer(&items[3])? != 0 {
        return Err(invalid("Model probe must start at epoch zero"));
    }
    let optimizer = tuple(&items[2], 3)?;
    if integer(&optimizer[2])? != 0 {
        return Err(invalid("Initial AdamW step must be zero"));
    }
    for tree in &optimizer[..2] {
        for tensor in matching_parameters(tree, &contract)? {
            if tensor.bits.iter().any(|bits| f32::from_bits(*bits) != 0.0) {
                return Err(invalid("Initial AdamW moments must be zero"));
            }
        }
    }
    Ok(contract)
}

pub(super) fn validate_state(directory: &Path, contract: &Contract, epochs: usize) -> Result<()> {
    validate_contract(contract)?;
    let state = read_native(&directory.join("training.nstate"))?;
    let items = tuple(&state, 7)?;
    if metadata(&items[0])? != contract.metadata
        || integer(&items[3])? < 0
        || usize::try_from(integer(&items[3])?).ok() != Some(epochs)
        || scalar_vector(&items[4])?.to_bits() != contract.lr.to_bits()
        || positive_integer(&items[5])? != contract.batch
        || positive_integer(&items[6])? != contract.accumulation_steps
    {
        return Err(invalid(
            "Native training state metadata, epoch, or recipe differs from the recorded contract",
        ));
    }
    let parameters = matching_parameters(&items[1], contract)?;
    let optimizer = tuple(&items[2], 3)?;
    matching_parameters(&optimizer[0], contract)?;
    let second_moments = matching_parameters(&optimizer[1], contract)?;
    if second_moments
        .iter()
        .any(|tensor| tensor.bits.iter().any(|bits| f32::from_bits(*bits) < 0.0))
    {
        return Err(invalid("AdamW second moments must be nonnegative"));
    }
    let updates = expected_updates(contract, epochs)?;
    if integer(&optimizer[2])? < 0 || usize::try_from(integer(&optimizer[2])?).ok() != Some(updates)
    {
        return Err(invalid(
            "AdamW step does not match completed epochs and the deterministic data plan",
        ));
    }
    validate_weights(
        &directory.join("model.safetensors"),
        contract.parameters_are_tuple,
        &parameters,
    )?;
    validate_boundary(directory, contract, epochs)
}

pub(super) fn validate_boundary(
    directory: &Path,
    contract: &Contract,
    epochs: usize,
) -> Result<()> {
    let boundary = read_native(&directory.join("boundary.nstate"))?;
    let items = tuple(&boundary, 4)?;
    let expected = [
        epochs,
        expected_updates(contract, epochs)?,
        contract.train_rows,
        0,
    ];
    for (actual, expected) in items.iter().zip(expected) {
        if usize::try_from(integer(actual)?).ok() != Some(expected) {
            return Err(invalid(
                "Native epoch boundary counters differ from the committed state and data plan",
            ));
        }
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WeightSpec {
    dtype: String,
    shape: BoundedShape,
    data_offsets: [usize; 2],
}
struct WeightHeader(BTreeMap<String, WeightSpec>);
impl<'de> Deserialize<'de> for WeightHeader {
    fn deserialize<D: de::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct HeaderVisitor;
        impl<'de> Visitor<'de> for HeaderVisitor {
            type Value = WeightHeader;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a bounded safetensors header with unique tensor keys")
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<WeightHeader, A::Error> {
                let mut entries = BTreeMap::new();
                while let Some(key) = map.next_key::<String>()? {
                    if entries.len() == MAX_LEAVES || entries.contains_key(&key) {
                        return Err(de::Error::custom(
                            "Safetensors header has duplicate keys or exceeds 1024 tensors",
                        ));
                    }
                    entries.insert(key, map.next_value()?);
                }
                Ok(WeightHeader(entries))
            }
        }
        deserializer.deserialize_map(HeaderVisitor)
    }
}
fn validate_weights(path: &Path, is_tuple: bool, tensors: &[&NativeTensor]) -> Result<()> {
    let bytes = read_regular(path, MAX_WEIGHT_BYTES)?;
    let prefix: [u8; 8] = bytes
        .get(..8)
        .and_then(|slice| slice.try_into().ok())
        .ok_or_else(|| invalid("Safetensors file has no complete header length"))?;
    let header_len = usize::try_from(u64::from_le_bytes(prefix))
        .ok()
        .filter(|length| {
            (2..=MAX_HEADER_BYTES).contains(length) && *length <= bytes.len().saturating_sub(8)
        })
        .ok_or_else(|| invalid("Invalid safetensors header length"))?;
    let header: WeightHeader = serde_json::from_slice(&bytes[8..8 + header_len])
        .map_err(|error| invalid(format!("Invalid safetensors header: {error}")))?;
    if header.0.len() != tensors.len() {
        return Err(invalid(
            "Safetensors keys do not match the native parameter tree",
        ));
    }
    let payload = &bytes[8 + header_len..];
    let mut intervals = Vec::new();
    for (index, tensor) in tensors.iter().enumerate() {
        let key = if is_tuple {
            format!("tuple.{index}")
        } else {
            "tensor".to_owned()
        };
        let spec = header
            .0
            .get(&key)
            .ok_or_else(|| invalid("Safetensors keys do not match the native parameter tree"))?;
        if spec.dtype != "F32" || spec.shape.0 != tensor.shape {
            return Err(invalid(
                "Safetensors dtype or shape differs from native parameters",
            ));
        }
        let [start, end] = spec.data_offsets;
        let length = tensor
            .bits
            .len()
            .checked_mul(4)
            .ok_or_else(|| invalid("Safetensors tensor size overflow"))?;
        if end < start || end > payload.len() || end - start != length {
            return Err(invalid(
                "Safetensors offsets do not match the parameter shape or file size",
            ));
        }
        intervals.push((start, end));
        for (bytes, expected) in payload[start..end]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(&tensor.bits)
        {
            let actual = u32::from_le_bytes(*bytes);
            if !f32::from_bits(actual).is_finite() || actual != *expected {
                return Err(invalid(
                    "Safetensors parameter bits differ from native training state",
                ));
            }
        }
    }
    intervals.sort_unstable();
    let mut cursor = 0;
    for (start, end) in intervals {
        if start != cursor {
            return Err(invalid(
                "Safetensors payload has overlapping tensors or gaps",
            ));
        }
        cursor = end;
    }
    if cursor != payload.len() {
        return Err(invalid("Safetensors payload has unclaimed trailing bytes"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contract() -> Contract {
        Contract {
            schema_version: 1,
            metadata: [1, 99, 1, 1, 1, 0],
            parameters_are_tuple: false,
            parameter_shapes: vec![vec![1]],
            lr: 0.05,
            batch: 4,
            accumulation_steps: 2,
            default_epochs: 2,
            validation_cap: 10.0,
            columns: ["x".to_owned(), "y".to_owned()],
            train_rows: 9,
        }
    }

    struct Temporary(PathBuf);
    impl Temporary {
        fn new() -> Self {
            static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/trainer-chat/native-state-tests");
            fs::create_dir_all(&root).unwrap();
            let path = root.join(format!(
                "{}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos(),
                NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for Temporary {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    // These hand-built fixtures exercise the read-only decoder; production
    // state is always emitted by native save_state, never by this module.
    fn int(value: i64) -> Value {
        json!({"kind":"i64","value":value})
    }
    fn tensor(value: f32) -> Value {
        json!({"kind":"tensor","shape":[1],"bits":format!("{:08x}", value.to_bits())})
    }
    fn tuple_json(items: Vec<Value>) -> Value {
        json!({"kind":"tuple","items":items})
    }
    fn metadata_json(c: &Contract) -> Value {
        tuple_json(c.metadata.iter().map(|v| int(*v)).collect())
    }
    fn write_native(path: &Path, payload: Value) {
        fs::write(
            path,
            serde_json::to_vec(&json!({"format":"neura-state","version":1,"payload":payload}))
                .unwrap(),
        )
        .unwrap();
    }
    fn write_weights(path: &Path, header: &str, value: f32) {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend(value.to_le_bytes());
        fs::write(path, bytes).unwrap();
    }
    fn state_json(c: &Contract, second: f32) -> Value {
        tuple_json(vec![
            metadata_json(c),
            tensor(0.75),
            tuple_json(vec![tensor(0.1), tensor(second), int(2)]),
            int(1),
            tensor(c.lr),
            int(c.batch as i64),
            int(c.accumulation_steps as i64),
        ])
    }

    #[test]
    fn native_decoder_rejects_ambiguous_or_incompatible_nodes() {
        for payload in [
            r#"{"kind":"i64","kind":"i64","value":0}"#,
            r#"{"kind":"i64","value":0,"items":[]}"#,
            r#"{"kind":"tuple","items":[]}"#,
            r#"{"kind":"tensor","shape":[1],"bits":"7f800000"}"#,
            r#"{"kind":"tensor","shape":[1],"bits":"3F800000"}"#,
            r#"{"kind":"tensor","shape":[2],"bits":"3f800000"}"#,
            r#"{"kind":"tensor","shape":[1],"bits":"3f800000","extra":0}"#,
            r#"{"kind":"future","value":0}"#,
        ] {
            assert!(
                serde_json::from_str::<NativeNode>(payload).is_err(),
                "{payload}"
            );
        }
        let valid: NativeNode =
            serde_json::from_str(r#"{"bits":"80000000","shape":[1],"kind":"tensor"}"#).unwrap();
        let NativeNode::Tensor(value) = valid else {
            panic!("expected Tensor")
        };
        assert_eq!(value.bits, vec![(-0.0f32).to_bits()]);
        let mut deep = r#"{"kind":"i64","value":0}"#.to_owned();
        for _ in 0..17 {
            deep = format!("{{\"kind\":\"tuple\",\"items\":[{deep}]}}");
        }
        assert!(serde_json::from_str::<NativeNode>(&deep).is_err());
        let too_many = tuple_json((0..1025).map(|_| int(0)).collect());
        assert!(serde_json::from_value::<NativeNode>(too_many).is_err());
        let too_wide = json!({"kind":"tensor","shape":vec![1;17],"bits":"00000000"});
        assert!(serde_json::from_value::<NativeNode>(too_wide).is_err());
    }

    #[test]
    fn recipe_contract_bounds_and_update_plan_are_checked() {
        let mut c = contract();
        assert!(validate_contract(&c).is_ok());
        assert_eq!(updates_per_epoch(&c).ok(), Some(2));
        c.train_rows = 8;
        assert_eq!(updates_per_epoch(&c).ok(), Some(1));
        c.metadata[5] = 1;
        assert!(validate_contract(&c).is_err());
        c = contract();
        c.default_epochs = 10_001;
        assert!(validate_contract(&c).is_err());
        c = contract();
        c.parameter_shapes = vec![vec![MAX_ELEMENTS / 3 + 1]];
        assert!(validate_contract(&c).is_err());
        c = contract();
        c.lr = f32::NAN;
        assert!(validate_contract(&c).is_err());
        c = contract();
        c.parameter_shapes = vec![vec![1], vec![1]];
        assert!(validate_contract(&c).is_err());
    }

    #[test]
    fn probe_requires_initial_adamw_tree_and_supported_envelope() {
        let temporary = Temporary::new();
        let path = temporary.0.join("model-probe.nstate");
        let c = contract();
        let probe = |moment| {
            tuple_json(vec![
                metadata_json(&c),
                tensor(0.25),
                tuple_json(vec![tensor(moment), tensor(0.0), int(0)]),
                int(0),
                tensor(c.lr),
                int(4),
                int(2),
                int(2),
                tensor(10.0),
            ])
        };
        write_native(&path, probe(0.0));
        let inspected = inspect_probe(&path, c.columns.clone(), c.train_rows)
            .unwrap_or_else(|_| panic!("valid native probe rejected"));
        assert_eq!(inspected, c);
        write_native(&path, probe(0.1));
        assert!(inspect_probe(&path, c.columns.clone(), c.train_rows).is_err());
        fs::write(
            &path,
            br#"{"format":"neura-state","version":2,"payload":{"kind":"i64","value":0}}"#,
        )
        .unwrap();
        assert!(read_native(&path).is_err());
        fs::write(&path, br#"{"format":"neura-state","version":1,"version":1,"payload":{"kind":"i64","value":0}}"#).unwrap();
        assert!(read_native(&path).is_err());
    }

    #[test]
    fn training_state_requires_exact_weights_moments_and_boundary() {
        let temporary = Temporary::new();
        let c = contract();
        let state_path = temporary.0.join("training.nstate");
        let boundary_path = temporary.0.join("boundary.nstate");
        let weights_path = temporary.0.join("model.safetensors");
        write_native(&state_path, state_json(&c, 0.01));
        write_native(
            &boundary_path,
            tuple_json(vec![int(1), int(2), int(9), int(0)]),
        );
        let header = r#"{"tensor":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        write_weights(&weights_path, header, 0.75);
        assert!(validate_state(&temporary.0, &c, 1).is_ok());
        assert!(validate_state(&temporary.0, &c, 2).is_err());
        write_weights(&weights_path, header, 0.5);
        assert!(validate_state(&temporary.0, &c, 1).is_err());
        write_weights(&weights_path, header, 0.75);
        write_native(&state_path, state_json(&c, -0.01));
        assert!(validate_state(&temporary.0, &c, 1).is_err());
        write_native(&state_path, state_json(&c, 0.01));
        write_native(
            &boundary_path,
            tuple_json(vec![int(1), int(2), int(9), int(1)]),
        );
        assert!(validate_state(&temporary.0, &c, 1).is_err());
        write_native(
            &boundary_path,
            tuple_json(vec![int(1), int(2), int(9), int(0)]),
        );
        let mut changed = c.clone();
        changed.metadata[2] += 1;
        assert!(validate_state(&temporary.0, &changed, 1).is_err());
    }

    #[test]
    fn safetensors_rejects_unknown_duplicate_and_invalid_header_data() {
        let temporary = Temporary::new();
        let path = temporary.0.join("model.safetensors");
        let tensor = NativeTensor {
            shape: vec![1],
            bits: vec![0.75f32.to_bits()],
        };
        for header in [
            r#"{"tensor":{"dtype":"F32","shape":[1],"data_offsets":[0,4],"extra":0}}"#,
            r#"{"tensor":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"tensor":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            r#"{"other":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            r#"{"tensor":{"dtype":"F64","shape":[1],"data_offsets":[0,4]}}"#,
            r#"{"tensor":{"dtype":"F32","shape":[1],"data_offsets":[1,5]}}"#,
            r#"{"tensor":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#,
        ] {
            write_weights(&path, header, 0.75);
            assert!(
                validate_weights(&path, false, &[&tensor]).is_err(),
                "{header}"
            );
        }
    }
}
