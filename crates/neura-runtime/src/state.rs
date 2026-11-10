//! Versioned payload storage for parameter/optimizer trees, not a full training
//! checkpoint. No RNG, cursor, code or experiment metadata is inferred here.
//!
//! The aggregate f32 cap bounds encoded hex to 32 MiB. Decoding is guided by an
//! already validated prototype: malicious arrays cannot allocate extra ranks,
//! tuple children or leaves before being rejected. JSON string scratch remains
//! bounded by the independently enforced 64 MiB file limit.
use serde::{
    Serialize, Serializer,
    de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor},
    ser::{SerializeSeq, SerializeStruct},
};
use serde_json::{Value, json};
use std::{
    fmt,
    fs::{self, File, OpenOptions},
    io::{self, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

pub(crate) const MAX_STATE_FILE_BYTES: u64 = 64 * 1024 * 1024;
pub(crate) const MAX_STATE_TENSOR_ELEMENTS: usize = 4_194_304;
pub(crate) const MAX_STATE_ELEMENTS: usize = 4_194_304;
pub(crate) const MAX_STATE_RANK: usize = 16;
pub(crate) const MAX_STATE_DEPTH: usize = 16;
pub(crate) const MAX_STATE_LEAVES: usize = 1024;
const FORMAT: &str = "neura-state";
const VERSION: u32 = 1;
static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum StateValue {
    Tensor { shape: Vec<usize>, values: Vec<f32> },
    Int(i64),
    Tuple(Vec<StateValue>),
}

#[derive(Debug)]
pub(crate) struct StateError {
    pub code: &'static str,
    pub message: String,
    pub actual: Value,
}
fn error(path: &str, code: &'static str, message: impl Into<String>) -> StateError {
    StateError {
        code,
        message: message.into(),
        actual: json!({"path":path}),
    }
}
fn io_error(path: &str, problem: impl fmt::Display) -> StateError {
    error(
        path,
        "NR-STATE-001",
        format!("State file I/O failed: {problem}"),
    )
}

#[derive(Default)]
struct Budget {
    elements: usize,
    leaves: usize,
}
fn validate(
    value: &StateValue,
    depth: usize,
    budget: &mut Budget,
    path: &str,
) -> Result<(), StateError> {
    if depth > MAX_STATE_DEPTH {
        return Err(error(
            path,
            "NR-STATE-004",
            "State nesting exceeds depth 16 (root depth 0)",
        ));
    }
    match value {
        StateValue::Tuple(items) => {
            if items.is_empty() {
                return Err(error(path, "NR-STATE-002", "State tuples must be nonempty"));
            }
            // Every nonempty descendant has a leaf; reject excessive fan-out
            // before traversing a caller-provided huge tuple.
            if items.len() > MAX_STATE_LEAVES {
                return Err(error(
                    path,
                    "NR-STATE-004",
                    "State tuple exceeds the 1024-leaf budget",
                ));
            }
            for item in items {
                validate(item, depth + 1, budget, path)?;
            }
        }
        StateValue::Int(_) | StateValue::Tensor { .. } => {
            budget.leaves += 1;
            if budget.leaves > MAX_STATE_LEAVES {
                return Err(error(path, "NR-STATE-004", "State exceeds 1024 leaves"));
            }
            if let StateValue::Tensor { shape, values } = value {
                if shape.len() > MAX_STATE_RANK {
                    return Err(error(path, "NR-STATE-004", "State tensor rank exceeds 16"));
                }
                let count = shape
                    .iter()
                    .try_fold(1usize, |n, dim| n.checked_mul(*dim))
                    .ok_or_else(|| {
                        error(path, "NR-STATE-004", "State tensor shape product overflow")
                    })?;
                if count > MAX_STATE_TENSOR_ELEMENTS {
                    return Err(error(
                        path,
                        "NR-STATE-004",
                        "State tensor exceeds 4194304 elements",
                    ));
                }
                budget.elements = budget
                    .elements
                    .checked_add(count)
                    .filter(|n| *n <= MAX_STATE_ELEMENTS)
                    .ok_or_else(|| {
                        error(
                            path,
                            "NR-STATE-004",
                            "State exceeds the aggregate 4194304-element budget",
                        )
                    })?;
                if values.len() != count {
                    return Err(error(
                        path,
                        "NR-STATE-002",
                        "State tensor data length does not match its shape",
                    ));
                }
                if values.iter().any(|v| !v.is_finite()) {
                    return Err(error(
                        path,
                        "NR-STATE-002",
                        "State tensors must contain finite f32 values",
                    ));
                }
            }
        }
    }
    Ok(())
}

struct Payload<'a>(&'a StateValue);
struct Items<'a>(&'a [StateValue]);
struct HexValues<'a>(&'a [f32]);
impl fmt::Display for HexValues<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for value in self.0 {
            write!(f, "{:08x}", value.to_bits())?;
        }
        Ok(())
    }
}
impl Serialize for HexValues<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}
impl Serialize for Items<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut sequence = serializer.serialize_seq(Some(self.0.len()))?;
        for item in self.0 {
            sequence.serialize_element(&Payload(item))?;
        }
        sequence.end()
    }
}
impl Serialize for Payload<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            StateValue::Tensor { shape, values } => {
                let mut state = serializer.serialize_struct("Tensor", 3)?;
                state.serialize_field("kind", "tensor")?;
                state.serialize_field("shape", shape)?;
                state.serialize_field("bits", &HexValues(values))?;
                state.end()
            }
            StateValue::Int(value) => {
                let mut state = serializer.serialize_struct("Int", 2)?;
                state.serialize_field("kind", "i64")?;
                state.serialize_field("value", value)?;
                state.end()
            }
            StateValue::Tuple(items) => {
                let mut state = serializer.serialize_struct("Tuple", 2)?;
                state.serialize_field("kind", "tuple")?;
                state.serialize_field("items", &Items(items))?;
                state.end()
            }
        }
    }
}
struct Envelope<'a>(&'a StateValue);
impl Serialize for Envelope<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut state = serializer.serialize_struct("NeuraState", 3)?;
        state.serialize_field("format", FORMAT)?;
        state.serialize_field("version", &VERSION)?;
        state.serialize_field("payload", &Payload(self.0))?;
        state.end()
    }
}

struct LimitedWriter<W> {
    inner: W,
    bytes: u64,
    exceeded: bool,
}
impl<W: Write> Write for LimitedWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() as u64 > MAX_STATE_FILE_BYTES.saturating_sub(self.bytes) {
            self.exceeded = true;
            return Err(io::Error::other("State file exceeds 64 MiB"));
        }
        let written = self.inner.write(bytes)?;
        self.bytes += written as u64;
        Ok(written)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}
struct Temporary {
    path: PathBuf,
    committed: bool,
}
impl Drop for Temporary {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

pub(crate) fn save(path: &str, payload: &StateValue) -> Result<(), StateError> {
    // Validate before opening even a temporary file, preserving an old artifact
    // when the caller supplies an invalid or oversized payload.
    validate(payload, 0, &mut Budget::default(), path)?;
    let destination = Path::new(path);
    let parent = destination
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let name = destination
        .file_name()
        .ok_or_else(|| io_error(path, "State path needs a file name"))?;
    let mut reserved = None;
    for _ in 0..64 {
        let candidate = parent.join(format!(
            ".{}.neura-state-{}-{}.tmp",
            name.to_string_lossy(),
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                reserved = Some((
                    Temporary {
                        path: candidate,
                        committed: false,
                    },
                    file,
                ));
                break;
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(io_error(path, e)),
        }
    }
    let (mut temporary, file) =
        reserved.ok_or_else(|| io_error(path, "Cannot reserve a temporary state file"))?;
    let mut writer = LimitedWriter {
        inner: BufWriter::with_capacity(65536, file),
        bytes: 0,
        exceeded: false,
    };
    if let Err(e) = serde_json::to_writer(&mut writer, &Envelope(payload)) {
        return Err(error(
            path,
            if writer.exceeded {
                "NR-STATE-004"
            } else {
                "NR-STATE-001"
            },
            format!("Cannot serialize state: {e}"),
        ));
    }
    writer
        .write_all(b"\n")
        .and_then(|()| writer.flush())
        .map_err(|e| io_error(path, e))?;
    writer
        .inner
        .get_ref()
        .sync_all()
        .map_err(|e| io_error(path, e))?;
    drop(writer); // Windows needs the handle closed before replacing the file.
    crate::io::atomic_replace(&temporary.path, destination).map_err(|e| io_error(path, e))?;
    temporary.committed = true;
    Ok(())
}

struct LimitedReader<R> {
    inner: R,
    bytes: u64,
    exceeded: bool,
}
impl<R: Read> Read for LimitedReader<R> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        if output.is_empty() {
            return Ok(0);
        }
        let requested = output
            .len()
            .min((MAX_STATE_FILE_BYTES.saturating_sub(self.bytes) + 1) as usize);
        let count = self.inner.read(&mut output[..requested])?;
        self.bytes += count as u64;
        if self.bytes > MAX_STATE_FILE_BYTES {
            self.exceeded = true;
            return Err(io::Error::other("State file exceeds 64 MiB"));
        }
        Ok(count)
    }
}

struct ExactString<'a> {
    expected: &'a str,
    message: &'static str,
}
impl<'de> DeserializeSeed<'de> for ExactString<'_> {
    type Value = ();
    fn deserialize<D: de::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        struct StringVisitor<'a>(ExactString<'a>);
        impl Visitor<'_> for StringVisitor<'_> {
            type Value = ();
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "the string {:?}", self.0.expected)
            }
            fn visit_str<E: de::Error>(self, value: &str) -> Result<(), E> {
                if value == self.0.expected {
                    Ok(())
                } else {
                    Err(E::custom(self.0.message))
                }
            }
        }
        deserializer.deserialize_str(StringVisitor(self))
    }
}
struct RejectExtra(&'static str);
impl<'de> DeserializeSeed<'de> for RejectExtra {
    type Value = ();
    fn deserialize<D: de::Deserializer<'de>>(self, _deserializer: D) -> Result<(), D::Error> {
        Err(de::Error::custom(self.0))
    }
}
struct Shape<'a>(&'a [usize]);
impl<'de> DeserializeSeed<'de> for Shape<'_> {
    type Value = ();
    fn deserialize<D: de::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        struct ShapeVisitor<'a>(&'a [usize]);
        impl<'de> Visitor<'de> for ShapeVisitor<'_> {
            type Value = ();
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("the exact prototype shape")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<(), A::Error> {
                for expected in self.0 {
                    let actual = sequence
                        .next_element::<usize>()?
                        .ok_or_else(|| de::Error::custom("prototype mismatch: tensor rank"))?;
                    if actual != *expected {
                        return Err(de::Error::custom("prototype mismatch: tensor shape"));
                    }
                }
                sequence.next_element_seed(RejectExtra("prototype mismatch: tensor rank"))?;
                Ok(())
            }
        }
        deserializer.deserialize_seq(ShapeVisitor(self.0))
    }
}
struct Bits(usize);
impl<'de> DeserializeSeed<'de> for Bits {
    type Value = Vec<f32>;
    fn deserialize<D: de::Deserializer<'de>>(self, deserializer: D) -> Result<Vec<f32>, D::Error> {
        struct BitsVisitor(usize);
        impl Visitor<'_> for BitsVisitor {
            type Value = Vec<f32>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("eight lowercase hex digits per finite f32 value")
            }
            fn visit_str<E: de::Error>(self, value: &str) -> Result<Vec<f32>, E> {
                if value.len() != self.0 * 8 {
                    return Err(E::custom(
                        "State bit payload length differs from its prototype",
                    ));
                }
                let mut output = Vec::with_capacity(self.0);
                for word in value.as_bytes().as_chunks::<8>().0 {
                    let mut bits = 0u32;
                    for byte in word {
                        let digit = match byte {
                            b'0'..=b'9' => byte - b'0',
                            b'a'..=b'f' => byte - b'a' + 10,
                            _ => return Err(E::custom("State bits must use lowercase hex digits")),
                        };
                        bits = (bits << 4) | u32::from(digit);
                    }
                    let number = f32::from_bits(bits);
                    if !number.is_finite() {
                        return Err(E::custom("State bit payload contains NaN or infinity"));
                    }
                    output.push(number);
                }
                Ok(output)
            }
        }
        deserializer.deserialize_str(BitsVisitor(self.0))
    }
}
struct Children<'a>(&'a [StateValue]);
impl<'de> DeserializeSeed<'de> for Children<'_> {
    type Value = Vec<StateValue>;
    fn deserialize<D: de::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Vec<StateValue>, D::Error> {
        struct ChildrenVisitor<'a>(&'a [StateValue]);
        impl<'de> Visitor<'de> for ChildrenVisitor<'_> {
            type Value = Vec<StateValue>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("the exact nonempty prototype tuple")
            }
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut sequence: A,
            ) -> Result<Vec<StateValue>, A::Error> {
                let mut children = Vec::with_capacity(self.0.len());
                for prototype in self.0 {
                    children.push(
                        sequence
                            .next_element_seed(Node(prototype))?
                            .ok_or_else(|| de::Error::custom("prototype mismatch: tuple length"))?,
                    );
                }
                sequence.next_element_seed(RejectExtra("prototype mismatch: tuple length"))?;
                Ok(children)
            }
        }
        deserializer.deserialize_seq(ChildrenVisitor(self.0))
    }
}
struct Node<'a>(&'a StateValue);
impl<'de> DeserializeSeed<'de> for Node<'_> {
    type Value = StateValue;
    fn deserialize<D: de::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<StateValue, D::Error> {
        struct NodeVisitor<'a>(&'a StateValue);
        impl<'de> Visitor<'de> for NodeVisitor<'_> {
            type Value = StateValue;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a typed Neura state node matching the prototype")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<StateValue, A::Error> {
                let mut kind = false;
                let mut shape = false;
                let mut bits = None;
                let mut integer = None;
                let mut items = None;
                while let Some(field) = map.next_key::<String>()? {
                    match (field.as_str(), self.0) {
                        ("kind", _) => {
                            if kind {
                                return Err(de::Error::duplicate_field("kind"));
                            }
                            kind = true;
                            let expected = match self.0 {
                                StateValue::Tensor { .. } => "tensor",
                                StateValue::Int(_) => "i64",
                                StateValue::Tuple(_) => "tuple",
                            };
                            map.next_value_seed(ExactString {
                                expected,
                                message: "prototype mismatch: state node kind",
                            })?;
                        }
                        (
                            "shape",
                            StateValue::Tensor {
                                shape: expected, ..
                            },
                        ) => {
                            if shape {
                                return Err(de::Error::duplicate_field("shape"));
                            }
                            shape = true;
                            map.next_value_seed(Shape(expected))?;
                        }
                        ("bits", StateValue::Tensor { values, .. }) => {
                            if bits.is_some() {
                                return Err(de::Error::duplicate_field("bits"));
                            }
                            bits = Some(map.next_value_seed(Bits(values.len()))?);
                        }
                        ("value", StateValue::Int(_)) => {
                            if integer.is_some() {
                                return Err(de::Error::duplicate_field("value"));
                            }
                            integer = Some(map.next_value::<i64>()?);
                        }
                        ("items", StateValue::Tuple(expected)) => {
                            if items.is_some() {
                                return Err(de::Error::duplicate_field("items"));
                            }
                            items = Some(map.next_value_seed(Children(expected))?);
                        }
                        _ => {
                            return Err(de::Error::custom(format!(
                                "Unknown state field {field:?} for prototype node"
                            )));
                        }
                    }
                }
                if !kind {
                    return Err(de::Error::missing_field("kind"));
                }
                match self.0 {
                    StateValue::Tensor {
                        shape: expected, ..
                    } => {
                        if !shape {
                            return Err(de::Error::missing_field("shape"));
                        }
                        Ok(StateValue::Tensor {
                            shape: expected.clone(),
                            values: bits.ok_or_else(|| de::Error::missing_field("bits"))?,
                        })
                    }
                    StateValue::Int(_) => Ok(StateValue::Int(
                        integer.ok_or_else(|| de::Error::missing_field("value"))?,
                    )),
                    StateValue::Tuple(_) => Ok(StateValue::Tuple(
                        items.ok_or_else(|| de::Error::missing_field("items"))?,
                    )),
                }
            }
        }
        deserializer.deserialize_map(NodeVisitor(self.0))
    }
}
struct State<'a>(&'a StateValue);
impl<'de> DeserializeSeed<'de> for State<'_> {
    type Value = StateValue;
    fn deserialize<D: de::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<StateValue, D::Error> {
        struct StateVisitor<'a>(&'a StateValue);
        impl<'de> Visitor<'de> for StateVisitor<'_> {
            type Value = StateValue;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a strict version 1 Neura state envelope")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<StateValue, A::Error> {
                let mut format = false;
                let mut version = false;
                let mut payload = None;
                while let Some(field) = map.next_key::<String>()? {
                    match field.as_str() {
                        "format" => {
                            if format {
                                return Err(de::Error::duplicate_field("format"));
                            }
                            format = true;
                            map.next_value_seed(ExactString {
                                expected: FORMAT,
                                message: "Unsupported state format",
                            })?;
                        }
                        "version" => {
                            if version {
                                return Err(de::Error::duplicate_field("version"));
                            }
                            version = true;
                            if map.next_value::<u32>()? != VERSION {
                                return Err(de::Error::custom("Unsupported state version"));
                            }
                        }
                        "payload" => {
                            if payload.is_some() {
                                return Err(de::Error::duplicate_field("payload"));
                            }
                            payload = Some(map.next_value_seed(Node(self.0))?);
                        }
                        _ => {
                            return Err(de::Error::unknown_field(
                                &field,
                                &["format", "version", "payload"],
                            ));
                        }
                    }
                }
                if !format {
                    return Err(de::Error::missing_field("format"));
                }
                if !version {
                    return Err(de::Error::missing_field("version"));
                }
                payload.ok_or_else(|| de::Error::missing_field("payload"))
            }
        }
        deserializer.deserialize_map(StateVisitor(self.0))
    }
}

pub(crate) fn load(path: &str, prototype: &StateValue) -> Result<StateValue, StateError> {
    validate(prototype, 0, &mut Budget::default(), path)?;
    // Check before opening as well: opening a named pipe could block before its
    // handle metadata becomes available. Recheck the opened handle below.
    let initial_metadata = fs::metadata(path).map_err(|e| io_error(path, e))?;
    if !initial_metadata.is_file() {
        return Err(error(
            path,
            "NR-STATE-002",
            "State input must be a regular file",
        ));
    }
    let file = File::open(path).map_err(|e| io_error(path, e))?;
    let metadata = file.metadata().map_err(|e| io_error(path, e))?;
    if !metadata.is_file() {
        return Err(error(
            path,
            "NR-STATE-002",
            "State input must be a regular file",
        ));
    }
    if metadata.len() > MAX_STATE_FILE_BYTES {
        return Err(error(path, "NR-STATE-004", "State file exceeds 64 MiB"));
    }
    let mut reader = LimitedReader {
        inner: BufReader::with_capacity(65536, file),
        bytes: 0,
        exceeded: false,
    };
    let result = {
        let mut deserializer = serde_json::Deserializer::from_reader(&mut reader);
        State(prototype)
            .deserialize(&mut deserializer)
            .and_then(|value| {
                deserializer.end()?;
                Ok(value)
            })
    };
    result.map_err(|e| {
        let code = if reader.exceeded {
            "NR-STATE-004"
        } else if e.is_io() {
            "NR-STATE-001"
        } else if e.to_string().starts_with("prototype mismatch:") {
            "NR-STATE-003"
        } else {
            "NR-STATE-002"
        };
        error(path, code, format!("Cannot load state: {e}"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "neura-state-test-{}-{}",
                std::process::id(),
                NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
        fn path(&self) -> String {
            self.0.join("state.json").to_string_lossy().into_owned()
        }
        fn write(&self, value: &str) {
            fs::write(self.path(), value).unwrap();
        }
        fn temporary_count(&self) -> usize {
            fs::read_dir(&self.0)
                .unwrap()
                .filter(|e| {
                    e.as_ref()
                        .unwrap()
                        .file_name()
                        .to_string_lossy()
                        .ends_with(".tmp")
                })
                .count()
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            // Tests create at most one explicit child directory; remove only
            // fixture files, without a recursive filesystem deletion helper.
            for item in fs::read_dir(&self.0).unwrap().flatten() {
                if item.file_type().unwrap().is_dir() {
                    for file in fs::read_dir(item.path()).unwrap().flatten() {
                        let _ = fs::remove_file(file.path());
                    }
                    let _ = fs::remove_dir(item.path());
                } else {
                    let _ = fs::remove_file(item.path());
                }
            }
            let _ = fs::remove_dir(&self.0);
        }
    }
    fn tensor(shape: Vec<usize>, values: Vec<f32>) -> StateValue {
        StateValue::Tensor { shape, values }
    }
    fn envelope(payload: &str) -> String {
        format!("{{\"format\":\"neura-state\",\"version\":1,\"payload\":{payload}}}")
    }
    #[test]
    fn roundtrip_mixed_tree_preserves_all_f32_bits_and_i64_extremes() {
        let fixture = Fixture::new();
        let bits = [
            0x00000000, 0x80000000, 0x00000001, 0x007fffff, 0x00800000, 0x3f800000, 0xbf800000,
            0x7f7fffff,
        ];
        let payload = StateValue::Tuple(vec![
            tensor(vec![2, 4], bits.map(f32::from_bits).to_vec()),
            StateValue::Tuple(vec![StateValue::Int(i64::MIN), StateValue::Int(i64::MAX)]),
            tensor(vec![0, 3], vec![]),
            tensor(vec![], vec![0.25]),
        ]);
        save(&fixture.path(), &payload).unwrap();
        let result = load(&fixture.path(), &payload).unwrap();
        let StateValue::Tuple(items) = result else {
            panic!()
        };
        let StateValue::Tensor { values, .. } = &items[0] else {
            panic!()
        };
        assert_eq!(values.iter().map(|n| n.to_bits()).collect::<Vec<_>>(), bits);
        assert_eq!(
            items[1],
            StateValue::Tuple(vec![StateValue::Int(i64::MIN), StateValue::Int(i64::MAX)])
        );
        assert_eq!(items[2], tensor(vec![0, 3], vec![]));
        assert_eq!(items[3], tensor(vec![], vec![0.25]));
    }
    #[test]
    fn prototype_matches_structure_and_shapes_but_not_integer_or_tensor_contents() {
        let fixture = Fixture::new();
        let payload = StateValue::Tuple(vec![tensor(vec![2], vec![1.0, -2.0]), StateValue::Int(9)]);
        save(&fixture.path(), &payload).unwrap();
        assert_eq!(
            load(
                &fixture.path(),
                &StateValue::Tuple(vec![tensor(vec![2], vec![0.0; 2]), StateValue::Int(0)])
            )
            .unwrap(),
            payload
        );
        for prototype in [
            StateValue::Int(0),
            StateValue::Tuple(vec![tensor(vec![1, 2], vec![0.0; 2]), StateValue::Int(0)]),
            StateValue::Tuple(vec![tensor(vec![2], vec![0.0; 2])]),
        ] {
            assert!(load(&fixture.path(), &prototype).is_err());
        }
    }
    #[test]
    fn malformed_unknown_duplicate_incomplete_trailing_and_versions_are_rejected() {
        let fixture = Fixture::new();
        for invalid in [
            "{}".to_string(),
            envelope("{\"kind\":\"i64\",\"value\":2,\"extra\":0}"),
            envelope("{\"kind\":\"i64\",\"value\":2,\"value\":3}"),
            envelope("{\"kind\":\"i64\"}"),
            envelope("{\"kind\":\"i64\",\"value\":9223372036854775808}"),
            envelope("{\"kind\":\"i64\",\"value\":1.0}"),
            format!("{} false", envelope("{\"kind\":\"i64\",\"value\":1}")),
            "{\"format\":\"neura-state\",\"version\":2,\"payload\":{\"kind\":\"i64\",\"value\":1}}".to_string(),
            "{\"format\":\"neura-state\",\"version\":1,\"version\":1,\"payload\":{\"kind\":\"i64\",\"value\":1}}".to_string(),
            "{\"format\":\"neura-state\",\"version\":1,\"payload\":".to_string(),
        ] { fixture.write(&invalid); assert!(load(&fixture.path(), &StateValue::Int(0)).is_err(), "{invalid}"); }
    }
    #[test]
    fn invalid_bit_lengths_characters_nonfinite_and_mismatched_shapes_are_rejected() {
        let fixture = Fixture::new();
        let prototype = tensor(vec![1], vec![0.0]);
        for invalid in [
            "",
            "0000000",
            "000000000",
            "zzzzzzzz",
            "7f800000",
            "ff800000",
            "7fc00000",
            "7fffffff",
        ] {
            fixture.write(&envelope(&format!(
                "{{\"kind\":\"tensor\",\"shape\":[1],\"bits\":\"{invalid}\"}}"
            )));
            assert!(load(&fixture.path(), &prototype).is_err());
        }
        fixture.write(&envelope(
            "{\"bits\":\"80000000\",\"shape\":[1],\"kind\":\"tensor\"}",
        ));
        let StateValue::Tensor { values, .. } = load(&fixture.path(), &prototype).unwrap() else {
            panic!()
        };
        assert_eq!(values[0].to_bits(), 0x80000000);
        fixture.write(&envelope(
            "{\"kind\":\"tensor\",\"shape\":[1,1],\"bits\":\"00000000\"}",
        ));
        assert_eq!(
            load(&fixture.path(), &prototype).unwrap_err().code,
            "NR-STATE-003"
        );
    }
    #[test]
    fn malicious_extra_arrays_and_nested_nodes_fail_at_the_prototype_boundary() {
        let fixture = Fixture::new();
        fixture.write(&envelope(
            "{\"kind\":\"tuple\",\"items\":[{\"kind\":\"i64\",\"value\":1},[[[[[]]]]]]}",
        ));
        assert_eq!(
            load(
                &fixture.path(),
                &StateValue::Tuple(vec![StateValue::Int(0)])
            )
            .unwrap_err()
            .code,
            "NR-STATE-003"
        );
        fixture.write(&envelope(
            "{\"kind\":\"tensor\",\"shape\":[1,[[[[[]]]]]],\"bits\":\"00000000\"}",
        ));
        assert_eq!(
            load(&fixture.path(), &tensor(vec![1], vec![0.0]))
                .unwrap_err()
                .code,
            "NR-STATE-003"
        );
    }
    #[test]
    fn preflight_limits_and_nonfinite_saves_preserve_the_previous_artifact() {
        let fixture = Fixture::new();
        save(&fixture.path(), &StateValue::Int(11)).unwrap();
        let before = fs::read(fixture.path()).unwrap();
        let mut deep = StateValue::Int(0);
        for _ in 0..MAX_STATE_DEPTH + 1 {
            deep = StateValue::Tuple(vec![deep]);
        }
        for invalid in [
            StateValue::Tuple(vec![]),
            tensor(vec![2], vec![0.0]),
            tensor(vec![1], vec![f32::NAN]),
            tensor(vec![1; 17], vec![0.0]),
            tensor(vec![usize::MAX, 2], vec![]),
            tensor(vec![MAX_STATE_TENSOR_ELEMENTS + 1], vec![]),
            StateValue::Tuple(vec![StateValue::Int(0); MAX_STATE_LEAVES + 1]),
            StateValue::Tuple(vec![
                tensor(vec![MAX_STATE_ELEMENTS], vec![0.0; MAX_STATE_ELEMENTS]),
                tensor(vec![1], vec![0.0]),
            ]),
            deep,
        ] {
            assert!(save(&fixture.path(), &invalid).is_err());
            assert_eq!(fs::read(fixture.path()).unwrap(), before);
            assert_eq!(fixture.temporary_count(), 0);
        }
        let mut budget = Budget {
            elements: MAX_STATE_ELEMENTS,
            leaves: 0,
        };
        assert_eq!(
            validate(&tensor(vec![1], vec![0.0]), 0, &mut budget, &fixture.path())
                .unwrap_err()
                .code,
            "NR-STATE-004"
        );
    }
    #[test]
    fn a_successful_save_atomically_replaces_old_state_and_failed_rename_cleans_temp() {
        let fixture = Fixture::new();
        save(&fixture.path(), &StateValue::Int(1)).unwrap();
        save(&fixture.path(), &StateValue::Int(2)).unwrap();
        assert_eq!(
            load(&fixture.path(), &StateValue::Int(0)).unwrap(),
            StateValue::Int(2)
        );
        assert_eq!(fixture.temporary_count(), 0);
        let directory = fixture.0.join("directory");
        fs::create_dir(&directory).unwrap();
        fs::write(directory.join("sentinel"), b"preserve").unwrap();
        assert!(save(&directory.to_string_lossy(), &StateValue::Int(3)).is_err());
        assert_eq!(fs::read(directory.join("sentinel")).unwrap(), b"preserve");
        assert_eq!(fixture.temporary_count(), 0);
    }
    #[test]
    fn concurrent_saves_publish_one_complete_payload_without_leaking_temporaries() {
        use std::sync::{Arc, Barrier};
        let fixture = Fixture::new();
        let path = fixture.path();
        let payloads = [
            StateValue::Tuple(vec![
                StateValue::Int(11),
                tensor(vec![4096], vec![f32::from_bits(0x80000000); 4096]),
            ]),
            StateValue::Tuple(vec![
                StateValue::Int(22),
                tensor(vec![4096], vec![f32::from_bits(0x3f800001); 4096]),
            ]),
        ];
        let barrier = Arc::new(Barrier::new(3));
        let threads = payloads.clone().map(|payload| {
            let barrier = Arc::clone(&barrier);
            let path = path.clone();
            std::thread::spawn(move || {
                barrier.wait();
                save(&path, &payload).unwrap();
            })
        });
        barrier.wait();
        for thread in threads {
            thread.join().unwrap();
        }
        let result = load(&path, &payloads[0]).unwrap();
        assert!(payloads.contains(&result));
        // StateValue equality treats -0.0 as +0.0; also prove the selected
        // complete writer's tensor bits match its integer discriminator.
        let StateValue::Tuple(items) = result else {
            panic!()
        };
        let StateValue::Int(discriminator) = items[0] else {
            panic!()
        };
        let StateValue::Tensor { values, .. } = &items[1] else {
            panic!()
        };
        let expected_bits = if discriminator == 11 {
            0x80000000
        } else {
            0x3f800001
        };
        assert!(values.iter().all(|value| value.to_bits() == expected_bits));
        assert_eq!(fixture.temporary_count(), 0);
    }
    #[test]
    fn oversized_file_is_rejected_before_deserializing_or_allocating_tensor_values() {
        let fixture = Fixture::new();
        File::create(fixture.path())
            .unwrap()
            .set_len(MAX_STATE_FILE_BYTES + 1)
            .unwrap();
        assert_eq!(
            load(&fixture.path(), &StateValue::Int(0)).unwrap_err().code,
            "NR-STATE-004"
        );
    }
    #[test]
    fn maximum_depth_and_leaf_count_are_supported_without_relaxing_the_limits() {
        let fixture = Fixture::new();
        let mut value = StateValue::Int(5);
        for _ in 0..MAX_STATE_DEPTH {
            value = StateValue::Tuple(vec![value]);
        }
        save(&fixture.path(), &value).unwrap();
        assert_eq!(load(&fixture.path(), &value).unwrap(), value);
        let leaves = StateValue::Tuple(vec![StateValue::Int(-1); MAX_STATE_LEAVES]);
        save(&fixture.path(), &leaves).unwrap();
        assert_eq!(load(&fixture.path(), &leaves).unwrap(), leaves);
    }
}
