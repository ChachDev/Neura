//! One bounded numerical batch contract for delimited tables and JSONL objects.
use crate::csv::{delimited_headers, validate_selection};
use crate::{
    Batch, CsvDataset, CsvStats, DataError, MAX_COLUMNS, MAX_FIELD_BYTES, MAX_RECORD_BYTES,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{self, BufRead, BufReader, Read},
    path::{Path, PathBuf},
};

const INPUT_BUFFER_BYTES: usize = 16_384;
const MAX_JSON_METADATA_DEPTH: usize = 64;
type JsonlRow = Vec<(String, Option<f32>)>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceFormat {
    Csv,
    Tsv,
    Jsonl,
    Auto,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DataConfig {
    pub path: PathBuf,
    pub feature_columns: Vec<String>,
    pub target_columns: Vec<String>,
    pub batch_size: usize,
    pub format: SourceFormat,
}
impl DataConfig {
    pub fn open_reader(&self) -> Result<DataReader, DataError> {
        DataReader::open(
            &self.path,
            &self.feature_columns,
            &self.target_columns,
            self.batch_size,
            self.format,
        )
    }
    pub fn feature_count(&self) -> usize {
        self.feature_columns.len()
    }
    pub fn target_count(&self) -> usize {
        self.target_columns.len()
    }
}

pub type DataStats = CsvStats;
enum ReaderKind {
    Delimited(Box<CsvDataset>),
    Jsonl(Box<JsonlDataset>),
}
pub struct DataReader {
    config: DataConfig,
    reader: ReaderKind,
}

impl DataReader {
    pub fn open(
        path: &Path,
        feature_columns: &[String],
        target_columns: &[String],
        batch_size: usize,
        format: SourceFormat,
    ) -> Result<Self, DataError> {
        validate_selection(path, feature_columns, target_columns, batch_size)?;
        let format = if format == SourceFormat::Auto {
            detect_format_for_columns(path, feature_columns, target_columns)?
        } else {
            format
        };
        let config = DataConfig {
            path: path.to_owned(),
            feature_columns: feature_columns.to_vec(),
            target_columns: target_columns.to_vec(),
            batch_size,
            format,
        };
        let reader = match format {
            SourceFormat::Csv => ReaderKind::Delimited(Box::new(CsvDataset::open(
                path,
                feature_columns,
                target_columns,
                batch_size,
            )?)),
            SourceFormat::Tsv => ReaderKind::Delimited(Box::new(CsvDataset::open_delimited(
                path,
                feature_columns,
                target_columns,
                batch_size,
                b'\t',
            )?)),
            SourceFormat::Jsonl => ReaderKind::Jsonl(Box::new(JsonlDataset::open(&config)?)),
            SourceFormat::Auto => unreachable!("Auto was resolved before creating the reader"),
        };
        Ok(Self { config, reader })
    }
    /// The returned configuration pins the detected format for subsequent epochs.
    pub fn config(&self) -> DataConfig {
        self.config.clone()
    }
    pub fn path(&self) -> &Path {
        &self.config.path
    }
    pub fn format(&self) -> SourceFormat {
        self.config.format
    }
    pub fn feature_count(&self) -> usize {
        self.config.feature_count()
    }
    pub fn target_count(&self) -> usize {
        self.config.target_count()
    }
    pub fn batch_size(&self) -> usize {
        self.config.batch_size
    }
    pub fn headers(&self) -> &[String] {
        match &self.reader {
            ReaderKind::Delimited(reader) => reader.headers(),
            ReaderKind::Jsonl(reader) => &reader.headers,
        }
    }
    pub fn next_batch(&mut self) -> Result<Option<Batch>, DataError> {
        match &mut self.reader {
            ReaderKind::Delimited(reader) => reader.next_batch(),
            ReaderKind::Jsonl(reader) => reader.next_batch(),
        }
    }
    pub fn rewind(&mut self) -> Result<(), DataError> {
        *self = self.config.open_reader()?;
        Ok(())
    }
    pub fn stats(&self) -> DataStats {
        match &self.reader {
            ReaderKind::Delimited(reader) => reader.stats(),
            ReaderKind::Jsonl(reader) => reader.stats(),
        }
    }
    pub fn rows_read(&self) -> u64 {
        self.stats().rows_read
    }
    pub fn batches_read(&self) -> u64 {
        self.stats().batches_read
    }
    pub fn numeric_values_copied(&self) -> u64 {
        self.stats().numeric_values_copied
    }
    pub fn bytes_read(&self) -> u64 {
        self.stats().bytes_read
    }
    pub fn bytes_consumed(&self) -> u64 {
        self.stats().bytes_consumed
    }
}

fn extension_format(path: &Path) -> Option<SourceFormat> {
    match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
        "csv" => Some(SourceFormat::Csv),
        "tsv" => Some(SourceFormat::Tsv),
        "jsonl" | "ndjson" => Some(SourceFormat::Jsonl),
        _ => None,
    }
}
/// Known extensions are authoritative. Otherwise inspect a bounded prefix and
/// one bounded header per delimiter; ambiguous input requires an explicit format.
pub fn detect_format(path: &Path) -> Result<SourceFormat, DataError> {
    detect(path, &[], &[])
}
pub fn detect_format_for_columns(
    path: &Path,
    features: &[String],
    targets: &[String],
) -> Result<SourceFormat, DataError> {
    detect(path, features, targets)
}
fn detect(path: &Path, features: &[String], targets: &[String]) -> Result<SourceFormat, DataError> {
    if let Some(format) = extension_format(path) {
        return Ok(format);
    }
    let mut prefix = Vec::new();
    File::open(path)
        .and_then(|file| {
            file.take(INPUT_BUFFER_BYTES as u64)
                .read_to_end(&mut prefix)
        })
        .map_err(|error| {
            DataError::new(
                path,
                "NR-DATA-001",
                format!("Cannot inspect source: {error}"),
            )
        })?;
    let content = prefix.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(&prefix);
    if content
        .iter()
        .copied()
        .find(|byte| !byte.is_ascii_whitespace())
        == Some(b'{')
    {
        return Ok(SourceFormat::Jsonl);
    }
    let candidates: Vec<_> = [(SourceFormat::Csv, b','), (SourceFormat::Tsv, b'\t')]
        .into_iter()
        .filter_map(|(format, delimiter)| {
            let headers = delimited_headers(path, delimiter).ok()?;
            let known_selection = !features.is_empty() || !targets.is_empty();
            ((known_selection || headers.len() >= 2)
                && features
                    .iter()
                    .chain(targets)
                    .all(|name| headers.contains(name)))
            .then_some(format)
        })
        .collect();
    if candidates.len() == 1 {
        return Ok(candidates[0]);
    }
    Err(DataError::new(
        path,
        "NR-DATA-009",
        "Cannot unambiguously detect a supported numerical source; specify csv, tsv or jsonl explicitly",
    ))
}

struct CountingFile {
    file: File,
    bytes_read: u64,
}
impl Read for CountingFile {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let count = self.file.read(bytes)?;
        self.bytes_read += count as u64;
        Ok(count)
    }
}
struct JsonlLines {
    path: PathBuf,
    reader: BufReader<CountingFile>,
    row: u64,
    bytes_consumed: u64,
    buffer: Vec<u8>,
    selected: HashSet<String>,
}
impl JsonlLines {
    fn open(config: &DataConfig) -> Result<Self, DataError> {
        let path = &config.path;
        let file = File::open(path).map_err(|error| {
            DataError::new(path, "NR-DATA-001", format!("Cannot open JSONL: {error}"))
        })?;
        Ok(Self {
            path: path.to_owned(),
            reader: BufReader::with_capacity(
                INPUT_BUFFER_BYTES,
                CountingFile {
                    file,
                    bytes_read: 0,
                },
            ),
            row: 0,
            bytes_consumed: 0,
            buffer: Vec::new(),
            selected: config
                .feature_columns
                .iter()
                .chain(&config.target_columns)
                .cloned()
                .collect(),
        })
    }
    fn next(&mut self) -> Result<Option<JsonlRow>, DataError> {
        self.buffer.clear();
        loop {
            let chunk = self.reader.fill_buf().map_err(|error| {
                DataError::new(&self.path, "NR-DATA-001", error.to_string()).at(
                    self.row + 1,
                    None,
                    None,
                )
            })?;
            if chunk.is_empty() {
                if self.buffer.is_empty() {
                    return Ok(None);
                }
                break;
            }
            let take = chunk
                .iter()
                .position(|byte| *byte == b'\n')
                .map_or(chunk.len(), |index| index + 1);
            if self
                .buffer
                .len()
                .checked_add(take)
                .is_none_or(|size| size > MAX_RECORD_BYTES)
            {
                return Err(DataError::new(
                    &self.path,
                    "NR-DATA-007",
                    "JSONL line exceeds the encoded-byte limit",
                )
                .at(self.row + 1, None, None));
            }
            self.buffer.extend_from_slice(&chunk[..take]);
            self.reader.consume(take);
            self.bytes_consumed += take as u64;
            if self.buffer.last() == Some(&b'\n') {
                break;
            }
        }
        self.row += 1;
        if self.buffer.last() == Some(&b'\n') {
            self.buffer.pop();
        }
        if self.buffer.last() == Some(&b'\r') {
            self.buffer.pop();
        }
        let bytes = if self.row == 1 {
            self.buffer
                .strip_prefix(&[0xef, 0xbb, 0xbf])
                .unwrap_or(&self.buffer)
        } else {
            &self.buffer
        };
        let text = std::str::from_utf8(bytes).map_err(|error| {
            DataError::new(&self.path, "NR-DATA-003", "JSONL source must be UTF-8").at(
                self.row,
                Some(error.valid_up_to() + 1),
                None,
            )
        })?;
        parse_object(&self.path, self.row, text, &self.selected).map(Some)
    }
}

/// Selected values convert original decimal tokens directly to f32, avoiding an
/// intermediate f64 rounding. Unselected metadata uses serde's allocation-free
/// IgnoredAny after enforcing the field byte and nesting bounds.
fn parse_object(
    path: &Path,
    row: u64,
    text: &str,
    selected: &HashSet<String>,
) -> Result<JsonlRow, DataError> {
    let bytes = text.as_bytes();
    let mut position = 0;
    let mut values = Vec::new();
    let mut keys = HashSet::new();
    let framing = |at: usize, message: &str| {
        DataError::new(path, "NR-DATA-008", message).at(row, Some(at + 1), None)
    };
    let space = |position: &mut usize| {
        while *position < bytes.len() && matches!(bytes[*position], b' ' | b'\t' | b'\r') {
            *position += 1;
        }
    };
    space(&mut position);
    if bytes.get(position) != Some(&b'{') {
        return Err(framing(
            position,
            "Each JSONL line must be one nonempty numerical object",
        ));
    }
    position += 1;
    space(&mut position);
    if bytes.get(position) == Some(&b'}') {
        return Err(framing(position, "JSONL objects cannot be empty"));
    }
    loop {
        let column = values.len() + 1;
        if column > MAX_COLUMNS {
            return Err(DataError::new(
                path,
                "NR-DATA-007",
                "JSONL object has too many properties",
            )
            .at(row, Some(column), None));
        }
        if bytes.get(position) != Some(&b'"') {
            return Err(framing(position, "Expected a JSON object property name"));
        }
        let begin = position;
        position += 1;
        let mut escaped = false;
        while position < bytes.len() {
            let byte = bytes[position];
            position += 1;
            if position - begin > MAX_FIELD_BYTES {
                return Err(DataError::new(
                    path,
                    "NR-DATA-007",
                    "JSONL property name exceeds the encoded-byte limit",
                )
                .at(row, Some(column), None));
            }
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                break;
            }
        }
        let key: String = serde_json::from_str(&text[begin..position])
            .map_err(|_| framing(begin, "Invalid JSON property name"))?;
        if key.trim().is_empty() || !keys.insert(key.clone()) {
            return Err(DataError::new(
                path,
                "NR-DATA-004",
                "JSONL property names must be nonempty and unique",
            )
            .at(row, Some(column), Some(&key)));
        }
        space(&mut position);
        if bytes.get(position) != Some(&b':') {
            return Err(framing(position, "Expected ':' after a JSON property name"));
        }
        position += 1;
        space(&mut position);
        let begin = position;
        let wanted = selected.contains(&key);
        if wanted {
            while position < bytes.len() && !matches!(bytes[position], b',' | b'}') {
                position += 1;
            }
        } else {
            let mut depth = 0usize;
            let mut quoted = false;
            let mut escaped = false;
            while position < bytes.len() {
                let byte = bytes[position];
                if quoted {
                    if escaped {
                        escaped = false;
                    } else if byte == b'\\' {
                        escaped = true;
                    } else if byte == b'"' {
                        quoted = false;
                    }
                } else {
                    match byte {
                        b'"' => quoted = true,
                        b'[' | b'{' => {
                            depth += 1;
                            if depth > MAX_JSON_METADATA_DEPTH {
                                return Err(DataError::new(
                                    path,
                                    "NR-DATA-007",
                                    "JSONL metadata exceeds 64 nesting levels",
                                )
                                .at(row, Some(column), Some(&key)));
                            }
                        }
                        b']' | b'}' if depth > 0 => depth -= 1,
                        b',' | b'}' if depth == 0 => break,
                        _ => {}
                    }
                }
                position += 1;
                if position - begin > MAX_FIELD_BYTES {
                    return Err(DataError::new(
                        path,
                        "NR-DATA-007",
                        "JSONL metadata field exceeds the encoded-byte limit",
                    )
                    .at(row, Some(column), Some(&key)));
                }
            }
        }
        let token = text[begin..position].trim_matches([' ', '\t', '\r']);
        if token.len() > MAX_FIELD_BYTES {
            return Err(DataError::new(
                path,
                "NR-DATA-007",
                "JSONL numeric field exceeds the encoded-byte limit",
            )
            .at(row, Some(column), Some(&key)));
        }
        let number = if wanted {
            if serde_json::from_str::<serde_json::Number>(token).is_err() {
                return Err(DataError::new(path, "NR-DATA-006", "Selected JSONL values must be JSON numbers, without strings, null, booleans, arrays or nested objects").at(row, Some(column), Some(&key)));
            }
            Some(
                token
                    .parse::<f32>()
                    .ok()
                    .filter(|number| number.is_finite())
                    .ok_or_else(|| {
                        DataError::new(
                            path,
                            "NR-DATA-006",
                            "JSONL number is outside finite f32 range",
                        )
                        .at(row, Some(column), Some(&key))
                    })?,
            )
        } else {
            let mut decoder = serde_json::Deserializer::from_str(token);
            serde::de::IgnoredAny::deserialize(&mut decoder)
                .and_then(|_| decoder.end())
                .map_err(|error| {
                    DataError::new(
                        path,
                        "NR-DATA-008",
                        format!("Invalid JSONL metadata: {error}"),
                    )
                    .at(row, Some(column), Some(&key))
                })?;
            None
        };
        values.push((key, number));
        space(&mut position);
        match bytes.get(position) {
            Some(b',') => {
                position += 1;
                space(&mut position);
            }
            Some(b'}') => {
                position += 1;
                space(&mut position);
                if position != bytes.len() {
                    return Err(framing(position, "Unexpected data after JSONL object"));
                }
                return Ok(values);
            }
            _ => {
                return Err(framing(
                    position,
                    "JSONL object is missing its closing brace",
                ));
            }
        }
    }
}

struct JsonlDataset {
    config: DataConfig,
    lines: JsonlLines,
    headers: Vec<String>,
    pending: Option<JsonlRow>,
    stats: DataStats,
    failed: Option<DataError>,
    eof: bool,
}
impl JsonlDataset {
    fn open(config: &DataConfig) -> Result<Self, DataError> {
        let mut lines = JsonlLines::open(config)?;
        let pending = lines.next()?.ok_or_else(|| {
            DataError::new(
                &config.path,
                "NR-DATA-004",
                "JSONL must contain at least one numerical object",
            )
        })?;
        let headers: Vec<_> = pending.iter().map(|(name, _)| name.clone()).collect();
        for name in config.feature_columns.iter().chain(&config.target_columns) {
            if !headers.contains(name) {
                return Err(DataError::new(
                    &config.path,
                    "NR-DATA-005",
                    format!("JSONL object does not contain property {name:?}"),
                )
                .at(1, None, Some(name)));
            }
        }
        Ok(Self {
            config: config.clone(),
            lines,
            headers,
            pending: Some(pending),
            stats: DataStats {
                rows_read: 0,
                batches_read: 0,
                numeric_values_copied: 0,
                bytes_read: 0,
                bytes_consumed: 0,
                batch_capacity_elements: config.batch_size
                    * (config.feature_count() + config.target_count()),
                peak_batch_rows: 0,
            },
            failed: None,
            eof: false,
        })
    }
    fn stats(&self) -> DataStats {
        let mut stats = self.stats.clone();
        stats.bytes_read = self.lines.reader.get_ref().bytes_read;
        stats.bytes_consumed = self.lines.bytes_consumed;
        stats
    }
    fn next_batch(&mut self) -> Result<Option<Batch>, DataError> {
        if let Some(error) = &self.failed {
            return Err(error.clone());
        }
        if self.eof {
            return Ok(None);
        }
        let result = self.next_inner();
        if let Err(error) = &result {
            self.failed = Some(error.clone());
        }
        result
    }
    fn next_inner(&mut self) -> Result<Option<Batch>, DataError> {
        let mut batch = Batch {
            features: Vec::new(),
            targets: Vec::new(),
            rows: 0,
            feature_count: self.config.feature_count(),
            target_count: self.config.target_count(),
        };
        for (buffer, count) in [
            (&mut batch.features, self.config.feature_count()),
            (&mut batch.targets, self.config.target_count()),
        ] {
            buffer
                .try_reserve_exact(self.config.batch_size * count)
                .map_err(|_| {
                    DataError::new(
                        &self.config.path,
                        "NR-DATA-007",
                        "Cannot reserve the bounded JSONL batch",
                    )
                })?;
        }
        for _ in 0..self.config.batch_size {
            let next = if let Some(row) = self.pending.take() {
                Some(row)
            } else {
                self.lines.next()?
            };
            let Some(row) = next else {
                self.eof = true;
                break;
            };
            let values: HashMap<_, _> = row
                .iter()
                .map(|(key, value)| (key.as_str(), *value))
                .collect();
            if values.len() != self.headers.len()
                || self
                    .headers
                    .iter()
                    .any(|name| !values.contains_key(name.as_str()))
            {
                return Err(DataError::new(&self.config.path, "NR-DATA-010", "JSONL object property set changed; every row must match the first object's schema").at(self.lines.row, None, None));
            }
            for name in &self.config.feature_columns {
                batch
                    .features
                    .push(
                        values
                            .get(name.as_str())
                            .copied()
                            .flatten()
                            .ok_or_else(|| {
                                DataError::new(
                                    &self.config.path,
                                    "NR-DATA-006",
                                    "Selected JSONL value is not a finite f32",
                                )
                                .at(
                                    self.lines.row,
                                    None,
                                    Some(name),
                                )
                            })?,
                    );
            }
            for name in &self.config.target_columns {
                batch
                    .targets
                    .push(
                        values
                            .get(name.as_str())
                            .copied()
                            .flatten()
                            .ok_or_else(|| {
                                DataError::new(
                                    &self.config.path,
                                    "NR-DATA-006",
                                    "Selected JSONL value is not a finite f32",
                                )
                                .at(
                                    self.lines.row,
                                    None,
                                    Some(name),
                                )
                            })?,
                    );
            }
            batch.rows += 1;
            self.stats.rows_read += 1;
            self.stats.numeric_values_copied += (batch.feature_count + batch.target_count) as u64;
        }
        if batch.rows == 0 {
            return Ok(None);
        }
        self.stats.batches_read += 1;
        self.stats.peak_batch_rows = self.stats.peak_batch_rows.max(batch.rows);
        Ok(Some(batch))
    }
}
