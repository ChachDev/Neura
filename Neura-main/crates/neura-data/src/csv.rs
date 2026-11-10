use ::csv::{Reader, ReaderBuilder, StringRecord};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    fmt,
    fs::File,
    io::{self, BufRead, BufReader, Read},
    path::{Path, PathBuf},
};

pub const MAX_BATCH_SIZE: usize = 65_536;
pub const MAX_BATCH_ELEMENTS: usize = 1_048_576;
pub const MAX_COLUMNS: usize = 1_024;
pub const MAX_RECORD_BYTES: usize = 1_048_576;
pub const MAX_FIELD_BYTES: usize = 65_536;
pub const MAX_PREVIEW_ROWS: usize = 100;
pub const MAX_PREVIEW_BYTES: usize = 1_048_576;
pub const MAX_TEXT_ROWS: usize = 5_000;
pub const MAX_TEXT_BYTES: usize = 8 * 1_048_576;
const INPUT_BUFFER_BYTES: usize = 16_384;
const DECODER_BUFFER_BYTES: usize = 8_192;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(transparent)]
pub struct DataError(Box<DataErrorDetails>);

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DataErrorDetails {
    pub code: String,
    pub message: String,
    pub path: PathBuf,
    /// CSV/TSV logical record including header 1; JSONL physical line starting at 1.
    pub row: Option<u64>,
    /// One-based source field/property ordinal, not the selected tensor column.
    /// JSONL framing errors use the one-based source byte position within the line.
    pub column: Option<usize>,
    pub column_name: Option<String>,
}

impl std::ops::Deref for DataError {
    type Target = DataErrorDetails;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl std::ops::DerefMut for DataError {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl DataError {
    pub(crate) fn new(path: &Path, code: &str, message: impl Into<String>) -> Self {
        Self(Box::new(DataErrorDetails {
            code: code.into(),
            message: message.into(),
            path: path.to_owned(),
            row: None,
            column: None,
            column_name: None,
        }))
    }
    pub(crate) fn at(mut self, row: u64, column: Option<usize>, name: Option<&str>) -> Self {
        self.row = Some(row);
        self.column = column;
        self.column_name = name.map(str::to_owned);
        self
    }
}

impl fmt::Display for DataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.path.display(), self.code)?;
        if let Some(row) = self.row {
            write!(f, " at source row {row}")?;
        }
        if let Some(column) = self.column {
            write!(f, ", column {column}")?;
        }
        write!(f, ": {}", self.message)
    }
}
impl std::error::Error for DataError {}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CsvDatasetConfig {
    pub path: PathBuf,
    pub feature_columns: Vec<String>,
    pub target_columns: Vec<String>,
    pub batch_size: usize,
}

impl CsvDatasetConfig {
    pub fn open_reader(&self) -> Result<CsvDataset, DataError> {
        CsvDataset::open(
            &self.path,
            &self.feature_columns,
            &self.target_columns,
            self.batch_size,
        )
    }
    pub fn feature_count(&self) -> usize {
        self.feature_columns.len()
    }
    pub fn target_count(&self) -> usize {
        self.target_columns.len()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Batch {
    /// Row-major f32 values, in the explicitly requested column order.
    pub features: Vec<f32>,
    pub targets: Vec<f32>,
    pub rows: usize,
    pub feature_count: usize,
    pub target_count: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct CsvStats {
    pub rows_read: u64,
    pub batches_read: u64,
    pub numeric_values_copied: u64,
    /// Bytes actually read from the file, including bounded read-ahead.
    pub bytes_read: u64,
    /// Raw source bytes delivered to the decoder, including a leading BOM.
    pub bytes_consumed: u64,
    /// Fixed maximum payload reservation for one returned batch, in f32 values.
    pub batch_capacity_elements: usize,
    pub peak_batch_rows: usize,
}

/// A finite-f32 CSV stream. Only the header is decoded by `open`; data records
/// are decoded on demand. File read-ahead is fixed and does not retain the file.
pub struct CsvDataset {
    config: CsvDatasetConfig,
    delimiter: u8,
    rows: CsvRows,
    features: Vec<usize>,
    targets: Vec<usize>,
    rows_read: u64,
    batches_read: u64,
    numeric_values_copied: u64,
    peak_batch_rows: usize,
    eof: bool,
    failed: Option<DataError>,
}

impl CsvDataset {
    pub fn open(
        path: &Path,
        feature_columns: &[String],
        target_columns: &[String],
        batch_size: usize,
    ) -> Result<Self, DataError> {
        Self::open_delimited(path, feature_columns, target_columns, batch_size, b',')
    }

    pub(crate) fn open_delimited(
        path: &Path,
        feature_columns: &[String],
        target_columns: &[String],
        batch_size: usize,
        delimiter: u8,
    ) -> Result<Self, DataError> {
        validate_selection(path, feature_columns, target_columns, batch_size)?;
        let rows = CsvRows::open_delimited(path, delimiter)?;
        let lookup: HashMap<&str, usize> = rows
            .headers
            .iter()
            .enumerate()
            .map(|(i, name)| (name.as_str(), i))
            .collect();
        let select = |names: &[String]| -> Result<Vec<usize>, DataError> {
            names
                .iter()
                .map(|name| {
                    lookup.get(name.as_str()).copied().ok_or_else(|| {
                        DataError::new(
                            path,
                            "NR-DATA-005",
                            format!("CSV header does not contain column {name:?}"),
                        )
                        .at(1, None, Some(name))
                    })
                })
                .collect()
        };
        let features = select(feature_columns)?;
        let targets = select(target_columns)?;
        Ok(Self {
            config: CsvDatasetConfig {
                path: path.to_owned(),
                feature_columns: feature_columns.to_vec(),
                target_columns: target_columns.to_vec(),
                batch_size,
            },
            delimiter,
            rows,
            features,
            targets,
            rows_read: 0,
            batches_read: 0,
            numeric_values_copied: 0,
            peak_batch_rows: 0,
            eof: false,
            failed: None,
        })
    }

    pub fn config(&self) -> CsvDatasetConfig {
        self.config.clone()
    }
    pub fn path(&self) -> &Path {
        &self.config.path
    }
    pub fn headers(&self) -> &[String] {
        &self.rows.headers
    }
    pub fn feature_columns(&self) -> &[String] {
        &self.config.feature_columns
    }
    pub fn target_columns(&self) -> &[String] {
        &self.config.target_columns
    }
    pub fn feature_count(&self) -> usize {
        self.features.len()
    }
    pub fn target_count(&self) -> usize {
        self.targets.len()
    }
    pub fn batch_size(&self) -> usize {
        self.config.batch_size
    }
    pub fn rows_read(&self) -> u64 {
        self.rows_read
    }
    pub fn batches_read(&self) -> u64 {
        self.batches_read
    }
    pub fn numeric_values_copied(&self) -> u64 {
        self.numeric_values_copied
    }
    pub fn bytes_read(&self) -> u64 {
        self.rows.bytes_read()
    }
    pub fn bytes_consumed(&self) -> u64 {
        self.rows.bytes_consumed()
    }
    pub fn stats(&self) -> CsvStats {
        CsvStats {
            rows_read: self.rows_read,
            batches_read: self.batches_read,
            numeric_values_copied: self.numeric_values_copied,
            bytes_read: self.bytes_read(),
            bytes_consumed: self.bytes_consumed(),
            batch_capacity_elements: self.batch_size()
                * (self.feature_count() + self.target_count()),
            peak_batch_rows: self.peak_batch_rows,
        }
    }

    /// A short final batch is returned normally. An error discards that batch
    /// and leaves the reader failed until `rewind` (or a fresh reader) succeeds.
    pub fn next_batch(&mut self) -> Result<Option<Batch>, DataError> {
        if let Some(error) = &self.failed {
            return Err(error.clone());
        }
        if self.eof {
            return Ok(None);
        }
        let result = self.next_batch_inner();
        if let Err(error) = &result {
            self.failed = Some(error.clone());
        }
        result
    }

    fn next_batch_inner(&mut self) -> Result<Option<Batch>, DataError> {
        let mut batch = Batch {
            features: Vec::new(),
            targets: Vec::new(),
            rows: 0,
            feature_count: self.feature_count(),
            target_count: self.target_count(),
        };
        batch
            .features
            .try_reserve_exact(self.batch_size() * batch.feature_count)
            .map_err(|_| {
                DataError::new(
                    self.path(),
                    "NR-DATA-007",
                    "Cannot reserve the bounded feature batch",
                )
            })?;
        batch
            .targets
            .try_reserve_exact(self.batch_size() * batch.target_count)
            .map_err(|_| {
                DataError::new(
                    self.path(),
                    "NR-DATA-007",
                    "Cannot reserve the bounded target batch",
                )
            })?;
        for _ in 0..self.batch_size() {
            if !self.rows.read()? {
                self.eof = true;
                break;
            }
            let row = self.rows.row;
            for &column in &self.features {
                batch.features.push(parse_number(
                    &self.rows.path,
                    &self.rows.record,
                    &self.rows.headers,
                    row,
                    column,
                )?);
            }
            for &column in &self.targets {
                batch.targets.push(parse_number(
                    &self.rows.path,
                    &self.rows.record,
                    &self.rows.headers,
                    row,
                    column,
                )?);
            }
            batch.rows += 1;
            self.rows_read += 1;
            self.numeric_values_copied += (batch.feature_count + batch.target_count) as u64;
        }
        if batch.rows == 0 {
            return Ok(None);
        }
        self.batches_read += 1;
        self.peak_batch_rows = self.peak_batch_rows.max(batch.rows);
        Ok(Some(batch))
    }

    /// Reopen from disk, revalidate the header, and reset counters. No content
    /// hash or immutable-file guarantee is implied across epochs.
    pub fn rewind(&mut self) -> Result<(), DataError> {
        let reopened = Self::open_delimited(
            self.path(),
            &self.config.feature_columns,
            &self.config.target_columns,
            self.batch_size(),
            self.delimiter,
        )?;
        *self = reopened;
        Ok(())
    }
}

pub(crate) fn validate_selection(
    path: &Path,
    features: &[String],
    targets: &[String],
    batch_size: usize,
) -> Result<(), DataError> {
    if batch_size == 0 || batch_size > MAX_BATCH_SIZE {
        return Err(DataError::new(
            path,
            "NR-DATA-007",
            format!("Batch size must be between 1 and {MAX_BATCH_SIZE}"),
        ));
    }
    if features.is_empty() || targets.is_empty() {
        return Err(DataError::new(
            path,
            "NR-DATA-005",
            "Feature and target selections must both be nonempty",
        ));
    }
    let width = features
        .len()
        .checked_add(targets.len())
        .filter(|n| *n <= MAX_COLUMNS)
        .ok_or_else(|| DataError::new(path, "NR-DATA-007", "Too many selected columns"))?;
    if batch_size
        .checked_mul(width)
        .is_none_or(|n| n > MAX_BATCH_ELEMENTS)
    {
        return Err(DataError::new(
            path,
            "NR-DATA-007",
            format!("A batch may contain at most {MAX_BATCH_ELEMENTS} numeric values"),
        ));
    }
    let mut name_bytes = 0usize;
    for selection in [features, targets] {
        let mut seen = HashSet::new();
        for name in selection {
            name_bytes = name_bytes.saturating_add(name.len());
            if name.len() > MAX_FIELD_BYTES || name_bytes > MAX_RECORD_BYTES {
                return Err(DataError::new(
                    path,
                    "NR-DATA-007",
                    "Selected column names exceed the bounded name budget",
                ));
            }
            if name.trim().is_empty() || !seen.insert(name.as_str()) {
                return Err(DataError::new(
                    path,
                    "NR-DATA-005",
                    "Column selections cannot contain empty or repeated names",
                ));
            }
        }
    }
    Ok(())
}

fn parse_number(
    path: &Path,
    record: &StringRecord,
    headers: &[String],
    row: u64,
    column: usize,
) -> Result<f32, DataError> {
    let text = record.get(column).unwrap_or("").trim();
    let value = text.parse::<f32>().ok().filter(|value| value.is_finite());
    value.ok_or_else(|| {
        let excerpt: String = text.chars().take(64).collect();
        DataError::new(
            path,
            "NR-DATA-006",
            format!("Expected a finite f32 number, got {excerpt:?}"),
        )
        .at(
            row,
            Some(column + 1),
            headers.get(column).map(String::as_str),
        )
    })
}

#[derive(Clone, Debug, Serialize)]
pub struct CsvPreview {
    pub path: PathBuf,
    pub headers: Vec<String>,
    pub rows: Vec<Vec<String>>,
    /// None when only the header was requested; otherwise one extra record was
    /// examined to determine whether more rows exist.
    pub has_more: Option<bool>,
    pub bytes_read: u64,
    pub bytes_consumed: u64,
}

pub fn csv_headers(path: &Path) -> Result<Vec<String>, DataError> {
    Ok(CsvRows::open(path)?.headers)
}

pub(crate) fn delimited_headers(path: &Path, delimiter: u8) -> Result<Vec<String>, DataError> {
    Ok(CsvRows::open_delimited(path, delimiter)?.headers)
}

pub fn inspect_csv(path: &Path, max_rows: usize) -> Result<CsvPreview, DataError> {
    if max_rows > MAX_PREVIEW_ROWS {
        return Err(DataError::new(
            path,
            "NR-DATA-007",
            "CSV preview row limit exceeded",
        ));
    }
    let mut reader = CsvRows::open(path)?;
    let mut rows = Vec::new();
    let mut bytes = 0usize;
    let mut reached_eof = false;
    for _ in 0..max_rows {
        if !reader.read()? {
            reached_eof = true;
            break;
        }
        bytes = bytes.saturating_add(reader.record.as_slice().len());
        if bytes > MAX_PREVIEW_BYTES {
            return Err(
                DataError::new(path, "NR-DATA-007", "CSV preview byte limit exceeded")
                    .at(reader.row, None, None),
            );
        }
        rows.push(reader.record.iter().map(str::to_owned).collect());
    }
    let has_more = if max_rows == 0 {
        None
    } else if reached_eof {
        Some(false)
    } else {
        Some(reader.read()?)
    };
    Ok(CsvPreview {
        path: path.to_owned(),
        headers: reader.headers.clone(),
        rows,
        has_more,
        bytes_read: reader.bytes_read(),
        bytes_consumed: reader.bytes_consumed(),
    })
}

/// Read at most `max_rows` selected text values. Tuple indices are one-based
/// data-row indices (the header is excluded). This is a bounded import, not a
/// validation or hash of the remaining file.
pub fn read_text_column(
    path: &Path,
    column: &str,
    max_rows: usize,
) -> Result<Vec<(usize, String)>, DataError> {
    if max_rows == 0 || max_rows > MAX_TEXT_ROWS {
        return Err(DataError::new(
            path,
            "NR-DATA-007",
            format!("Text import requires 1..={MAX_TEXT_ROWS} rows"),
        ));
    }
    let mut reader = CsvRows::open(path)?;
    let index = reader
        .headers
        .iter()
        .position(|name| name == column)
        .ok_or_else(|| {
            DataError::new(
                path,
                "NR-DATA-005",
                format!("CSV header does not contain column {column:?}"),
            )
            .at(1, None, Some(column))
        })?;
    let mut result = Vec::new();
    let mut bytes = 0usize;
    for row in 1..=max_rows {
        if !reader.read()? {
            break;
        }
        let text = reader.record.get(index).unwrap_or("");
        bytes = bytes.saturating_add(text.len());
        if bytes > MAX_TEXT_BYTES {
            return Err(DataError::new(
                path,
                "NR-DATA-007",
                "Selected text exceeds the import byte limit",
            )
            .at(reader.row, Some(index + 1), Some(column)));
        }
        result.push((row, text.to_owned()));
    }
    Ok(result)
}

struct CsvRows {
    path: PathBuf,
    reader: Reader<StrictCsvRead>,
    record: StringRecord,
    headers: Vec<String>,
    row: u64,
}

impl CsvRows {
    fn open(path: &Path) -> Result<Self, DataError> {
        Self::open_delimited(path, b',')
    }
    fn open_delimited(path: &Path, delimiter: u8) -> Result<Self, DataError> {
        let input = StrictCsvRead::open(path, delimiter).map_err(|error| {
            DataError::new(path, "NR-DATA-001", format!("Cannot open CSV: {error}"))
        })?;
        let reader = ReaderBuilder::new()
            .delimiter(delimiter)
            .has_headers(false)
            .flexible(false)
            .buffer_capacity(DECODER_BUFFER_BYTES)
            .from_reader(input);
        let mut rows = Self {
            path: path.to_owned(),
            reader,
            record: StringRecord::new(),
            headers: Vec::new(),
            row: 0,
        };
        if !rows.read()? || rows.record.is_empty() {
            return Err(DataError::new(
                path,
                "NR-DATA-004",
                "CSV must begin with a nonempty header record",
            ));
        }
        let mut seen = HashSet::new();
        for (column, name) in rows.record.iter().enumerate() {
            if name.trim().is_empty() || !seen.insert(name) {
                return Err(DataError::new(
                    path,
                    "NR-DATA-004",
                    "CSV header names must be nonempty and unique",
                )
                .at(1, Some(column + 1), Some(name)));
            }
        }
        rows.headers = rows.record.iter().map(str::to_owned).collect();
        Ok(rows)
    }

    fn read(&mut self) -> Result<bool, DataError> {
        match self.reader.read_record(&mut self.record) {
            Ok(exists) => {
                if exists {
                    self.row += 1;
                }
                Ok(exists)
            }
            Err(error) => {
                if let Some(violation) = &self.reader.get_ref().failure {
                    return Err(
                        DataError::new(&self.path, violation.code, &violation.message).at(
                            violation.row,
                            Some(violation.column),
                            None,
                        ),
                    );
                }
                let row = error
                    .position()
                    .map(|position| position.record() + 1)
                    .unwrap_or(self.row + 1);
                let (code, column) = match error.kind() {
                    ::csv::ErrorKind::Utf8 { err, .. } => ("NR-DATA-003", Some(err.field() + 1)),
                    ::csv::ErrorKind::Io(_) => ("NR-DATA-001", None),
                    _ => ("NR-DATA-002", None),
                };
                Err(DataError::new(&self.path, code, error.to_string()).at(
                    row,
                    column,
                    column
                        .and_then(|i| self.headers.get(i - 1))
                        .map(String::as_str),
                ))
            }
        }
    }
    fn bytes_read(&self) -> u64 {
        self.reader.get_ref().input.get_ref().bytes_read
    }
    fn bytes_consumed(&self) -> u64 {
        self.reader.get_ref().bytes_consumed
    }
}

struct CountingFile {
    file: File,
    bytes_read: u64,
}
impl Read for CountingFile {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let count = self.file.read(output)?;
        self.bytes_read += count as u64;
        Ok(count)
    }
}

#[derive(Clone)]
struct Violation {
    code: &'static str,
    message: String,
    row: u64,
    column: usize,
}

#[derive(Clone, Copy)]
enum QuoteState {
    Start,
    Unquoted,
    Quoted,
    Closed,
}

struct Scanner {
    delimiter: u8,
    state: QuoteState,
    row: u64,
    column: usize,
    record_bytes: usize,
    field_bytes: usize,
    has_content: bool,
    after_cr: bool,
}

impl Scanner {
    fn new(delimiter: u8) -> Self {
        Self {
            delimiter,
            state: QuoteState::Start,
            row: 1,
            column: 1,
            record_bytes: 0,
            field_bytes: 0,
            has_content: false,
            after_cr: false,
        }
    }
    fn error(&self, code: &'static str, message: &str) -> Violation {
        Violation {
            code,
            message: message.into(),
            row: self.row,
            column: self.column,
        }
    }
    fn field_byte(&mut self) -> Result<(), Violation> {
        self.field_bytes += 1;
        if self.field_bytes > MAX_FIELD_BYTES {
            Err(self.error("NR-DATA-007", "CSV field exceeds the encoded-byte limit"))
        } else {
            Ok(())
        }
    }
    fn next_field(&mut self) -> Result<(), Violation> {
        self.column += 1;
        self.field_bytes = 0;
        self.state = QuoteState::Start;
        if self.column > MAX_COLUMNS {
            Err(self.error("NR-DATA-007", "CSV record has too many columns"))
        } else {
            Ok(())
        }
    }
    /// Validate framing/quote placement and bound raw bytes before the csv
    /// decoder can grow its record allocation. Decoding remains the csv crate's job.
    fn byte(&mut self, byte: u8) -> Result<bool, Violation> {
        if self.after_cr {
            self.after_cr = false;
            if byte == b'\n' {
                return Ok(false);
            }
        }
        self.record_bytes += 1;
        if self.record_bytes > MAX_RECORD_BYTES {
            return Err(self.error("NR-DATA-007", "CSV record exceeds the encoded-byte limit"));
        }
        if matches!(byte, b'\r' | b'\n') && !matches!(self.state, QuoteState::Quoted) {
            if self.has_content {
                self.row += 1;
            }
            self.column = 1;
            self.record_bytes = 0;
            self.field_bytes = 0;
            self.has_content = false;
            self.after_cr = byte == b'\r';
            self.state = QuoteState::Start;
            return Ok(true);
        }
        self.has_content = true;
        match self.state {
            QuoteState::Start => match byte {
                b'"' => {
                    self.field_byte()?;
                    self.state = QuoteState::Quoted;
                }
                value if value == self.delimiter => self.next_field()?,
                _ => {
                    self.field_byte()?;
                    self.state = QuoteState::Unquoted;
                }
            },
            QuoteState::Unquoted => match byte {
                b'"' => return Err(self.error("NR-DATA-002", "Quote inside an unquoted CSV field")),
                value if value == self.delimiter => self.next_field()?,
                _ => self.field_byte()?,
            },
            QuoteState::Quoted => {
                self.field_byte()?;
                if byte == b'"' {
                    self.state = QuoteState::Closed;
                }
            }
            QuoteState::Closed => match byte {
                b'"' => {
                    self.field_byte()?;
                    self.state = QuoteState::Quoted;
                }
                value if value == self.delimiter => self.next_field()?,
                _ => {
                    return Err(
                        self.error("NR-DATA-002", "Unexpected byte after a closing CSV quote")
                    );
                }
            },
        }
        Ok(false)
    }
    fn finish(&self) -> Result<(), Violation> {
        if matches!(self.state, QuoteState::Quoted) {
            Err(self.error("NR-DATA-002", "Unclosed quoted CSV field at end of file"))
        } else {
            Ok(())
        }
    }
}

struct StrictCsvRead {
    input: BufReader<CountingFile>,
    scanner: Scanner,
    failure: Option<Violation>,
    bytes_consumed: u64,
}

impl StrictCsvRead {
    fn open(path: &Path, delimiter: u8) -> io::Result<Self> {
        let mut input = BufReader::with_capacity(
            INPUT_BUFFER_BYTES,
            CountingFile {
                file: File::open(path)?,
                bytes_read: 0,
            },
        );
        let bom = input.fill_buf()?.starts_with(&[0xef, 0xbb, 0xbf]);
        if bom {
            input.consume(3);
        }
        Ok(Self {
            input,
            scanner: Scanner::new(delimiter),
            failure: None,
            bytes_consumed: if bom { 3 } else { 0 },
        })
    }
    fn reject(&mut self, violation: Violation) -> io::Error {
        let message = violation.message.clone();
        self.failure = Some(violation);
        io::Error::new(io::ErrorKind::InvalidData, message)
    }
}

impl Read for StrictCsvRead {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        if output.is_empty() {
            return Ok(0);
        }
        if let Some(violation) = &self.failure {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                &*violation.message,
            ));
        }
        let available = self.input.fill_buf()?;
        if available.is_empty() {
            if let Err(violation) = self.scanner.finish() {
                return Err(self.reject(violation));
            }
            return Ok(0);
        }
        let mut copied = 0;
        let mut violation = None;
        for &byte in &available[..available.len().min(output.len())] {
            match self.scanner.byte(byte) {
                Ok(end_record) => {
                    output[copied] = byte;
                    copied += 1;
                    if end_record {
                        break;
                    }
                }
                Err(error) => {
                    violation = Some(error);
                    break;
                }
            }
        }
        if let Some(violation) = violation {
            return Err(self.reject(violation));
        }
        self.input.consume(copied);
        self.bytes_consumed += copied as u64;
        Ok(copied)
    }
}
