//! Bounded streaming data readers, independent of tensor backends.

pub mod csv;
pub mod source;
pub use source::{
    DataConfig, DataReader, DataStats, SourceFormat, detect_format, detect_format_for_columns,
};

pub use csv::{
    Batch, CsvDataset, CsvDatasetConfig, CsvPreview, CsvStats, DataError, MAX_BATCH_ELEMENTS,
    MAX_BATCH_SIZE, MAX_COLUMNS, MAX_FIELD_BYTES, MAX_RECORD_BYTES, csv_headers, inspect_csv,
    read_text_column,
};
pub mod annotations;
pub mod text;
pub mod tokenizer;
