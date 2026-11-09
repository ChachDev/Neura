//! One bounded entry point for discovering local sources. Inspection identifies
//! capabilities; it never claims that an unknown/document codec was decoded.
use std::{
    fs::{self, File},
    io::{self, Read},
    path::{Path, PathBuf},
};

pub const MAX_INPUT_ENTRIES: usize = 5_000;
const MAX_INPUT_DEPTH: usize = 16;
const PREFIX_BYTES: usize = 16_384;
const MAX_INSPECT_FILES: usize = 100;

#[derive(Debug)]
pub struct SourceInfo {
    pub path: PathBuf,
    pub bytes: u64,
    pub kind: &'static str,
    pub format: String,
    pub numeric_batches: bool,
    pub annotation: bool,
    pub adapter_note: &'static str,
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

/// Deterministic traversal with an entry budget, no symlink following and no
/// partial-success truncation. A folder with unsupported files is still useful
/// to inspect, but consumers must explicitly decide which adapters to use.
pub fn collect_files(path: &Path) -> io::Result<Vec<PathBuf>> {
    let root = path.canonicalize()?;
    if root.is_file() {
        return Ok(vec![root]);
    }
    if !root.is_dir() {
        return Err(invalid("Input must be a regular file or directory"));
    }
    let mut pending = vec![(root, 0usize)];
    let mut files = Vec::new();
    let mut entries = 0usize;
    while let Some((directory, depth)) = pending.pop() {
        for entry in fs::read_dir(directory)? {
            let entry = entry?;
            entries += 1;
            if entries > MAX_INPUT_ENTRIES {
                return Err(invalid(
                    "Input exceeds 5000 directory entries; choose a smaller folder",
                ));
            }
            let kind = entry.file_type()?;
            if kind.is_symlink() {
                return Err(invalid(format!(
                    "Folder input does not follow links: {}; pass the intended source explicitly",
                    entry.path().display()
                )));
            }
            if kind.is_dir() {
                if depth >= MAX_INPUT_DEPTH {
                    return Err(invalid("Input exceeds 16 nested directory levels"));
                }
                pending.push((entry.path(), depth + 1));
            } else if kind.is_file() {
                files.push(entry.path());
            } else {
                return Err(invalid("Input contains a non-regular file"));
            }
        }
    }
    files.sort();
    Ok(files)
}

fn utf8_prefix(bytes: &[u8], complete: bool) -> Option<&str> {
    match std::str::from_utf8(bytes) {
        Ok(text) => Some(text.trim_start_matches('\u{feff}')),
        Err(error) if !complete && error.error_len().is_none() => {
            std::str::from_utf8(&bytes[..error.valid_up_to()]).ok()
        }
        Err(_) => None,
    }
}

pub fn inspect_file(path: &Path) -> io::Result<SourceInfo> {
    let path = path.canonicalize()?;
    let metadata = fs::metadata(&path)?;
    if !metadata.is_file() {
        return Err(invalid("Expected a regular source file"));
    }
    let extension = path
        .extension()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase();
    let mut prefix = Vec::new();
    File::open(&path)?
        .take(PREFIX_BYTES as u64)
        .read_to_end(&mut prefix)?;
    let text = utf8_prefix(&prefix, metadata.len() <= PREFIX_BYTES as u64)
        .filter(|text| !text.contains('\0'));
    let detected_table = if !matches!(
        extension.as_str(),
        "json"
            | "pdf"
            | "docx"
            | "doc"
            | "odt"
            | "pptx"
            | "xlsx"
            | "parquet"
            | "arrow"
            | "txt"
            | "md"
            | "rst"
            | "log"
            | "text"
    ) && crate::label_server::mime(
        &path,
        neura_data::annotations::SampleKind::Image,
    )
    .is_none()
        && crate::label_server::mime(&path, neura_data::annotations::SampleKind::Video).is_none()
        && crate::label_server::mime(&path, neura_data::annotations::SampleKind::Audio).is_none()
    {
        neura_data::detect_format(&path).ok()
    } else {
        None
    };
    let (kind, format, numeric_batches, annotation, adapter_note) = match extension.as_str() {
        "csv" => (
            "table",
            "csv",
            true,
            false,
            "Select feature and target columns for data_batches",
        ),
        "tsv" => (
            "table",
            "tsv",
            true,
            false,
            "Select feature and target columns for data_batches",
        ),
        "jsonl" | "ndjson" => (
            "table",
            "jsonl",
            true,
            false,
            "One object per line; numeric columns use data_batches",
        ),
        "json" => (
            "structured",
            "json",
            false,
            false,
            "Nested JSON/arrays need an explicit adapter; JSONL rows are supported",
        ),
        "pdf" | "docx" | "doc" | "odt" | "pptx" | "xlsx" => (
            "document",
            extension.as_str(),
            false,
            false,
            "Source recognized; extraction/decoding adapter is not installed",
        ),
        "parquet" | "arrow" => (
            "table",
            extension.as_str(),
            false,
            false,
            "Source recognized; a columnar decoding adapter is not installed",
        ),
        "txt" | "md" | "rst" | "log" | "text" if text.is_some() => (
            "text",
            "utf8",
            false,
            true,
            "UTF-8 preview only; complete text validated during import",
        ),
        _ if detected_table.is_some() => (
            "table",
            match detected_table.unwrap() {
                neura_data::SourceFormat::Csv => "csv",
                neura_data::SourceFormat::Tsv => "tsv",
                neura_data::SourceFormat::Jsonl => "jsonl",
                neura_data::SourceFormat::Auto => unreachable!(),
            },
            true,
            false,
            "Format inferred from a bounded prefix; columns validated by data_batches",
        ),
        _ if crate::label_server::mime(&path, neura_data::annotations::SampleKind::Image)
            .is_some() =>
        {
            (
                "image",
                extension.as_str(),
                false,
                true,
                "Annotation supported; tensor decoding is a separate adapter",
            )
        }
        _ if crate::label_server::mime(&path, neura_data::annotations::SampleKind::Video)
            .is_some() =>
        {
            (
                "video",
                extension.as_str(),
                false,
                true,
                "Browser codec required; ambiguous containers default to video",
            )
        }
        _ if crate::label_server::mime(&path, neura_data::annotations::SampleKind::Audio)
            .is_some() =>
        {
            (
                "audio",
                extension.as_str(),
                false,
                true,
                "Browser codec required; tensor decoding is a separate adapter",
            )
        }
        _ if text.is_some_and(|value| value.trim_start().starts_with('{')) => (
            "structured",
            "json-like",
            false,
            false,
            "JSON-like prefix; row structure is checked by the selected reader",
        ),
        _ if text.is_some() => (
            "text",
            "utf8",
            false,
            true,
            "UTF-8 preview only; complete text validated during import",
        ),
        _ => (
            "binary",
            "unknown",
            false,
            false,
            "Raw source identified; an explicit decoding adapter is required",
        ),
    };
    Ok(SourceInfo {
        path,
        bytes: metadata.len(),
        kind,
        format: format.into(),
        numeric_batches,
        annotation,
        adapter_note,
    })
}

pub fn inspect(path: &Path, limit: usize) -> io::Result<serde_json::Value> {
    if limit > MAX_INSPECT_FILES {
        return Err(invalid("Inspection --limit must be between 0 and 100"));
    }
    let files = collect_files(path)?;
    let sources = files
        .iter()
        .take(limit)
        .map(|path| inspect_file(path))
        .collect::<io::Result<Vec<_>>>()?;
    let sources: Vec<_> = sources.into_iter().map(|source| serde_json::json!({
        "path":source.path, "bytes":source.bytes, "kind":source.kind, "format":source.format,
        "numeric_batches":source.numeric_batches, "annotation":source.annotation,
        "adapter_note":source.adapter_note
    })).collect();
    Ok(
        serde_json::json!({"message_type":"data_sources", "schema_version":1,
        "path":path.canonicalize()?, "files":files.len(), "sources":sources,
        "shown":sources.len(), "truncated":files.len()>sources.len(),
        "inspection_only":true}),
    )
}
