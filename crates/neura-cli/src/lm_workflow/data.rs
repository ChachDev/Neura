//! Bounded document indexing and lazy token windows. A disposable disk cache
//! avoids repeated BPE while source validation and window order stay unchanged.
#[path = "data_cache.rs"]
mod cache;

use super::{Result, Window};
use neura_data::tokenizer::ByteBpe;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File, Metadata},
    io::{BufRead, BufReader, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    time::SystemTime,
};

pub(super) const MAX_CORPUS: usize = 64 * 1024 * 1024;
// Preserve old byte-project documents, whose entire corpus could be 2 MiB.
pub(super) const MAX_LINE: usize = 2 * 1024 * 1024;
pub(super) const MAX_DOCS: usize = 100_000;
pub(super) const MAX_WINDOWS: usize = 1_000_000;

/// Serialized resource policy; these limits do not alter document identity,
/// tokenization, split membership, or the order of training windows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct CorpusLimits {
    pub max_bytes: u64,
    pub max_documents: usize,
    pub max_windows: usize,
}
impl Default for CorpusLimits {
    fn default() -> Self {
        Self {
            max_bytes: MAX_CORPUS as u64,
            max_documents: MAX_DOCS,
            max_windows: MAX_WINDOWS,
        }
    }
}
impl CorpusLimits {
    pub(super) fn scalable() -> Self {
        Self {
            max_bytes: 8 * 1024 * 1024 * 1024,
            max_documents: 1_000_000,
            max_windows: 100_000_000,
        }
    }
    pub(super) fn is_default(&self) -> bool {
        *self == Self::default()
    }
    pub(super) fn validate(&self) -> Result<()> {
        if !(1..=1024 * 1024 * 1024 * 1024).contains(&self.max_bytes)
            || !(3..=10_000_000).contains(&self.max_documents)
            || !(1..=1_000_000_000).contains(&self.max_windows)
        {
            return Err("Corpus limits require 1..1099511627776 bytes, 3..10000000 documents and 1..1000000000 windows".into());
        }
        if usize::try_from(self.max_bytes).is_err() {
            return Err("This corpus byte limit requires a 64-bit build".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Split {
    Train,
    Validation,
    Test,
}
impl Split {
    fn parse(value: &str) -> Result<Self> {
        match value {
            "train" => Ok(Self::Train),
            "validation" => Ok(Self::Validation),
            "test" => Ok(Self::Test),
            _ => Err(format!(
                "Unknown corpus split '{value}'; expected train, validation or test"
            )),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Document {
    split: String,
    text: String,
    group_id: Option<String>,
}

fn parse_document(bytes: &[u8]) -> Result<Document> {
    let mut document: Document =
        serde_json::from_slice(bytes).map_err(|e| format!("Invalid corpus JSON: {e}"))?;
    document.text = document.text.replace("\r\n", "\n").trim().to_owned();
    if document.text.len() < 2 {
        return Err("Every document needs at least two normalized UTF-8 bytes".into());
    }
    if let Some(group) = &mut document.group_id {
        *group = group.trim().to_owned();
        if group.is_empty() || group.len() > 512 {
            return Err("group_id must contain 1..512 UTF-8 bytes after trimming".into());
        }
    }
    Ok(document)
}

#[derive(Clone, PartialEq, Eq)]
struct Stamp {
    length: u64,
    modified: Option<SystemTime>,
}
impl Stamp {
    fn from(metadata: &Metadata, limits: CorpusLimits) -> Result<Self> {
        if !metadata.is_file() || metadata.len() > limits.max_bytes {
            return Err(format!(
                "Corpus must be a regular file of at most {} bytes",
                limits.max_bytes
            ));
        }
        Ok(Self {
            length: metadata.len(),
            modified: metadata.modified().ok(),
        })
    }
}

struct Record {
    offset: u64,
    line_len: usize,
    split: Split,
    normalized_hash: [u8; 32],
    token_count: usize,
    tokens: Option<cache::Location>,
}

pub(super) struct Corpus {
    limits: CorpusLimits,
    path: PathBuf,
    records: Vec<Record>,
    tokenizer: ByteBpe,
    stamp: Stamp,
    token_cache: Option<cache::CacheFile>,
    cache_status: &'static str,
    pub raw_sha256: String,
}

impl Corpus {
    #[cfg(test)]
    pub(super) fn scan(path: &Path, tokenizer: &ByteBpe) -> Result<Self> {
        Self::scan_with_limits(path, tokenizer, CorpusLimits::default())
    }

    pub(super) fn scan_with_limits(
        path: &Path,
        tokenizer: &ByteBpe,
        limits: CorpusLimits,
    ) -> Result<Self> {
        limits.validate()?;
        tokenizer.validate().map_err(|e| e.to_string())?;
        let path = path
            .canonicalize()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let stamp = Stamp::from(&fs::metadata(&path).map_err(|e| e.to_string())?, limits)?;
        // Invalid/partial/old caches never change which source documents are
        // accepted. Re-run the authoritative scan if any cached record fails.
        if let Ok(reader) = cache::Reader::open(&path, stamp.length, tokenizer, limits)
            && let Ok(corpus) = Self::scan_pass(&path, tokenizer, limits, Some(reader), None)
        {
            return Ok(corpus);
        }
        let writer = cache::Writer::create(&path, tokenizer, limits).ok();
        Self::scan_pass(&path, tokenizer, limits, None, writer)
    }

    fn scan_pass(
        path: &Path,
        tokenizer: &ByteBpe,
        limits: CorpusLimits,
        mut token_reader: Option<cache::Reader>,
        mut token_writer: Option<cache::Writer>,
    ) -> Result<Self> {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let stamp = Stamp::from(&file.metadata().map_err(|e| e.to_string())?, limits)?;
        let mut reader = BufReader::new(file);
        let mut records = Vec::new();
        let mut seen = HashSet::new();
        let mut groups = HashMap::new();
        let mut offset = 0u64;
        let mut line_number = 0usize;
        let mut raw_hash = Sha256::new();
        let mut bytes = Vec::new();
        loop {
            bytes.clear();
            // `take` bounds allocation before read_until can encounter a very
            // long line; checking line length after an unbounded read is unsafe.
            let count = (&mut reader)
                .take(MAX_LINE as u64 + 1)
                .read_until(b'\n', &mut bytes)
                .map_err(|e| e.to_string())?;
            if count == 0 {
                break;
            }
            line_number += 1;
            if count > MAX_LINE {
                return Err(format!(
                    "Corpus line {line_number} exceeds the 2 MiB physical-line limit"
                ));
            }
            if offset
                .checked_add(count as u64)
                .is_none_or(|n| n > limits.max_bytes)
            {
                return Err(format!(
                    "Corpus grew beyond {} bytes while scanning",
                    limits.max_bytes
                ));
            }
            raw_hash.update(&bytes);
            let line_offset = offset;
            offset += count as u64;
            let line = std::str::from_utf8(&bytes)
                .map_err(|e| format!("Corpus line {line_number}: {e}"))?;
            if line.trim().is_empty() {
                continue;
            }
            if records.len() >= limits.max_documents {
                return Err(format!("Corpus exceeds {} documents", limits.max_documents));
            }
            let document =
                parse_document(&bytes).map_err(|e| format!("Corpus line {line_number}: {e}"))?;
            let split = Split::parse(&document.split)?;
            let normalized_hash: [u8; 32] = Sha256::digest(document.text.as_bytes()).into();
            if !seen.insert(normalized_hash) {
                return Err(format!(
                    "Duplicate normalized document on line {line_number}; remove repeats across and within splits"
                ));
            }
            if let Some(group) = document.group_id {
                if let Some((previous, previous_line)) = groups.get(&group) {
                    if *previous != split {
                        return Err(format!(
                            "group_id '{group}' crosses splits on lines {previous_line} and {line_number}; keep related documents in one split"
                        ));
                    }
                } else {
                    groups.insert(group, (split, line_number));
                }
            }
            let mut record = Record {
                offset: line_offset,
                line_len: count,
                split,
                normalized_hash,
                token_count: 0,
                tokens: None,
            };
            if let Some(reader) = &mut token_reader {
                let location = reader.document(&record, document.text.as_bytes(), tokenizer)?;
                record.token_count = location.count();
                record.tokens = Some(location);
            } else {
                let tokens = tokenizer
                    .encode(document.text.as_bytes())
                    .map_err(|e| format!("Corpus line {line_number}: {e}"))?;
                if tokens.len() < 2 {
                    return Err(format!(
                        "Corpus document on line {line_number} encodes to fewer than two tokens; use a longer document or a smaller BPE vocabulary"
                    ));
                }
                record.token_count = tokens.len();
                if let Some(writer) = &mut token_writer {
                    match writer.document(&record, document.text.len(), &tokens) {
                        Ok(location) => record.tokens = Some(location),
                        // A full/readonly cache volume must not prevent training.
                        Err(_) => token_writer = None,
                    }
                }
            }
            records.push(record);
        }
        if offset != stamp.length
            || Stamp::from(
                &reader.get_ref().metadata().map_err(|e| e.to_string())?,
                limits,
            )? != stamp
            || Stamp::from(&fs::metadata(path).map_err(|e| e.to_string())?, limits)? != stamp
        {
            return Err("Corpus changed while scanning".into());
        }
        for split in [Split::Train, Split::Validation, Split::Test] {
            if !records.iter().any(|record| record.split == split) {
                return Err(
                    "Corpus requires separate nonempty train, validation and test document splits"
                        .into(),
                );
            }
        }
        let raw_digest = raw_hash.finalize();
        let raw_sha256: [u8; 32] = raw_digest.into();
        let reused = token_reader.is_some();
        let token_cache = if let Some(reader) = token_reader {
            Some(reader.finish(raw_sha256)?)
        } else {
            token_writer.and_then(|writer| writer.finish(stamp.length, raw_sha256).ok())
        };
        let cache_status = if reused {
            "reused"
        } else if token_cache.is_some() {
            "built"
        } else {
            "unavailable"
        };
        Ok(Self {
            limits,
            path: path.to_path_buf(),
            records,
            tokenizer: tokenizer.clone(),
            stamp,
            token_cache,
            cache_status,
            raw_sha256: format!("{raw_digest:x}"),
        })
    }

    pub(super) fn cache_report(&self) -> serde_json::Value {
        serde_json::json!({
            "format": "neura.lm.token-cache.v1",
            "status": self.cache_status,
            "documents": self.records.len(),
            "tokenized_documents": if self.cache_status == "reused" { 0 } else { self.records.len() },
            "persistent_bytes": self.token_cache.as_ref().map_or(0, |cache| cache.bytes),
            "byte_limit": cache::max_bytes(self.limits),
        })
    }

    /// Opportunistic snapshot acceleration. Cache failure is harmless because
    /// the destination scan always validates or rebuilds this derived file.
    pub(super) fn copy_cache_to(&self, destination: &Path) {
        if let Some(cache) = &self.token_cache {
            let _ = cache.copy_to(destination, &self.tokenizer);
        }
    }

    fn unchanged(&self) -> Result<()> {
        if Stamp::from(
            &fs::metadata(&self.path).map_err(|e| e.to_string())?,
            self.limits,
        )? != self.stamp
        {
            return Err(
                "Corpus changed since its document index was created; rescan before continuing"
                    .into(),
            );
        }
        Ok(())
    }

    /// Re-read one exact physical line and validate its normalized identity.
    /// Metadata is checked both before and after the read; the hash protects
    /// against changed content in the indexed document as well.
    pub(super) fn read_document(&self, index: usize) -> Result<Vec<u8>> {
        let record = self
            .records
            .get(index)
            .ok_or("Document index is out of range")?;
        self.unchanged()?;
        let mut file = File::open(&self.path).map_err(|e| e.to_string())?;
        if Stamp::from(&file.metadata().map_err(|e| e.to_string())?, self.limits)? != self.stamp {
            return Err("Corpus changed before reading a document".into());
        }
        file.seek(SeekFrom::Start(record.offset))
            .map_err(|e| e.to_string())?;
        let mut bytes = vec![0; record.line_len];
        file.read_exact(&mut bytes)
            .map_err(|e| format!("Cannot read indexed corpus document: {e}"))?;
        let document = parse_document(&bytes)?;
        let actual: [u8; 32] = Sha256::digest(document.text.as_bytes()).into();
        if actual != record.normalized_hash || Split::parse(&document.split)? != record.split {
            return Err("Indexed corpus document identity changed".into());
        }
        if Stamp::from(&file.metadata().map_err(|e| e.to_string())?, self.limits)? != self.stamp {
            return Err("Corpus changed while reading a document".into());
        }
        self.unchanged()?;
        Ok(document.text.into_bytes())
    }

    pub(super) fn documents(&self, split: &str) -> usize {
        let Ok(split) = Split::parse(split) else {
            return 0;
        };
        self.records
            .iter()
            .filter(|record| record.split == split)
            .count()
    }

    pub(super) fn token_count(&self, split: &str) -> usize {
        let Ok(split) = Split::parse(split) else {
            return 0;
        };
        self.records
            .iter()
            .filter(|record| record.split == split)
            .map(|record| record.token_count)
            .sum()
    }

    pub(super) fn window_count(&self, context: usize, split: &str) -> Result<usize> {
        if context == 0 || context > MAX_LINE {
            return Err(format!("Token window context must be in 1..={MAX_LINE}"));
        }
        let split = Split::parse(split)?;
        let count = self
            .records
            .iter()
            .filter(|record| record.split == split)
            .try_fold(0usize, |total, record| {
                total
                    .checked_add((record.token_count - 1).div_ceil(context))
                    .filter(|&n| n <= self.limits.max_windows)
                    .ok_or_else(|| {
                        format!(
                            "Corpus split exceeds {} windows; reduce data or increase context",
                            self.limits.max_windows
                        )
                    })
            })?;
        Ok(count)
    }

    /// Stable under document reordering and independent of held-out documents.
    pub(super) fn training_fingerprint(&self) -> String {
        let mut hashes = self
            .records
            .iter()
            .filter(|record| record.split == Split::Train)
            .map(|record| record.normalized_hash)
            .collect::<Vec<_>>();
        hashes.sort_unstable();
        let mut digest = Sha256::new();
        digest.update(b"neura-lm-training-documents-v1\0");
        for hash in hashes {
            digest.update(hash);
        }
        format!("{:x}", digest.finalize())
    }

    pub(super) fn training_sample(
        &self,
        max_bytes: usize,
        max_docs: usize,
    ) -> Result<TrainingSample> {
        if max_bytes == 0
            || max_bytes > neura_data::tokenizer::MAX_TRAIN_BYTES
            || max_docs == 0
            || max_docs > neura_data::tokenizer::MAX_TRAIN_DOCUMENTS
        {
            return Err(format!(
                "BPE training sample limits must be 1..{} bytes and 1..{} documents",
                neura_data::tokenizer::MAX_TRAIN_BYTES,
                neura_data::tokenizer::MAX_TRAIN_DOCUMENTS
            ));
        }
        let mut sample = TrainingSample {
            documents: vec![],
            document_count: 0,
            byte_count: 0,
            truncated_documents: 0,
        };
        for (index, record) in self.records.iter().enumerate() {
            if record.split != Split::Train {
                continue;
            }
            if sample.byte_count == max_bytes || sample.documents.len() == max_docs {
                break;
            }
            let mut bytes = self.read_document(index)?;
            let available = max_bytes - sample.byte_count;
            if bytes.len() > available {
                bytes.truncate(available);
                sample.truncated_documents += 1;
            }
            sample.byte_count += bytes.len();
            sample.documents.push(bytes);
        }
        sample.document_count = sample.documents.len();
        Ok(sample)
    }

    pub(super) fn windows(
        &self,
        context: usize,
        split: &str,
        padding: i64,
    ) -> Result<WindowSet<'_>> {
        if padding != i64::from(self.tokenizer.padding_id()) {
            return Err("Window padding ID differs from tokenizer padding ID".into());
        }
        self.window_count(context, split)?;
        let split = Split::parse(split)?;
        let mut ends = Vec::new();
        let mut total = 0usize;
        for (index, record) in self.records.iter().enumerate() {
            if record.split != split {
                continue;
            }
            total = total
                .checked_add((record.token_count - 1).div_ceil(context))
                .filter(|&n| n <= self.limits.max_windows)
                .ok_or("Corpus window count exceeds configured limit")?;
            ends.push((total, index));
        }
        Ok(WindowSet {
            corpus: self,
            context,
            padding,
            ends,
            total,
            cached: None,
        })
    }
}

#[derive(Debug, Serialize)]
pub(super) struct TrainingSample {
    #[serde(skip)]
    pub documents: Vec<Vec<u8>>,
    pub document_count: usize,
    pub byte_count: usize,
    pub truncated_documents: usize,
}

pub(super) struct WindowSet<'corpus> {
    corpus: &'corpus Corpus,
    context: usize,
    padding: i64,
    // One cumulative endpoint per document, never one entry per token/window.
    ends: Vec<(usize, usize)>,
    total: usize,
    cached: Option<(usize, Vec<u32>)>,
}

impl WindowSet<'_> {
    pub(super) fn len(&self) -> usize {
        self.total
    }

    pub(super) fn get(&mut self, index: usize) -> Result<Window> {
        if index >= self.total {
            return Err("Token window index is out of range".into());
        }
        // A modification invalidates even a cached document. If the filesystem
        // cannot expose modification times, re-read and re-hash on each access.
        self.corpus.unchanged()?;
        let position = self.ends.partition_point(|&(end, _)| end <= index);
        let document_index = self.ends[position].1;
        let first = if position == 0 {
            0
        } else {
            self.ends[position - 1].0
        };
        if self
            .cached
            .as_ref()
            .is_none_or(|(cached, _)| *cached != document_index)
            || self.corpus.stamp.modified.is_none()
        {
            let record = &self.corpus.records[document_index];
            // A validated cache can disappear or be corrupted after scan. Its
            // captured per-document checksum prevents changed tokens leaking
            // into a run; re-tokenize the source on a read failure.
            let disk_tokens = self
                .corpus
                .token_cache
                .as_ref()
                .zip(record.tokens.as_ref())
                .filter(|_| self.corpus.stamp.modified.is_some())
                .and_then(|(cache, location)| cache.tokens(location).ok());
            let tokens = match disk_tokens {
                Some(tokens) => tokens,
                None => {
                    let bytes = self.corpus.read_document(document_index)?;
                    self.corpus
                        .tokenizer
                        .encode(&bytes)
                        .map_err(|e| e.to_string())?
                }
            };
            if tokens.len() != self.corpus.records[document_index].token_count {
                return Err("Indexed document token count changed".into());
            }
            self.cached = Some((document_index, tokens));
        }
        let tokens = &self.cached.as_ref().unwrap().1;
        let start = (index - first)
            .checked_mul(self.context)
            .ok_or("Token window offset overflow")?;
        let valid = self.context.min(tokens.len() - start - 1);
        let mut ids = vec![self.padding; self.context];
        let mut labels = vec![-1; self.context];
        for offset in 0..valid {
            ids[offset] = i64::from(tokens[start + offset]);
            labels[offset] = i64::from(tokens[start + offset + 1]);
        }
        Ok(Window { ids, labels, valid })
    }
}

#[cfg(test)]
#[path = "data_limits_tests.rs"]
mod limits_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // The general LM Scratch owns only worker.nr. These tests additionally own
    // one disposable cache file beside it, so clean it before Scratch::drop.
    struct Scratch(crate::lm_workflow::Scratch);
    impl Scratch {
        fn new() -> Result<Self> {
            crate::lm_workflow::Scratch::new().map(Self)
        }
    }
    impl std::ops::Deref for Scratch {
        type Target = crate::lm_workflow::Scratch;
        fn deref(&self) -> &Self::Target {
            &self.0
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_file(cache::path(&self.directory.join("worker.nr")));
        }
    }

    fn write(path: &Path, docs: &[serde_json::Value]) -> Vec<u8> {
        let bytes = docs
            .iter()
            .map(|doc| format!("{doc}\r\n"))
            .collect::<String>()
            .into_bytes();
        fs::write(path, &bytes).unwrap();
        bytes
    }
    fn docs() -> Vec<serde_json::Value> {
        vec![
            json!({"split":"train","text":"abcdef","group_id":"source-a"}),
            json!({"split":"train","text":"xy","group_id":"source-a"}),
            json!({"split":"validation","text":"validation","group_id":"source-b"}),
            json!({"split":"test","text":"heldout","group_id":"source-c"}),
        ]
    }

    #[test]
    fn streamed_windows_preserve_document_boundaries_padding_and_raw_identity() {
        let scratch = Scratch::new().unwrap();
        let path = scratch.directory.join("worker.nr");
        let bytes = write(&path, &docs());
        let corpus = Corpus::scan(&path, &ByteBpe::byte_only()).unwrap();
        assert_eq!(corpus.raw_sha256, format!("{:x}", Sha256::digest(&bytes)));
        assert_eq!(corpus.documents("train"), 2);
        assert_eq!(corpus.token_count("train"), 8);
        let mut windows = corpus.windows(3, "train", 256).unwrap();
        assert_eq!(windows.len(), 3);
        let a = windows.get(0).unwrap();
        assert_eq!(a.ids, [97, 98, 99]);
        assert_eq!(a.labels, [98, 99, 100]);
        let b = windows.get(1).unwrap();
        assert_eq!(b.ids, [100, 101, 256]);
        assert_eq!(b.labels, [101, 102, -1]);
        assert_eq!(b.valid, 2);
        let c = windows.get(2).unwrap();
        assert_eq!(c.ids, [120, 256, 256]);
        assert_eq!(c.labels, [121, -1, -1]);
        assert!(windows.get(3).is_err());
        assert!(corpus.windows(3, "train", 999).is_err());
    }

    #[test]
    fn groups_cannot_cross_splits_and_normalized_duplicates_are_rejected() {
        let scratch = Scratch::new().unwrap();
        let path = scratch.directory.join("worker.nr");
        let mut documents = docs();
        documents[2]["group_id"] = json!("source-a");
        write(&path, &documents);
        assert!(
            Corpus::scan(&path, &ByteBpe::byte_only())
                .err()
                .unwrap()
                .contains("crosses splits")
        );
        documents = docs();
        documents[2]["text"] = json!(" abcdef ");
        write(&path, &documents);
        assert!(
            Corpus::scan(&path, &ByteBpe::byte_only())
                .err()
                .unwrap()
                .contains("Duplicate")
        );
    }

    #[test]
    fn training_sample_excludes_heldout_and_fingerprint_ignores_order() {
        let scratch = Scratch::new().unwrap();
        let path = scratch.directory.join("worker.nr");
        let mut documents = docs();
        write(&path, &documents);
        let corpus = Corpus::scan(&path, &ByteBpe::byte_only()).unwrap();
        let fingerprint = corpus.training_fingerprint();
        let sample = corpus.training_sample(7, 10).unwrap();
        assert_eq!(sample.documents, [b"abcdef".to_vec(), b"x".to_vec()]);
        assert_eq!(
            (
                sample.document_count,
                sample.byte_count,
                sample.truncated_documents
            ),
            (2, 7, 1)
        );
        documents.swap(0, 1);
        documents[2]["text"] = json!("changed validation");
        write(&path, &documents);
        let corpus = Corpus::scan(&path, &ByteBpe::byte_only()).unwrap();
        assert_eq!(corpus.training_fingerprint(), fingerprint);
    }

    #[test]
    fn changed_corpus_invalidates_the_cached_document() {
        let scratch = Scratch::new().unwrap();
        let path = scratch.directory.join("worker.nr");
        let mut documents = docs();
        write(&path, &documents);
        let corpus = Corpus::scan(&path, &ByteBpe::byte_only()).unwrap();
        let mut windows = corpus.windows(3, "train", 256).unwrap();
        windows.get(0).unwrap();
        documents[0]["text"] = json!("abcdef-more");
        write(&path, &documents);
        assert!(windows.get(1).err().unwrap().contains("changed"));
        assert!(corpus.read_document(0).is_err());
    }

    #[test]
    fn oversized_line_is_rejected_before_unbounded_read() {
        let scratch = Scratch::new().unwrap();
        let path = scratch.directory.join("worker.nr");
        fs::write(&path, vec![b'x'; MAX_LINE + 1]).unwrap();
        assert!(
            Corpus::scan(&path, &ByteBpe::byte_only())
                .err()
                .unwrap()
                .contains("physical-line limit")
        );
    }

    #[test]
    fn legacy_byte_document_larger_than_one_mib_remains_readable() {
        let scratch = Scratch::new().unwrap();
        let path = scratch.directory.join("worker.nr");
        let mut documents = docs();
        let length = 1024 * 1024 + 32;
        documents[0]["text"] = json!("a".repeat(length));
        write(&path, &documents);
        let corpus = Corpus::scan(&path, &ByteBpe::byte_only()).unwrap();
        assert_eq!(corpus.read_document(0).unwrap().len(), length);
        assert_eq!(corpus.token_count("train"), length + 2);
    }

    #[test]
    fn documents_compressed_to_one_token_are_rejected_with_actionable_error() {
        let scratch = Scratch::new().unwrap();
        let path = scratch.directory.join("worker.nr");
        let tokenizer = ByteBpe::train(&[&b"aaaa"[..]], 257).unwrap();
        write(
            &path,
            &[
                json!({"split":"train","text":"aa"}),
                json!({"split":"validation","text":"bb"}),
                json!({"split":"test","text":"cc"}),
            ],
        );
        assert!(
            Corpus::scan(&path, &tokenizer)
                .err()
                .unwrap()
                .contains("fewer than two tokens")
        );
    }

    fn bpe_docs() -> Vec<serde_json::Value> {
        vec![
            json!({"split":"train","text":"  abab ababab abacus abcdef  ","group_id":"a"}),
            json!({"split":"train","text":"a second document ababab abcdef","group_id":"a"}),
            json!({"split":"validation","text":"held out validation ababab","group_id":"b"}),
            json!({"split":"test","text":"held out test abcdef","group_id":"c"}),
        ]
    }

    fn bpe() -> ByteBpe {
        ByteBpe::train(
            &[
                b"abab ababab abacus abcdef",
                b"a second document ababab abcdef",
            ],
            270,
        )
        .unwrap()
    }

    fn assert_reference_windows(corpus: &Corpus, documents: &[serde_json::Value]) {
        for split in ["train", "validation", "test"] {
            for context in [1, 3, 8, 128] {
                let padding = i64::from(corpus.tokenizer.padding_id());
                let mut windows = corpus.windows(context, split, padding).unwrap();
                let mut expected = Vec::new();
                for document in documents.iter().filter(|d| d["split"] == split) {
                    let bytes = document["text"].as_str().unwrap().replace("\r\n", "\n");
                    let tokens = corpus.tokenizer.encode(bytes.trim().as_bytes()).unwrap();
                    for start in (0..tokens.len() - 1).step_by(context) {
                        let valid = context.min(tokens.len() - start - 1);
                        let mut ids = vec![padding; context];
                        let mut labels = vec![-1; context];
                        for i in 0..valid {
                            ids[i] = i64::from(tokens[start + i]);
                            labels[i] = i64::from(tokens[start + i + 1]);
                        }
                        expected.push((ids, labels, valid));
                    }
                }
                assert_eq!(windows.len(), expected.len());
                // Bounce across documents as epoch shuffling does.
                for i in (0..expected.len()).rev().chain(0..expected.len()) {
                    let window = windows.get(i).unwrap();
                    assert_eq!((window.ids, window.labels, window.valid), expected[i]);
                }
            }
        }
    }

    #[test]
    fn persistent_bpe_cache_skips_encoding_and_preserves_all_windows_and_identity() {
        let scratch = Scratch::new().unwrap();
        let path = scratch.directory.join("worker.nr");
        let docs = bpe_docs();
        write(&path, &docs);
        let cold = Corpus::scan(&path, &bpe()).unwrap();
        assert_eq!(cold.cache_report()["status"], "built");
        assert_eq!(cold.cache_report()["tokenized_documents"], docs.len());
        assert_reference_windows(&cold, &docs);
        let bytes = fs::read(cache::path(&path)).unwrap();
        let warm = Corpus::scan(&path, &bpe()).unwrap();
        assert_eq!(warm.cache_report()["status"], "reused");
        assert_eq!(warm.cache_report()["tokenized_documents"], 0);
        assert_eq!(warm.raw_sha256, cold.raw_sha256);
        assert_eq!(warm.training_fingerprint(), cold.training_fingerprint());
        assert_eq!(fs::read(cache::path(&path)).unwrap(), bytes);
        assert_reference_windows(&warm, &docs);
    }

    #[test]
    fn damaged_cache_is_rebuilt_without_trusting_counts_checksums_or_trailing_data() {
        let scratch = Scratch::new().unwrap();
        let path = scratch.directory.join("worker.nr");
        let docs = bpe_docs();
        write(&path, &docs);
        Corpus::scan(&path, &bpe()).unwrap();
        let cache_path = cache::path(&path);
        let original = fs::read(&cache_path).unwrap();
        let mut damaged = Vec::new();
        damaged.push(original[..20].to_vec());
        damaged.push(original[..original.len() - 1].to_vec());
        let mut body = original.clone();
        *body.last_mut().unwrap() ^= 1;
        damaged.push(body);
        let mut source_hash = original.clone();
        source_hash[16] ^= 1;
        damaged.push(source_hash);
        let mut count = original.clone();
        // Fixed 124-byte header + entry's 49-byte metadata prefix.
        count[173..177].copy_from_slice(&u32::MAX.to_le_bytes());
        damaged.push(count);
        let mut trailing = original.clone();
        trailing.extend_from_slice(b"unexpected trailing data");
        damaged.push(trailing);
        for bytes in damaged {
            fs::write(&cache_path, bytes).unwrap();
            let corpus = Corpus::scan(&path, &bpe()).unwrap();
            assert_eq!(corpus.cache_report()["status"], "built");
            assert_eq!(fs::read(&cache_path).unwrap(), original);
            assert_reference_windows(&corpus, &docs);
        }
    }

    #[test]
    fn source_and_tokenizer_changes_invalidate_persistent_cache() {
        let scratch = Scratch::new().unwrap();
        let path = scratch.directory.join("worker.nr");
        let mut docs = bpe_docs();
        write(&path, &docs);
        let initial = Corpus::scan(&path, &bpe()).unwrap();
        let byte = Corpus::scan(&path, &ByteBpe::byte_only()).unwrap();
        assert_eq!(byte.cache_report()["status"], "built");
        assert_eq!(byte.raw_sha256, initial.raw_sha256);
        assert_reference_windows(&byte, &docs);
        assert!(byte.token_count("train") > initial.token_count("train"));
        let before = fs::metadata(&path).unwrap().len();
        docs[0]["text"] = json!("  cbcb cbcbcb cbacus abcdef  ");
        write(&path, &docs);
        assert_eq!(fs::metadata(&path).unwrap().len(), before);
        let changed = Corpus::scan(&path, &ByteBpe::byte_only()).unwrap();
        assert_eq!(changed.cache_report()["status"], "built");
        assert_ne!(changed.raw_sha256, initial.raw_sha256);
        assert_reference_windows(&changed, &docs);
        // Cache presence must never bypass the original leakage validator.
        docs[2]["group_id"] = json!("a");
        write(&path, &docs);
        assert!(
            Corpus::scan(&path, &ByteBpe::byte_only())
                .err()
                .unwrap()
                .contains("crosses splits")
        );
    }

    #[test]
    fn cache_disappearing_or_corrupting_after_scan_falls_back_to_source_tokens() {
        let scratch = Scratch::new().unwrap();
        let path = scratch.directory.join("worker.nr");
        let docs = bpe_docs();
        write(&path, &docs);
        let corpus = Corpus::scan(&path, &bpe()).unwrap();
        fs::write(cache::path(&path), b"broken").unwrap();
        assert_reference_windows(&corpus, &docs);
        fs::remove_file(cache::path(&path)).unwrap();
        assert_reference_windows(&corpus, &docs);
    }

    #[test]
    fn unavailable_cache_destination_preserves_read_only_fallback() {
        let scratch = Scratch::new().unwrap();
        let path = scratch.directory.join("worker.nr");
        let docs = bpe_docs();
        write(&path, &docs);
        let cache_path = cache::path(&path);
        // Portable write-refusal fixture, without assuming the test user lacks
        // permission to change readonly files on each supported operating system.
        fs::create_dir(&cache_path).unwrap();
        let corpus = Corpus::scan(&path, &bpe()).unwrap();
        assert_eq!(corpus.cache_report()["status"], "unavailable");
        assert!(cache_path.is_dir());
        assert_reference_windows(&corpus, &docs);
        fs::remove_dir(&cache_path).unwrap();
    }

    #[test]
    fn snapshot_cache_copy_is_revalidated_against_its_own_source() {
        let source = Scratch::new().unwrap();
        let destination = Scratch::new().unwrap();
        let source_path = source.directory.join("worker.nr");
        let destination_path = destination.directory.join("worker.nr");
        let mut documents = bpe_docs();
        write(&source_path, &documents);
        write(&destination_path, &documents);
        let corpus = Corpus::scan(&source_path, &bpe()).unwrap();
        corpus.copy_cache_to(&destination_path);
        let copied = Corpus::scan(&destination_path, &bpe()).unwrap();
        assert_eq!(copied.cache_report()["status"], "reused");
        assert_eq!(copied.raw_sha256, corpus.raw_sha256);
        assert_reference_windows(&copied, &documents);
        // A copied cache can never make the destination accept another corpus.
        documents[1]["text"] = json!("a changed document that was not in the snapshot");
        write(&destination_path, &documents);
        corpus.copy_cache_to(&destination_path);
        let changed = Corpus::scan(&destination_path, &bpe()).unwrap();
        assert_eq!(changed.cache_report()["status"], "built");
        assert_ne!(changed.raw_sha256, corpus.raw_sha256);
        assert_reference_windows(&changed, &documents);
    }
}
