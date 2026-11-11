//! Bounded document indexing and lazy token windows. The corpus index contains
//! offsets and hashes, not document text or a materialized list of all windows.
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
    fn from(metadata: &Metadata) -> Result<Self> {
        if !metadata.is_file() || metadata.len() > MAX_CORPUS as u64 {
            return Err("Corpus must be a regular file of at most 64 MiB".into());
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
}

pub(super) struct Corpus {
    path: PathBuf,
    records: Vec<Record>,
    tokenizer: ByteBpe,
    stamp: Stamp,
    pub raw_sha256: String,
}

impl Corpus {
    pub(super) fn scan(path: &Path, tokenizer: &ByteBpe) -> Result<Self> {
        tokenizer.validate().map_err(|e| e.to_string())?;
        let path = path
            .canonicalize()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let file = File::open(&path).map_err(|e| e.to_string())?;
        let stamp = Stamp::from(&file.metadata().map_err(|e| e.to_string())?)?;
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
            if offset + count as u64 > MAX_CORPUS as u64 {
                return Err("Corpus grew beyond 64 MiB while scanning".into());
            }
            raw_hash.update(&bytes);
            let line_offset = offset;
            offset += count as u64;
            let line = std::str::from_utf8(&bytes)
                .map_err(|e| format!("Corpus line {line_number}: {e}"))?;
            if line.trim().is_empty() {
                continue;
            }
            if records.len() == MAX_DOCS {
                return Err("Corpus exceeds 100000 documents".into());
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
            let token_count = tokenizer
                .encode(document.text.as_bytes())
                .map_err(|e| format!("Corpus line {line_number}: {e}"))?
                .len();
            if token_count < 2 {
                return Err(format!(
                    "Corpus document on line {line_number} encodes to fewer than two tokens; use a longer document or a smaller BPE vocabulary"
                ));
            }
            records.push(Record {
                offset: line_offset,
                line_len: count,
                split,
                normalized_hash,
                token_count,
            });
        }
        if offset != stamp.length
            || Stamp::from(&reader.get_ref().metadata().map_err(|e| e.to_string())?)? != stamp
            || Stamp::from(&fs::metadata(&path).map_err(|e| e.to_string())?)? != stamp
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
        Ok(Self {
            path,
            records,
            tokenizer: tokenizer.clone(),
            stamp,
            raw_sha256: format!("{:x}", raw_hash.finalize()),
        })
    }

    fn unchanged(&self) -> Result<()> {
        if Stamp::from(&fs::metadata(&self.path).map_err(|e| e.to_string())?)? != self.stamp {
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
        if Stamp::from(&file.metadata().map_err(|e| e.to_string())?)? != self.stamp {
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
        if Stamp::from(&file.metadata().map_err(|e| e.to_string())?)? != self.stamp {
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
        if context == 0 {
            return Err("Token window context must be positive".into());
        }
        let split = Split::parse(split)?;
        let count = self
            .records
            .iter()
            .filter(|record| record.split == split)
            .map(|record| (record.token_count - 1).div_ceil(context))
            .sum::<usize>();
        if count > MAX_WINDOWS {
            return Err(
                "Corpus split exceeds 1000000 windows; reduce data or increase context".into(),
            );
        }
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
        if max_bytes == 0 || max_bytes > 2 * 1024 * 1024 || max_docs == 0 || max_docs > 10_000 {
            return Err(
                "BPE training sample limits must be 1..2097152 bytes and 1..10000 documents".into(),
            );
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
            total += (record.token_count - 1).div_ceil(context);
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
            let bytes = self.corpus.read_document(document_index)?;
            let tokens = self
                .corpus
                .tokenizer
                .encode(&bytes)
                .map_err(|e| e.to_string())?;
            if tokens.len() != self.corpus.records[document_index].token_count {
                return Err("Indexed document token count changed".into());
            }
            self.cached = Some((document_index, tokens));
        }
        let tokens = &self.cached.as_ref().unwrap().1;
        let start = (index - first) * self.context;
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
mod tests {
    use super::*;
    use crate::lm_workflow::Scratch;
    use serde_json::json;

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
}
