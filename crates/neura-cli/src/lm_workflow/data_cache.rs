//! Disposable, bounded token storage. Source JSONL remains the authority for
//! document metadata, split validation and project identity.
use super::{CorpusLimits, MAX_LINE, Record, Result, Split};
use neura_data::tokenizer::ByteBpe;
use sha2::{Digest, Sha256};
use std::{
    ffi::OsString,
    fs::{self, File, OpenOptions},
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const MAGIC: &[u8; 16] = b"NEURALMCACHE0001";
const HEADER: usize = 124;
const ENTRY: usize = 85;
pub(super) fn max_bytes(limits: CorpusLimits) -> u64 {
    // Constructors validate the policy first. Saturation also keeps this
    // metadata-only reporting helper safe for an unvalidated caller.
    (HEADER as u64)
        .saturating_add((limits.max_documents as u64).saturating_mul(ENTRY as u64))
        .saturating_add(limits.max_bytes.saturating_mul(4))
}
static NEXT: AtomicU64 = AtomicU64::new(0);

pub(super) fn path(source: &Path) -> PathBuf {
    let mut name = OsString::from(".");
    name.push(source.file_name().unwrap_or_default());
    name.push(".neura-token-cache");
    source.with_file_name(name)
}

fn tokenizer_hash(tokenizer: &ByteBpe) -> Result<[u8; 32]> {
    let mut digest = Sha256::new();
    // Bump the magic/domain if normalization or encoding semantics change.
    digest.update(b"neura-lm-token-cache-v1.crlf-trim.byte-bpe-v1\0");
    digest.update(serde_json::to_vec(tokenizer).map_err(|e| e.to_string())?);
    Ok(digest.finalize().into())
}

fn is_link(metadata: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        metadata.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    {
        metadata.file_type().is_symlink()
    }
}

fn regular(path: &Path, limits: CorpusLimits) -> Result<u64> {
    let metadata = fs::symlink_metadata(path).map_err(|e| e.to_string())?;
    if !metadata.file_type().is_file() || is_link(&metadata) || metadata.len() > max_bytes(limits) {
        return Err("Token cache is not a bounded regular file".into());
    }
    Ok(metadata.len())
}

fn replaceable(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_file() && !is_link(&metadata) => Ok(()),
        Ok(_) => Err("Cannot replace a token cache directory or symlink".into()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.to_string()),
    }
}

fn split_code(split: Split) -> u8 {
    match split {
        Split::Train => 0,
        Split::Validation => 1,
        Split::Test => 2,
    }
}

#[derive(Clone)]
pub(super) struct Location {
    offset: u64,
    count: usize,
    sha256: [u8; 32],
}

pub(super) struct CacheFile {
    path: PathBuf,
    limits: CorpusLimits,
    pub(super) bytes: u64,
}

impl CacheFile {
    pub(super) fn tokens(&self, location: &Location) -> Result<Vec<u32>> {
        let length = regular(&self.path, self.limits)?;
        let mut file = File::open(&self.path).map_err(|e| e.to_string())?;
        if file.metadata().map_err(|e| e.to_string())?.len() != length {
            return Err("Token cache changed before reading".into());
        }
        if location.count > MAX_LINE
            || location.offset < HEADER as u64
            || location
                .offset
                .checked_add(location.count as u64 * 4)
                .is_none_or(|n| n > length)
        {
            return Err("Token cache offset/count is outside the file".into());
        }
        file.seek(SeekFrom::Start(location.offset))
            .map_err(|e| e.to_string())?;
        let mut bytes = vec![0; location.count * 4];
        file.read_exact(&mut bytes).map_err(|e| e.to_string())?;
        if <[u8; 32]>::from(Sha256::digest(&bytes)) != location.sha256 {
            return Err("Token cache payload checksum mismatch".into());
        }
        Ok(decode_words(&bytes))
    }

    pub(super) fn copy_to(&self, destination: &Path, tokenizer: &ByteBpe) -> Result<()> {
        if regular(&self.path, self.limits)? != self.bytes {
            return Err("Token cache changed before snapshot copy".into());
        }
        let source = File::open(&self.path).map_err(|e| e.to_string())?;
        let mut writer = Writer::create(destination, tokenizer, self.limits)?;
        let file = writer.file.as_mut().unwrap();
        file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
        let count = std::io::copy(&mut source.take(max_bytes(self.limits) + 1), file)
            .map_err(|e| e.to_string())?;
        if count != self.bytes || count > max_bytes(self.limits) {
            return Err("Token cache changed during snapshot copy".into());
        }
        writer.position = count;
        // The destination's Corpus::scan validates every copied entry and hash
        // against its own immutable source snapshot before using any token.
        writer.publish().map(|_| ())
    }
}

fn decode_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| u32::from_le_bytes(*chunk))
        .collect()
}

pub(super) struct Reader {
    path: PathBuf,
    limits: CorpusLimits,
    file: BufReader<File>,
    length: u64,
    source_hash: [u8; 32],
    body_hash: [u8; 32],
    expected_documents: usize,
    documents: usize,
    position: u64,
    tokens: u64,
    digest: Sha256,
}

impl Reader {
    pub(super) fn open(
        source: &Path,
        source_length: u64,
        tokenizer: &ByteBpe,
        limits: CorpusLimits,
    ) -> Result<Self> {
        limits.validate()?;
        if source_length > limits.max_bytes {
            return Err("Source exceeds configured corpus byte limit".into());
        }
        let path = path(source);
        let length = regular(&path, limits)?;
        if length < HEADER as u64 {
            return Err("Truncated token cache header".into());
        }
        let mut file = BufReader::new(File::open(&path).map_err(|e| e.to_string())?);
        let mut header = [0; HEADER];
        file.read_exact(&mut header).map_err(|e| e.to_string())?;
        let expected_documents = u32::from_le_bytes(header[88..92].try_into().unwrap()) as usize;
        if &header[..16] != MAGIC
            || header[48..80] != tokenizer_hash(tokenizer)?
            || u64::from_le_bytes(header[80..88].try_into().unwrap()) != source_length
            || !(3..=limits.max_documents).contains(&expected_documents)
        {
            return Err("Token cache format/source length/tokenizer identity is stale".into());
        }
        Ok(Self {
            path,
            limits,
            file,
            length,
            source_hash: header[16..48].try_into().unwrap(),
            body_hash: header[92..124].try_into().unwrap(),
            expected_documents,
            documents: 0,
            position: HEADER as u64,
            tokens: 0,
            digest: Sha256::new(),
        })
    }

    pub(super) fn document(
        &mut self,
        record: &Record,
        normalized: &[u8],
        tokenizer: &ByteBpe,
    ) -> Result<Location> {
        if self.documents >= self.expected_documents {
            return Err("Token cache has too few documents".into());
        }
        let mut entry = [0; ENTRY];
        self.file
            .read_exact(&mut entry)
            .map_err(|e| e.to_string())?;
        self.digest.update(entry);
        self.position += ENTRY as u64;
        let count = u32::from_le_bytes(entry[49..53].try_into().unwrap()) as usize;
        if u64::from_le_bytes(entry[..8].try_into().unwrap()) != record.offset
            || u32::from_le_bytes(entry[8..12].try_into().unwrap()) as usize != record.line_len
            || entry[12] != split_code(record.split)
            || u32::from_le_bytes(entry[13..17].try_into().unwrap()) as usize != normalized.len()
            || entry[17..49] != record.normalized_hash
            || !(2..=normalized.len()).contains(&count)
            || count > MAX_LINE
            || self.position + count as u64 * 4 > self.length
            || self
                .tokens
                .checked_add(count as u64)
                .is_none_or(|n| n > self.limits.max_bytes)
        {
            return Err("Token cache document metadata/count is invalid or stale".into());
        }
        let location = Location {
            offset: self.position,
            count,
            sha256: entry[53..85].try_into().unwrap(),
        };
        let mut bytes = vec![0; count * 4];
        self.file
            .read_exact(&mut bytes)
            .map_err(|e| e.to_string())?;
        self.digest.update(&bytes);
        if <[u8; 32]>::from(Sha256::digest(&bytes)) != location.sha256 {
            return Err("Token cache document checksum mismatch".into());
        }
        let tokens = decode_words(&bytes);
        // Also verify IDs, padding exclusion and decoded document identity.
        // A cache is disposable local data, not an authenticated artifact.
        if tokenizer.decode(&tokens).map_err(|e| e.to_string())? != normalized {
            return Err("Token cache does not decode to the source document".into());
        }
        self.position += count as u64 * 4;
        self.tokens += count as u64;
        self.documents += 1;
        Ok(location)
    }

    pub(super) fn finish(mut self, source_hash: [u8; 32]) -> Result<CacheFile> {
        if self.source_hash != source_hash
            || self.documents != self.expected_documents
            || self.position != self.length
            || self.file.read(&mut [0]).map_err(|e| e.to_string())? != 0
            || <[u8; 32]>::from(self.digest.finalize()) != self.body_hash
        {
            return Err("Token cache source/body checksum or document count mismatch".into());
        }
        Ok(CacheFile {
            path: self.path,
            limits: self.limits,
            bytes: self.length,
        })
    }
}

pub(super) struct Writer {
    path: PathBuf,
    limits: CorpusLimits,
    pending: PathBuf,
    file: Option<BufWriter<File>>,
    tokenizer_hash: [u8; 32],
    digest: Sha256,
    position: u64,
    documents: usize,
    tokens: u64,
    published: bool,
}

impl Writer {
    pub(super) fn create(source: &Path, tokenizer: &ByteBpe, limits: CorpusLimits) -> Result<Self> {
        limits.validate()?;
        let path = path(source);
        replaceable(&path)?;
        let tokenizer_hash = tokenizer_hash(tokenizer)?;
        for _ in 0..64 {
            let mut name = path.as_os_str().to_os_string();
            name.push(format!(
                ".{}.{}.pending",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let pending = PathBuf::from(name);
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&pending)
            {
                Ok(file) => {
                    let mut writer = Self {
                        path,
                        limits,
                        pending,
                        file: Some(BufWriter::new(file)),
                        tokenizer_hash,
                        digest: Sha256::new(),
                        position: HEADER as u64,
                        documents: 0,
                        tokens: 0,
                        published: false,
                    };
                    writer
                        .file
                        .as_mut()
                        .unwrap()
                        .write_all(&[0; HEADER])
                        .map_err(|e| e.to_string())?;
                    return Ok(writer);
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.to_string()),
            }
        }
        Err("Cannot reserve token cache temporary file".into())
    }

    pub(super) fn document(
        &mut self,
        record: &Record,
        normalized_length: usize,
        tokens: &[u32],
    ) -> Result<Location> {
        if !(2..=MAX_LINE).contains(&tokens.len())
            || tokens.len() > normalized_length
            || self.documents >= self.limits.max_documents
            || self
                .tokens
                .checked_add(tokens.len() as u64)
                .is_none_or(|n| n > self.limits.max_bytes)
            || self
                .position
                .checked_add(ENTRY as u64 + tokens.len() as u64 * 4)
                .is_none_or(|n| n > max_bytes(self.limits))
            || record.line_len > MAX_LINE
            || normalized_length > record.line_len
            || record
                .offset
                .checked_add(record.line_len as u64)
                .is_none_or(|n| n > self.limits.max_bytes)
        {
            return Err("Token cache exceeds bounded storage limits".into());
        }
        let bytes: Vec<_> = tokens.iter().flat_map(|n| n.to_le_bytes()).collect();
        let location = Location {
            offset: self.position + ENTRY as u64,
            count: tokens.len(),
            sha256: Sha256::digest(&bytes).into(),
        };
        let mut entry = [0; ENTRY];
        entry[..8].copy_from_slice(&record.offset.to_le_bytes());
        entry[8..12].copy_from_slice(&(record.line_len as u32).to_le_bytes());
        entry[12] = split_code(record.split);
        entry[13..17].copy_from_slice(&(normalized_length as u32).to_le_bytes());
        entry[17..49].copy_from_slice(&record.normalized_hash);
        entry[49..53].copy_from_slice(&(tokens.len() as u32).to_le_bytes());
        entry[53..85].copy_from_slice(&location.sha256);
        let file = self.file.as_mut().unwrap();
        file.write_all(&entry).map_err(|e| e.to_string())?;
        file.write_all(&bytes).map_err(|e| e.to_string())?;
        self.digest.update(entry);
        self.digest.update(&bytes);
        self.position += (ENTRY + bytes.len()) as u64;
        self.documents += 1;
        self.tokens += tokens.len() as u64;
        Ok(location)
    }

    pub(super) fn finish(mut self, source_length: u64, source_hash: [u8; 32]) -> Result<CacheFile> {
        if source_length > self.limits.max_bytes
            || !(3..=self.limits.max_documents).contains(&self.documents)
        {
            return Err("Token cache source/document count exceeds configured limits".into());
        }
        let mut header = [0; HEADER];
        header[..16].copy_from_slice(MAGIC);
        header[16..48].copy_from_slice(&source_hash);
        header[48..80].copy_from_slice(&self.tokenizer_hash);
        header[80..88].copy_from_slice(&source_length.to_le_bytes());
        header[88..92].copy_from_slice(&(self.documents as u32).to_le_bytes());
        header[92..124].copy_from_slice(&self.digest.clone().finalize());
        let file = self.file.as_mut().unwrap();
        file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
        file.write_all(&header).map_err(|e| e.to_string())?;
        self.publish()
    }

    fn publish(mut self) -> Result<CacheFile> {
        let file = self.file.as_mut().unwrap();
        file.flush().map_err(|e| e.to_string())?;
        file.get_ref().sync_all().map_err(|e| e.to_string())?;
        drop(self.file.take());
        // Never replace a directory or follow an existing cache symlink.
        replaceable(&self.path)?;
        fs::rename(&self.pending, &self.path).map_err(|e| e.to_string())?;
        self.published = true;
        Ok(CacheFile {
            path: self.path.clone(),
            limits: self.limits,
            bytes: self.position,
        })
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        drop(self.file.take());
        if !self.published {
            // Only the exact sibling file exclusively created by this writer.
            let _ = fs::remove_file(&self.pending);
        }
    }
}

impl Location {
    pub(super) fn count(&self) -> usize {
        self.count
    }
}
