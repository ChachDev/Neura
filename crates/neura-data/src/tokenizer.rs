//! Deterministic byte-level BPE, independent of tensor backends and text splits.
//!
//! Callers select training documents before calling [`ByteBpe::train`]. This API
//! never combines documents and never reads validation/test data implicitly.
//! IDs 0..256 are bytes; merge rank `r` produces ID `256 + r`. The padding ID is
//! one past the final vocabulary and cannot be encoded or decoded as text.
//!
//! Training accepts at most 8 MiB across 100,000 documents; callers may choose a
//! training-only sample independently of their full corpus. Requested vocabulary
//! sizes are 256..=65536, and callers must use the actual returned size. Incremental
//! pair counts avoid rescanning every document for every new vocabulary token. Training
//! work, individual token expansions, total vocabulary expansions, input bytes,
//! and decoded output bytes all have explicit limits below.
//!
//! The JSON contract is `{ "format": "neura.byte_bpe", "version": 1,
//! "merges": [{ "left": 97, "right": 98 }] }`. Rules are ordered by rank;
//! their output IDs, vocabulary size, and padding ID are derived, not stored.
//! Unknown fields and malformed or ambiguous merge graphs are rejected.

use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use std::{
    cmp::Reverse,
    collections::{BTreeSet, BinaryHeap, HashMap, HashSet},
    fmt,
};

pub const FORMAT: &str = "neura.byte_bpe";
pub const VERSION: u32 = 1;
pub const BASE_VOCAB_SIZE: usize = 256;
pub const MAX_VOCAB_SIZE: usize = 65_536;
pub const MAX_TRAIN_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_TRAIN_DOCUMENTS: usize = 100_000;
pub const MAX_ENCODE_BYTES: usize = 2 * 1024 * 1024;
pub const MAX_DECODE_TOKENS: usize = 2 * 1024 * 1024;
pub const MAX_DECODE_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_TOKEN_BYTES: usize = 4096;
pub const MAX_VOCAB_BYTES: usize = 64 * 1024 * 1024;
const LEGACY_MAX_VOCAB_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_CONTRACT_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_TRAIN_WORK: usize = 1024 * 1024 * 1024;
pub const MAX_TRAIN_PAIRS: usize = 1024 * 1024;
pub const MAX_TRAIN_MEMORY_BYTES: usize = 512 * 1024 * 1024;
const MAX_MERGES: usize = MAX_VOCAB_SIZE - BASE_VOCAB_SIZE;
const MAX_ENCODE_WORK: usize = 16 * 1024 * 1024;
const NONE: usize = usize::MAX;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenizerError {
    pub message: String,
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for TokenizerError {}

type Result<T> = std::result::Result<T, TokenizerError>;

fn error(message: impl Into<String>) -> TokenizerError {
    TokenizerError {
        message: message.into(),
    }
}

/// One ranked pair rule. The output ID is implicit in its position in `merges`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Merge {
    pub left: u32,
    pub right: u32,
}

/// An immutable, validated tokenizer. Serialization contains only the versioned
/// merge contract, never cached maps or token expansions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ByteBpe {
    merges: Vec<Merge>,
    tokens: Vec<Vec<u8>>,
    ranks: HashMap<(u32, u32), u32>,
}

type Pair = (u32, u32);
const TRAIN_NONE: u32 = u32::MAX;

/// Fixed-size nodes keep both document links and a doubly linked list of all
/// occurrences of their current outgoing pair. No per-occurrence allocation.
#[derive(Clone, Copy)]
struct TrainingNode {
    token: u32,
    previous: u32,
    next: u32,
    pair_previous: u32,
    pair_next: u32,
}
#[derive(Clone, Copy)]
struct PairOccurrences {
    first: u32,
    count: u32,
}
#[derive(Clone, Copy)]
struct TrainingLimits {
    work: usize,
    memory: usize,
    pairs: usize,
}
impl Default for TrainingLimits {
    fn default() -> Self {
        Self {
            work: MAX_TRAIN_WORK,
            memory: MAX_TRAIN_MEMORY_BYTES,
            pairs: MAX_TRAIN_PAIRS,
        }
    }
}
#[derive(Default)]
struct TrainingStats {
    work: usize,
    pair_updates: usize,
    selected_occurrences: usize,
}
struct TrainingIndex {
    nodes: Vec<TrainingNode>,
    pairs: HashMap<Pair, PairOccurrences>,
    // Exactly one priority entry for each eligible pair, with no lazy/stale
    // heap entries. Reverse frequency + natural pair order implements old ties.
    priority: BTreeSet<(Reverse<u32>, Pair)>,
    peak_pairs: usize,
    snapshot_count: usize,
    document_bytes: usize,
    vocab_bytes: usize,
    vocab_tokens: usize,
    limits: TrainingLimits,
    stats: TrainingStats,
}
impl TrainingIndex {
    fn new(
        documents: &[&[u8]],
        total: usize,
        limits: TrainingLimits,
        tokens: &[Vec<u8>],
    ) -> Result<Self> {
        let mut index = Self {
            nodes: Vec::new(),
            pairs: HashMap::new(),
            priority: BTreeSet::new(),
            peak_pairs: 0,
            snapshot_count: 0,
            document_bytes: 0,
            vocab_bytes: BASE_VOCAB_SIZE,
            vocab_tokens: BASE_VOCAB_SIZE,
            limits,
            stats: TrainingStats::default(),
        };
        // Canonical order makes transient index state and budget failures
        // invariant under input permutations. Sorting moves references only.
        let passes = documents.len().next_power_of_two().trailing_zeros() as usize;
        index.document_bytes = documents
            .len()
            .checked_mul(2 * std::mem::size_of::<&[u8]>())
            .ok_or_else(|| error("BPE document workspace overflow"))?;
        index.ensure_memory_for(0, 0)?;
        // At each merge-sort level, a comparison visits at most the bytes of
        // the document consumed by that comparison, plus one length check.
        let sorting_work = total
            .checked_add(documents.len())
            .and_then(|n| n.checked_mul(passes))
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| error("BPE document sorting work overflow"))?;
        index.charge(sorting_work)?;
        let mut ordered = Vec::new();
        ordered
            .try_reserve_exact(documents.len())
            .map_err(|_| error("BPE document-order allocation failed"))?;
        ordered.extend_from_slice(documents);
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(documents.len())
            .map_err(|_| error("BPE document-sort allocation failed"))?;
        scratch.extend_from_slice(documents);
        let mut width = 1;
        while width < ordered.len() {
            for start in (0..ordered.len()).step_by(2 * width) {
                let middle = (start + width).min(ordered.len());
                let end = (start + 2 * width).min(ordered.len());
                let (mut left, mut right) = (start, middle);
                for slot in &mut scratch[start..end] {
                    if right == end || (left < middle && ordered[left] <= ordered[right]) {
                        *slot = ordered[left];
                        left += 1;
                    } else {
                        *slot = ordered[right];
                        right += 1;
                    }
                }
            }
            std::mem::swap(&mut ordered, &mut scratch);
            width *= 2;
        }
        drop(scratch);
        index.document_bytes = std::mem::size_of_val(documents);
        index.ensure_memory_for(total, 0)?;
        index.charge(total)?;
        index
            .nodes
            .try_reserve_exact(total)
            .map_err(|_| error("BPE training node allocation failed"))?;
        for document in &ordered {
            let start = index.nodes.len();
            let end = start + document.len();
            for (offset, &byte) in document.iter().enumerate() {
                let position = start + offset;
                index.nodes.push(TrainingNode {
                    token: u32::from(byte),
                    previous: if offset == 0 {
                        TRAIN_NONE
                    } else {
                        (position - 1) as u32
                    },
                    next: if position + 1 == end {
                        TRAIN_NONE
                    } else {
                        (position + 1) as u32
                    },
                    pair_previous: TRAIN_NONE,
                    pair_next: TRAIN_NONE,
                });
            }
        }
        drop(ordered);
        index.document_bytes = 0;
        for left in 0..total {
            index.add_pair(left as u32, tokens)?;
        }
        Ok(index)
    }
    fn charge(&mut self, amount: usize) -> Result<()> {
        charge(
            &mut self.stats.work,
            amount,
            self.limits.work,
            "incremental training",
        )
    }
    fn ensure_memory_for(&self, node_count: usize, pair_slots: usize) -> Result<()> {
        // A conservative logical workspace envelope, not a process-RSS promise:
        // nodes; hash/tree entries including retained hash capacity; two radix
        // arrays; token bytes + unique-expansion copies; vocabulary containers.
        let bytes = node_count
            .checked_mul(std::mem::size_of::<TrainingNode>())
            .and_then(|n| n.checked_add(self.document_bytes))
            .and_then(|n| pair_slots.checked_mul(128).and_then(|m| n.checked_add(m)))
            .and_then(|n| {
                self.snapshot_count
                    .checked_mul(8)
                    .and_then(|m| n.checked_add(m))
            })
            .and_then(|n| {
                self.vocab_bytes
                    .checked_mul(2)
                    .and_then(|m| n.checked_add(m))
            })
            .and_then(|n| {
                self.vocab_tokens
                    .checked_mul(256)
                    .and_then(|m| n.checked_add(m))
            });
        if bytes.is_none_or(|n| n > self.limits.memory) {
            return Err(error(format!(
                "BPE training workspace exceeds its {}-byte memory budget; use a smaller sample",
                self.limits.memory
            )));
        }
        Ok(())
    }
    fn ensure_memory(&self, pair_slots: usize) -> Result<()> {
        self.ensure_memory_for(self.nodes.len(), pair_slots)
    }
    fn pair_at(&self, left: u32, tokens: &[Vec<u8>]) -> Option<Pair> {
        let node = self.nodes[left as usize];
        if node.token == TRAIN_NONE || node.next == TRAIN_NONE {
            return None;
        }
        let right = self.nodes[node.next as usize].token;
        if tokens[node.token as usize].len() + tokens[right as usize].len() > MAX_TOKEN_BYTES {
            return None;
        }
        Some((node.token, right))
    }
    fn update_charge(&mut self) -> Result<()> {
        // Bounded tree navigation is charged as well as touching an occurrence.
        let levels = (self.priority.len() + 1).ilog2() as usize + 1;
        self.charge(2 * levels + 1)?;
        self.stats.pair_updates += 1;
        Ok(())
    }
    fn add_pair(&mut self, left: u32, tokens: &[Vec<u8>]) -> Result<()> {
        let Some(pair) = self.pair_at(left, tokens) else {
            return Ok(());
        };
        self.update_charge()?;
        let previous = self.pairs.get(&pair).copied();
        if previous.is_none() {
            if self.pairs.len() >= self.limits.pairs {
                return Err(error(format!(
                    "BPE training pair index exceeds its entry limit of {}; use a smaller sample",
                    self.limits.pairs
                )));
            }
            let peak = self.peak_pairs.max(self.pairs.len() + 1);
            self.ensure_memory(peak)?;
            self.pairs
                .try_reserve(1)
                .map_err(|_| error("BPE training pair-index allocation failed"))?;
            self.peak_pairs = peak;
        }
        let old = previous.unwrap_or(PairOccurrences {
            first: TRAIN_NONE,
            count: 0,
        });
        if old.count >= 2 {
            self.priority.remove(&(Reverse(old.count), pair));
        }
        self.nodes[left as usize].pair_previous = TRAIN_NONE;
        self.nodes[left as usize].pair_next = old.first;
        if old.first != TRAIN_NONE {
            self.nodes[old.first as usize].pair_previous = left;
        }
        let next = PairOccurrences {
            first: left,
            count: old.count + 1,
        };
        self.pairs.insert(pair, next);
        if next.count >= 2 {
            self.priority.insert((Reverse(next.count), pair));
        }
        Ok(())
    }
    fn remove_pair(&mut self, left: u32, tokens: &[Vec<u8>]) -> Result<()> {
        let Some(pair) = self.pair_at(left, tokens) else {
            return Ok(());
        };
        self.update_charge()?;
        let old = self.pairs[&pair];
        if old.count >= 2 {
            self.priority.remove(&(Reverse(old.count), pair));
        }
        let node = self.nodes[left as usize];
        if node.pair_previous != TRAIN_NONE {
            self.nodes[node.pair_previous as usize].pair_next = node.pair_next;
        }
        if node.pair_next != TRAIN_NONE {
            self.nodes[node.pair_next as usize].pair_previous = node.pair_previous;
        }
        self.nodes[left as usize].pair_previous = TRAIN_NONE;
        self.nodes[left as usize].pair_next = TRAIN_NONE;
        if old.count == 1 {
            self.pairs.remove(&pair);
        } else {
            let next = PairOccurrences {
                first: if old.first == left {
                    node.pair_next
                } else {
                    old.first
                },
                count: old.count - 1,
            };
            self.pairs.insert(pair, next);
            if next.count >= 2 {
                self.priority.insert((Reverse(next.count), pair));
            }
        }
        Ok(())
    }
    fn sorted_occurrences(&mut self, pair: Pair) -> Result<Vec<u32>> {
        let occurrences = self.pairs[&pair];
        self.snapshot_count = occurrences.count as usize;
        self.ensure_memory(self.peak_pairs)?;
        // Four fixed radix passes avoid unmetered comparison sorting and give
        // the original left-to-right replacement order in every document.
        self.charge(
            self.snapshot_count
                .checked_mul(10)
                .and_then(|n| n.checked_add(1024))
                .ok_or_else(|| error("BPE training sort work overflow"))?,
        )?;
        self.stats.selected_occurrences += self.snapshot_count;
        let mut positions = Vec::new();
        positions
            .try_reserve_exact(self.snapshot_count)
            .map_err(|_| error("BPE occurrence allocation failed"))?;
        let mut current = occurrences.first;
        while current != TRAIN_NONE {
            positions.push(current);
            current = self.nodes[current as usize].pair_next;
        }
        debug_assert_eq!(positions.len(), self.snapshot_count);
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(positions.len())
            .map_err(|_| error("BPE radix allocation failed"))?;
        scratch.resize(positions.len(), 0u32);
        for shift in [0, 8, 16, 24] {
            let mut counts = [0usize; 256];
            for &position in &positions {
                counts[((position >> shift) & 255) as usize] += 1;
            }
            let mut start = 0;
            for count in &mut counts {
                let length = *count;
                *count = start;
                start += length;
            }
            for &position in &positions {
                let bucket = ((position >> shift) & 255) as usize;
                scratch[counts[bucket]] = position;
                counts[bucket] += 1;
            }
            std::mem::swap(&mut positions, &mut scratch);
        }
        Ok(positions)
    }
    fn apply_rule(&mut self, pair: Pair, new_id: u32, tokens: &[Vec<u8>]) -> Result<()> {
        let positions = self.sorted_occurrences(pair)?;
        for left in positions {
            self.charge(1)?;
            if self.pair_at(left, tokens) != Some(pair) {
                continue;
            }
            let right = self.nodes[left as usize].next;
            let previous = self.nodes[left as usize].previous;
            let next = self.nodes[right as usize].next;
            if previous != TRAIN_NONE {
                self.remove_pair(previous, tokens)?;
            }
            self.remove_pair(left, tokens)?;
            self.remove_pair(right, tokens)?;
            self.nodes[left as usize].token = new_id;
            self.nodes[left as usize].next = next;
            self.nodes[right as usize].token = TRAIN_NONE;
            self.nodes[right as usize].previous = TRAIN_NONE;
            self.nodes[right as usize].next = TRAIN_NONE;
            if next != TRAIN_NONE {
                self.nodes[next as usize].previous = left;
            }
            if previous != TRAIN_NONE {
                self.add_pair(previous, tokens)?;
            }
            self.add_pair(left, tokens)?;
        }
        self.snapshot_count = 0;
        debug_assert!(!self.pairs.contains_key(&pair));
        Ok(())
    }
}

#[derive(Serialize)]
struct ContractRef<'a> {
    format: &'static str,
    version: u32,
    merges: &'a [Merge],
}

struct BoundedMerges(Vec<Merge>);

impl<'de> Deserialize<'de> for BoundedMerges {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct Visitor;
        impl<'de> de::Visitor<'de> for Visitor {
            type Value = BoundedMerges;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("at most 65280 ranked byte-pair merge rules")
            }
            fn visit_seq<A: de::SeqAccess<'de>>(
                self,
                mut sequence: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                if sequence.size_hint().is_some_and(|n| n > MAX_MERGES) {
                    return Err(de::Error::custom("BPE vocabulary exceeds 65536 tokens"));
                }
                let mut merges = Vec::new();
                while let Some(merge) = sequence.next_element::<Merge>()? {
                    if merges.len() == MAX_MERGES {
                        return Err(de::Error::custom("BPE vocabulary exceeds 65536 tokens"));
                    }
                    merges.push(merge);
                }
                Ok(BoundedMerges(merges))
            }
        }
        deserializer.deserialize_seq(Visitor)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Contract {
    format: String,
    version: u32,
    merges: BoundedMerges,
}

impl Serialize for ByteBpe {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        ContractRef {
            format: FORMAT,
            version: VERSION,
            merges: &self.merges,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ByteBpe {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let contract = Contract::deserialize(deserializer)?;
        if contract.format != FORMAT || contract.version != VERSION {
            return Err(de::Error::custom("Unsupported byte BPE format/version"));
        }
        Self::from_merges(contract.merges.0).map_err(de::Error::custom)
    }
}

fn charge(work: &mut usize, amount: usize, limit: usize, operation: &str) -> Result<()> {
    *work = work
        .checked_add(amount)
        .filter(|n| *n <= limit)
        .ok_or_else(|| {
            error(format!(
                "BPE {operation} work exceeds {limit}; use a smaller training sample or vocabulary"
            ))
        })?;
    Ok(())
}

impl ByteBpe {
    pub fn byte_only() -> Self {
        Self {
            merges: Vec::new(),
            tokens: (0..256).map(|byte| vec![byte as u8]).collect(),
            ranks: HashMap::new(),
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Padding is a separate input-only ID, not a member of the text vocabulary.
    pub fn padding_id(&self) -> u32 {
        self.tokens.len() as u32
    }

    pub fn merges(&self) -> &[Merge] {
        &self.merges
    }

    /// Read a bounded JSON contract and validate all rules before exposing it.
    /// Ordinary serde deserialization also validates the rules and bounds their
    /// count; this entry point additionally caps the complete input byte length.
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        if bytes.len() > MAX_CONTRACT_BYTES {
            return Err(error("BPE contract exceeds 8 MiB"));
        }
        serde_json::from_slice(bytes).map_err(|e| error(format!("Invalid BPE contract: {e}")))
    }

    pub fn validate(&self) -> Result<()> {
        Self::from_merges(self.merges.clone()).map(|_| ())
    }

    fn from_merges(merges: Vec<Merge>) -> Result<Self> {
        if merges.len() > MAX_MERGES {
            return Err(error("BPE vocabulary exceeds 65536 tokens"));
        }
        let mut tokenizer = Self::byte_only();
        let mut unique: HashSet<Vec<u8>> = tokenizer.tokens.iter().cloned().collect();
        let mut expanded_bytes = BASE_VOCAB_SIZE;
        for (rank, merge) in merges.iter().enumerate() {
            let id = BASE_VOCAB_SIZE + rank;
            if merge.left as usize >= id || merge.right as usize >= id {
                return Err(error(format!(
                    "BPE merge {rank} has a forward, cyclic or unknown token reference"
                )));
            }
            if tokenizer
                .ranks
                .insert((merge.left, merge.right), rank as u32)
                .is_some()
            {
                return Err(error(format!(
                    "BPE merge {rank} duplicates an earlier pair"
                )));
            }
            let left = &tokenizer.tokens[merge.left as usize];
            let right = &tokenizer.tokens[merge.right as usize];
            let length = left.len() + right.len();
            if length > MAX_TOKEN_BYTES {
                return Err(error("BPE token expansion exceeds 4096 bytes"));
            }
            expanded_bytes += length;
            if expanded_bytes > MAX_VOCAB_BYTES {
                return Err(error("BPE vocabulary expansions exceed 64 MiB"));
            }
            let mut bytes = Vec::with_capacity(length);
            bytes.extend_from_slice(left);
            bytes.extend_from_slice(right);
            if !unique.insert(bytes.clone()) {
                return Err(error(format!(
                    "BPE merge {rank} duplicates an existing token byte sequence"
                )));
            }
            tokenizer.tokens.push(bytes);
        }
        tokenizer.merges = merges;
        Ok(tokenizer)
    }

    /// Train on exactly these documents. Counts include overlapping adjacent
    /// pairs, replacements are nonoverlapping and proceed left to right. Ties
    /// choose the lexicographically smallest `(left_id, right_id)` pair. Thus
    /// document order and hash-map iteration order cannot change the contract.
    ///
    /// Training stops before the requested vocabulary when no pair occurs at
    /// least twice, or when the token/vocabulary expansion bound is reached.
    /// Pair-index work and logical workspace are bounded separately; exhaustion is an
    /// explicit error. Use the actual returned `vocab_size()` for model shapes.
    pub fn train(documents: &[&[u8]], target_vocab_size: usize) -> Result<Self> {
        Self::train_bounded(documents, target_vocab_size, TrainingLimits::default())
            .map(|(model, _)| model)
    }

    fn train_bounded(
        documents: &[&[u8]],
        target_vocab_size: usize,
        limits: TrainingLimits,
    ) -> Result<(Self, TrainingStats)> {
        if !(BASE_VOCAB_SIZE..=MAX_VOCAB_SIZE).contains(&target_vocab_size) {
            return Err(error("Requested BPE vocabulary must be in 256..=65536"));
        }
        if documents.len() > MAX_TRAIN_DOCUMENTS {
            return Err(error("BPE training sample exceeds 100000 documents"));
        }
        let total = documents
            .iter()
            .try_fold(0usize, |n, doc| n.checked_add(doc.len()))
            .filter(|n| *n <= MAX_TRAIN_BYTES)
            .ok_or_else(|| error("BPE training sample exceeds 8 MiB"))?;
        let mut tokenizer = Self::byte_only();
        if target_vocab_size == BASE_VOCAB_SIZE || total == 0 {
            return Ok((tokenizer, TrainingStats::default()));
        }
        let mut index = TrainingIndex::new(documents, total, limits, &tokenizer.tokens)?;
        let mut unique: HashSet<Vec<u8>> = tokenizer.tokens.iter().cloned().collect();
        let mut expanded_bytes = BASE_VOCAB_SIZE;
        // Preserve the historical stopping point for existing small-vocabulary
        // callers, even when a larger requested vocabulary permits more bytes.
        let expansion_limit = if target_vocab_size <= 4096 {
            LEGACY_MAX_VOCAB_BYTES
        } else {
            MAX_VOCAB_BYTES
        };
        while tokenizer.vocab_size() < target_vocab_size {
            let Some(&(_, pair)) = index.priority.first() else {
                break;
            };
            let (left, right) = pair;
            let length =
                tokenizer.tokens[left as usize].len() + tokenizer.tokens[right as usize].len();
            if expanded_bytes + length > expansion_limit {
                break;
            }
            index.vocab_bytes = expanded_bytes + length;
            index.vocab_tokens = tokenizer.vocab_size() + 1;
            index.ensure_memory(index.peak_pairs)?;
            let mut bytes = tokenizer.tokens[left as usize].clone();
            bytes.extend_from_slice(&tokenizer.tokens[right as usize]);
            if !unique.insert(bytes.clone()) {
                return Err(error(
                    "BPE training encountered an ambiguous duplicate token expansion",
                ));
            }
            expanded_bytes += length;
            let new_id = tokenizer.vocab_size() as u32;
            tokenizer.ranks.insert(pair, tokenizer.merges.len() as u32);
            tokenizer.merges.push(Merge { left, right });
            tokenizer.tokens.push(bytes);
            index.apply_rule(pair, new_id, &tokenizer.tokens)?;
        }
        Ok((tokenizer, index.stats))
    }

    /// Encode by lowest available merge rank, breaking equal ranks left to
    /// right. The heap/list implementation avoids a full document scan for each
    /// vocabulary rule. No Unicode normalization or boundary insertion occurs.
    pub fn encode(&self, bytes: &[u8]) -> Result<Vec<u32>> {
        if bytes.len() > MAX_ENCODE_BYTES {
            return Err(error("BPE encode input exceeds 2 MiB"));
        }
        if self.merges.is_empty() {
            return Ok(bytes.iter().map(|&b| u32::from(b)).collect());
        }
        struct Node {
            id: u32,
            previous: usize,
            next: usize,
            alive: bool,
        }
        let mut nodes: Vec<_> = bytes
            .iter()
            .enumerate()
            .map(|(i, &byte)| Node {
                id: u32::from(byte),
                previous: i.checked_sub(1).unwrap_or(NONE),
                next: if i + 1 < bytes.len() { i + 1 } else { NONE },
                alive: true,
            })
            .collect();
        let mut heap = BinaryHeap::new();
        let mut work = bytes.len();
        for i in 0..bytes.len().saturating_sub(1) {
            if let Some(&rank) = self.ranks.get(&(nodes[i].id, nodes[i + 1].id)) {
                heap.push(Reverse((rank, i)));
            }
        }
        while let Some(Reverse((rank, left))) = heap.pop() {
            charge(&mut work, 1, MAX_ENCODE_WORK, "encoding")?;
            if !nodes[left].alive {
                continue;
            }
            let right = nodes[left].next;
            if right == NONE || self.ranks.get(&(nodes[left].id, nodes[right].id)) != Some(&rank) {
                continue;
            }
            nodes[left].id = BASE_VOCAB_SIZE as u32 + rank;
            nodes[right].alive = false;
            let next = nodes[right].next;
            nodes[left].next = next;
            if next != NONE {
                nodes[next].previous = left;
            }
            for start in [nodes[left].previous, left] {
                if start == NONE || nodes[start].next == NONE {
                    continue;
                }
                if let Some(&rank) = self
                    .ranks
                    .get(&(nodes[start].id, nodes[nodes[start].next].id))
                {
                    charge(&mut work, 1, MAX_ENCODE_WORK, "encoding")?;
                    heap.push(Reverse((rank, start)));
                }
            }
        }
        Ok(nodes
            .into_iter()
            .filter(|node| node.alive)
            .map(|node| node.id)
            .collect())
    }

    /// Expand token IDs into exact bytes, including invalid/incomplete UTF-8.
    /// Padding and unknown IDs are rejected, never silently dropped or replaced.
    pub fn decode(&self, ids: &[u32]) -> Result<Vec<u8>> {
        if ids.len() > MAX_DECODE_TOKENS {
            return Err(error("BPE decode input exceeds 2097152 tokens"));
        }
        let mut size = 0usize;
        for &id in ids {
            let token = self.tokens.get(id as usize).ok_or_else(|| {
                error(if id == self.padding_id() {
                    "BPE padding ID cannot be decoded as text".to_owned()
                } else {
                    format!("Unknown BPE token ID {id}")
                })
            })?;
            size = size
                .checked_add(token.len())
                .filter(|n| *n <= MAX_DECODE_BYTES)
                .ok_or_else(|| error("BPE decoded bytes exceed 16 MiB"))?;
        }
        let mut bytes = Vec::with_capacity(size);
        for &id in ids {
            bytes.extend_from_slice(&self.tokens[id as usize]);
        }
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn contract(pairs: &[(u32, u32)]) -> Vec<u8> {
        serde_json::to_vec(&json!({"format":FORMAT,"version":VERSION,
            "merges":pairs.iter().map(|&(left,right)|json!({"left":left,"right":right})).collect::<Vec<_>>()
        })).unwrap()
    }

    fn tokenizer(pairs: &[(u32, u32)]) -> ByteBpe {
        ByteBpe::from_json(&contract(pairs)).unwrap()
    }

    // Deliberately independent, simple specification: one left-to-right pass
    // per ranked rule, rather than the production heap/list implementation.
    fn reference_encode(tokenizer: &ByteBpe, bytes: &[u8]) -> Vec<u32> {
        let mut ids: Vec<u32> = bytes.iter().map(|&b| u32::from(b)).collect();
        for (rank, rule) in tokenizer.merges().iter().enumerate() {
            let mut next = Vec::new();
            let mut index = 0;
            while index < ids.len() {
                if index + 1 < ids.len() && (ids[index], ids[index + 1]) == (rule.left, rule.right)
                {
                    next.push(256 + rank as u32);
                    index += 2;
                } else {
                    next.push(ids[index]);
                    index += 1;
                }
            }
            ids = next;
        }
        ids
    }

    #[test]
    fn base_vocabulary_preserves_every_byte_and_keeps_padding_separate() {
        let bpe = ByteBpe::byte_only();
        let bytes: Vec<u8> = (0..=255).collect();
        let ids = bpe.encode(&bytes).unwrap();
        assert_eq!(ids, (0..256).collect::<Vec<u32>>());
        assert_eq!(bpe.decode(&ids).unwrap(), bytes);
        assert_eq!(bpe.vocab_size(), 256);
        assert_eq!(bpe.padding_id(), 256);
        assert!(bpe.decode(&[256]).unwrap_err().message.contains("padding"));
        assert!(bpe.decode(&[u32::MAX]).is_err());
        assert!(bpe.encode(&[]).unwrap().is_empty());
        assert!(bpe.decode(&[]).unwrap().is_empty());
    }

    #[test]
    fn training_known_pairs_counts_overlap_and_replaces_nonoverlapping_pairs() {
        let bpe = ByteBpe::train(&[b"banana", b"banana"], 258).unwrap();
        assert_eq!(
            bpe.merges(),
            &[
                Merge {
                    left: 97,
                    right: 110
                },
                Merge {
                    left: 98,
                    right: 256
                }
            ]
        );
        assert_eq!(bpe.encode(b"banana").unwrap(), vec![257, 256, 97]);
        let repeated = ByteBpe::train(&[b"aaaaa"], 257).unwrap();
        assert_eq!(
            repeated.merges(),
            &[Merge {
                left: 97,
                right: 97
            }]
        );
        assert_eq!(repeated.encode(b"aaaaa").unwrap(), vec![256, 256, 97]);
        assert_eq!(ByteBpe::train(&[b"aaa"], 4096).unwrap().vocab_size(), 257);
    }

    #[test]
    fn ties_are_lexicographic_and_independent_of_document_order() {
        let first: &[&[u8]] = &[b"ab", b"ac", b"ab", b"ac", b"aa"];
        let second: &[&[u8]] = &[b"ac", b"aa", b"ab", b"ac", b"ab"];
        let a = ByteBpe::train(first, 4096).unwrap();
        let b = ByteBpe::train(second, 4096).unwrap();
        assert_eq!(
            a.merges(),
            &[
                Merge {
                    left: 97,
                    right: 98
                },
                Merge {
                    left: 97,
                    right: 99
                }
            ]
        );
        assert_eq!(
            serde_json::to_vec(&a).unwrap(),
            serde_json::to_vec(&b).unwrap()
        );
        assert_eq!(a, b);
    }

    #[test]
    fn training_never_counts_pairs_across_document_boundaries() {
        let separated = ByteBpe::train(&[b"a", b"b", b"a", b"b"], 300).unwrap();
        assert_eq!(separated.vocab_size(), 256);
        let joined = ByteBpe::train(&[b"abab"], 300).unwrap();
        assert_eq!(
            joined.merges(),
            &[Merge {
                left: 97,
                right: 98
            }]
        );
    }

    #[test]
    fn ranked_encoding_prefers_lower_rank_over_overlapping_later_pairs() {
        let bpe = tokenizer(&[(97, 98), (98, 99), (256, 99), (99, 100)]);
        assert_eq!(bpe.encode(b"abcd").unwrap(), vec![258, 100]);
        let reversed = tokenizer(&[(98, 99), (97, 98), (97, 256)]);
        assert_eq!(reversed.encode(b"abc").unwrap(), vec![258]);
        let repeats = tokenizer(&[(97, 97), (256, 97), (256, 256)]);
        assert_eq!(repeats.encode(b"aaaa").unwrap(), vec![258]);
        assert_eq!(repeats.encode(b"aaaaa").unwrap(), vec![256, 257]);
    }

    #[test]
    fn heap_encoding_matches_ranked_pass_reference_on_exhaustive_short_inputs() {
        let models = [
            tokenizer(&[(97, 97), (256, 97), (256, 256)]),
            tokenizer(&[(98, 99), (97, 98), (97, 256), (99, 99), (258, 259)]),
            ByteBpe::train(
                &[b"abracadabra abracadabra", b"banana banana", b"aaaaa aaaaa"],
                320,
            )
            .unwrap(),
        ];
        for len in 0..=7u32 {
            for mut code in 0..3usize.pow(len) {
                let bytes: Vec<u8> = (0..len)
                    .map(|_| {
                        let byte = b'a' + (code % 3) as u8;
                        code /= 3;
                        byte
                    })
                    .collect();
                for bpe in &models {
                    let encoded = bpe.encode(&bytes).unwrap();
                    assert_eq!(encoded, reference_encode(bpe, &bytes), "{bytes:?}");
                    assert_eq!(bpe.decode(&encoded).unwrap(), bytes);
                }
            }
        }
    }

    #[test]
    fn unicode_and_arbitrary_decoded_bytes_roundtrip_without_normalization() {
        let text = "Привет, 世界! 🧠 e\u{301} é\r\n";
        let bpe = ByteBpe::train(&[text.as_bytes(), text.as_bytes()], 350).unwrap();
        assert_eq!(
            bpe.decode(&bpe.encode(text.as_bytes()).unwrap()).unwrap(),
            text.as_bytes()
        );
        assert_eq!(
            bpe.decode(&[0xff, 0xc3, 0x00]).unwrap(),
            vec![0xff, 0xc3, 0x00]
        );
        let serialized = serde_json::to_vec(&bpe).unwrap();
        let loaded = ByteBpe::from_json(&serialized).unwrap();
        assert_eq!(loaded, bpe);
        assert_eq!(serde_json::to_vec(&loaded).unwrap(), serialized);
        loaded.validate().unwrap();
    }

    #[test]
    fn malformed_and_ambiguous_merge_contracts_are_rejected_during_deserialization() {
        for pairs in [
            vec![(256, 97)],            // forward/self reference
            vec![(97, 257), (256, 98)], // cycle
            vec![(97, u32::MAX)],
            vec![(97, 98), (97, 98)], // same pair twice
            vec![(97, 98), (98, 99), (256, 99), (97, 257)], // abc through two segmentations
        ] {
            let bytes = contract(&pairs);
            assert!(ByteBpe::from_json(&bytes).is_err());
            assert!(serde_json::from_slice::<ByteBpe>(&bytes).is_err());
        }
        for value in [
            json!({"format":"other","version":1,"merges":[]}),
            json!({"format":FORMAT,"version":2,"merges":[]}),
            json!({"format":FORMAT,"version":1,"merges":[],"padding_id":256}),
            json!({"format":FORMAT,"version":1,"merges":[{"left":97,"right":98,"output":256}]}),
            json!({"format":FORMAT,"version":1,"merges":[{"left":-1,"right":98}]}),
            json!({"format":FORMAT,"version":1}),
        ] {
            assert!(ByteBpe::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
        }
        assert!(
            ByteBpe::from_json(
                br#"{"format":"neura.byte_bpe","version":1,"version":1,"merges":[]}"#
            )
            .is_err()
        );
        assert!(ByteBpe::from_json(br#"{"format":"neura.byte_bpe","version":1,"merges":[{"left":97,"left":98,"right":99}]}"#).is_err());
        assert!(ByteBpe::from_json(&vec![b' '; MAX_CONTRACT_BYTES + 1]).is_err());
    }

    #[test]
    fn vocabulary_and_expansion_limits_precede_large_allocation() {
        let too_many = vec![(0, 0); MAX_MERGES + 1];
        assert!(
            ByteBpe::from_json(&contract(&too_many))
                .unwrap_err()
                .message
                .contains("65536")
        );
        let mut pairs = vec![(97, 97)];
        for rank in 1..=12 {
            pairs.push((255 + rank, 255 + rank));
        }
        assert!(
            ByteBpe::from_json(&contract(&pairs))
                .unwrap_err()
                .message
                .contains("4096 bytes")
        );
        pairs.pop(); // last token is 4096 bytes
        let bpe = tokenizer(&pairs);
        let maximum_id = bpe.vocab_size() as u32 - 1;
        assert_eq!(bpe.decode(&[maximum_id]).unwrap().len(), 4096);
        assert!(
            bpe.decode(&vec![maximum_id; MAX_DECODE_BYTES / 4096 + 1])
                .is_err()
        );
        assert!(bpe.encode(&vec![b'a'; MAX_ENCODE_BYTES + 1]).is_err());
        assert!(bpe.decode(&vec![0; MAX_DECODE_TOKENS + 1]).is_err());
    }

    #[test]
    fn training_limits_are_explicit_and_small_corpora_may_return_smaller_vocabularies() {
        assert!(ByteBpe::train(&[b"a"], 255).is_err());
        assert!(ByteBpe::train(&[b"a"], MAX_VOCAB_SIZE + 1).is_err());
        let large = vec![0; MAX_TRAIN_BYTES + 1];
        assert!(ByteBpe::train(&[&large], 256).is_err());
        let docs = vec![b"".as_slice(); MAX_TRAIN_DOCUMENTS + 1];
        assert!(ByteBpe::train(&docs, 256).is_err());
        assert_eq!(
            ByteBpe::train(&[b"unique"], 4096).unwrap().vocab_size(),
            256
        );
        assert_eq!(ByteBpe::train(&[], 4096).unwrap().vocab_size(), 256);
        let mut work = MAX_TRAIN_WORK;
        assert!(charge(&mut work, 1, MAX_TRAIN_WORK, "training").is_err());
    }
    // Independent old specification: full counts and replacement passes.
    fn reference_train(documents: &[&[u8]], target_vocab_size: usize) -> Result<ByteBpe> {
        if !(BASE_VOCAB_SIZE..=4096).contains(&target_vocab_size) {
            return Err(error("Requested BPE vocabulary must be in 256..=4096"));
        }
        if documents.len() > 10_000 {
            return Err(error("BPE training sample exceeds 10000 documents"));
        }
        let total = documents
            .iter()
            .try_fold(0usize, |n, doc| n.checked_add(doc.len()))
            .filter(|n| *n <= (2 * 1024 * 1024))
            .ok_or_else(|| error("BPE training sample exceeds 2 MiB"))?;
        let mut sequences: Vec<Vec<u32>> = documents
            .iter()
            .map(|doc| doc.iter().map(|&b| u32::from(b)).collect())
            .collect();
        let mut tokenizer = ByteBpe::byte_only();
        let mut unique: HashSet<Vec<u8>> = tokenizer.tokens.iter().cloned().collect();
        let mut expanded_bytes = BASE_VOCAB_SIZE;
        let mut work = total;
        while tokenizer.vocab_size() < target_vocab_size {
            let mut counts: HashMap<(u32, u32), usize> = HashMap::new();
            for sequence in &sequences {
                charge(
                    &mut work,
                    sequence.len().saturating_sub(1),
                    256 * 1024 * 1024,
                    "training",
                )?;
                for pair in sequence.windows(2) {
                    *counts.entry((pair[0], pair[1])).or_default() += 1;
                }
            }
            let mut best: Option<((u32, u32), usize)> = None;
            for (pair, count) in counts {
                if count < 2
                    || tokenizer.tokens[pair.0 as usize].len()
                        + tokenizer.tokens[pair.1 as usize].len()
                        > MAX_TOKEN_BYTES
                {
                    continue;
                }
                if best.is_none_or(|(previous, frequency)| {
                    count > frequency || count == frequency && pair < previous
                }) {
                    best = Some((pair, count));
                }
            }
            let Some(((left, right), _)) = best else {
                break;
            };
            let mut bytes = tokenizer.tokens[left as usize].clone();
            bytes.extend_from_slice(&tokenizer.tokens[right as usize]);
            if expanded_bytes + bytes.len() > LEGACY_MAX_VOCAB_BYTES {
                break;
            }
            // A ranked rule only introduces pairs involving its new token ID;
            // duplicate byte strings are not useful additional vocabulary.
            if !unique.insert(bytes.clone()) {
                return Err(error(
                    "BPE training encountered an ambiguous duplicate token expansion",
                ));
            }
            expanded_bytes += bytes.len();
            let new_id = tokenizer.vocab_size() as u32;
            tokenizer
                .ranks
                .insert((left, right), tokenizer.merges.len() as u32);
            tokenizer.merges.push(Merge { left, right });
            tokenizer.tokens.push(bytes);
            for sequence in &mut sequences {
                charge(&mut work, sequence.len(), 256 * 1024 * 1024, "training")?;
                let mut read = 0;
                let mut write = 0;
                while read < sequence.len() {
                    if read + 1 < sequence.len()
                        && sequence[read] == left
                        && sequence[read + 1] == right
                    {
                        sequence[write] = new_id;
                        read += 2;
                    } else {
                        sequence[write] = sequence[read];
                        read += 1;
                    }
                    write += 1;
                }
                sequence.truncate(write);
            }
        }
        Ok(tokenizer)
    }

    #[test]
    fn incremental_training_matches_simple_rescan_oracle_for_random_and_overlapping_inputs() {
        let mut random = 0x81d5_79ab_1376_210fu64;
        for case in 0..700 {
            random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
            let count = 1 + (random as usize % 7);
            let mut documents = Vec::new();
            for document in 0..count {
                let length = if case < 20 {
                    case * 5 + document
                } else {
                    (random >> 16) as usize % 128
                };
                let mut bytes = Vec::new();
                for _ in 0..length {
                    random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
                    bytes.push(if case < 20 {
                        (case % 3) as u8
                    } else {
                        (random >> 32) as u8 % 7
                    });
                }
                documents.push(bytes);
            }
            let refs = documents.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let target = 256 + case % 100;
            let expected = reference_train(&refs, target).unwrap();
            let (actual, stats) =
                ByteBpe::train_bounded(&refs, target, TrainingLimits::default()).unwrap();
            assert_eq!(actual, expected, "case {case}, documents={documents:?}");
            assert_eq!(
                serde_json::to_vec(&actual).unwrap(),
                serde_json::to_vec(&expected).unwrap()
            );
            let total = documents.iter().map(Vec::len).sum::<usize>();
            assert!(
                stats.pair_updates <= 6 * total,
                "only changed adjacencies may be revisited"
            );
            assert!(
                stats.selected_occurrences <= 2 * total,
                "overlap may invalidate at most one extra occurrence per removal"
            );
            let reversed = refs.into_iter().rev().collect::<Vec<_>>();
            let (reordered, reordered_stats) =
                ByteBpe::train_bounded(&reversed, target, TrainingLimits::default()).unwrap();
            assert_eq!(reordered, actual);
            assert_eq!(
                reordered_stats.work, stats.work,
                "work accounting must also be order independent"
            );
            if case % 50 == 1 && stats.work > 0 {
                let limits = TrainingLimits {
                    work: stats.work - 1,
                    ..TrainingLimits::default()
                };
                let original = documents.iter().map(Vec::as_slice).collect::<Vec<_>>();
                assert_eq!(
                    ByteBpe::train_bounded(&original, target, limits).err(),
                    ByteBpe::train_bounded(&reversed, target, limits).err(),
                );
            }
        }
    }

    #[test]
    fn training_and_json_roundtrip_support_vocabulary_beyond_4096_without_rescans() {
        let mut documents = Vec::new();
        for left in 0..32u8 {
            for right in 0..=255u8 {
                documents.push(vec![left, right]);
                documents.push(vec![left, right]);
            }
        }
        let refs = documents.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let (model, stats) =
            ByteBpe::train_bounded(&refs, 8192, TrainingLimits::default()).unwrap();
        assert_eq!(model.vocab_size(), 8192);
        for (rank, merge) in model.merges().iter().enumerate() {
            assert_eq!(
                *merge,
                Merge {
                    left: (rank / 256) as u32,
                    right: (rank % 256) as u32
                }
            );
        }
        // Each selected rule touches only its two documents; a full corpus scan
        // per merge would visit hundreds of millions of positions here.
        assert!(stats.pair_updates < 4 * documents.len());
        assert!(stats.work < 32 * 1024 * 1024);
        let bytes = serde_json::to_vec(&model).unwrap();
        assert!(bytes.len() < MAX_CONTRACT_BYTES);
        let loaded = ByteBpe::from_json(&bytes).unwrap();
        assert_eq!(loaded, model);
        let sample = (0..=255u8).collect::<Vec<_>>();
        assert_eq!(
            loaded.decode(&loaded.encode(&sample).unwrap()).unwrap(),
            sample
        );
    }

    #[test]
    fn largest_v1_vocabulary_uses_derived_padding_and_rejects_one_more_rule() {
        let rules = (0..MAX_MERGES)
            .map(|index| Merge {
                left: (index / 256) as u32,
                right: (index % 256) as u32,
            })
            .collect::<Vec<_>>();
        let model = ByteBpe::from_merges(rules.clone()).unwrap();
        assert_eq!(model.vocab_size(), 65_536);
        assert_eq!(model.padding_id(), 65_536);
        let json = serde_json::to_vec(&model).unwrap();
        assert!(json.len() < MAX_CONTRACT_BYTES);
        assert_eq!(ByteBpe::from_json(&json).unwrap(), model);
        assert!(
            model
                .decode(&[65_536])
                .unwrap_err()
                .message
                .contains("padding")
        );
        let mut invalid = rules;
        invalid.push(Merge {
            left: 255,
            right: 255,
        });
        assert!(ByteBpe::from_merges(invalid).is_err());
    }

    #[test]
    fn incremental_work_pair_and_memory_limits_fail_explicitly() {
        let documents = &[b"ababacabacab".as_slice()];
        for (limits, reason) in [
            (
                TrainingLimits {
                    work: 1,
                    ..TrainingLimits::default()
                },
                "work",
            ),
            (
                TrainingLimits {
                    memory: 1,
                    ..TrainingLimits::default()
                },
                "memory budget",
            ),
            (
                TrainingLimits {
                    pairs: 1,
                    ..TrainingLimits::default()
                },
                "entry limit",
            ),
        ] {
            let error = ByteBpe::train_bounded(documents, 300, limits)
                .err()
                .unwrap();
            assert!(error.message.contains(reason), "{error}");
        }
        // A finite global work budget applies even to many repeated merges.
        let limits = TrainingLimits {
            work: 200,
            ..TrainingLimits::default()
        };
        assert!(
            ByteBpe::train_bounded(&[b"aaaaaaaaaaaaaaaa"], 300, limits)
                .err()
                .unwrap()
                .message
                .contains("work")
        );
    }
}
