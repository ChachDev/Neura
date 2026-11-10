//! Deterministic, bounded preparation of accepted whole-text classifications.
//!
//! The transform is an unsigned term-frequency hash: split on non-alphanumeric
//! Unicode characters, lowercase each token (without Unicode normalization),
//! SHA-256 its UTF-8 bytes, use digest byte zero as the bucket, then L2 normalize.
//! CSV columns are x0..x255 followed by one-hot y0..y{classes.len()-1}.
use crate::annotations::{self, Project, ReviewStatus, SampleKind, Target};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    io::{self, Write},
};

pub const FEATURE_COUNT: usize = 256;
pub const TRANSFORM_VERSION: &str = "word-hash-l2-sha256-v1";
pub const MAX_OUTPUT_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrepareConfig {
    pub seed: u64,
    pub validation_percent: u8,
    pub test_percent: u8,
}
impl Default for PrepareConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            validation_percent: 20,
            test_percent: 20,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextSplit {
    Train,
    Validation,
    Test,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextRow {
    pub sample_id: String,
    pub annotation_id: String,
    pub content_sha256: String,
    pub class_index: usize,
    pub split: TextSplit,
    /// One-based data-row index; row one is physical CSV line two.
    pub row_index: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExclusionReason {
    NonText,
    NoAcceptedClass,
    AmbiguousClass,
    NoTokens,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextExclusion {
    pub sample_id: String,
    pub reason: ExclusionReason,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextFiles {
    pub train_sha256: String,
    pub validation_sha256: String,
    pub test_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextCounts {
    pub total_samples: usize,
    pub included_rows: usize,
    pub excluded_samples: usize,
    pub distinct_contents: usize,
    pub train_rows: usize,
    pub validation_rows: usize,
    pub test_rows: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextManifest {
    pub schema_version: u32,
    /// SHA-256 of compact serde JSON for Project, not the source file bytes.
    pub source_project_sha256: String,
    pub transform_version: String,
    pub feature_count: usize,
    pub seed: u64,
    pub validation_percent: u8,
    pub test_percent: u8,
    /// Only represented classes, in the original project's class order.
    pub classes: Vec<String>,
    pub files: TextFiles,
    pub rows: Vec<TextRow>,
    pub exclusions: Vec<TextExclusion>,
    /// Most frequent training-row class; ties use the lowest class index.
    pub majority_class_index: usize,
    pub counts: TextCounts,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedDataset {
    pub manifest: TextManifest,
    pub train_csv: String,
    pub validation_csv: String,
    pub test_csv: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct TextError {
    pub code: String,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub annotation_id: Option<String>,
}
impl TextError {
    fn new(code: &str, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            sample_id: None,
            annotation_id: None,
        }
    }
    fn at(mut self, sample_id: &str, annotation_id: Option<&str>) -> Self {
        self.sample_id = Some(sample_id.into());
        self.annotation_id = annotation_id.map(str::to_owned);
        self
    }
}
impl std::fmt::Display for TextError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}
impl std::error::Error for TextError {}

/// This function has no corpus fitting, random state, file I/O, or label access.
pub fn features(text: &str) -> Vec<f32> {
    let mut counts = [0.0_f64; FEATURE_COUNT];
    for token in text
        .split(|ch: char| !ch.is_alphanumeric())
        .filter(|word| !word.is_empty())
    {
        let hash = Sha256::digest(token.to_lowercase().as_bytes());
        counts[usize::from(hash[0])] += 1.0;
    }
    let norm = counts.iter().map(|count| count * count).sum::<f64>().sqrt();
    counts
        .into_iter()
        .map(|count| {
            if norm == 0.0 {
                0.0
            } else {
                (count / norm) as f32
            }
        })
        .collect()
}

fn check_config(config: PrepareConfig) -> Result<(), TextError> {
    if config.validation_percent == 0
        || config.test_percent == 0
        || u16::from(config.validation_percent) + u16::from(config.test_percent) >= 100
    {
        return Err(TextError::new(
            "NR-TEXT-001",
            "Validation and test percentages must be positive and sum to less than 100",
        ));
    }
    Ok(())
}

/// Count/hash serialized bytes without materializing an unbounded JSON buffer.
struct BoundedHasher {
    bytes: usize,
    limit: usize,
    hash: Sha256,
}
impl Write for BoundedHasher {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        if buffer.len() > self.limit.saturating_sub(self.bytes) {
            return Err(io::Error::other(
                "Serialized text preparation input/output exceeds 8 MiB",
            ));
        }
        self.bytes += buffer.len();
        self.hash.update(buffer);
        Ok(buffer.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
fn bounded_json_hash(value: &impl Serialize) -> Result<String, TextError> {
    let mut writer = BoundedHasher {
        bytes: 0,
        limit: MAX_OUTPUT_BYTES,
        hash: Sha256::new(),
    };
    serde_json::to_writer(&mut writer, value).map_err(|error| {
        TextError::new(
            "NR-TEXT-004",
            format!("Cannot serialize bounded text preparation JSON: {error}"),
        )
    })?;
    Ok(format!("{:x}", writer.hash.finalize()))
}

fn append(output: &mut String, value: &str) -> Result<(), TextError> {
    if value.len() > MAX_OUTPUT_BYTES.saturating_sub(output.len()) {
        return Err(TextError::new(
            "NR-TEXT-004",
            "A prepared CSV exceeds the 8 MiB output limit",
        ));
    }
    output.push_str(value);
    Ok(())
}
fn csv_header(classes: usize) -> Result<String, TextError> {
    let mut output = String::new();
    for index in 0..FEATURE_COUNT {
        if index != 0 {
            append(&mut output, ",")?;
        }
        append(&mut output, &format!("x{index}"))?;
    }
    for index in 0..classes {
        append(&mut output, &format!(",y{index}"))?;
    }
    append(&mut output, "\n")?;
    Ok(output)
}
fn append_row(
    output: &mut String,
    text: &str,
    class: usize,
    classes: usize,
) -> Result<(), TextError> {
    for (index, value) in features(text).into_iter().enumerate() {
        if index != 0 {
            append(output, ",")?;
        }
        // Rust's shortest round-trip f32 formatting is locale-independent.
        append(output, &value.to_string())?;
    }
    for index in 0..classes {
        append(output, if index == class { ",1" } else { ",0" })?;
    }
    append(output, "\n")
}

/// Ranking domain: seed as eight little-endian bytes, then the ASCII content SHA.
/// Per class, floor(n*p/100) held-out groups are clamped to leave at least one
/// group in all three splits; validation allocation is clamped before test.
fn split_groups<'a>(
    groups: impl Iterator<Item = &'a str>,
    config: PrepareConfig,
) -> BTreeMap<&'a str, TextSplit> {
    let mut ranked: Vec<_> = groups
        .map(|sha| {
            let mut hash = Sha256::new();
            hash.update(config.seed.to_le_bytes());
            hash.update(sha.as_bytes());
            (format!("{:x}", hash.finalize()), sha)
        })
        .collect();
    ranked.sort_unstable();
    let count = ranked.len();
    let validation = (count * usize::from(config.validation_percent) / 100)
        .max(1)
        .min(count.saturating_sub(2));
    let test = (count * usize::from(config.test_percent) / 100)
        .max(1)
        .min(count.saturating_sub(validation + 1));
    ranked
        .into_iter()
        .enumerate()
        .map(|(index, (_, sha))| {
            (
                sha,
                if index < validation {
                    TextSplit::Validation
                } else if index < validation + test {
                    TextSplit::Test
                } else {
                    TextSplit::Train
                },
            )
        })
        .collect()
}

pub fn prepare(project: &Project, config: PrepareConfig) -> Result<PreparedDataset, TextError> {
    check_config(config)?;
    // Interchange validation checks inline text hashes without opening media.
    annotations::validate(project).map_err(|error| TextError {
        code: "NR-TEXT-001".into(),
        message: error.to_string(),
        sample_id: error.sample_id,
        annotation_id: error.annotation_id,
    })?;
    let source_project_sha256 = bounded_json_hash(project)?;
    let mut exclusions = Vec::new();
    let mut groups =
        BTreeMap::<&str, (usize, Vec<(&annotations::Sample, &annotations::Annotation)>)>::new();
    let mut represented = HashSet::new();
    for sample in &project.samples {
        let reason = if sample.kind != SampleKind::Text {
            Some(ExclusionReason::NonText)
        } else {
            let mut accepted = sample.annotations.iter().filter(|ann| {
                ann.status == ReviewStatus::Accepted && matches!(ann.target, Target::Class)
            });
            match (accepted.next(), accepted.next()) {
                (None, _) => Some(ExclusionReason::NoAcceptedClass),
                (Some(_), Some(_)) => Some(ExclusionReason::AmbiguousClass),
                (Some(annotation), None) => {
                    let text = sample.text.as_deref().unwrap_or_default();
                    if !text.chars().any(char::is_alphanumeric) {
                        Some(ExclusionReason::NoTokens)
                    } else {
                        let class = project
                            .classes
                            .iter()
                            .position(|label| label == &annotation.label)
                            .ok_or_else(|| {
                                TextError::new("NR-TEXT-001", "Accepted class is not declared")
                            })?;
                        let group = groups
                            .entry(sample.sha256.as_str())
                            .or_insert_with(|| (class, Vec::new()));
                        if group.0 != class {
                            return Err(TextError::new(
                                "NR-TEXT-003",
                                "Identical text content has conflicting accepted classes",
                            )
                            .at(&sample.id, Some(&annotation.id)));
                        }
                        group.1.push((sample, annotation));
                        represented.insert(class);
                        None
                    }
                }
            }
        };
        if let Some(reason) = reason {
            exclusions.push(TextExclusion {
                sample_id: sample.id.clone(),
                reason,
            });
        }
    }
    exclusions.sort_unstable_by(|left, right| left.sample_id.cmp(&right.sample_id));
    let classes: Vec<_> = project
        .classes
        .iter()
        .enumerate()
        .filter(|(index, _)| represented.contains(index))
        .map(|(_, class)| class.clone())
        .collect();
    if classes.len() < 2 {
        return Err(TextError::new(
            "NR-TEXT-002",
            "Text preparation needs at least two represented accepted classes",
        ));
    }
    let mut assignments = BTreeMap::new();
    for original_class in 0..project.classes.len() {
        if !represented.contains(&original_class) {
            continue;
        }
        let class_groups: Vec<_> = groups
            .iter()
            .filter(|(_, (class, _))| *class == original_class)
            .map(|(sha, _)| *sha)
            .collect();
        if class_groups.len() < 3 {
            return Err(TextError::new(
                "NR-TEXT-002",
                format!(
                    "Class {:?} needs at least three distinct eligible text contents for train/validation/test; found {}",
                    project.classes[original_class],
                    class_groups.len()
                ),
            ));
        }
        assignments.extend(split_groups(class_groups.into_iter(), config));
    }
    let mut prepared_rows = Vec::new();
    for (sha, (original_class, samples)) in &groups {
        let class_index = classes
            .iter()
            .position(|label| label == &project.classes[*original_class])
            .ok_or_else(|| TextError::new("NR-TEXT-001", "Missing represented class"))?;
        for (sample, annotation) in samples {
            prepared_rows.push((
                assignments[sha],
                *sha,
                sample.id.as_str(),
                annotation.id.as_str(),
                class_index,
                sample.text.as_deref().unwrap_or_default(),
            ));
        }
    }
    prepared_rows.sort_unstable_by(|left, right| {
        (left.0, left.1, left.2, left.3).cmp(&(right.0, right.1, right.2, right.3))
    });
    let mut outputs = [
        csv_header(classes.len())?,
        csv_header(classes.len())?,
        csv_header(classes.len())?,
    ];
    let mut row_counts = [0_usize; 3];
    let mut train_classes = vec![0_usize; classes.len()];
    let mut rows = Vec::with_capacity(prepared_rows.len());
    for (split, sha, sample_id, annotation_id, class_index, text) in prepared_rows {
        let index = split_index(split);
        append_row(&mut outputs[index], text, class_index, classes.len())?;
        row_counts[index] += 1;
        if split == TextSplit::Train {
            train_classes[class_index] += 1;
        }
        rows.push(TextRow {
            sample_id: sample_id.into(),
            annotation_id: annotation_id.into(),
            content_sha256: sha.into(),
            class_index,
            split,
            row_index: row_counts[index],
        });
    }
    let [train_csv, validation_csv, test_csv] = outputs;
    let counts = TextCounts {
        total_samples: project.samples.len(),
        included_rows: rows.len(),
        excluded_samples: exclusions.len(),
        distinct_contents: groups.len(),
        train_rows: row_counts[0],
        validation_rows: row_counts[1],
        test_rows: row_counts[2],
    };
    let manifest = TextManifest {
        schema_version: 1,
        source_project_sha256,
        transform_version: TRANSFORM_VERSION.into(),
        feature_count: FEATURE_COUNT,
        seed: config.seed,
        validation_percent: config.validation_percent,
        test_percent: config.test_percent,
        classes,
        files: TextFiles {
            train_sha256: annotations::digest(train_csv.as_bytes()),
            validation_sha256: annotations::digest(validation_csv.as_bytes()),
            test_sha256: annotations::digest(test_csv.as_bytes()),
        },
        rows,
        exclusions,
        majority_class_index: majority(&train_classes),
        counts,
    };
    validate_manifest(&manifest)?;
    Ok(PreparedDataset {
        manifest,
        train_csv,
        validation_csv,
        test_csv,
    })
}

fn split_index(split: TextSplit) -> usize {
    match split {
        TextSplit::Train => 0,
        TextSplit::Validation => 1,
        TextSplit::Test => 2,
    }
}
fn majority(counts: &[usize]) -> usize {
    let mut result = 0;
    for index in 1..counts.len() {
        if counts[index] > counts[result] {
            result = index;
        }
    }
    result
}
fn valid_sha(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|ch| ch.is_ascii_digit() || (b'a'..=b'f').contains(&ch))
}
fn valid_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|ch| ch.is_ascii_alphanumeric() || b"_-.:".contains(&ch))
}

/// Validate the manifest's bounded schema and internal provenance consistency.
/// File content hashes must additionally be checked by the consumer with the
/// actual CSV bytes; this pure validator does not open files or read Project.
pub fn validate_manifest(manifest: &TextManifest) -> Result<(), TextError> {
    let invalid = |message: &str| TextError::new("NR-TEXT-005", message);
    if manifest.schema_version != 1
        || manifest.transform_version != TRANSFORM_VERSION
        || manifest.feature_count != FEATURE_COUNT
    {
        return Err(invalid("Unsupported text manifest schema or transform"));
    }
    let config = PrepareConfig {
        seed: manifest.seed,
        validation_percent: manifest.validation_percent,
        test_percent: manifest.test_percent,
    };
    check_config(config).map_err(|_| invalid("Invalid text manifest split percentages"))?;
    if !valid_sha(&manifest.source_project_sha256)
        || [
            &manifest.files.train_sha256,
            &manifest.files.validation_sha256,
            &manifest.files.test_sha256,
        ]
        .into_iter()
        .any(|sha| !valid_sha(sha))
    {
        return Err(invalid("Manifest fingerprints must be lowercase SHA-256"));
    }
    let mut labels = HashSet::new();
    if !(2..=128).contains(&manifest.classes.len())
        || manifest.classes.iter().any(|label| {
            label.trim().is_empty() || label.len() > 128 || !labels.insert(label.as_str())
        })
    {
        return Err(invalid(
            "Manifest needs 2..128 unique nonempty bounded classes",
        ));
    }
    if manifest.rows.len() > annotations::MAX_SAMPLES
        || manifest.exclusions.len() > annotations::MAX_SAMPLES
        || manifest.rows.len() + manifest.exclusions.len() > annotations::MAX_SAMPLES
    {
        return Err(invalid("Manifest sample count exceeds 5000"));
    }
    let mut ids = HashSet::new();
    let mut groups = BTreeMap::<&str, (usize, TextSplit)>::new();
    let mut row_counts = [0_usize; 3];
    let mut per_class = vec![[0_usize; 3]; manifest.classes.len()];
    let mut previous = None;
    for row in &manifest.rows {
        if !valid_id(&row.sample_id)
            || !valid_id(&row.annotation_id)
            || !ids.insert(row.sample_id.as_str())
            || !valid_sha(&row.content_sha256)
            || row.class_index >= manifest.classes.len()
        {
            return Err(invalid(
                "Invalid or duplicate row identity, content fingerprint or class index",
            )
            .at(&row.sample_id, Some(&row.annotation_id)));
        }
        let order = (
            row.split,
            row.content_sha256.as_str(),
            row.sample_id.as_str(),
            row.annotation_id.as_str(),
        );
        if previous.is_some_and(|prior| prior >= order) {
            return Err(invalid(
                "Manifest rows must follow deterministic split/content/sample order",
            ));
        }
        previous = Some(order);
        let index = split_index(row.split);
        row_counts[index] += 1;
        per_class[row.class_index][index] += 1;
        if row.row_index != row_counts[index] {
            return Err(invalid(
                "Row indices must be contiguous and one-based within each split",
            ));
        }
        if let Some((class, split)) =
            groups.insert(row.content_sha256.as_str(), (row.class_index, row.split))
            && (class != row.class_index || split != row.split)
        {
            return Err(
                invalid("Duplicate content must have one class and one split")
                    .at(&row.sample_id, Some(&row.annotation_id)),
            );
        }
    }
    let mut previous_id = None;
    for excluded in &manifest.exclusions {
        if !valid_id(&excluded.sample_id)
            || !ids.insert(excluded.sample_id.as_str())
            || previous_id.is_some_and(|prior| prior >= excluded.sample_id.as_str())
        {
            return Err(invalid(
                "Exclusion IDs must be valid, unique, disjoint from rows and sorted",
            ));
        }
        previous_id = Some(excluded.sample_id.as_str());
    }
    for (class, class_counts) in per_class.iter().enumerate() {
        if class_counts.contains(&0) {
            return Err(invalid(
                "Every represented class needs rows in all three splits",
            ));
        }
        let class_groups: Vec<_> = groups
            .iter()
            .filter(|(_, (index, _))| *index == class)
            .map(|(sha, _)| *sha)
            .collect();
        if class_groups.len() < 3 {
            return Err(invalid(
                "Every represented class needs at least three distinct contents",
            ));
        }
        for (sha, expected) in split_groups(class_groups.into_iter(), config) {
            if groups[sha].1 != expected {
                return Err(invalid(
                    "Content split does not match the declared seed and percentages",
                ));
            }
        }
    }
    let expected_counts = TextCounts {
        total_samples: ids.len(),
        included_rows: manifest.rows.len(),
        excluded_samples: manifest.exclusions.len(),
        distinct_contents: groups.len(),
        train_rows: row_counts[0],
        validation_rows: row_counts[1],
        test_rows: row_counts[2],
    };
    if manifest.counts != expected_counts {
        return Err(invalid(
            "Manifest counts do not match its row and exclusion references",
        ));
    }
    let train_classes: Vec<_> = per_class.iter().map(|counts| counts[0]).collect();
    if manifest.majority_class_index != majority(&train_classes) {
        return Err(invalid(
            "Majority baseline must be computed from training rows only, with class-order tie breaking",
        ));
    }
    bounded_json_hash(manifest)
        .map_err(|_| invalid("Manifest exceeds the 8 MiB serialized output limit"))?;
    Ok(())
}
