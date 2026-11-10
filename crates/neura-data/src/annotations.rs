//! Versioned annotation interchange shared by people, models and local tools.
//! Validation never promotes a model proposal into accepted training data.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

pub const MAX_PROJECT_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_PROFILE_BYTES: usize = 2 * 1024 * 1024;
pub const MAX_SAMPLES: usize = 5000;
pub const MAX_TRACK_KEYFRAMES: usize = 256;
pub const MAX_PROJECT_TRACK_KEYFRAMES: usize = 10_000;
const MAX_MEDIA_BYTES: u64 = 16 * 1024 * 1024 * 1024;
const MAX_ANNOTATION_TIME_MS: u64 = 7 * 24 * 60 * 60 * 1000;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Project {
    pub schema_version: u32,
    pub name: String,
    pub classes: Vec<String>,
    #[serde(
        default,
        deserialize_with = "present_optional",
        skip_serializing_if = "Option::is_none"
    )]
    pub labeling: Option<Labeling>,
    pub samples: Vec<Sample>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Labeling {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub instructions: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub class_settings: Vec<ClassSetting>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub profiles: Vec<ToolProfile>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClassSetting {
    pub label: String,
    #[serde(
        default,
        deserialize_with = "present_optional",
        skip_serializing_if = "Option::is_none"
    )]
    pub color: Option<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolProfile {
    pub kind: SampleKind,
    pub tools: Vec<String>,
    pub default_tool: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LabelingProfile {
    pub schema_version: u32,
    pub name: String,
    pub classes: Vec<String>,
    #[serde(
        default,
        deserialize_with = "present_optional",
        skip_serializing_if = "Option::is_none"
    )]
    pub labeling: Option<Labeling>,
}

// Optional fields may be absent, but an explicitly supplied null is not a
// configuration value. Keep JSON Schema, browser and Rust acceptance aligned.
fn present_optional<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

pub fn validate_configuration(profile: &LabelingProfile) -> Result<(), ValidationError> {
    let error = |message| ValidationError::new("NR-LABEL-001", message);
    if profile.schema_version != 1 || profile.name.trim().is_empty() || profile.name.len() > 256 {
        return Err(error(
            "Configuration requires schema_version 1 and a name of 1..256 UTF-8 bytes",
        ));
    }
    let mut labels = HashSet::new();
    if profile.classes.is_empty()
        || profile.classes.len() > 128
        || profile
            .classes
            .iter()
            .any(|label| label.trim().is_empty() || label.len() > 128 || !labels.insert(label))
    {
        return Err(error(
            "Declare 1..128 unique nonempty classes of at most 128 UTF-8 bytes",
        ));
    }
    if let Some(settings) = &profile.labeling {
        if settings.instructions.len() > 16384
            || settings.class_settings.len() > 128
            || settings.profiles.len() > 4
        {
            return Err(error("Configuration metadata exceeds its limit"));
        }
        let mut seen = HashSet::new();
        for setting in &settings.class_settings {
            if !labels.contains(&setting.label)
                || !seen.insert(&setting.label)
                || setting.description.len() > 2048
                || setting.color.as_ref().is_some_and(|color| {
                    color.len() != 7
                        || !color.starts_with('#')
                        || !color[1..].bytes().all(|byte| byte.is_ascii_hexdigit())
                })
            {
                return Err(error(
                    "Class settings require unique declared labels, #RRGGBB colors and descriptions of at most 2048 UTF-8 bytes",
                ));
            }
        }
        let mut kinds = HashSet::new();
        for profile in &settings.profiles {
            let allowed: &[&str] = match profile.kind {
                SampleKind::Text => &["class", "text_span"],
                SampleKind::Image => &["class", "box"],
                SampleKind::Video => &["class", "segment", "frame_box", "video_track"],
                SampleKind::Audio => &["class", "segment"],
            };
            let mut tools = HashSet::new();
            if !kinds.insert(profile.kind as u8)
                || profile.tools.is_empty()
                || profile.tools.len() > allowed.len()
                || profile
                    .tools
                    .iter()
                    .any(|tool| !allowed.contains(&tool.as_str()) || !tools.insert(tool))
                || !profile.tools.contains(&profile.default_tool)
            {
                return Err(error(
                    "Each modality profile requires unique supported tools and an enabled default tool",
                ));
            }
        }
    }
    Ok(())
}

impl From<&Project> for LabelingProfile {
    fn from(project: &Project) -> Self {
        Self {
            schema_version: project.schema_version,
            name: project.name.clone(),
            classes: project.classes.clone(),
            labeling: project.labeling.clone(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SampleKind {
    Text,
    Image,
    Video,
    Audio,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    pub id: String,
    pub kind: SampleKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset: Option<String>,
    pub sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default)]
    pub annotations: Vec<Annotation>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewStatus {
    Proposed,
    Accepted,
    Rejected,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
    Human,
    Model,
    Rule,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Annotation {
    pub id: String,
    pub label: String,
    pub status: ReviewStatus,
    pub origin: Origin,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub producer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    pub target: Target,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrackKeyframe {
    pub time_ms: u64,
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

/// Geometry evaluated on an explicit track curve, without an assumed frame rate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackBox {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Target {
    Class,
    TextSpan {
        start: usize,
        end: usize,
    },
    Box {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    },
    FrameBox {
        time_ms: u64,
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    },
    Segment {
        start_ms: u64,
        end_ms: u64,
    },
    VideoTrack {
        start_ms: u64,
        end_ms: u64,
        keyframes: Vec<TrackKeyframe>,
    },
}

#[derive(Clone, Debug, Serialize)]
pub struct ValidationError {
    pub code: String,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub annotation_id: Option<String>,
}

impl ValidationError {
    pub fn new(code: &str, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            sample_id: None,
            annotation_id: None,
        }
    }
    fn at(mut self, sample: &Sample, annotation: Option<&Annotation>) -> Self {
        self.sample_id = Some(sample.id.clone());
        self.annotation_id = annotation.map(|value| value.id.clone());
        self
    }
}
impl std::fmt::Display for ValidationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}: {}", self.code, self.message)
    }
}
impl std::error::Error for ValidationError {}

#[derive(Clone, Debug, Serialize)]
pub struct ValidationReport {
    pub samples: usize,
    pub text_samples: usize,
    pub image_samples: usize,
    pub video_samples: usize,
    pub audio_samples: usize,
    pub accepted: usize,
    pub proposed: usize,
    pub rejected: usize,
    pub duplicate_content_groups: Vec<Vec<String>>,
}

pub fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn identifier(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|ch| ch.is_ascii_alphanumeric() || b"_-.:".contains(&ch))
}

fn normalized_box(x: f64, y: f64, width: f64, height: f64) -> bool {
    [x, y, width, height].iter().all(|value| value.is_finite())
        && x >= 0.0
        && y >= 0.0
        && width > 0.0
        && height > 0.0
        && x + width <= 1.0 + 1e-9
        && y + height <= 1.0 + 1e-9
}

fn valid_track(start_ms: u64, end_ms: u64, keyframes: &[TrackKeyframe]) -> bool {
    start_ms < end_ms
        && end_ms <= MAX_ANNOTATION_TIME_MS
        && !keyframes.is_empty()
        && keyframes.len() <= MAX_TRACK_KEYFRAMES
        && keyframes.iter().all(|key| {
            key.time_ms >= start_ms
                && key.time_ms <= end_ms
                && normalized_box(key.x, key.y, key.width, key.height)
        })
        && keyframes
            .windows(2)
            .all(|keys| keys[0].time_ms < keys[1].time_ms)
}

/// Evaluate a validated video track only inside its visible [start_ms, end_ms)
/// period. Adjacent explicit keyframes interpolate linearly; before the first
/// and after the last anchor, geometry holds. An end_ms anchor may influence
/// interpolation but does not make the excluded endpoint visible. Invalid
/// tracks and other target kinds return None; no automatic tracking is implied.
pub fn video_track_box_at(target: &Target, time_ms: u64) -> Option<TrackBox> {
    let Target::VideoTrack {
        start_ms,
        end_ms,
        keyframes,
    } = target
    else {
        return None;
    };
    if !valid_track(*start_ms, *end_ms, keyframes) || time_ms < *start_ms || time_ms >= *end_ms {
        return None;
    }
    let geometry = |key: &TrackKeyframe| TrackBox {
        x: key.x,
        y: key.y,
        width: key.width,
        height: key.height,
    };
    let right = keyframes.partition_point(|key| key.time_ms < time_ms);
    if right == 0 {
        return Some(geometry(&keyframes[0]));
    }
    if right == keyframes.len() {
        return Some(geometry(&keyframes[right - 1]));
    }
    if keyframes[right].time_ms == time_ms {
        return Some(geometry(&keyframes[right]));
    }
    let left = &keyframes[right - 1];
    let right = &keyframes[right];
    let fraction = (time_ms - left.time_ms) as f64 / (right.time_ms - left.time_ms) as f64;
    let lerp = |a: f64, b: f64| a + (b - a) * fraction;
    Some(TrackBox {
        x: lerp(left.x, right.x),
        y: lerp(left.y, right.y),
        width: lerp(left.width, right.width),
        height: lerp(left.height, right.height),
    })
}

pub fn validate(project: &Project) -> Result<ValidationReport, ValidationError> {
    validate_configuration(&LabelingProfile::from(project))?;
    let error = |message: &str| ValidationError::new("NR-LABEL-001", message);
    if project.schema_version != 1 {
        return Err(error("Unsupported annotation schema_version; expected 1"));
    }
    if project.name.trim().is_empty() || project.name.len() > 256 {
        return Err(error("Project name must contain 1..256 UTF-8 bytes"));
    }
    let mut classes = HashSet::new();
    if project.classes.is_empty() || project.classes.len() > 128 {
        return Err(error("Declare 1..128 label classes"));
    }
    for label in &project.classes {
        if label.trim().is_empty() || label.len() > 128 || !classes.insert(label.as_str()) {
            return Err(error(
                "Label classes must be nonempty, unique and at most 128 bytes",
            ));
        }
    }
    if project.samples.is_empty() || project.samples.len() > MAX_SAMPLES {
        return Err(error("A project must contain 1..5000 samples"));
    }
    let mut report = ValidationReport {
        samples: project.samples.len(),
        text_samples: 0,
        image_samples: 0,
        video_samples: 0,
        audio_samples: 0,
        accepted: 0,
        proposed: 0,
        rejected: 0,
        duplicate_content_groups: Vec::new(),
    };
    let mut ids = HashSet::new();
    let mut content: HashMap<&str, Vec<String>> = HashMap::new();
    let mut annotation_count = 0usize;
    let mut track_keyframes = 0usize;
    for sample in &project.samples {
        if !identifier(&sample.id) || !ids.insert(sample.id.as_str()) {
            return Err(error("Sample IDs must be unique ASCII identifiers (letters, digits, _ - . :) up to 128 bytes").at(sample, None));
        }
        if sample.sha256.len() != 64
            || !sample
                .sha256
                .bytes()
                .all(|ch| ch.is_ascii_digit() || (b'a'..=b'f').contains(&ch))
        {
            return Err(
                error("Each sample needs a lowercase SHA-256 source fingerprint").at(sample, None),
            );
        }
        if sample
            .source
            .as_ref()
            .is_some_and(|source| source.len() > 4096)
        {
            return Err(error("Sample provenance exceeds 4096 bytes").at(sample, None));
        }
        match sample.kind {
            SampleKind::Text => {
                report.text_samples += 1;
                let Some(text) = &sample.text else {
                    return Err(error("Text sample requires text").at(sample, None));
                };
                if sample.asset.is_some()
                    || text.len() > 256 * 1024
                    || digest(text.as_bytes()) != sample.sha256
                {
                    return Err(error("Text must be at most 256 KiB, match its fingerprint and have no media asset").at(sample, None));
                }
            }
            SampleKind::Image | SampleKind::Video | SampleKind::Audio => {
                match sample.kind {
                    SampleKind::Image => report.image_samples += 1,
                    SampleKind::Video => report.video_samples += 1,
                    SampleKind::Audio => report.audio_samples += 1,
                    SampleKind::Text => unreachable!(),
                }
                if sample.text.is_some()
                    || sample
                        .asset
                        .as_ref()
                        .is_none_or(|path| path.trim().is_empty() || path.len() > 4096)
                {
                    return Err(
                        error("Media sample requires an asset path and no inline text")
                            .at(sample, None),
                    );
                }
            }
        }
        content
            .entry(&sample.sha256)
            .or_default()
            .push(sample.id.clone());
        let mut annotation_ids = HashSet::new();
        if sample.annotations.len() > 1024 {
            return Err(error("A sample cannot exceed 1024 annotations").at(sample, None));
        }
        annotation_count += sample.annotations.len();
        if annotation_count > 100_000 {
            return Err(error("A project cannot exceed 100000 annotations"));
        }
        for annotation in &sample.annotations {
            let invalid = |message: &str| error(message).at(sample, Some(annotation));
            if !identifier(&annotation.id) || !annotation_ids.insert(&annotation.id) {
                return Err(invalid(
                    "Annotation IDs must be valid and unique within a sample",
                ));
            }
            if !classes.contains(annotation.label.as_str()) {
                return Err(invalid(
                    "Annotation label is not declared in project classes",
                ));
            }
            if annotation
                .confidence
                .is_some_and(|value| !value.is_finite() || !(0.0..=1.0).contains(&value))
            {
                return Err(invalid("Confidence must be finite and between 0 and 1"));
            }
            if annotation
                .producer
                .as_ref()
                .is_some_and(|name| name.trim().is_empty() || name.len() > 256)
            {
                return Err(invalid("Producer must contain 1..256 bytes when present"));
            }
            if annotation.color.as_ref().is_some_and(|color| {
                color.len() != 7
                    || !color.starts_with('#')
                    || !color.as_bytes()[1..].iter().all(u8::is_ascii_hexdigit)
            }) {
                return Err(invalid(
                    "Annotation color must be #RRGGBB with six ASCII hexadecimal digits",
                ));
            }
            match &annotation.target {
                Target::Class => {}
                Target::TextSpan { start, end } => {
                    let Some(text) = &sample.text else {
                        return Err(invalid("Text spans are only valid for text samples"));
                    };
                    if start >= end
                        || *end > text.len()
                        || !text.is_char_boundary(*start)
                        || !text.is_char_boundary(*end)
                    {
                        return Err(invalid(
                            "Text span must select a nonempty UTF-8 byte range on character boundaries",
                        ));
                    }
                }
                Target::Box {
                    x,
                    y,
                    width,
                    height,
                } => {
                    if sample.kind != SampleKind::Image || !normalized_box(*x, *y, *width, *height)
                    {
                        return Err(invalid(
                            "Image box must be a positive normalized rectangle contained in [0,1]",
                        ));
                    }
                }
                Target::FrameBox {
                    time_ms,
                    x,
                    y,
                    width,
                    height,
                } => {
                    if sample.kind != SampleKind::Video
                        || *time_ms > MAX_ANNOTATION_TIME_MS
                        || !normalized_box(*x, *y, *width, *height)
                    {
                        return Err(invalid(
                            "Video frame box requires 0 <= time_ms <= 7 days and a positive normalized rectangle contained in [0,1]",
                        ));
                    }
                }
                Target::Segment { start_ms, end_ms } => {
                    if !matches!(sample.kind, SampleKind::Video | SampleKind::Audio)
                        || start_ms >= end_ms
                        || *end_ms > MAX_ANNOTATION_TIME_MS
                    {
                        return Err(invalid(
                            "Video or audio segment requires 0 <= start_ms < end_ms <= 7 days",
                        ));
                    }
                }
                Target::VideoTrack {
                    start_ms,
                    end_ms,
                    keyframes,
                } => {
                    if sample.kind != SampleKind::Video
                        || !valid_track(*start_ms, *end_ms, keyframes)
                    {
                        return Err(invalid(
                            "Video tracks require video, 0 <= start_ms < end_ms <= 7 days and 1..256 ordered unique keyframes inside [start_ms,end_ms], each with a positive normalized box",
                        ));
                    }
                    track_keyframes += keyframes.len();
                    if track_keyframes > MAX_PROJECT_TRACK_KEYFRAMES {
                        return Err(invalid(
                            "A project cannot exceed 10000 video track keyframes",
                        ));
                    }
                }
            }
            match annotation.status {
                ReviewStatus::Accepted => report.accepted += 1,
                ReviewStatus::Proposed => report.proposed += 1,
                ReviewStatus::Rejected => report.rejected += 1,
            }
        }
    }
    report.duplicate_content_groups = content
        .into_values()
        .filter(|group| group.len() > 1)
        .collect();
    report
        .duplicate_content_groups
        .sort_by(|left, right| left[0].cmp(&right[0]));
    Ok(report)
}

pub fn load(path: &Path) -> Result<(Project, String), ValidationError> {
    let bytes = read_bounded(path, MAX_PROJECT_BYTES)?;
    let project: Project = serde_json::from_slice(&bytes).map_err(|error| {
        ValidationError::new("NR-LABEL-002", format!("Invalid project JSON: {error}"))
    })?;
    validate(&project)?;
    Ok((project, digest(&bytes)))
}

pub fn read_bounded(path: &Path, max: usize) -> Result<Vec<u8>, ValidationError> {
    let mut bytes = Vec::new();
    File::open(path)
        .and_then(|file| file.take(max as u64 + 1).read_to_end(&mut bytes))
        .map_err(|error| {
            ValidationError::new(
                "NR-LABEL-003",
                format!("Cannot read '{}': {error}", path.display()),
            )
        })?;
    if bytes.len() > max {
        return Err(ValidationError::new(
            "NR-LABEL-004",
            format!("'{}' exceeds the {max}-byte limit", path.display()),
        ));
    }
    Ok(bytes)
}

pub fn asset_path(project_path: &Path, sample: &Sample) -> Result<PathBuf, ValidationError> {
    let asset = sample
        .asset
        .as_ref()
        .ok_or_else(|| ValidationError::new("NR-LABEL-005", "Sample has no media asset"))?;
    let manifest = project_path.canonicalize().map_err(|error| {
        ValidationError::new(
            "NR-LABEL-005",
            format!(
                "Cannot resolve project '{}': {error}",
                project_path.display()
            ),
        )
    })?;
    let requested = manifest.parent().unwrap_or(Path::new(".")).join(asset);
    let path = requested.canonicalize().map_err(|error| {
        ValidationError::new(
            "NR-LABEL-005",
            format!("Cannot open media '{}': {error}", requested.display()),
        )
    })?;
    if !path.is_file() {
        return Err(ValidationError::new(
            "NR-LABEL-005",
            "Media asset must be a regular file",
        ));
    }
    Ok(path)
}

pub fn hash_file(path: &Path) -> Result<String, ValidationError> {
    let mut file = File::open(path).map_err(|error| {
        ValidationError::new(
            "NR-LABEL-003",
            format!("Cannot open '{}': {error}", path.display()),
        )
    })?;
    if file
        .metadata()
        .map_err(|error| ValidationError::new("NR-LABEL-003", error.to_string()))?
        .len()
        > MAX_MEDIA_BYTES
    {
        return Err(ValidationError::new(
            "NR-LABEL-004",
            "Media asset exceeds 16 GiB",
        ));
    }
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(|error| ValidationError::new("NR-LABEL-003", error.to_string()))?;
        if count == 0 {
            break;
        }
        total += count as u64;
        if total > MAX_MEDIA_BYTES {
            return Err(ValidationError::new(
                "NR-LABEL-004",
                "Media asset exceeds 16 GiB",
            ));
        }
        hasher.update(&buffer[..count]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

pub fn verify_assets(path: &Path, project: &Project) -> Result<(), ValidationError> {
    validate(project)?;
    let mut hashes = HashMap::new();
    for sample in &project.samples {
        if sample.kind != SampleKind::Text {
            let asset = asset_path(path, sample)?;
            let actual = match hashes.entry(asset.clone()) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(hash_file(&asset)?)
                }
            };
            if *actual != sample.sha256 {
                return Err(ValidationError::new(
                    "NR-LABEL-006",
                    "Media changed since import; reimport it before annotating",
                )
                .at(sample, None));
            }
        }
    }
    Ok(())
}

/// Sources and class definitions remain immutable during an annotation session.
pub fn validate_edit(original: &Project, edited: &Project) -> Result<(), ValidationError> {
    validate(edited)?;
    let mut expected = original.clone();
    if expected.samples.len() == edited.samples.len() {
        for (left, right) in expected.samples.iter_mut().zip(&edited.samples) {
            left.annotations = right.annotations.clone();
        }
    }
    if expected != *edited {
        return Err(ValidationError::new(
            "NR-LABEL-007",
            "An annotation edit may change annotations only; sources, sample order and label classes are immutable",
        ));
    }
    Ok(())
}

/// A configuration transaction can rename classes and change annotations, but
/// cannot replace/reorder source samples or alter their provenance/fingerprints.
pub fn validate_configuration_edit(
    original: &Project,
    edited: &Project,
) -> Result<(), ValidationError> {
    validate(edited)?;
    let mut expected = original.clone();
    expected.name = edited.name.clone();
    expected.classes = edited.classes.clone();
    expected.labeling = edited.labeling.clone();
    validate_edit(&expected, edited)
}

/// Store a complete project through a synced sibling file and rename.
/// Cooperating Neura writers hold a persistent sibling advisory lock through the
/// hash check and rename. The OS releases the lock when its file handle closes.
pub fn save(
    path: &Path,
    project: &Project,
    expected: Option<&str>,
) -> Result<String, ValidationError> {
    validate(project)?;
    let mut bytes = serde_json::to_vec_pretty(project)
        .map_err(|error| ValidationError::new("NR-LABEL-002", error.to_string()))?;
    bytes.push(b'\n');
    if bytes.len() > MAX_PROJECT_BYTES {
        return Err(ValidationError::new(
            "NR-LABEL-004",
            "Project JSON exceeds 8 MiB",
        ));
    }
    let io_error = |error: std::io::Error| {
        ValidationError::new(
            "NR-LABEL-008",
            format!("Cannot save '{}': {error}", path.display()),
        )
    };
    let destination = if expected.is_some() {
        // Editing a manifest through a symlink must update its physical target,
        // just as the annotation server does, and share that target's lock.
        path.canonicalize().map_err(io_error)?
    } else {
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .canonicalize()
            .map_err(io_error)?;
        let name = path.file_name().ok_or_else(|| {
            io_error(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "Project path must name a file",
            ))
        })?;
        parent.join(name)
    };
    let path = destination.as_path();
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let name = path.file_name().ok_or_else(|| {
        io_error(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Project path must name a file",
        ))
    })?;
    let mut lock_name = std::ffi::OsString::from(".");
    lock_name.push(name);
    lock_name.push(".neura.lock");
    let project_lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(parent.join(lock_name))
        .map_err(io_error)?;
    project_lock.try_lock().map_err(|error| match error {
        std::fs::TryLockError::WouldBlock => ValidationError::new(
            "NR-LABEL-009",
            "Another Neura writer is saving this project; retry after refreshing",
        ),
        std::fs::TryLockError::Error(error) => io_error(error),
    })?;
    // Keep the lock file in place. Unlinking it would let a second Linux process
    // open a new inode while another writer still owns a handle to the old one.
    if let Some(expected) = expected {
        let current = read_bounded(path, MAX_PROJECT_BYTES)?;
        if digest(&current) != expected {
            return Err(ValidationError::new(
                "NR-LABEL-009",
                "Project changed on disk; refresh before saving",
            ));
        }
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let temporary = path.with_file_name(format!(
            ".neura-{}-{}.tmp",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
            .map_err(io_error)?;
        let result = (|| {
            file.write_all(&bytes)?;
            file.sync_all()?;
            drop(file);
            fs::rename(&temporary, path)
        })();
        if let Err(error) = result {
            let _ = fs::remove_file(&temporary);
            return Err(io_error(error));
        }
    } else {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(io_error)?;
        file.write_all(&bytes)
            .and_then(|()| file.sync_all())
            .map_err(io_error)?;
    }
    Ok(digest(&bytes))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Proposal {
    pub sample_id: String,
    pub source_sha256: String,
    pub annotation: Annotation,
}

/// Import proposals transactionally in memory; confirmed decisions are never overwritten.
pub fn merge_proposals(
    project: &Project,
    json_lines: &str,
) -> Result<(Project, usize), ValidationError> {
    if json_lines.len() > MAX_PROJECT_BYTES {
        return Err(ValidationError::new(
            "NR-LABEL-004",
            "Proposals exceed 8 MiB",
        ));
    }
    let mut edited = project.clone();
    let indices: HashMap<_, _> = edited
        .samples
        .iter()
        .enumerate()
        .map(|(index, sample)| (sample.id.clone(), index))
        .collect();
    let mut added = 0;
    for (index, line) in json_lines.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let proposal: Proposal = serde_json::from_str(line).map_err(|error| {
            ValidationError::new(
                "NR-LABEL-010",
                format!("Proposal line {}: {error}", index + 1),
            )
        })?;
        let Some(&sample_index) = indices.get(&proposal.sample_id) else {
            return Err(ValidationError::new(
                "NR-LABEL-010",
                format!("Unknown proposal sample {}", proposal.sample_id),
            ));
        };
        let sample = &mut edited.samples[sample_index];
        if proposal.source_sha256 != sample.sha256 {
            return Err(ValidationError::new(
                "NR-LABEL-006",
                "Proposal source fingerprint is stale",
            )
            .at(sample, None));
        }
        if proposal.annotation.status != ReviewStatus::Proposed
            || proposal.annotation.origin == Origin::Human
        {
            return Err(ValidationError::new(
                "NR-LABEL-010",
                "Imported predictions must be model/rule proposals; review them before acceptance",
            )
            .at(sample, Some(&proposal.annotation)));
        }
        if let Some(existing) = sample
            .annotations
            .iter()
            .find(|value| value.id == proposal.annotation.id)
        {
            if *existing == proposal.annotation {
                continue;
            }
            return Err(ValidationError::new(
                "NR-LABEL-010",
                "Proposal ID already exists; confirmed decisions cannot be overwritten",
            )
            .at(sample, Some(existing)));
        }
        sample.annotations.push(proposal.annotation);
        added += 1;
    }
    validate_edit(project, &edited)?;
    Ok((edited, added))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn configuration_rejects_null_fields_and_incompatible_tools() {
        let valid = serde_json::json!({"schema_version":1,"name":"Profile","classes":["a"],"labeling":{"class_settings":[{"label":"a","color":"#Ab12EF"}]}});
        let profile: LabelingProfile = serde_json::from_value(valid.clone()).unwrap();
        validate_configuration(&profile).unwrap();
        for malformed in [
            serde_json::json!({"class_settings":null}),
            serde_json::json!({"profiles":null}),
            serde_json::json!({"class_settings":[{"label":"a","color":null}]}),
        ] {
            let mut input = valid.clone();
            input["labeling"] = malformed;
            assert!(serde_json::from_value::<LabelingProfile>(input).is_err());
        }
        for tools in [
            serde_json::json!(["box"]),
            serde_json::json!(["class", "class"]),
            serde_json::json!([]),
        ] {
            let mut input = valid.clone();
            input["labeling"] = serde_json::json!({"profiles":[{"kind":"audio","tools":tools,"default_tool":"class"}]});
            assert!(validate_configuration(&serde_json::from_value(input).unwrap()).is_err());
        }
    }

    #[test]
    fn configuration_transaction_keeps_sources_immutable_and_preserves_annotation_metadata() {
        let mut original = project();
        original.samples[0]
            .annotations
            .push(annotation(Target::Class));
        let mut edited = original.clone();
        edited.classes[0] = "renamed".into();
        edited.samples[0].annotations[0].label = "renamed".into();
        validate_configuration_edit(&original, &edited).unwrap();
        assert!(validate_edit(&original, &edited).is_err());
        let mut changed_source = edited.clone();
        changed_source.samples[0].source = Some("changed".into());
        assert!(validate_configuration_edit(&original, &changed_source).is_err());
        let before = original.samples[0].annotations[0].clone();
        edited.samples[0].annotations[0].label = before.label.clone();
        assert_eq!(edited.samples[0].annotations[0], before);
    }

    fn project() -> Project {
        Project {
            schema_version: 1,
            name: "Review".into(),
            classes: vec!["good".into(), "bad".into()],
            labeling: None,
            samples: vec![Sample {
                id: "row-1".into(),
                kind: SampleKind::Text,
                text: Some("Привет 🧠".into()),
                asset: None,
                sha256: digest("Привет 🧠".as_bytes()),
                source: None,
                annotations: Vec::new(),
            }],
        }
    }
    fn annotation(target: Target) -> Annotation {
        Annotation {
            id: "prediction-1".into(),
            label: "good".into(),
            status: ReviewStatus::Proposed,
            origin: Origin::Model,
            confidence: Some(0.6),
            producer: Some("test@1".into()),
            color: None,
            target,
        }
    }

    fn sample_of_kind(kind: SampleKind) -> Sample {
        let mut sample = project().samples.remove(0);
        sample.kind = kind;
        if kind != SampleKind::Text {
            sample.text = None;
            sample.asset = Some("media.bin".into());
            sample.sha256 = digest(b"referenced media bytes");
        }
        sample
    }

    fn frame_box(time_ms: u64) -> Target {
        Target::FrameBox {
            time_ms,
            x: 0.1,
            y: 0.2,
            width: 0.3,
            height: 0.4,
        }
    }

    fn keyframe(time_ms: u64, x: f64) -> TrackKeyframe {
        TrackKeyframe {
            time_ms,
            x,
            y: 0.2,
            width: 0.1,
            height: 0.3,
        }
    }

    fn video_track() -> Target {
        Target::VideoTrack {
            start_ms: 100,
            end_ms: 900,
            keyframes: vec![keyframe(200, 0.1), keyframe(600, 0.5), keyframe(900, 0.8)],
        }
    }

    #[test]
    fn video_tracks_are_video_only_with_ordered_anchors_in_inclusive_period() {
        let mut p = project();
        p.samples[0].annotations.push(annotation(video_track()));
        for kind in [
            SampleKind::Text,
            SampleKind::Image,
            SampleKind::Audio,
            SampleKind::Video,
        ] {
            let mut sample = sample_of_kind(kind);
            sample.annotations = p.samples[0].annotations.clone();
            p.samples = vec![sample];
            assert_eq!(validate(&p).is_ok(), kind == SampleKind::Video);
        }
        for target in [
            Target::VideoTrack {
                start_ms: 100,
                end_ms: 100,
                keyframes: vec![keyframe(100, 0.1)],
            },
            Target::VideoTrack {
                start_ms: 200,
                end_ms: 100,
                keyframes: vec![keyframe(100, 0.1)],
            },
            Target::VideoTrack {
                start_ms: 0,
                end_ms: MAX_ANNOTATION_TIME_MS + 1,
                keyframes: vec![keyframe(0, 0.1)],
            },
            Target::VideoTrack {
                start_ms: 100,
                end_ms: 900,
                keyframes: vec![],
            },
            Target::VideoTrack {
                start_ms: 100,
                end_ms: 900,
                keyframes: vec![keyframe(99, 0.1)],
            },
            Target::VideoTrack {
                start_ms: 100,
                end_ms: 900,
                keyframes: vec![keyframe(901, 0.1)],
            },
            Target::VideoTrack {
                start_ms: 100,
                end_ms: 900,
                keyframes: vec![keyframe(400, 0.1), keyframe(200, 0.5)],
            },
            Target::VideoTrack {
                start_ms: 100,
                end_ms: 900,
                keyframes: vec![keyframe(200, 0.1), keyframe(200, 0.5)],
            },
        ] {
            p.samples[0].annotations[0].target = target;
            let error = validate(&p).unwrap_err();
            assert_eq!(error.code, "NR-LABEL-001");
            assert_eq!(error.annotation_id.as_deref(), Some("prediction-1"));
            assert!(video_track_box_at(&p.samples[0].annotations[0].target, 200).is_none());
        }
        p.samples[0].annotations[0].target = Target::VideoTrack {
            start_ms: 0,
            end_ms: MAX_ANNOTATION_TIME_MS,
            keyframes: vec![keyframe(MAX_ANNOTATION_TIME_MS, 0.1)],
        };
        validate(&p).unwrap();
        for time in [
            serde_json::json!(-1),
            serde_json::json!(1.5),
            serde_json::json!("100"),
        ] {
            let mut value = serde_json::to_value(video_track()).unwrap();
            value["keyframes"][0]["time_ms"] = time;
            assert!(serde_json::from_value::<Target>(value).is_err());
        }
        let mut extra = serde_json::to_value(video_track()).unwrap();
        extra["keyframes"][0]["frame_index"] = serde_json::json!(12);
        assert!(serde_json::from_value::<Target>(extra).is_err());
    }

    #[test]
    fn video_track_geometry_is_finite_positive_and_contained_with_existing_tolerance() {
        let mut p = project();
        p.samples = vec![sample_of_kind(SampleKind::Video)];
        p.samples[0].annotations.push(annotation(video_track()));
        for (x, y, width, height) in [
            (-0.1, 0.0, 0.1, 0.2),
            (0.0, -0.1, 0.1, 0.2),
            (0.0, 0.0, 0.0, 0.2),
            (0.0, 0.0, 0.1, 0.0),
            (0.9, 0.0, 0.2, 0.2),
            (0.0, 0.9, 0.1, 0.2),
            (f64::NAN, 0.0, 0.1, 0.2),
            (0.0, 0.0, f64::INFINITY, 0.2),
        ] {
            p.samples[0].annotations[0].target = Target::VideoTrack {
                start_ms: 0,
                end_ms: 1000,
                keyframes: vec![TrackKeyframe {
                    time_ms: 500,
                    x,
                    y,
                    width,
                    height,
                }],
            };
            assert!(validate(&p).is_err());
        }
        p.samples[0].annotations[0].target = Target::VideoTrack {
            start_ms: 0,
            end_ms: 1000,
            keyframes: vec![TrackKeyframe {
                time_ms: 1000,
                x: 0.0,
                y: 0.0,
                width: 1.0000000005,
                height: 1.0,
            }],
        };
        validate(&p).unwrap();
    }

    #[test]
    fn video_track_curve_holds_and_interpolates_without_assumed_frame_rate() {
        let target = video_track();
        assert!(video_track_box_at(&target, 99).is_none());
        assert!(video_track_box_at(&target, 900).is_none());
        assert_eq!(
            video_track_box_at(&target, 100),
            video_track_box_at(&target, 200)
        );
        let middle = video_track_box_at(&target, 400).unwrap();
        assert!((middle.x - 0.3).abs() < 1e-12);
        assert_eq!(middle.y, 0.2);
        assert_eq!(middle.width, 0.1);
        assert_eq!(middle.height, 0.3);
        assert!((video_track_box_at(&target, 800).unwrap().x - 0.7).abs() < 1e-12);
        let moving = Target::VideoTrack {
            start_ms: 100,
            end_ms: 900,
            keyframes: vec![
                keyframe(200, 0.1),
                TrackKeyframe {
                    time_ms: 600,
                    x: 0.5,
                    y: 0.4,
                    width: 0.2,
                    height: 0.1,
                },
            ],
        };
        let middle = video_track_box_at(&moving, 400).unwrap();
        for (actual, expected) in [
            (middle.x, 0.3),
            (middle.y, 0.3),
            (middle.width, 0.15),
            (middle.height, 0.2),
        ] {
            assert!((actual - expected).abs() < 1e-12);
        }
        let held = Target::VideoTrack {
            start_ms: 100,
            end_ms: 900,
            keyframes: vec![keyframe(200, 0.1), keyframe(600, 0.5)],
        };
        assert_eq!(video_track_box_at(&held, 899).unwrap().x, 0.5);
        let tiny = f64::from_bits(1);
        let exact = Target::VideoTrack {
            start_ms: 0,
            end_ms: 1000,
            keyframes: vec![
                TrackKeyframe {
                    width: 0.5,
                    ..keyframe(0, 0.1)
                },
                TrackKeyframe {
                    width: tiny,
                    ..keyframe(500, 0.2)
                },
            ],
        };
        assert_eq!(video_track_box_at(&exact, 500).unwrap().width, tiny);
        assert!(
            video_track_box_at(
                &Target::Segment {
                    start_ms: 0,
                    end_ms: 1000
                },
                500
            )
            .is_none()
        );
    }

    #[test]
    fn video_track_keyframe_budgets_apply_per_track_and_across_all_statuses() {
        let anchors = |count: usize| (0..count).map(|time| keyframe(time as u64, 0.1)).collect();
        let mut p = project();
        p.samples = vec![sample_of_kind(SampleKind::Video)];
        p.samples[0]
            .annotations
            .push(annotation(Target::VideoTrack {
                start_ms: 0,
                end_ms: 1000,
                keyframes: anchors(256),
            }));
        validate(&p).unwrap();
        p.samples[0].annotations[0].target = Target::VideoTrack {
            start_ms: 0,
            end_ms: 1000,
            keyframes: anchors(257),
        };
        assert!(validate(&p).is_err());
        p.samples[0].annotations.clear();
        for index in 0..39 {
            let mut ann = annotation(Target::VideoTrack {
                start_ms: 0,
                end_ms: 1000,
                keyframes: anchors(256),
            });
            ann.id = format!("track-{index}");
            ann.status = ReviewStatus::Rejected;
            p.samples[0].annotations.push(ann);
        }
        let mut final_track = annotation(Target::VideoTrack {
            start_ms: 0,
            end_ms: 1000,
            keyframes: anchors(16),
        });
        final_track.id = "last-track".into();
        let mut second_sample = sample_of_kind(SampleKind::Video);
        second_sample.id = "video-2".into();
        second_sample.annotations.push(final_track);
        p.samples.push(second_sample);
        validate(&p).unwrap();
        if let Target::VideoTrack { keyframes, .. } = &mut p.samples[1].annotations[0].target {
            keyframes.push(keyframe(16, 0.1));
        }
        let error = validate(&p).unwrap_err();
        assert!(error.message.contains("10000"));
        assert_eq!(error.annotation_id.as_deref(), Some("last-track"));
    }

    #[test]
    fn video_track_proposals_review_roundtrip_and_export_keep_complete_target_and_color() {
        let mut p = project();
        p.samples = vec![sample_of_kind(SampleKind::Video)];
        let mut prediction = annotation(video_track());
        prediction.color = Some("#aB09eF".into());
        let proposal = serde_json::json!({"sample_id":p.samples[0].id,"source_sha256":p.samples[0].sha256,"annotation":prediction});
        let (mut edited, added) = merge_proposals(&p, &proposal.to_string()).unwrap();
        assert_eq!(added, 1);
        assert_eq!(validate(&edited).unwrap().accepted, 0);
        assert_eq!(edited.samples[0].annotations[0], prediction);
        assert_eq!(
            merge_proposals(&edited, &proposal.to_string()).unwrap().1,
            0
        );
        let serialized = serde_json::to_value(&edited).unwrap();
        assert_eq!(serialized["schema_version"], 1);
        assert_eq!(
            serialized["samples"][0]["annotations"][0]["target"]["kind"],
            "video_track"
        );
        assert_eq!(
            serde_json::from_value::<Project>(serialized).unwrap(),
            edited
        );
        edited.samples[0].annotations[0].status = ReviewStatus::Accepted;
        validate_edit(&p, &edited).unwrap();
        let mut exported = serde_json::to_value(&edited.samples[0]).unwrap();
        exported["schema_version"] = serde_json::json!(1);
        assert_eq!(
            exported["annotations"][0]["target"],
            proposal["annotation"]["target"]
        );
        assert_eq!(
            exported["annotations"][0]["target"]["keyframes"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
        assert_eq!(exported["annotations"][0]["color"], "#aB09eF");
        assert_eq!(exported["annotations"][0]["origin"], "model");
        assert_eq!(exported["annotations"][0]["producer"], "test@1");
        assert_eq!(exported["annotations"][0]["confidence"], 0.6);
        assert_eq!(exported["annotations"][0]["status"], "accepted");
        let mut overwrite = proposal.clone();
        overwrite["annotation"]["target"]["keyframes"][0]["x"] = serde_json::json!(0.2);
        assert!(merge_proposals(&edited, &overwrite.to_string()).is_err());
        assert_eq!(edited.samples[0].annotations[0].target, prediction.target);
    }

    #[test]
    fn optional_annotation_color_preserves_legacy_json_and_exact_hex_case() {
        let mut p = project();
        p.samples[0].annotations.push(annotation(Target::Class));
        let legacy = serde_json::to_value(&p).unwrap();
        assert!(
            legacy["samples"][0]["annotations"][0]
                .get("color")
                .is_none()
        );
        let restored: Project = serde_json::from_value(legacy.clone()).unwrap();
        assert_eq!(restored.samples[0].annotations[0].color, None);
        assert_eq!(serde_json::to_value(restored).unwrap(), legacy);
        for color in ["#000000", "#ffffff", "#ABCDEF", "#aB09eF"] {
            p.samples[0].annotations[0].color = Some(color.into());
            validate(&p).unwrap();
            let json = serde_json::to_value(&p).unwrap();
            assert_eq!(json["samples"][0]["annotations"][0]["color"], color);
            assert_eq!(serde_json::from_value::<Project>(json).unwrap(), p);
        }
        let mut invalid_type = serde_json::to_value(&p).unwrap();
        invalid_type["samples"][0]["annotations"][0]["color"] =
            serde_json::json!({"background":"red"});
        assert!(serde_json::from_value::<Project>(invalid_type).is_err());
    }

    #[test]
    fn annotation_color_rejects_noncanonical_css_and_unicode_with_annotation_context() {
        let mut p = project();
        p.samples[0].annotations.push(annotation(Target::Class));
        for color in [
            "",
            "red",
            "#abc",
            "#abcd",
            "#abcdef00",
            "abcdef",
            "#12345g",
            " #123456",
            "#123456 ",
            "#12345\n",
            "#１２３４５６",
            "#12é45",
            "rgb(0,0,0)",
            "var(--color)",
            "#123456;display:none",
            "url(javascript:alert(1))",
        ] {
            p.samples[0].annotations[0].color = Some(color.into());
            let error = validate(&p).unwrap_err();
            assert_eq!(error.code, "NR-LABEL-001", "{color:?}");
            assert_eq!(error.sample_id.as_deref(), Some("row-1"));
            assert_eq!(error.annotation_id.as_deref(), Some("prediction-1"));
        }
    }

    #[test]
    fn proposal_color_survives_review_and_export_without_changing_provenance() {
        let p = project();
        let mut prediction = annotation(Target::Class);
        prediction.color = Some("#aB09eF".into());
        let proposal = serde_json::json!({"sample_id":p.samples[0].id,"source_sha256":p.samples[0].sha256,"annotation":prediction});
        let (mut edited, count) = merge_proposals(&p, &proposal.to_string()).unwrap();
        assert_eq!(count, 1);
        assert_eq!(edited.samples[0].annotations[0], prediction);
        assert_eq!(
            merge_proposals(&edited, &proposal.to_string()).unwrap().1,
            0
        );
        edited.samples[0].annotations[0].status = ReviewStatus::Accepted;
        validate_edit(&p, &edited).unwrap();
        let reviewed = &edited.samples[0].annotations[0];
        assert_eq!(reviewed.color.as_deref(), Some("#aB09eF"));
        assert_eq!(reviewed.origin, Origin::Model);
        assert_eq!(reviewed.confidence, Some(0.6));
        assert_eq!(reviewed.producer.as_deref(), Some("test@1"));
        let mut export = serde_json::to_value(&edited.samples[0]).unwrap();
        export["schema_version"] = serde_json::json!(1);
        assert_eq!(export["annotations"][0]["color"], "#aB09eF");
        assert_eq!(export["annotations"][0]["status"], "accepted");
        assert_eq!(export["annotations"][0]["origin"], "model");
        let mut conflicting = proposal.clone();
        conflicting["annotation"]["color"] = serde_json::json!("#123456");
        assert!(merge_proposals(&edited, &conflicting.to_string()).is_err());
        assert_eq!(
            edited.samples[0].annotations[0].color.as_deref(),
            Some("#aB09eF")
        );
        let mut invalid = proposal;
        invalid["annotation"]["color"] = serde_json::json!("#123456;display:none");
        assert!(merge_proposals(&p, &invalid.to_string()).is_err());
        assert!(p.samples[0].annotations.is_empty());
    }

    #[test]
    fn target_modalities_include_audio_segments_and_video_frame_boxes_in_version_one() {
        let cases = [
            (
                Target::Class,
                vec![
                    SampleKind::Text,
                    SampleKind::Image,
                    SampleKind::Video,
                    SampleKind::Audio,
                ],
            ),
            (
                Target::TextSpan { start: 0, end: 2 },
                vec![SampleKind::Text],
            ),
            (
                Target::Box {
                    x: 0.1,
                    y: 0.2,
                    width: 0.3,
                    height: 0.4,
                },
                vec![SampleKind::Image],
            ),
            (frame_box(1234), vec![SampleKind::Video]),
            (
                Target::Segment {
                    start_ms: 100,
                    end_ms: 200,
                },
                vec![SampleKind::Video, SampleKind::Audio],
            ),
        ];
        for (target, allowed) in cases {
            for kind in [
                SampleKind::Text,
                SampleKind::Image,
                SampleKind::Video,
                SampleKind::Audio,
            ] {
                let mut p = project();
                p.samples = vec![sample_of_kind(kind)];
                p.samples[0].annotations.push(annotation(target.clone()));
                assert_eq!(
                    validate(&p).is_ok(),
                    allowed.contains(&kind),
                    "{kind:?}: {target:?}"
                );
            }
        }
        let mut p = project();
        for (id, kind) in [("video", SampleKind::Video), ("audio", SampleKind::Audio)] {
            let mut sample = sample_of_kind(kind);
            sample.id = id.into();
            p.samples.push(sample);
        }
        let report = validate(&p).unwrap();
        assert_eq!(
            (
                report.samples,
                report.text_samples,
                report.image_samples,
                report.video_samples,
                report.audio_samples
            ),
            (3, 1, 0, 1, 1)
        );
        assert_eq!(serde_json::to_value(report).unwrap()["audio_samples"], 1);
        assert_eq!(p.schema_version, 1);
    }

    #[test]
    fn frame_box_geometry_and_temporal_ranges_are_strict_and_keep_existing_tolerance() {
        let mut p = project();
        p.samples = vec![sample_of_kind(SampleKind::Video)];
        p.samples[0].annotations.push(annotation(frame_box(0)));
        for time in [0, MAX_ANNOTATION_TIME_MS] {
            p.samples[0].annotations[0].target = frame_box(time);
            validate(&p).unwrap();
        }
        p.samples[0].annotations[0].target = frame_box(MAX_ANNOTATION_TIME_MS + 1);
        assert!(validate(&p).is_err());
        for (x, y, width, height) in [
            (-0.1, 0.0, 0.5, 0.5),
            (0.0, 0.0, 0.0, 0.5),
            (0.0, 0.9, 0.5, 0.2),
            (f64::NAN, 0.0, 0.5, 0.5),
            (0.0, 0.0, f64::INFINITY, 0.5),
            (0.0, 0.0, 1.000000002, 1.0),
        ] {
            p.samples[0].annotations[0].target = Target::FrameBox {
                time_ms: 10,
                x,
                y,
                width,
                height,
            };
            assert!(validate(&p).is_err());
        }
        p.samples[0].annotations[0].target = Target::FrameBox {
            time_ms: 10,
            x: 0.0,
            y: 0.0,
            width: 1.0000000005,
            height: 1.0,
        };
        validate(&p).unwrap();
        for kind in [SampleKind::Video, SampleKind::Audio] {
            p.samples[0] = sample_of_kind(kind);
            for (start_ms, end_ms, valid) in [
                (0, 1, true),
                (0, MAX_ANNOTATION_TIME_MS, true),
                (MAX_ANNOTATION_TIME_MS - 1, MAX_ANNOTATION_TIME_MS, true),
                (0, 0, false),
                (20, 10, false),
                (0, MAX_ANNOTATION_TIME_MS + 1, false),
            ] {
                p.samples[0].annotations = vec![annotation(Target::Segment { start_ms, end_ms })];
                assert_eq!(validate(&p).is_ok(), valid);
            }
        }
        for time in [
            serde_json::json!(-1),
            serde_json::json!(1.5),
            serde_json::json!("1"),
        ] {
            assert!(serde_json::from_value::<Target>(serde_json::json!({"kind":"frame_box", "time_ms":time, "x":0, "y":0, "width":1, "height":1})).is_err());
        }
        assert!(serde_json::from_value::<Target>(serde_json::json!({"kind":"frame_box", "time_ms":0, "x":0, "y":0, "width":1, "height":1, "frame_index":0})).is_err());
    }

    #[test]
    fn media_proposals_roundtrip_without_promotion_or_embedded_media_and_reject_stale_hashes() {
        let mut p = project();
        p.samples = vec![
            sample_of_kind(SampleKind::Video),
            sample_of_kind(SampleKind::Audio),
        ];
        p.samples[0].id = "video-1".into();
        p.samples[1].id = "audio-1".into();
        let proposal = |sample: &Sample, target: Target| serde_json::json!({"sample_id":sample.id, "source_sha256":sample.sha256, "annotation":annotation(target)});
        let video = proposal(&p.samples[0], frame_box(1234));
        let audio = proposal(
            &p.samples[1],
            Target::Segment {
                start_ms: 250,
                end_ms: 900,
            },
        );
        let lines = format!("{video}\n{audio}\n");
        let (mut edited, count) = merge_proposals(&p, &lines).unwrap();
        assert_eq!(count, 2);
        assert_eq!(validate(&edited).unwrap().accepted, 0);
        assert_eq!(validate(&edited).unwrap().proposed, 2);
        assert_eq!(merge_proposals(&edited, &lines).unwrap().1, 0);
        let json = serde_json::to_value(&edited).unwrap();
        assert_eq!(json["schema_version"], 1);
        assert_eq!(
            json["samples"][0]["annotations"][0]["target"],
            serde_json::json!({"kind":"frame_box","time_ms":1234,"x":0.1,"y":0.2,"width":0.3,"height":0.4})
        );
        assert_eq!(json["samples"][1]["kind"], "audio");
        for sample in json["samples"].as_array().unwrap() {
            assert!(sample["asset"].is_string());
            assert!(sample.get("text").is_none());
            assert!(sample.get("data").is_none());
            assert!(sample.get("base64").is_none());
        }
        assert_eq!(serde_json::from_value::<Project>(json).unwrap(), edited);
        edited.samples[0].annotations[0].status = ReviewStatus::Accepted;
        assert!(merge_proposals(&edited, &video.to_string()).is_err());
        let mut stale = audio;
        stale["source_sha256"] = serde_json::json!(digest(b"changed audio"));
        assert_eq!(
            merge_proposals(&p, &stale.to_string()).unwrap_err().code,
            "NR-LABEL-006"
        );
        // Export rows reuse Sample's canonical serialized shape, including the reviewed target.
        let mut row = serde_json::to_value(&edited.samples[0]).unwrap();
        row["schema_version"] = serde_json::json!(1);
        assert_eq!(row["annotations"][0]["status"], "accepted");
        assert_eq!(row["annotations"][0]["target"]["kind"], "frame_box");
    }
    #[test]
    fn text_spans_use_utf8_bytes_and_reject_split_codepoints_and_stale_sources() {
        let mut p = project();
        p.samples[0]
            .annotations
            .push(annotation(Target::TextSpan { start: 13, end: 17 }));
        assert_eq!(validate(&p).unwrap().proposed, 1);
        p.samples[0].annotations[0].target = Target::TextSpan { start: 14, end: 17 };
        assert!(validate(&p).is_err());
        p.samples[0].annotations.clear();
        p.samples[0].text = Some("changed".into());
        assert!(validate(&p).is_err());
    }
    #[test]
    fn proposals_remain_unaccepted_and_conflicting_ids_are_transactional() {
        let original = project();
        let proposal = serde_json::json!({"sample_id":"row-1","source_sha256":original.samples[0].sha256,"annotation":annotation(Target::Class)}).to_string();
        let (mut edited, count) = merge_proposals(&original, &proposal).unwrap();
        assert_eq!(count, 1);
        assert_eq!(validate(&edited).unwrap().accepted, 0);
        assert_eq!(merge_proposals(&edited, &proposal).unwrap().1, 0);
        edited.samples[0].annotations[0].status = ReviewStatus::Accepted;
        assert!(merge_proposals(&edited, &proposal).is_err());
        assert_eq!(
            edited.samples[0].annotations[0].status,
            ReviewStatus::Accepted
        );
        assert!(original.samples[0].annotations.is_empty());
    }
    #[test]
    fn modality_coordinates_labels_duplicates_and_immutable_sources_are_checked() {
        let mut p = project();
        let mut image = p.samples[0].clone();
        image.id = "image-1".into();
        image.kind = SampleKind::Image;
        image.text = None;
        image.asset = Some("photo.png".into());
        image.annotations = vec![annotation(Target::Box {
            x: 0.9,
            y: 0.1,
            width: 0.2,
            height: 0.2,
        })];
        p.samples.push(image);
        assert!(validate(&p).is_err());
        p.samples[1].annotations[0].target = Target::Box {
            x: 0.1,
            y: 0.1,
            width: 0.2,
            height: 0.2,
        };
        assert_eq!(validate(&p).unwrap().duplicate_content_groups.len(), 1);
        let mut changed = p.clone();
        changed.samples[0].source = Some("new".into());
        assert!(validate_edit(&p, &changed).is_err());
        changed = p.clone();
        changed.samples[1].annotations[0].label = "unknown".into();
        assert!(validate(&changed).is_err());
        changed = p;
        changed.samples[1].annotations[0].confidence = Some(f64::NAN);
        assert!(validate(&changed).is_err());
    }
    #[test]
    fn save_refuses_existing_files_and_stale_edits_and_preserves_last_complete_project() {
        let directory = std::env::temp_dir().join(format!(
            "neura-label-save-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&directory).unwrap();
        let path = directory.join("project.json");
        let p = project();
        let first = save(&path, &p, None).unwrap();
        assert!(save(&path, &p, None).is_err());
        let mut edited = p.clone();
        edited.samples[0]
            .annotations
            .push(annotation(Target::Class));
        let second = save(&path, &edited, Some(&first)).unwrap();
        assert_ne!(first, second);
        assert!(save(&path, &p, Some(&first)).is_err());
        assert_eq!(load(&path).unwrap().0, edited);
        fs::remove_file(&path).unwrap();
        fs::remove_file(directory.join(".project.json.neura.lock")).unwrap();
        fs::remove_dir(directory).unwrap();
    }

    #[test]
    fn occupied_project_lock_refuses_writes_and_reopens_after_handle_drop() {
        let directory = std::env::temp_dir().join(format!(
            "neura-label-lock-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&directory).unwrap();
        let path = directory.join("project.json");
        let p = project();
        let original_hash = save(&path, &p, None).unwrap();
        let original_bytes = fs::read(&path).unwrap();
        let lock_path = directory.join(".project.json.neura.lock");
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&lock_path)
            .unwrap();
        lock.try_lock().unwrap();
        let mut edited = p.clone();
        edited.samples[0]
            .annotations
            .push(annotation(Target::Class));
        // A normalized alias must use the same lock as the canonical server path.
        let alias = directory.join(".").join("project.json");
        assert_eq!(
            save(&alias, &edited, Some(&original_hash))
                .unwrap_err()
                .code,
            "NR-LABEL-009"
        );
        assert_eq!(fs::read(&path).unwrap(), original_bytes);
        drop(lock);
        assert!(lock_path.is_file());
        assert_eq!(fs::metadata(&lock_path).unwrap().len(), 0);
        let new_hash = save(&alias, &edited, Some(&original_hash)).unwrap();
        assert_ne!(new_hash, original_hash);
        assert_eq!(load(&path).unwrap().0, edited);
        // Reopening the persistent file needs no PID check, stale-file removal or wait.
        let reopened = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&lock_path)
            .unwrap();
        reopened.try_lock().unwrap();
        drop(reopened);
        fs::remove_file(&path).unwrap();
        fs::remove_file(&lock_path).unwrap();
        fs::remove_dir(&directory).unwrap();
    }

    #[test]
    fn concurrent_neura_writers_cannot_both_commit_the_same_project_hash() {
        let directory = std::env::temp_dir().join(format!(
            "neura-label-concurrent-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&directory).unwrap();
        let path = directory.join("project.json");
        let p = project();
        let hash = save(&path, &p, None).unwrap();
        let mut proposed = p.clone();
        proposed.samples[0]
            .annotations
            .push(annotation(Target::Class));
        let mut accepted = proposed.clone();
        accepted.samples[0].annotations[0].status = ReviewStatus::Accepted;
        let barrier = std::sync::Barrier::new(3);
        let results = std::thread::scope(|scope| {
            let left = scope.spawn(|| {
                barrier.wait();
                save(&path, &proposed, Some(&hash))
            });
            let right = scope.spawn(|| {
                barrier.wait();
                save(&path, &accepted, Some(&hash))
            });
            barrier.wait();
            [left.join().unwrap(), right.join().unwrap()]
        });
        assert_eq!(results.iter().filter(|result| result.is_ok()).count(), 1);
        assert_eq!(
            results
                .iter()
                .find_map(|result| result.as_ref().err())
                .unwrap()
                .code,
            "NR-LABEL-009"
        );
        let stored = load(&path).unwrap().0;
        assert!(stored == proposed || stored == accepted);
        fs::remove_file(&path).unwrap();
        fs::remove_file(directory.join(".project.json.neura.lock")).unwrap();
        fs::remove_dir(&directory).unwrap();
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn symlink_manifest_edits_share_target_lock_keep_link_and_use_physical_assets() {
        let directory = std::env::temp_dir().join(format!(
            "neura-label-symlink-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&directory).unwrap();
        let physical = directory.join("physical");
        let aliases = directory.join("aliases");
        fs::create_dir(&physical).unwrap();
        fs::create_dir(&aliases).unwrap();
        let path = physical.join("project.json");
        let alias = aliases.join("review.json");
        let asset = physical.join("image.png");
        fs::write(&asset, b"source image bytes").unwrap();
        let mut p = project();
        p.samples.push(Sample {
            id: "image-1".into(),
            kind: SampleKind::Image,
            text: None,
            asset: Some("image.png".into()),
            sha256: digest(b"source image bytes"),
            source: None,
            annotations: Vec::new(),
        });
        let original_hash = save(&path, &p, None).unwrap();
        let canonical = path.canonicalize().unwrap();
        #[cfg(windows)]
        let linked = std::os::windows::fs::symlink_file(&canonical, &alias);
        #[cfg(unix)]
        let linked = std::os::unix::fs::symlink(&canonical, &alias);
        if let Err(error) = linked {
            assert!(
                error.kind() == std::io::ErrorKind::PermissionDenied
                    || (cfg!(windows) && error.raw_os_error() == Some(1314)),
                "{error}"
            );
            eprintln!("Skipping symlink assertions: creating a file symlink is not permitted");
            fs::remove_file(&path).unwrap();
            fs::remove_file(&asset).unwrap();
            fs::remove_file(physical.join(".project.json.neura.lock")).unwrap();
            fs::remove_dir(&aliases).unwrap();
            fs::remove_dir(&physical).unwrap();
            fs::remove_dir(&directory).unwrap();
            return;
        }
        assert_eq!(
            asset_path(&alias, &p.samples[1]).unwrap(),
            asset.canonicalize().unwrap()
        );
        verify_assets(&alias, &p).unwrap();
        let mut edited = p.clone();
        edited.samples[0]
            .annotations
            .push(annotation(Target::Class));
        let lock_path = physical.join(".project.json.neura.lock");
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&lock_path)
            .unwrap();
        lock.try_lock().unwrap();
        assert_eq!(
            save(&alias, &edited, Some(&original_hash))
                .unwrap_err()
                .code,
            "NR-LABEL-009"
        );
        assert_eq!(load(&path).unwrap().0, p);
        drop(lock);
        let edited_hash = save(&alias, &edited, Some(&original_hash)).unwrap();
        assert_ne!(edited_hash, original_hash);
        assert_eq!(load(&path).unwrap().0, edited);
        assert_eq!(alias.canonicalize().unwrap(), canonical);
        assert!(
            fs::symlink_metadata(&alias)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert!(save(&alias, &p, None).is_err());
        assert_eq!(load(&path).unwrap().0, edited);
        assert!(
            fs::symlink_metadata(&alias)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        fs::remove_file(&alias).unwrap();
        fs::remove_file(aliases.join(".review.json.neura.lock")).unwrap();
        fs::remove_file(&path).unwrap();
        fs::remove_file(&asset).unwrap();
        fs::remove_file(&lock_path).unwrap();
        fs::remove_dir(&aliases).unwrap();
        fs::remove_dir(&physical).unwrap();
        fs::remove_dir(&directory).unwrap();
    }
}
