use neura_data::{
    annotations::{self, Annotation, Origin, Project, ReviewStatus, Sample, SampleKind, Target},
    text::{self, ExclusionReason, PrepareConfig, TextManifest, TextSplit},
};
use std::collections::{BTreeMap, HashMap};

fn annotation(id: &str, label: &str, status: ReviewStatus) -> Annotation {
    Annotation {
        id: id.into(),
        label: label.into(),
        status,
        origin: Origin::Human,
        confidence: None,
        producer: None,
        color: None,
        target: Target::Class,
    }
}
fn sample(id: &str, text: &str, label: &str) -> Sample {
    Sample {
        id: id.into(),
        kind: SampleKind::Text,
        text: Some(text.into()),
        asset: None,
        sha256: annotations::digest(text.as_bytes()),
        source: Some("synthetic test fixture".into()),
        annotations: vec![annotation("class", label, ReviewStatus::Accepted)],
    }
}
fn project(per_class: usize) -> Project {
    Project {
        schema_version: 1,
        name: "Synthetic text classification".into(),
        classes: vec!["first".into(), "unused".into(), "second".into()],
        labeling: None,
        samples: (0..2)
            .flat_map(|class| {
                (0..per_class).map(move |index| {
                    sample(
                        &format!("s{class}-{index}"),
                        &format!("class {class} unique document {index}"),
                        if class == 0 { "first" } else { "second" },
                    )
                })
            })
            .collect(),
    }
}
fn default_prepare(project: &Project) -> text::PreparedDataset {
    text::prepare(project, PrepareConfig::default()).unwrap()
}
fn invalid(manifest: &TextManifest) {
    assert_eq!(
        text::validate_manifest(manifest).unwrap_err().code,
        "NR-TEXT-005"
    );
}

fn repair_row_order(manifest: &mut TextManifest) {
    manifest.rows.sort_by(|left, right| {
        (
            left.split,
            &left.content_sha256,
            &left.sample_id,
            &left.annotation_id,
        )
            .cmp(&(
                right.split,
                &right.content_sha256,
                &right.sample_id,
                &right.annotation_id,
            ))
    });
    let mut counts = [0; 3];
    for row in &mut manifest.rows {
        let index = match row.split {
            TextSplit::Train => 0,
            TextSplit::Validation => 1,
            TextSplit::Test => 2,
        };
        counts[index] += 1;
        row.row_index = counts[index];
    }
    manifest.counts.train_rows = counts[0];
    manifest.counts.validation_rows = counts[1];
    manifest.counts.test_rows = counts[2];
}

#[test]
fn unicode_tokenization_hash_buckets_and_l2_are_an_explicit_stable_transform() {
    assert_eq!(
        text::features("ПРИВЕТ, 世界! CAFÉ 123"),
        text::features("привет 世界 café 123")
    );
    assert_eq!(
        text::features("hello HELLO world"),
        text::features("HELLO\nworld hello")
    );
    let values = text::features("hello HELLO world");
    assert_eq!(values.len(), 256);
    assert_eq!(values.iter().filter(|value| **value != 0.0).count(), 2);
    // SHA256("hello")[0]=0x2c, SHA256("world")[0]=0x48.
    assert_eq!(values[44], (2.0_f64 / 5.0_f64.sqrt()) as f32);
    assert_eq!(values[72], (1.0_f64 / 5.0_f64.sqrt()) as f32);
    assert!(
        text::features(" \n…🙂!?--_")
            .iter()
            .all(|value| *value == 0.0)
    );
    // No implicit Unicode normalization: decomposed e+accent has token e.
    assert_eq!(text::features("e\u{301}"), text::features("e"));
    assert_ne!(text::features("é"), text::features("e"));
}

#[test]
fn preparation_is_order_independent_and_provenance_hash_names_canonical_project_bytes() {
    let mut source = project(12);
    let first = default_prepare(&source);
    source.samples.reverse();
    let mut reversed = default_prepare(&source);
    assert_eq!(first.train_csv, reversed.train_csv);
    assert_eq!(first.validation_csv, reversed.validation_csv);
    assert_eq!(first.test_csv, reversed.test_csv);
    assert_ne!(
        first.manifest.source_project_sha256,
        reversed.manifest.source_project_sha256
    );
    assert_eq!(
        reversed.manifest.source_project_sha256,
        annotations::digest(&serde_json::to_vec(&source).unwrap())
    );
    reversed.manifest.source_project_sha256 = first.manifest.source_project_sha256.clone();
    assert_eq!(first.manifest, reversed.manifest);
    assert_eq!(first.manifest.classes, ["first", "second"]);
    let changed_seed = text::prepare(
        &source,
        PrepareConfig {
            seed: 7,
            ..PrepareConfig::default()
        },
    )
    .unwrap();
    let assignments = |manifest: &TextManifest| {
        manifest
            .rows
            .iter()
            .map(|row| (row.sample_id.clone(), row.split))
            .collect::<BTreeMap<_, _>>()
    };
    assert_ne!(
        assignments(&first.manifest),
        assignments(&changed_seed.manifest)
    );
}

#[test]
fn csv_features_targets_hashes_and_row_references_roundtrip() {
    let source = project(7);
    let prepared = default_prepare(&source);
    for (split, csv, hash) in [
        (
            TextSplit::Train,
            &prepared.train_csv,
            &prepared.manifest.files.train_sha256,
        ),
        (
            TextSplit::Validation,
            &prepared.validation_csv,
            &prepared.manifest.files.validation_sha256,
        ),
        (
            TextSplit::Test,
            &prepared.test_csv,
            &prepared.manifest.files.test_sha256,
        ),
    ] {
        assert!(!csv.contains('\r'));
        assert!(csv.ends_with('\n'));
        assert_eq!(&annotations::digest(csv.as_bytes()), hash);
        let mut reader = csv::Reader::from_reader(csv.as_bytes());
        let headers = reader.headers().unwrap();
        assert_eq!(headers.len(), 258);
        assert_eq!(headers.get(0), Some("x0"));
        assert_eq!(headers.get(255), Some("x255"));
        assert_eq!(headers.get(256), Some("y0"));
        assert_eq!(headers.get(257), Some("y1"));
        for (index, record) in reader.records().enumerate() {
            let row = prepared
                .manifest
                .rows
                .iter()
                .find(|row| row.split == split && row.row_index == index + 1)
                .unwrap();
            let source_sample = source
                .samples
                .iter()
                .find(|sample| sample.id == row.sample_id)
                .unwrap();
            let values: Vec<f32> = record
                .unwrap()
                .iter()
                .map(|cell| cell.parse().unwrap())
                .collect();
            assert_eq!(
                &values[..256],
                text::features(source_sample.text.as_deref().unwrap())
            );
            assert!(values.iter().all(|value| value.is_finite()));
            let norm: f64 = values[..256]
                .iter()
                .map(|value| f64::from(*value).powi(2))
                .sum();
            assert!((norm - 1.0).abs() < 1e-6);
            assert_eq!(values[256 + row.class_index], 1.0);
            assert_eq!(values[256..].iter().sum::<f32>(), 1.0);
            assert_eq!(row.annotation_id, "class");
        }
    }
    let encoded = serde_json::to_vec(&prepared.manifest).unwrap();
    let decoded: TextManifest = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(decoded, prepared.manifest);
    text::validate_manifest(&decoded).unwrap();
}

#[test]
fn identical_contents_never_leak_and_conflicting_accepted_classes_are_an_error() {
    let mut source = project(8);
    for index in 0..10 {
        let mut duplicate = source.samples[index % 8].clone();
        duplicate.id = format!("duplicate-{index}");
        source.samples.push(duplicate);
    }
    let prepared = default_prepare(&source);
    let mut assignments = HashMap::new();
    for row in &prepared.manifest.rows {
        if let Some(previous) = assignments.insert(&row.content_sha256, row.split) {
            assert_eq!(previous, row.split);
        }
    }
    assert_eq!(prepared.manifest.counts.distinct_contents, 16);
    assert_eq!(prepared.manifest.counts.included_rows, 26);
    source.samples.last_mut().unwrap().annotations[0].label = "second".into();
    let error = text::prepare(&source, PrepareConfig::default()).unwrap_err();
    assert_eq!(error.code, "NR-TEXT-003");
    assert_eq!(error.sample_id.as_deref(), Some("duplicate-9"));
    assert_eq!(error.annotation_id.as_deref(), Some("class"));
}

#[test]
fn only_one_accepted_whole_text_class_is_eligible_and_media_never_opens() {
    let mut source = project(3);
    for (id, status) in [
        ("proposed", ReviewStatus::Proposed),
        ("rejected", ReviewStatus::Rejected),
    ] {
        let mut value = sample(id, id, "first");
        value.annotations[0].status = status;
        source.samples.push(value);
    }
    let mut ambiguous = sample("ambiguous", "ambiguous text", "first");
    ambiguous
        .annotations
        .push(annotation("other", "first", ReviewStatus::Accepted));
    source.samples.push(ambiguous);
    source.samples.push(sample("empty", " !…\n🙂 ", "second"));
    source.samples.push(Sample {
        id: "media".into(),
        kind: SampleKind::Image,
        text: None,
        asset: Some("does-not-exist/image.png".into()),
        sha256: "0".repeat(64),
        source: None,
        annotations: Vec::new(),
    });
    let mut span = annotation("span", "second", ReviewStatus::Accepted);
    span.target = Target::TextSpan { start: 0, end: 5 };
    source.samples[0].annotations.push(span);
    let prepared = default_prepare(&source);
    assert_eq!(prepared.manifest.counts.included_rows, 6);
    let reasons: BTreeMap<_, _> = prepared
        .manifest
        .exclusions
        .iter()
        .map(|excluded| (excluded.sample_id.as_str(), excluded.reason))
        .collect();
    assert_eq!(reasons["proposed"], ExclusionReason::NoAcceptedClass);
    assert_eq!(reasons["rejected"], ExclusionReason::NoAcceptedClass);
    assert_eq!(reasons["ambiguous"], ExclusionReason::AmbiguousClass);
    assert_eq!(reasons["empty"], ExclusionReason::NoTokens);
    assert_eq!(reasons["media"], ExclusionReason::NonText);
}

#[test]
fn insufficient_groups_and_invalid_inputs_fail_without_choosing_or_dropping_labels() {
    let mut source = project(3);
    source.samples.pop();
    assert_eq!(
        text::prepare(&source, PrepareConfig::default())
            .unwrap_err()
            .code,
        "NR-TEXT-002"
    );
    source
        .samples
        .retain(|sample| sample.annotations[0].label == "first");
    assert_eq!(
        text::prepare(&source, PrepareConfig::default())
            .unwrap_err()
            .code,
        "NR-TEXT-002"
    );
    let source = project(3);
    for (validation_percent, test_percent) in [(0, 20), (20, 0), (50, 50), (255, 1)] {
        assert_eq!(
            text::prepare(
                &source,
                PrepareConfig {
                    seed: 1,
                    validation_percent,
                    test_percent
                }
            )
            .unwrap_err()
            .code,
            "NR-TEXT-001"
        );
    }
    let extreme = text::prepare(
        &source,
        PrepareConfig {
            seed: 1,
            validation_percent: 98,
            test_percent: 1,
        },
    )
    .unwrap();
    assert_eq!(
        (
            extreme.manifest.counts.train_rows,
            extreme.manifest.counts.validation_rows,
            extreme.manifest.counts.test_rows
        ),
        (2, 2, 2)
    );
    let mut stale = source.clone();
    stale.samples[0].text = Some("changed source".into());
    let error = text::prepare(&stale, PrepareConfig::default()).unwrap_err();
    assert_eq!(error.code, "NR-TEXT-001");
    assert_eq!(error.sample_id.as_deref(), Some("s0-0"));
}

#[test]
fn baseline_is_training_only_even_when_held_out_duplicates_reverse_the_full_dataset_majority() {
    let mut source = project(3);
    let initial = default_prepare(&source);
    let held_out = initial
        .manifest
        .rows
        .iter()
        .find(|row| row.class_index == 1 && row.split == TextSplit::Test)
        .unwrap();
    let value = source
        .samples
        .iter()
        .find(|sample| sample.id == held_out.sample_id)
        .unwrap()
        .clone();
    for index in 0..20 {
        let mut duplicate = value.clone();
        duplicate.id = format!("held-out-{index}");
        source.samples.push(duplicate);
    }
    let prepared = default_prepare(&source);
    assert_eq!(prepared.manifest.majority_class_index, 0);
    assert_eq!(prepared.manifest.counts.train_rows, 2);
    assert_eq!(
        prepared
            .manifest
            .rows
            .iter()
            .filter(|row| row.class_index == 1)
            .count(),
        23
    );
}

#[test]
fn manifest_rejects_unknown_transform_tampered_references_leakage_counts_and_baseline() {
    let original = default_prepare(&project(6)).manifest;
    let mut value = original.clone();
    value.transform_version = "word-hash-v999".into();
    invalid(&value);
    let mut value = original.clone();
    value.feature_count = 255;
    invalid(&value);
    let mut value = original.clone();
    value.source_project_sha256 = "A".repeat(64);
    invalid(&value);
    let mut value = original.clone();
    value.files.test_sha256 = "not-a-hash".into();
    invalid(&value);
    let mut value = original.clone();
    value.rows[0].class_index = 2;
    invalid(&value);
    let mut value = original.clone();
    value.rows[1].sample_id = value.rows[0].sample_id.clone();
    invalid(&value);
    let mut value = original.clone();
    value.rows[0].row_index = 2;
    invalid(&value);
    let mut value = original.clone();
    value.rows[0].split = TextSplit::Test;
    invalid(&value);
    let mut value = original.clone();
    value.counts.included_rows += 1;
    invalid(&value);
    let mut value = original.clone();
    value.majority_class_index = 1;
    invalid(&value);
    let mut value = original.clone();
    value.classes[1] = value.classes[0].clone();
    invalid(&value);
    let mut source = project(6);
    let mut duplicate = source.samples[0].clone();
    duplicate.id = "dup".into();
    source.samples.push(duplicate);
    let mut value = default_prepare(&source).manifest;
    let row = value
        .rows
        .iter_mut()
        .find(|row| row.sample_id == "dup")
        .unwrap();
    row.split = match row.split {
        TextSplit::Train => TextSplit::Test,
        _ => TextSplit::Train,
    };
    repair_row_order(&mut value);
    let error = text::validate_manifest(&value).unwrap_err();
    assert!(error.message.contains("Duplicate content"));
    let mut value = original.clone();
    for row in &mut value.rows {
        row.split = match row.split {
            TextSplit::Validation => TextSplit::Test,
            TextSplit::Test => TextSplit::Validation,
            TextSplit::Train => TextSplit::Train,
        };
    }
    repair_row_order(&mut value);
    let error = text::validate_manifest(&value).unwrap_err();
    assert!(error.message.contains("declared seed"));
    let mut json = serde_json::to_value(&original).unwrap();
    json["unknown"] = true.into();
    assert!(serde_json::from_value::<TextManifest>(json).is_err());
    let mut json = serde_json::to_value(&original).unwrap();
    json["rows"][0]["hidden"] = true.into();
    assert!(serde_json::from_value::<TextManifest>(json).is_err());
}

#[test]
fn output_limit_is_enforced_before_accumulating_an_oversized_csv() {
    let vocabulary: String = (0x4e00..0x4f00)
        .map(|code| format!("{} ", char::from_u32(code).unwrap()))
        .collect();
    let mut source = project(3);
    source.samples = (0..5000)
        .map(|index| {
            sample(
                &format!("r{index}"),
                &format!("{vocabulary}{index}"),
                if index % 2 == 0 { "first" } else { "second" },
            )
        })
        .collect();
    assert!(serde_json::to_vec(&source).unwrap().len() < text::MAX_OUTPUT_BYTES);
    let error = text::prepare(
        &source,
        PrepareConfig {
            seed: 42,
            validation_percent: 1,
            test_percent: 1,
        },
    )
    .unwrap_err();
    assert_eq!(error.code, "NR-TEXT-004");
    assert!(error.message.contains("CSV"), "{}", error.message);
}
