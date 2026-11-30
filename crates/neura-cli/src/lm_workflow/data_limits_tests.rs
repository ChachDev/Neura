use super::*;
use serde_json::json;

struct Fixture(crate::lm_workflow::Scratch);
impl Fixture {
    fn new() -> Self {
        Self(crate::lm_workflow::Scratch::new().unwrap())
    }
    fn path(&self) -> PathBuf {
        self.0.directory.join("worker.nr")
    }
    fn write(&self) {
        let documents = [
            json!({"split":"train","text":"abcdef","group_id":"first"}),
            json!({"split":"train","text":"xy","group_id":"first"}),
            json!({"split":"validation","text":"validation","group_id":"second"}),
            json!({"split":"test","text":"heldout","group_id":"third"}),
        ];
        fs::write(
            self.path(),
            documents
                .iter()
                .map(|d| format!("{d}\n"))
                .collect::<String>(),
        )
        .unwrap();
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_file(cache::path(&self.path()));
    }
}

#[test]
fn corpus_profiles_round_trip_and_reject_invalid_resource_limits() {
    let default = CorpusLimits::default();
    assert!(default.is_default());
    assert_eq!(
        (
            default.max_bytes,
            default.max_documents,
            default.max_windows
        ),
        (64 * 1024 * 1024, 100_000, 1_000_000)
    );
    let scalable = CorpusLimits::scalable();
    assert!(!scalable.is_default());
    assert_eq!(
        (
            scalable.max_bytes,
            scalable.max_documents,
            scalable.max_windows
        ),
        (8 * 1024 * 1024 * 1024, 1_000_000, 100_000_000)
    );
    assert_eq!(
        serde_json::from_str::<CorpusLimits>(&serde_json::to_string(&scalable).unwrap()).unwrap(),
        scalable
    );
    for limits in [
        CorpusLimits {
            max_bytes: 0,
            ..default
        },
        CorpusLimits {
            max_bytes: 1024 * 1024 * 1024 * 1024 + 1,
            ..default
        },
        CorpusLimits {
            max_documents: 2,
            ..default
        },
        CorpusLimits {
            max_documents: 10_000_001,
            ..default
        },
        CorpusLimits {
            max_windows: 0,
            ..default
        },
        CorpusLimits {
            max_windows: 1_000_000_001,
            ..default
        },
    ] {
        assert!(limits.validate().is_err());
        assert!(
            Corpus::scan_with_limits(Path::new("absent-corpus"), &ByteBpe::byte_only(), limits)
                .is_err()
        );
    }
    assert!(
        serde_json::from_str::<CorpusLimits>(
            r#"{"max_bytes":1,"max_documents":3,"max_windows":1,"unknown":true}"#
        )
        .is_err()
    );
}

#[test]
fn stricter_source_document_and_window_limits_apply_to_a_warm_cache() {
    let fixture = Fixture::new();
    fixture.write();
    let path = fixture.path();
    let tokenizer = ByteBpe::byte_only();
    let initial = Corpus::scan(&path, &tokenizer).unwrap();
    let cache_bytes = fs::read(cache::path(&path)).unwrap();
    let length = fs::metadata(&path).unwrap().len();
    let small_docs = CorpusLimits {
        max_documents: 3,
        ..CorpusLimits::default()
    };
    assert!(cache::Reader::open(&path, length, &tokenizer, small_docs).is_err());
    assert!(
        Corpus::scan_with_limits(&path, &tokenizer, small_docs)
            .err()
            .unwrap()
            .contains("3 documents")
    );
    let small_bytes = CorpusLimits {
        max_bytes: length - 1,
        ..CorpusLimits::default()
    };
    assert!(cache::Reader::open(&path, length, &tokenizer, small_bytes).is_err());
    assert!(Corpus::scan_with_limits(&path, &tokenizer, small_bytes).is_err());
    assert_eq!(fs::read(cache::path(&path)).unwrap(), cache_bytes);

    let limits = CorpusLimits {
        max_bytes: length,
        max_documents: 4,
        max_windows: 3,
    };
    let warm = Corpus::scan_with_limits(&path, &tokenizer, limits).unwrap();
    assert_eq!(warm.cache_report()["status"], "reused");
    assert_eq!(warm.raw_sha256, initial.raw_sha256);
    assert_eq!(warm.training_fingerprint(), initial.training_fingerprint());
    assert!(warm.window_count(1, "train").is_err());
    let mut a = initial.windows(3, "train", 256).unwrap();
    let mut b = warm.windows(3, "train", 256).unwrap();
    // Nonsequential reads exercise the same resumed index and document order.
    for index in [2, 0, 1, 2] {
        let a = a.get(index).unwrap();
        let b = b.get(index).unwrap();
        assert_eq!((a.ids, a.labels, a.valid), (b.ids, b.labels, b.valid));
    }
}

#[test]
fn copied_cache_keeps_custom_limits_and_destination_validation() {
    let source = Fixture::new();
    let destination = Fixture::new();
    source.write();
    destination.write();
    let tokenizer = ByteBpe::byte_only();
    let limits = CorpusLimits {
        max_bytes: fs::metadata(source.path()).unwrap().len(),
        max_documents: 4,
        max_windows: 8,
    };
    let corpus = Corpus::scan_with_limits(&source.path(), &tokenizer, limits).unwrap();
    corpus.copy_cache_to(&destination.path());
    let copied = Corpus::scan_with_limits(&destination.path(), &tokenizer, limits).unwrap();
    assert_eq!(copied.cache_report()["status"], "reused");
    assert_eq!(
        copied.cache_report()["byte_limit"],
        cache::max_bytes(limits)
    );
    assert_eq!(copied.raw_sha256, corpus.raw_sha256);
    assert!(
        Corpus::scan_with_limits(
            &destination.path(),
            &tokenizer,
            CorpusLimits {
                max_documents: 3,
                ..limits
            }
        )
        .is_err()
    );
}

#[test]
fn nearly_one_hundred_million_windows_keep_only_a_document_index() {
    let mut corpus = Corpus {
        limits: CorpusLimits::scalable(),
        path: PathBuf::from("metadata-only-no-source-is-read"),
        records: (0..62)
            .map(|i| Record {
                offset: i * MAX_LINE as u64,
                line_len: MAX_LINE,
                split: Split::Train,
                normalized_hash: [i as u8; 32],
                token_count: 1_600_001,
                tokens: None,
            })
            .collect(),
        tokenizer: ByteBpe::byte_only(),
        stamp: Stamp {
            length: 0,
            modified: None,
        },
        token_cache: None,
        cache_status: "unavailable",
        raw_sha256: String::new(),
    };
    {
        let windows = corpus.windows(1, "train", 256).unwrap();
        assert_eq!(windows.len(), 99_200_000);
        assert_eq!(windows.ends.len(), 62);
        assert!(windows.cached.is_none());
    }
    assert!(corpus.windows(usize::MAX, "train", 256).is_err());
    corpus.limits = CorpusLimits::default();
    assert!(corpus.windows(1, "train", 256).is_err());
}

#[test]
fn source_above_legacy_byte_cap_is_governed_by_the_selected_profile() {
    let fixture = Fixture::new();
    let size = MAX_CORPUS as u64 + 1;
    File::create(fixture.path()).unwrap().set_len(size).unwrap();
    let tokenizer = ByteBpe::byte_only();
    assert!(
        Corpus::scan(&fixture.path(), &tokenizer)
            .err()
            .unwrap()
            .contains("67108864")
    );
    let limits = CorpusLimits {
        max_bytes: size,
        ..CorpusLimits::default()
    };
    // Larger metadata is admitted, but bounded line reading still rejects the
    // invalid source after at most MAX_LINE+1 bytes, without reading the file.
    assert!(
        Corpus::scan_with_limits(&fixture.path(), &tokenizer, limits)
            .err()
            .unwrap()
            .contains("physical-line limit")
    );
    assert!(!cache::path(&fixture.path()).exists());
}
