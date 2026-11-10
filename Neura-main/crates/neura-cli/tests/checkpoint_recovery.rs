//! Recovery runs in fresh CLI processes. Comparing tensor payloads (rather than
//! safetensors metadata) makes these checks sensitive to skipped/replayed updates.
use neura_data::annotations::digest;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

struct Work(PathBuf);
impl Work {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/checkpoint-chat")
            .join(format!(
                "checkpoint-test-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::create_dir(&path).unwrap();
        Self(path.canonicalize().unwrap())
    }
    fn path(&self, name: &str) -> String {
        self.0.join(name).to_string_lossy().into_owned()
    }
}
impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn invoke(args: &[&str], fault: Option<&str>) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_neura"));
    command
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .args(args)
        .env_remove("NEURA_CHECKPOINT_FAULT");
    if let Some(fault) = fault {
        command.env("NEURA_CHECKPOINT_FAULT", fault);
    }
    command.output().unwrap()
}
fn ok(args: &[&str]) -> Value {
    let output = invoke(args, None);
    assert!(
        output.status.success(),
        "{args:?}: {} {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}
fn interrupted(args: &[&str], fault: &str) {
    let output = invoke(args, Some(fault));
    assert_eq!(
        output.status.code(),
        Some(86),
        "{args:?}, {fault}: {} {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
fn bad(args: &[&str], diagnostic: Option<&str>) {
    let output = invoke(args, None);
    assert!(!output.status.success(), "Unexpected success: {args:?}");
    if let Some(diagnostic) = diagnostic {
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(diagnostic),
            "{args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
fn prepare(path: &str, recipe: &str, accumulation: &str, epochs: &str) {
    ok(&[
        "text",
        "prepare",
        "examples/text_classification/labeled.json",
        path,
        "--recipe",
        recipe,
        "--batch",
        "4",
        "--accumulate",
        accumulation,
        "--epochs",
        epochs,
        "--json",
    ]);
    if accumulation == "3" {
        let rows = read(Path::new(path).join("manifest.json"))["counts"]["train_rows"]
            .as_u64()
            .unwrap();
        assert_ne!(rows % 4, 0, "fixture must exercise a partial minibatch");
        assert_ne!(rows.div_ceil(4) % 3, 0, "fixture must flush an epoch tail");
    }
}
fn read(path: impl AsRef<Path>) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}
fn write(path: impl AsRef<Path>, value: &Value) {
    fs::write(path, serde_json::to_vec_pretty(value).unwrap()).unwrap();
}
fn snapshot(directory: impl AsRef<Path>) -> BTreeMap<String, Vec<u8>> {
    fn walk(root: &Path, directory: &Path, files: &mut BTreeMap<String, Vec<u8>>) {
        for entry in fs::read_dir(directory).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(root, &path, files);
            } else {
                files.insert(
                    path.strip_prefix(root)
                        .unwrap()
                        .to_string_lossy()
                        .into_owned(),
                    fs::read(&path).unwrap(),
                );
            }
        }
    }
    let mut files = BTreeMap::new();
    walk(directory.as_ref(), directory.as_ref(), &mut files);
    files
}
fn weights(directory: &str) -> BTreeMap<String, Vec<u8>> {
    let bytes = fs::read(Path::new(directory).join("model.safetensors")).unwrap();
    let length = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + length]).unwrap();
    header
        .as_object()
        .unwrap()
        .iter()
        .filter(|(key, _)| key.as_str() != "__metadata__")
        .map(|(name, value)| {
            let start = value["data_offsets"][0].as_u64().unwrap() as usize;
            let end = value["data_offsets"][1].as_u64().unwrap() as usize;
            (
                name.clone(),
                bytes[8 + length + start..8 + length + end].to_vec(),
            )
        })
        .collect()
}
fn assert_same_training(actual: &str, reference: &str, recipe: &str, epochs: u64) {
    assert_eq!(weights(actual), weights(reference));
    if recipe == "adamw" {
        assert_eq!(
            fs::read(Path::new(actual).join("optimizer.nstate")).unwrap(),
            fs::read(Path::new(reference).join("optimizer.nstate")).unwrap()
        );
    } else {
        assert!(!Path::new(actual).join("optimizer.nstate").exists());
    }
    let receipt = read(Path::new(actual).join("run.json"));
    assert_eq!(receipt["schema_version"], 5);
    assert_eq!(receipt["workflow_version"], "neura-text-v5");
    assert_eq!(receipt["progress"]["completed_epochs"], epochs);
    ok(&["text", "evaluate", actual, "--json"]);
}
fn train_interrupted(prepared: &str, destination: &str, journal: &str, fault: &str) {
    interrupted(
        &[
            "text",
            "train",
            prepared,
            destination,
            "--checkpoint-dir",
            journal,
            "--device",
            "cpu",
            "--json",
        ],
        fault,
    );
    assert!(!Path::new(destination).exists());
}

#[test]
fn adamw_and_sgd_recover_in_new_processes_without_replayed_updates_or_tail_loss() {
    let work = Work::new();
    for recipe in ["adamw", "sgd"] {
        for accumulation in ["1", "3"] {
            let prefix = format!("{recipe}-{accumulation}");
            let prepared = work.path(&format!("{prefix}-prepared"));
            let full = work.path(&format!("{prefix}-full"));
            let journal = work.path(&format!("{prefix}-journal"));
            let crashed = work.path(&format!("{prefix}-crashed"));
            let crashed_again = work.path(&format!("{prefix}-crashed-again"));
            let recovered = work.path(&format!("{prefix}-recovered"));
            prepare(&prepared, recipe, accumulation, "3");
            ok(&[
                "text", "train", &prepared, &full, "--device", "cpu", "--json",
            ]);
            let original_prepared = snapshot(&prepared);
            train_interrupted(&prepared, &crashed, &journal, "after-generation:1");
            let first = Path::new(&journal).join("generations/generation-000001");
            let first_checkpoint = snapshot(&first);
            let input = snapshot(Path::new(&journal).join("input"));
            let plan = fs::read(Path::new(&journal).join("plan.json")).unwrap();
            interrupted(
                &["text", "recover", &journal, &crashed_again, "--json"],
                "after-generation:2",
            );
            assert!(!Path::new(&crashed_again).exists());
            assert_eq!(first_checkpoint, snapshot(&first));
            ok(&["text", "recover", &journal, &recovered, "--json"]);
            assert_same_training(&recovered, &full, recipe, 3);
            assert_eq!(first_checkpoint, snapshot(&first));
            assert_eq!(input, snapshot(Path::new(&journal).join("input")));
            assert_eq!(
                plan,
                fs::read(Path::new(&journal).join("plan.json")).unwrap()
            );
            assert_eq!(original_prepared, snapshot(&prepared));
        }
    }
}

#[test]
fn incomplete_generation_is_never_applied_and_final_generation_needs_no_extra_update() {
    let work = Work::new();
    let prepared = work.path("prepared");
    let full = work.path("full");
    prepare(&prepared, "adamw", "3", "3");
    ok(&["text", "train", &prepared, &full, "--json"]);
    for fault in ["before-generation:2", "after-state:2", "after-generation:3"] {
        let prefix = fault.replace(':', "-");
        let crashed = work.path(&format!("{prefix}-crashed"));
        let journal = work.path(&format!("{prefix}-journal"));
        let recovered = work.path(&format!("{prefix}-recovered"));
        train_interrupted(&prepared, &crashed, &journal, fault);
        let first = Path::new(&journal).join("generations/generation-000001");
        let saved = snapshot(&first);
        // A process may leave an unpublished directory. Its state and metadata
        // cannot make it a checkpoint, even if its apparent epoch is larger.
        let partial = Path::new(&journal).join("generations/.neura-text-unpublished");
        fs::create_dir_all(&partial).unwrap();
        fs::write(partial.join("checkpoint.json"), b"{torn").unwrap();
        fs::write(partial.join("optimizer.nstate"), b"{torn").unwrap();
        ok(&["text", "recover", &journal, &recovered, "--json"]);
        assert_same_training(&recovered, &full, "adamw", 3);
        assert_eq!(saved, snapshot(&first));
    }
    let journal = work.path("no-completed-generation");
    let crashed = work.path("before-first-crashed");
    let destination = work.path("before-first-destination");
    train_interrupted(&prepared, &crashed, &journal, "before-generation:1");
    // Before the first epoch is committed, the pinned deterministic input is
    // the epoch-zero boundary. Initialization and all training start afresh.
    let report = ok(&["text", "recover", &journal, &destination, "--json"]);
    assert_eq!(report["recovered_epochs_this_run"], 0);
    assert_same_training(&destination, &full, "adamw", 3);
}

#[test]
fn resume_journal_preserves_parent_and_recovery_refuses_existing_or_nested_destination() {
    let work = Work::new();
    let prepared = work.path("prepared");
    let parent = work.path("parent");
    let journal = work.path("journal");
    let crashed = work.path("crashed");
    let reference = work.path("reference");
    let recovered = work.path("recovered");
    prepare(&prepared, "sgd", "3", "1");
    ok(&["text", "train", &prepared, &parent, "--json"]);
    let saved_parent = snapshot(&parent);
    ok(&[
        "text", "resume", &parent, &reference, "--epochs", "2", "--json",
    ]);
    interrupted(
        &[
            "text",
            "resume",
            &parent,
            &crashed,
            "--epochs",
            "2",
            "--checkpoint-dir",
            &journal,
            "--json",
        ],
        "after-generation:1",
    );
    assert!(!Path::new(&crashed).exists());
    let original_journal = snapshot(&journal);
    let existing = work.path("existing");
    fs::create_dir(&existing).unwrap();
    fs::write(Path::new(&existing).join("sentinel"), b"keep").unwrap();
    bad(&["text", "recover", &journal, &existing, "--json"], None);
    assert_eq!(
        fs::read(Path::new(&existing).join("sentinel")).unwrap(),
        b"keep"
    );
    bad(
        &[
            "text",
            "recover",
            &journal,
            &format!("{journal}/nested"),
            "--json",
        ],
        None,
    );
    assert_eq!(original_journal, snapshot(&journal));
    assert_eq!(saved_parent, snapshot(&parent));
    ok(&[
        "text", "recover", &journal, &recovered, "--device", "cpu", "--json",
    ]);
    assert_same_training(&recovered, &reference, "sgd", 3);
    assert_eq!(saved_parent, snapshot(&parent));
    let receipt = read(Path::new(&recovered).join("run.json"));
    assert_eq!(
        receipt["progress"]["parent_run_id"],
        read(Path::new(&parent).join("run.json"))["run_id"]
    );
    // A published recovered run remains an ordinary immutable completed-run
    // parent, including when its receipt inventories checkpoint metadata.
    let second_journal = work.path("second-journal");
    let second_crashed = work.path("second-crashed");
    let second_recovered = work.path("second-recovered");
    let second_reference = work.path("second-reference");
    let saved_recovered = snapshot(&recovered);
    ok(&[
        "text",
        "resume",
        &reference,
        &second_reference,
        "--epochs",
        "1",
        "--json",
    ]);
    let legacy_child = work.path("legacy-child-of-recovered");
    ok(&[
        "text",
        "resume",
        &recovered,
        &legacy_child,
        "--epochs",
        "1",
        "--json",
    ]);
    assert_same_training(&legacy_child, &second_reference, "sgd", 4);
    assert_eq!(saved_recovered, snapshot(&recovered));
    interrupted(
        &[
            "text",
            "resume",
            &recovered,
            &second_crashed,
            "--epochs",
            "1",
            "--checkpoint-dir",
            &second_journal,
            "--json",
        ],
        "after-generation:1",
    );
    ok(&[
        "text",
        "recover",
        &second_journal,
        &second_recovered,
        "--json",
    ]);
    assert_same_training(&second_recovered, &second_reference, "sgd", 4);
    assert_eq!(saved_recovered, snapshot(&recovered));
}

#[test]
fn starting_a_journal_never_replaces_an_existing_directory_or_modifies_the_source() {
    let work = Work::new();
    let prepared = work.path("prepared");
    let journal = work.path("existing-journal");
    let destination = work.path("destination");
    prepare(&prepared, "sgd", "3", "1");
    let source = snapshot(&prepared);
    fs::create_dir(&journal).unwrap();
    fs::write(Path::new(&journal).join("sentinel"), b"keep").unwrap();
    let existing = snapshot(&journal);
    bad(
        &[
            "text",
            "train",
            &prepared,
            &destination,
            "--checkpoint-dir",
            &journal,
            "--json",
        ],
        None,
    );
    assert!(!Path::new(&destination).exists());
    assert_eq!(existing, snapshot(&journal));
    assert_eq!(source, snapshot(&prepared));
    let nested = format!("{prepared}/checkpoint-journal");
    bad(
        &[
            "text",
            "train",
            &prepared,
            &destination,
            "--checkpoint-dir",
            &nested,
            "--json",
        ],
        None,
    );
    assert!(!Path::new(&destination).exists());
    assert!(!Path::new(&nested).exists());
    assert_eq!(source, snapshot(&prepared));
}

#[test]
fn strict_journal_schema_and_pinned_code_data_settings_are_checked_before_publication() {
    let work = Work::new();
    let prepared = work.path("prepared");
    let journal = work.path("journal");
    let crashed = work.path("crashed");
    prepare(&prepared, "adamw", "3", "3");
    train_interrupted(&prepared, &crashed, &journal, "after-generation:1");
    let plan_path = Path::new(&journal).join("plan.json");
    let original_plan = fs::read(&plan_path).unwrap();
    let mut plan: Value = serde_json::from_slice(&original_plan).unwrap();
    for (name, value) in [
        ("schema_version", json!(999)),
        ("boundary", json!("per-update-v999")),
        ("data_order", json!("shuffle")),
        ("rng", json!("untracked-stochastic-rng")),
        ("budget_policy", json!("different-policy")),
        ("runtime_binary_sha256", json!("0".repeat(64))),
        ("device_sha256", json!("0".repeat(64))),
        ("unexpected", json!(true)),
    ] {
        plan[name] = value;
        write(&plan_path, &plan);
        let destination = work.path(name);
        bad(
            &["text", "recover", &journal, &destination, "--json"],
            Some("NR-TEXT-114"),
        );
        assert!(!Path::new(&destination).exists());
        fs::write(&plan_path, &original_plan).unwrap();
        plan = serde_json::from_slice(&original_plan).unwrap();
    }
    for name in ["main.nr", "train.csv", "settings.json"] {
        let path = Path::new(&journal).join("input").join(name);
        let original = fs::read(&path).unwrap();
        let mut changed = original.clone();
        changed.extend_from_slice(b"\n ");
        fs::write(&path, changed).unwrap();
        let destination = work.path(&format!("changed-{name}"));
        bad(
            &["text", "recover", &journal, &destination, "--json"],
            Some("NR-TEXT-114"),
        );
        assert!(!Path::new(&destination).exists());
        fs::write(&path, original).unwrap();
    }
    // Adding a source file also changes the complete inventory, even when no
    // existing module imports it.
    let extra = Path::new(&journal).join("input/unused.nr");
    fs::write(&extra, b"fn unused() -> i64:\n    return 1\n").unwrap();
    let destination = work.path("extra-source");
    bad(
        &["text", "recover", &journal, &destination, "--json"],
        Some("NR-TEXT-114"),
    );
    fs::remove_file(extra).unwrap();
    let destination = work.path("epochs-override");
    bad(
        &[
            "text",
            "recover",
            &journal,
            &destination,
            "--epochs",
            "4",
            "--json",
        ],
        None,
    );
    let destination = work.path("budget-override");
    bad(
        &[
            "text",
            "recover",
            &journal,
            &destination,
            "--max-steps",
            "1",
            "--json",
        ],
        None,
    );
    let destination = work.path("valid-after-failures");
    ok(&["text", "recover", &journal, &destination, "--json"]);
}

#[test]
fn torn_or_corrupt_published_generation_is_refused_without_destroying_durable_checkpoint() {
    let work = Work::new();
    let prepared = work.path("prepared");
    let journal = work.path("journal");
    let crashed = work.path("crashed");
    prepare(&prepared, "adamw", "3", "3");
    train_interrupted(&prepared, &crashed, &journal, "after-generation:2");
    let first = Path::new(&journal).join("generations/generation-000001");
    let saved_first = snapshot(&first);
    let second = Path::new(&journal).join("generations/generation-000002");
    for name in ["checkpoint.json", "optimizer.nstate", "model.safetensors"] {
        let path = second.join(name);
        let original = fs::read(&path).unwrap();
        fs::write(&path, &original[..original.len() / 2]).unwrap();
        let destination = work.path(&format!("torn-{name}"));
        bad(
            &["text", "recover", &journal, &destination, "--json"],
            Some("NR-TEXT-114"),
        );
        assert!(!Path::new(&destination).exists());
        assert_eq!(saved_first, snapshot(&first));
        assert_eq!(fs::read(&path).unwrap(), original[..original.len() / 2]);
        fs::write(&path, original).unwrap();
    }
    let metadata = second.join("checkpoint.json");
    let original = fs::read(&metadata).unwrap();
    let mut changed: Value = serde_json::from_slice(&original).unwrap();
    changed["unexpected"] = json!(true);
    write(&metadata, &changed);
    let destination = work.path("metadata-unknown-field");
    bad(
        &["text", "recover", &journal, &destination, "--json"],
        Some("NR-TEXT-114"),
    );
    assert_eq!(saved_first, snapshot(&first));
    fs::write(metadata, original).unwrap();

    let metadata_path = second.join("checkpoint.json");
    let original_metadata = fs::read(&metadata_path).unwrap();
    for (field, value) in [
        ("schema_version", json!(999)),
        ("completed_updates", json!(999)),
        ("pending_microbatches", json!(1)),
        ("previous_checkpoint_sha256", json!("0".repeat(64))),
    ] {
        let mut metadata: Value = serde_json::from_slice(&original_metadata).unwrap();
        metadata[field] = value;
        write(&metadata_path, &metadata);
        let destination = work.path(&format!("inconsistent-{field}"));
        bad(
            &["text", "recover", &journal, &destination, "--json"],
            Some("NR-TEXT-114"),
        );
        assert!(!Path::new(&destination).exists());
        assert_eq!(saved_first, snapshot(&first));
    }
    fs::write(&metadata_path, &original_metadata).unwrap();

    // A hash-consistent state still must satisfy the native optimizer contract.
    // This is the last generation, so there is no successor hash to reseal.
    let state_path = second.join("optimizer.nstate");
    let original_state = fs::read(&state_path).unwrap();
    let metadata_path = second.join("checkpoint.json");
    let original_metadata = fs::read(&metadata_path).unwrap();
    let mut state: Value = serde_json::from_slice(&original_state).unwrap();
    state["payload"]["items"][1]["items"][2]["value"] = json!(999);
    write(&state_path, &state);
    let mut metadata: Value = serde_json::from_slice(&original_metadata).unwrap();
    metadata["files"]["optimizer.nstate"] = json!(digest(&fs::read(&state_path).unwrap()));
    write(&metadata_path, &metadata);
    let destination = work.path("hash-consistent-wrong-step");
    bad(
        &["text", "recover", &journal, &destination, "--json"],
        Some("NR-TEXT-114"),
    );
    assert!(!Path::new(&destination).exists());
    assert_eq!(saved_first, snapshot(&first));
    fs::write(state_path, original_state).unwrap();
    fs::write(metadata_path, original_metadata).unwrap();
    let destination = work.path("valid-after-repair");
    ok(&["text", "recover", &journal, &destination, "--json"]);
}

#[cfg(any(windows, unix))]
#[test]
fn another_process_cannot_recover_a_journal_while_its_writer_lock_is_held() {
    let work = Work::new();
    let prepared = work.path("prepared");
    let journal = work.path("journal");
    let crashed = work.path("crashed");
    let destination = work.path("destination");
    prepare(&prepared, "sgd", "3", "2");
    train_interrupted(&prepared, &crashed, &journal, "after-generation:1");
    let original = snapshot(&journal);
    let mut options = fs::OpenOptions::new();
    options.read(true).write(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.share_mode(0);
    }
    let lock = options
        .open(Path::new(&journal).join(".writer-lock"))
        .unwrap();
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        unsafe extern "C" {
            fn flock(fd: i32, operation: i32) -> i32;
        }
        assert_eq!(unsafe { flock(lock.as_raw_fd(), 2 | 4) }, 0);
    }
    // The CLI is a separate process from this lock owner. It must refuse
    // rather than wait indefinitely, train twice, or replace the lock file.
    bad(
        &["text", "recover", &journal, &destination, "--json"],
        Some("NR-TEXT-114"),
    );
    assert!(!Path::new(&destination).exists());
    drop(lock);
    assert_eq!(original, snapshot(&journal));
    ok(&["text", "recover", &journal, &destination, "--json"]);
}

#[cfg(not(feature = "cuda"))]
#[test]
fn unavailable_explicit_recovery_device_is_rejected_before_reading_journal() {
    let work = Work::new();
    let journal = work.path("missing-journal");
    let destination = work.path("destination");
    bad(
        &[
            "text",
            "recover",
            &journal,
            &destination,
            "--device",
            "cuda",
            "--json",
        ],
        Some("NR-DEVICE-002"),
    );
    assert!(!Path::new(&destination).exists());
}
