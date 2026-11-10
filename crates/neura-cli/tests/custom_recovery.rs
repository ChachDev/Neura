//! Custom-model recovery uses real CLI processes and the shared epoch journal.
//! No check below describes a pre-publication fault as a mid-epoch hard kill.
use neura_data::annotations::digest;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

struct Work {
    path: PathBuf,
    parent: PathBuf,
}
impl Work {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let parent = root().join("target/trainer-chat/custom-recovery-tests");
        fs::create_dir_all(&parent).unwrap();
        let parent = parent.canonicalize().unwrap();
        let path = parent.join(format!(
            "{}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self { path, parent }
    }
    fn at(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
    fn source(&self, model: &str) -> PathBuf {
        let path = self.at(&format!("{model}-source"));
        copy_tree(&root().join("examples/custom-training").join(model), &path);
        if !path.join("README.md").exists() {
            fs::write(path.join("README.md"), "Custom-model recovery fixture.\n").unwrap();
        }
        path
    }
}
impl Drop for Work {
    fn drop(&mut self) {
        if let Ok(path) = self.path.canonicalize()
            && path.starts_with(&self.parent)
            && path.parent() == Some(self.parent.as_path())
        {
            let _ = fs::remove_dir_all(path);
        }
    }
}
fn copy_tree(source: &Path, destination: &Path) {
    fs::create_dir(destination).unwrap();
    for entry in fs::read_dir(source).unwrap() {
        let entry = entry.unwrap();
        assert!(!entry.file_type().unwrap().is_symlink());
        let target = destination.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), target).unwrap();
        }
    }
}
fn snapshot(directory: &Path) -> BTreeMap<String, Vec<u8>> {
    fn walk(root: &Path, directory: &Path, files: &mut BTreeMap<String, Vec<u8>>) {
        for entry in fs::read_dir(directory).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            if entry.file_type().unwrap().is_dir() {
                walk(root, &path, files);
            } else {
                files.insert(
                    path.strip_prefix(root)
                        .unwrap()
                        .to_string_lossy()
                        .replace('\\', "/"),
                    fs::read(path).unwrap(),
                );
            }
        }
    }
    let mut files = BTreeMap::new();
    walk(directory, directory, &mut files);
    files
}
fn read(path: impl AsRef<Path>) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}
fn write(path: impl AsRef<Path>, value: &Value) {
    fs::write(path, serde_json::to_vec_pretty(value).unwrap()).unwrap();
}
fn invoke(arguments: &[&str], fault: Option<&str>) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_neura"));
    command
        .current_dir(root())
        .args(arguments)
        .env_remove("NEURA_CHECKPOINT_FAULT")
        .env_remove("NEURA_MODEL_EPOCH_FAULT");
    if let Some(fault) = fault {
        command.env("NEURA_CHECKPOINT_FAULT", fault);
    }
    command.output().unwrap()
}
fn path(path: &Path) -> &str {
    path.to_str().unwrap()
}
fn ok(arguments: &[&str]) -> Value {
    let output = invoke(arguments, None);
    assert!(
        output.status.success(),
        "{arguments:?}: {} {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}
fn interrupted(arguments: &[&str], fault: &str) {
    let output = invoke(arguments, Some(fault));
    assert_eq!(
        output.status.code(),
        Some(86),
        "{arguments:?}, {fault}: {} {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
fn interrupted_after_update(arguments: &[&str], epoch: usize) {
    let output = Command::new(env!("CARGO_BIN_EXE_neura"))
        .current_dir(root())
        .args(arguments)
        .env_remove("NEURA_CHECKPOINT_FAULT")
        .env("NEURA_MODEL_EPOCH_FAULT", format!("after-update:{epoch}"))
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(86),
        "{arguments:?}, after-update:{epoch}: {} {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
fn bad(arguments: &[&str]) {
    let output = invoke(arguments, None);
    assert!(
        !output.status.success(),
        "unexpected success: {arguments:?}"
    );
    let errors = String::from_utf8_lossy(&output.stderr);
    assert!(!errors.contains("NR-INTERNAL-001"), "{errors}");
    assert!(
        errors.contains("diagnostic"),
        "missing localized diagnostic: {errors}"
    );
}
fn train(source: &Path, destination: &Path, journal: &Path, epochs: &str, fault: Option<&str>) {
    let arguments = [
        "model",
        "train",
        path(source),
        path(destination),
        "--epochs",
        epochs,
        "--checkpoint-dir",
        path(journal),
        "--device",
        "cpu",
        "--json",
    ];
    if let Some(fault) = fault {
        interrupted(&arguments, fault);
        assert!(!destination.exists());
    } else {
        ok(&arguments);
    }
}
fn recover(journal: &Path, destination: &Path, fault: Option<&str>) -> Option<Value> {
    let arguments = [
        "model",
        "recover",
        path(journal),
        path(destination),
        "--json",
    ];
    if let Some(fault) = fault {
        interrupted(&arguments, fault);
        assert!(!destination.exists());
        None
    } else {
        Some(ok(&arguments))
    }
}
fn generations(journal: &Path) -> Vec<PathBuf> {
    let mut found: Vec<_> = fs::read_dir(journal.join("generations"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|entry| {
            entry
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("generation-")
        })
        .collect();
    found.sort();
    found
}
fn reference(source: &Path, destination: &Path, epochs: usize) {
    copy_tree(source, destination);
    fs::write(
        destination.join("uninterrupted.nr"),
        format!("from main import fit\nfn main() -> unit:\n    fit(false, {epochs})\n"),
    )
    .unwrap();
    let output = invoke(
        &[
            "run",
            path(&destination.join("uninterrupted.nr")),
            "--device",
            "cpu",
            "--json",
        ],
        None,
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
fn tensor_payload(directory: &Path) -> BTreeMap<String, (Value, Vec<u8>)> {
    let bytes = fs::read(directory.join("model.safetensors")).unwrap();
    let length = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + length]).unwrap();
    header
        .as_object()
        .unwrap()
        .iter()
        .filter(|(name, _)| name.as_str() != "__metadata__")
        .map(|(name, value)| {
            let start = value["data_offsets"][0].as_u64().unwrap() as usize;
            let end = value["data_offsets"][1].as_u64().unwrap() as usize;
            (
                name.clone(),
                (
                    value["shape"].clone(),
                    bytes[8 + length + start..8 + length + end].to_vec(),
                ),
            )
        })
        .collect()
}
fn same_training(actual: &Path, reference: &Path, epochs: usize) {
    assert_eq!(
        fs::read(actual.join("training.nstate")).unwrap(),
        fs::read(reference.join("training.nstate")).unwrap(),
        "all native parameter/moment bits and counters"
    );
    assert_eq!(tensor_payload(actual), tensor_payload(reference));
    let state = read(actual.join("training.nstate"));
    assert_eq!(state["payload"]["items"][3]["value"], epochs);
    assert_eq!(
        state["payload"]["items"][2]["items"][2]["value"],
        epochs * 2
    );
    let boundary = read(actual.join("boundary.nstate"));
    let items = boundary["payload"]["items"].as_array().unwrap();
    assert_eq!(
        items
            .iter()
            .map(|value| value["value"].as_u64().unwrap())
            .collect::<Vec<_>>(),
        vec![epochs as u64, (epochs * 2) as u64, 9, 0]
    );
    let receipt = read(actual.join("model-run.json"));
    assert_eq!(receipt["schema_version"], 1);
    assert_eq!(receipt["format"], "neura-model-run");
    assert_eq!(receipt["progress"]["completed_epochs"], epochs);
    assert_eq!(receipt["device"]["selected"], "cpu");
}
fn reseal(journal: &Path) {
    let plan_hash = digest(&fs::read(journal.join("plan.json")).unwrap());
    let mut previous: Option<String> = None;
    for generation in generations(journal) {
        let metadata_path = generation.join("checkpoint.json");
        let mut metadata = read(&metadata_path);
        metadata["plan_sha256"] = json!(plan_hash);
        metadata["previous_checkpoint_sha256"] = json!(previous);
        for (name, hash) in metadata["files"].as_object_mut().unwrap() {
            *hash = json!(digest(&fs::read(generation.join(name)).unwrap()));
        }
        write(&metadata_path, &metadata);
        previous = Some(digest(&fs::read(metadata_path).unwrap()));
    }
}
fn rejected_copy(work: &Work, original: &Path, name: &str, mutate: impl FnOnce(&Path)) {
    let journal = work.at(name);
    let destination = work.at(&format!("{name}-output"));
    copy_tree(original, &journal);
    mutate(&journal);
    let before = snapshot(&journal);
    bad(&[
        "model",
        "recover",
        path(&journal),
        path(&destination),
        "--json",
    ]);
    assert!(
        !destination.exists(),
        "{name}: rejected input published destination"
    );
    assert_eq!(
        snapshot(&journal),
        before,
        "{name}: rejection changed durable journal"
    );
}

#[test]
fn both_models_recover_across_four_new_processes_and_match_direct_uninterrupted_training() {
    let work = Work::new();
    for model in ["regression", "classification"] {
        let source = work.source(model);
        fs::create_dir(source.join("nested")).unwrap();
        fs::write(
            source.join("nested/unused.nr"),
            "fn unused() -> i64:\n    return 19\n",
        )
        .unwrap();
        fs::write(
            source.join("extra-settings.json"),
            "{\"fixture\": \"full-inventory\"}\n",
        )
        .unwrap();
        let source_before = snapshot(&source);
        let reference_path = work.at(&format!("{model}-reference"));
        reference(&source, &reference_path, 4);
        let journal = work.at(&format!("{model}-journal"));
        train(
            &source,
            &work.at(&format!("{model}-crashed")),
            &journal,
            "4",
            Some("after-generation:1"),
        );
        let input = snapshot(&journal.join("input"));
        let plan = fs::read(journal.join("plan.json")).unwrap();
        let first = snapshot(&generations(&journal)[0]);
        let detached_source = work.at(&format!("{model}-detached-source"));
        fs::rename(&source, &detached_source).unwrap();
        recover(
            &journal,
            &work.at(&format!("{model}-second-crash")),
            Some("before-generation:2"),
        );
        assert_eq!(generations(&journal).len(), 1);
        recover(
            &journal,
            &work.at(&format!("{model}-third-crash")),
            Some("after-generation:2"),
        );
        let second = snapshot(&generations(&journal)[1]);
        recover(
            &journal,
            &work.at(&format!("{model}-fourth-crash")),
            Some("before-run:4"),
        );
        assert_eq!(generations(&journal).len(), 4);
        let recovered = work.at(&format!("{model}-recovered"));
        recover(&journal, &recovered, None);
        same_training(&recovered, &reference_path, 4);
        assert_eq!(snapshot(&generations(&journal)[0]), first);
        assert_eq!(snapshot(&generations(&journal)[1]), second);
        assert_eq!(snapshot(&journal.join("input")), input);
        assert_eq!(fs::read(journal.join("plan.json")).unwrap(), plan);
        assert_eq!(snapshot(&detached_source), source_before);
        let complete_journal = snapshot(&journal);
        let republished = work.at(&format!("{model}-republished"));
        recover(&journal, &republished, None);
        same_training(&republished, &reference_path, 4);
        assert_eq!(
            snapshot(&journal),
            complete_journal,
            "complete recovery must do no extra updates or journal writes"
        );
    }
}

#[test]
fn epoch_zero_and_unpublished_states_never_replace_a_completed_generation() {
    let work = Work::new();
    let source = work.source("classification");
    let reference_path = work.at("reference");
    reference(&source, &reference_path, 3);
    for (index, fault, count) in [
        (0, "before-generation:1", 0),
        (1, "before-generation:2", 1),
        (2, "after-state:2", 1),
        (3, "after-generation:3", 3),
    ] {
        let journal = work.at(&format!("journal-{index}"));
        train(
            &source,
            &work.at(&format!("crashed-{index}")),
            &journal,
            "3",
            Some(fault),
        );
        let committed = generations(&journal);
        assert_eq!(committed.len(), count);
        let before: Vec<_> = committed.iter().map(|path| snapshot(path)).collect();
        let partial = journal.join("generations/.neura-text-unpublished-custom-probe");
        fs::create_dir(&partial).unwrap();
        fs::write(partial.join("checkpoint.json"), b"{torn").unwrap();
        fs::write(partial.join("training.nstate"), b"{torn").unwrap();
        let partial_before = snapshot(&partial);
        let recovered = work.at(&format!("recovered-{index}"));
        recover(&journal, &recovered, None);
        same_training(&recovered, &reference_path, 3);
        for (path, bytes) in committed.iter().zip(before) {
            assert_eq!(snapshot(path), bytes);
        }
        assert_eq!(snapshot(&partial), partial_before);
    }
}

#[test]
fn completed_run_resume_chain_uses_native_state_and_preserves_all_parents() {
    let work = Work::new();
    let source = work.source("regression");
    let reference_path = work.at("reference");
    reference(&source, &reference_path, 4);
    let first = work.at("first");
    train(&source, &first, &work.at("first-journal"), "1", None);
    let first_before = snapshot(&first);
    let mut parent = first.clone();
    for total in 2..=4 {
        let next = work.at(&format!("run-{total}"));
        let journal = work.at(&format!("resume-journal-{total}"));
        let parent_before = snapshot(&parent);
        interrupted(
            &[
                "model",
                "resume",
                path(&parent),
                path(&work.at(&format!("resume-crashed-{total}"))),
                "--epochs",
                "1",
                "--checkpoint-dir",
                path(&journal),
                "--json",
            ],
            "after-generation:1",
        );
        recover(&journal, &next, None);
        let receipt = read(next.join("model-run.json"));
        assert_eq!(receipt["progress"]["epochs_this_run"], 1);
        assert_eq!(receipt["progress"]["completed_epochs"], total);
        assert_eq!(
            receipt["progress"]["parent_receipt_sha256"],
            digest(&fs::read(parent.join("model-run.json")).unwrap())
        );
        assert_eq!(snapshot(&parent), parent_before);
        parent = next;
    }
    same_training(&parent, &reference_path, 4);
    assert_eq!(snapshot(&first), first_before);
}

#[test]
fn changed_inventory_and_unknown_or_incompatible_plan_are_refused_without_mutation() {
    let work = Work::new();
    let source = work.source("regression");
    fs::create_dir(source.join("nested")).unwrap();
    fs::write(
        source.join("nested/unused.nr"),
        "fn unused() -> i64:\n    return 1\n",
    )
    .unwrap();
    fs::write(source.join("settings.json"), "{\"fixture\":1}\n").unwrap();
    let journal = work.at("original");
    train(
        &source,
        &work.at("crashed"),
        &journal,
        "3",
        Some("after-generation:1"),
    );
    let original = snapshot(&journal);
    for (index, (field, value)) in [
        ("schema_version", json!(999)),
        ("kind", json!("unknown-journal")),
        ("unexpected", json!(true)),
        ("boundary", json!("unrecorded-update")),
        ("data_order", json!("shuffle")),
        ("rng", json!("unrecorded-rng")),
        ("budget_policy", json!("reset-unbounded")),
        ("runtime_binary_sha256", json!("0".repeat(64))),
        ("device_sha256", json!("0".repeat(64))),
    ]
    .into_iter()
    .enumerate()
    {
        rejected_copy(&work, &journal, &format!("plan-{index}"), |copy| {
            let mut plan = read(copy.join("plan.json"));
            plan[field] = value;
            write(copy.join("plan.json"), &plan);
            reseal(copy);
        });
    }
    for (index, name) in [
        "main.nr",
        "model.nr",
        "train.csv",
        "validation.csv",
        "nested/unused.nr",
        "settings.json",
        "README.md",
    ]
    .iter()
    .enumerate()
    {
        rejected_copy(&work, &journal, &format!("inventory-{index}"), |copy| {
            let changed = copy.join("input").join(name);
            let mut bytes = fs::read(&changed).unwrap();
            bytes.extend_from_slice(b"\n ");
            fs::write(changed, bytes).unwrap();
        });
    }
    rejected_copy(&work, &journal, "extra-unimported-module", |copy| {
        fs::write(
            copy.join("input/unused-extra.nr"),
            "fn unused_extra() -> i64:\n    return 2\n",
        )
        .unwrap();
    });
    rejected_copy(&work, &journal, "coherent-source-map-omission", |copy| {
        let plan_path = copy.join("plan.json");
        let mut plan = read(&plan_path);
        assert!(
            plan["source_files"]
                .as_object_mut()
                .unwrap()
                .remove("nested/unused.nr")
                .is_some()
        );
        write(plan_path, &plan);
        reseal(copy);
    });
    rejected_copy(&work, &journal, "coherent-contract-change", |copy| {
        let model_path = copy.join("input/model.nr");
        let model = fs::read_to_string(&model_path)
            .unwrap()
            .replace("(1, 2001, 1, 1, 1, 0)", "(1, 2001, 2, 1, 1, 0)");
        fs::write(&model_path, model).unwrap();
        let mut plan = read(copy.join("plan.json"));
        plan["input_files"]["model.nr"] = json!(digest(&fs::read(model_path).unwrap()));
        plan["source_files"]["model.nr"] = plan["input_files"]["model.nr"].clone();
        write(copy.join("plan.json"), &plan);
        reseal(copy);
    });
    assert_eq!(snapshot(&journal), original);
}

#[test]
fn native_payload_and_checkpoint_corruption_are_rejected_even_when_rehashed() {
    let work = Work::new();
    let source = work.source("classification");
    let journal = work.at("original");
    train(
        &source,
        &work.at("crashed"),
        &journal,
        "3",
        Some("after-generation:2"),
    );
    let original = snapshot(&journal);
    for (index, (field, value)) in [
        ("schema_version", json!(999)),
        ("unexpected", json!(true)),
        ("pending_microbatches", json!(1)),
        ("completed_updates", json!(999)),
        ("completed_epochs", json!(999)),
        ("completed_train_rows_this_run", json!(17)),
        ("previous_checkpoint_sha256", json!("0".repeat(64))),
    ]
    .into_iter()
    .enumerate()
    {
        rejected_copy(&work, &journal, &format!("checkpoint-{index}"), |copy| {
            let metadata_path = generations(copy).pop().unwrap().join("checkpoint.json");
            let mut metadata = read(&metadata_path);
            metadata[field] = value;
            write(metadata_path, &metadata);
        });
    }
    for (index, name) in [
        "checkpoint.json",
        "training.nstate",
        "model.safetensors",
        "boundary.nstate",
    ]
    .iter()
    .enumerate()
    {
        rejected_copy(&work, &journal, &format!("torn-{index}"), |copy| {
            fs::write(generations(copy).pop().unwrap().join(name), b"{torn").unwrap();
        });
    }
    for mutation in [
        "version",
        "unknown-field",
        "shape",
        "step",
        "epoch",
        "metadata",
        "params-vs-weights",
        "nonfinite",
        "negative-second-moment",
    ] {
        rejected_copy(&work, &journal, &format!("state-{mutation}"), |copy| {
            let state_path = generations(copy).pop().unwrap().join("training.nstate");
            let mut state = read(&state_path);
            match mutation {
                "version" => state["version"] = json!(999),
                "unknown-field" => state["unexpected"] = json!(true),
                "shape" => state["payload"]["items"][1]["items"][0]["shape"] = json!([97]),
                "step" => state["payload"]["items"][2]["items"][2]["value"] = json!(999),
                "epoch" => state["payload"]["items"][3]["value"] = json!(999),
                "metadata" => state["payload"]["items"][0]["items"][2]["value"] = json!(999),
                "params-vs-weights" | "nonfinite" => {
                    let leaf = &mut state["payload"]["items"][1]["items"][0]["bits"];
                    let bits = leaf.as_str().unwrap();
                    let replacement = if mutation == "nonfinite" {
                        "7fc00000".to_owned()
                    } else {
                        format!("{:08x}", u32::from_str_radix(&bits[..8], 16).unwrap() ^ 1)
                    };
                    *leaf = json!(replacement + &bits[8..]);
                }
                "negative-second-moment" => {
                    let leaf = &mut state["payload"]["items"][2]["items"][1]["items"][0]["bits"];
                    let bits = leaf.as_str().unwrap().to_owned();
                    *leaf = json!("bf800000".to_owned() + &bits[8..]);
                }
                _ => unreachable!(),
            }
            write(state_path, &state);
            reseal(copy);
        });
    }
    rejected_copy(&work, &journal, "rehashed-boundary-pending", |copy| {
        let boundary_path = generations(copy).pop().unwrap().join("boundary.nstate");
        let mut boundary = read(&boundary_path);
        boundary["payload"]["items"][3]["value"] = json!(1);
        write(boundary_path, &boundary);
        reseal(copy);
    });
    rejected_copy(&work, &journal, "generation-gap", |copy| {
        fs::rename(
            &generations(copy)[0],
            copy.join("generations/.neura-text-hidden-first"),
        )
        .unwrap();
    });
    rejected_copy(&work, &journal, "unexpected-generation-file", |copy| {
        fs::write(
            generations(copy).pop().unwrap().join("unexpected.txt"),
            b"unrecorded payload",
        )
        .unwrap();
    });
    // A valid generation one cannot excuse a corrupt committed successor.
    assert_eq!(snapshot(&journal), original);
}

#[test]
fn zero_epochs_device_errors_and_overlapping_destinations_do_not_publish() {
    let work = Work::new();
    let source = work.source("regression");
    let before = snapshot(&source);
    for epochs in ["0", "-1", "10001"] {
        let destination = work.at(&format!("invalid-{epochs}"));
        let journal = work.at(&format!("invalid-{epochs}-journal"));
        bad(&[
            "model",
            "train",
            path(&source),
            path(&destination),
            "--epochs",
            epochs,
            "--checkpoint-dir",
            path(&journal),
            "--json",
        ]);
        assert!(!destination.exists() && !journal.exists());
    }
    let existing = work.at("existing");
    fs::create_dir(&existing).unwrap();
    fs::write(existing.join("sentinel"), b"keep").unwrap();
    let existing_before = snapshot(&existing);
    for existing_journal in [false, true] {
        let destination = if existing_journal {
            work.at("fresh-output")
        } else {
            existing.clone()
        };
        let journal = if existing_journal {
            existing.clone()
        } else {
            work.at("fresh-journal")
        };
        bad(&[
            "model",
            "train",
            path(&source),
            path(&destination),
            "--epochs",
            "1",
            "--checkpoint-dir",
            path(&journal),
            "--json",
        ]);
        assert_eq!(snapshot(&existing), existing_before);
        if existing_journal {
            assert!(!destination.exists());
        } else {
            assert!(!journal.exists());
        }
    }
    for (index, (destination, journal)) in [
        (work.at("identical"), work.at("identical")),
        (source.join("forbidden-run"), work.at("nested-run-journal")),
        (
            work.at("nested-journal-run"),
            source.join("forbidden-journal"),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        bad(&[
            "model",
            "train",
            path(&source),
            path(&destination),
            "--epochs",
            "1",
            "--checkpoint-dir",
            path(&journal),
            "--json",
        ]);
        assert!(
            !destination.exists() && !journal.exists(),
            "overlap case {index}"
        );
    }
    let missing = work.at("missing-journal");
    let destination = work.at("bad-device-output");
    let output = invoke(
        &[
            "model",
            "recover",
            path(&missing),
            path(&destination),
            "--device",
            "cuda:999999",
            "--json",
        ],
        None,
    );
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("NR-DEVICE-00"));
    assert!(!destination.exists());
    assert_eq!(snapshot(&source), before);
}

#[cfg(any(windows, unix))]
#[test]
fn custom_recovery_uses_the_same_exclusive_process_writer_lock() {
    let work = Work::new();
    let source = work.source("classification");
    let journal = work.at("journal");
    train(
        &source,
        &work.at("crashed"),
        &journal,
        "2",
        Some("after-generation:1"),
    );
    let before = snapshot(&journal);
    let mut options = fs::OpenOptions::new();
    options.read(true).write(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.share_mode(0);
    }
    let lock = options.open(journal.join(".writer-lock")).unwrap();
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        unsafe extern "C" {
            fn flock(fd: i32, operation: i32) -> i32;
        }
        assert_eq!(unsafe { flock(lock.as_raw_fd(), 2 | 4) }, 0);
    }
    let destination = work.at("locked-output");
    bad(&[
        "model",
        "recover",
        path(&journal),
        path(&destination),
        "--json",
    ]);
    assert!(!destination.exists());
    drop(lock);
    assert_eq!(snapshot(&journal), before);
    recover(&journal, &destination, None);
}

#[test]
fn custom_entry_rejects_model_effects_shapes_and_changed_trainer_before_publication() {
    let work = Work::new();
    let original = work.source("regression");
    for mutation in [
        "initialize",
        "predict",
        "loss",
        "metric",
        "shape",
        "trainer",
        "metadata",
        "nonliteral-recipe",
    ] {
        let source = work.at(&format!("source-{mutation}"));
        copy_tree(&original, &source);
        let model_path = source.join("model.nr");
        let original_model = fs::read_to_string(&model_path).unwrap();
        let changed = match mutation {
            "initialize" | "predict" | "loss" | "metric" => {
                let start = original_model.find(&format!("fn {mutation}")).unwrap();
                let body = start + original_model[start..].find('\n').unwrap() + 1;
                format!(
                    "{}    let hidden = forbidden_helper()\n{}\nfn forbidden_helper() -> unit:\n    save_state(\"forbidden.nstate\", 1)\n",
                    &original_model[..body],
                    &original_model[body..]
                )
            }
            "shape" => original_model.replace(
                "return (tensor([[0.3, -0.5, 0.7], [0.4, 0.6, -0.3]])",
                "return (zeros(97)",
            ),
            "metadata" => original_model.replace("(1, 2001, 1, 1, 1, 0)", "(1, 2001, 1, 1, 1, 1)"),
            "nonliteral-recipe" => original_model.replace(
                "    return (0.03, 4, 2, 200, 0.01)",
                "    let rate = 0.03\n    return (rate, 4, 2, 200, 0.01)",
            ),
            "trainer" => {
                let main = source.join("main.nr");
                let original = fs::read_to_string(&main).unwrap();
                fs::write(main, original + "\n# unknown trainer revision\n").unwrap();
                original_model.clone()
            }
            _ => unreachable!(),
        };
        if mutation != "trainer" {
            assert_ne!(
                changed, original_model,
                "negative fixture did not mutate {mutation}"
            );
        }
        fs::write(model_path, changed).unwrap();
        let before = snapshot(&source);
        let destination = work.at(&format!("output-{mutation}"));
        let journal = work.at(&format!("journal-{mutation}"));
        bad(&[
            "model",
            "train",
            path(&source),
            path(&destination),
            "--epochs",
            "1",
            "--checkpoint-dir",
            path(&journal),
            "--json",
        ]);
        assert!(
            !destination.exists() && !journal.exists(),
            "{mutation} was rejected after durable publication"
        );
        assert_eq!(
            snapshot(&source),
            before,
            "{mutation} executed or changed source before rejection"
        );
    }
}

#[test]
fn strict_completed_parent_receipt_and_inventory_are_checked_before_resume_publication() {
    let work = Work::new();
    let source = work.source("regression");
    let parent = work.at("parent");
    train(&source, &parent, &work.at("parent-journal"), "1", None);
    let original = snapshot(&parent);
    for mutation in [
        "version",
        "unknown-field",
        "binary",
        "contract",
        "checkpoint",
        "state",
        "weights",
        "source",
        "extra-source",
    ] {
        let copied = work.at(&format!("parent-{mutation}"));
        copy_tree(&parent, &copied);
        match mutation {
            "version" | "unknown-field" | "binary" | "contract" => {
                let receipt_path = copied.join("model-run.json");
                let mut receipt = read(&receipt_path);
                match mutation {
                    "version" => receipt["schema_version"] = json!(999),
                    "unknown-field" => receipt["unexpected"] = json!(true),
                    "binary" => receipt["runtime_binary_sha256"] = json!("0".repeat(64)),
                    "contract" => receipt["contract"]["metadata"][2] = json!(999),
                    _ => unreachable!(),
                }
                write(receipt_path, &receipt);
            }
            "checkpoint" => {
                let checkpoint_path = copied.join("checkpoint.json");
                let mut checkpoint = read(&checkpoint_path);
                checkpoint["completed_updates"] = json!(999);
                write(&checkpoint_path, &checkpoint);
                let receipt_path = copied.join("model-run.json");
                let mut receipt = read(&receipt_path);
                receipt["files"]["checkpoint.json"] =
                    json!(digest(&fs::read(checkpoint_path).unwrap()));
                write(receipt_path, &receipt);
            }
            "state" | "weights" | "source" => {
                let name = match mutation {
                    "state" => "training.nstate",
                    "weights" => "model.safetensors",
                    _ => "model.nr",
                };
                let file = copied.join(name);
                let mut bytes = fs::read(&file).unwrap();
                bytes.extend_from_slice(b"\n ");
                fs::write(file, bytes).unwrap();
            }
            "extra-source" => fs::write(
                copied.join("unused-parent.nr"),
                "fn unused_parent() -> i64:\n    return 1\n",
            )
            .unwrap(),
            _ => unreachable!(),
        }
        let before = snapshot(&copied);
        let destination = work.at(&format!("resume-{mutation}"));
        let journal = work.at(&format!("resume-journal-{mutation}"));
        bad(&[
            "model",
            "resume",
            path(&copied),
            path(&destination),
            "--epochs",
            "1",
            "--checkpoint-dir",
            path(&journal),
            "--json",
        ]);
        assert!(
            !destination.exists() && !journal.exists(),
            "{mutation}: invalid parent published output"
        );
        assert_eq!(
            snapshot(&copied),
            before,
            "{mutation}: resume rejection changed parent"
        );
    }
    assert_eq!(snapshot(&parent), original);
}

#[test]
fn deliberate_process_exit_after_a_real_update_discards_the_incomplete_epoch() {
    let work = Work::new();
    for model in ["regression", "classification"] {
        let source = work.source(model);
        let reference_path = work.at(&format!("{model}-reference"));
        reference(&source, &reference_path, 4);
        let journal = work.at(&format!("{model}-journal"));
        train(
            &source,
            &work.at(&format!("{model}-first-crash")),
            &journal,
            "4",
            Some("after-generation:1"),
        );
        let first = generations(&journal).pop().unwrap();
        let before = snapshot(&journal);
        let work_before = snapshot(&work.path);
        let discarded = work.at(&format!("{model}-mid-epoch-crash"));
        interrupted_after_update(
            &[
                "model",
                "recover",
                path(&journal),
                path(&discarded),
                "--json",
            ],
            2,
        );
        assert!(!discarded.exists());
        assert_eq!(
            generations(&journal).len(),
            1,
            "an incomplete epoch must not commit"
        );
        assert_eq!(
            snapshot(&journal),
            before,
            "incomplete epoch changed a durable checkpoint"
        );
        let observations: Vec<_> = snapshot(&work.path)
            .into_keys()
            .filter(|name| {
                !work_before.contains_key(name)
                    && name.ends_with("/_model-update-observation.nstate")
                    && name.split('/').next().unwrap().starts_with(".neura-text-")
            })
            .collect();
        let observation = observations
            .iter()
            .find_map(|name| {
                let wire = read(work.path.join(name));
                (wire["payload"]["items"][1]["items"][2]["value"] == 3).then_some(wire)
            })
            .expect("a native observation must prove the first real update of epoch two completed");
        let committed = read(first.join("training.nstate"));
        assert_eq!(committed["payload"]["items"][2]["items"][2]["value"], 2);
        assert_ne!(
            observation["payload"]["items"][0], committed["payload"]["items"][1],
            "the observed update must actually change parameters"
        );
        let recovered = work.at(&format!("{model}-recovered"));
        recover(&journal, &recovered, None);
        same_training(&recovered, &reference_path, 4);
    }
}

#[test]
fn deliberate_exit_during_first_epoch_restarts_literal_initialization_without_a_generation() {
    let work = Work::new();
    for model in ["regression", "classification"] {
        let source = work.source(model);
        let source_before = snapshot(&source);
        let reference_path = work.at(&format!("{model}-reference"));
        reference(&source, &reference_path, 4);
        let journal = work.at(&format!("{model}-journal"));
        let discarded = work.at(&format!("{model}-first-update-crash"));
        let work_before = snapshot(&work.path);
        interrupted_after_update(
            &[
                "model",
                "train",
                path(&source),
                path(&discarded),
                "--epochs",
                "4",
                "--checkpoint-dir",
                path(&journal),
                "--device",
                "cpu",
                "--json",
            ],
            1,
        );
        assert!(!discarded.exists());
        assert!(generations(&journal).is_empty());
        let observations: Vec<_> = snapshot(&work.path)
            .into_keys()
            .filter(|name| {
                !work_before.contains_key(name)
                    && name.ends_with("/_model-update-observation.nstate")
            })
            .collect();
        assert_eq!(
            observations.len(),
            1,
            "must observe one real first-epoch update"
        );
        let observed = read(work.path.join(&observations[0]));
        assert_eq!(observed["payload"]["items"][1]["items"][2]["value"], 1);
        let prototype = read(journal.join("input/model-probe.nstate"));
        assert_ne!(
            observed["payload"]["items"][0],
            prototype["payload"]["items"][1]
        );
        let pinned = snapshot(&journal.join("input"));
        let plan = fs::read(journal.join("plan.json")).unwrap();
        let recovered = work.at(&format!("{model}-recovered"));
        recover(&journal, &recovered, None);
        same_training(&recovered, &reference_path, 4);
        assert_eq!(snapshot(&journal.join("input")), pinned);
        assert_eq!(fs::read(journal.join("plan.json")).unwrap(), plan);
        assert_eq!(snapshot(&source), source_before);
    }
}
