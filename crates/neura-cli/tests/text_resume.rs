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
            .join("../../target")
            .join(format!(
                "text-resume-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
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
fn invoke(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_neura"))
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .args(args)
        .output()
        .unwrap()
}
fn ok(args: &[&str]) -> Value {
    let output = invoke(args);
    assert!(
        output.status.success(),
        "{args:?}: {} {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}
fn bad(args: &[&str], code: Option<&str>) {
    let output = invoke(args);
    assert!(!output.status.success(), "Unexpected success: {args:?}");
    if let Some(code) = code {
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(code),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
fn read(directory: &str, name: &str) -> Value {
    serde_json::from_slice(&fs::read(Path::new(directory).join(name)).unwrap()).unwrap()
}
fn write(directory: &str, name: &str, value: &Value) {
    fs::write(
        Path::new(directory).join(name),
        serde_json::to_vec_pretty(value).unwrap(),
    )
    .unwrap();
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
}
fn snapshot(directory: &str) -> BTreeMap<String, Vec<u8>> {
    fs::read_dir(directory)
        .unwrap()
        .map(|entry| {
            let entry = entry.unwrap();
            (
                entry.file_name().to_string_lossy().into_owned(),
                fs::read(entry.path()).unwrap(),
            )
        })
        .collect()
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
fn reseal(directory: &str, changed: Option<&str>) {
    let mut receipt = read(directory, "run.json");
    if let Some(name) = changed {
        receipt["files"][name] = json!(digest(&fs::read(Path::new(directory).join(name)).unwrap()));
    }
    let mut canonical = receipt.clone();
    canonical.as_object_mut().unwrap().remove("run_id");
    // RunReceipt stores this as f32; serde_json::to_value promotes that exact
    // f32 to f64 before the canonical receipt digest is calculated.
    canonical["generation_settings"]["lr"] =
        json!((canonical["generation_settings"]["lr"].as_f64().unwrap() as f32) as f64);
    receipt["run_id"] = json!(digest(&serde_json::to_vec(&canonical).unwrap()));
    write(directory, "run.json", &receipt);
}

#[test]
fn both_generated_recipes_resume_exactly_after_flushed_epoch_tails() {
    let work = Work::new();
    for recipe in ["adamw", "sgd"] {
        for accumulation in ["1", "3"] {
            let prefix = format!("{recipe}-{accumulation}");
            let prepared = work.path(&format!("{prefix}-prepared"));
            let full_prepared = work.path(&format!("{prefix}-full-prepared"));
            let first = work.path(&format!("{prefix}-first"));
            let resumed = work.path(&format!("{prefix}-resumed"));
            let full = work.path(&format!("{prefix}-full"));
            prepare(&prepared, recipe, accumulation, "1");
            prepare(&full_prepared, recipe, accumulation, "3");
            let initial = ok(&["text", "train", &prepared, &first, "--json"]);
            assert_eq!(initial["progress"]["completed_epochs"], 1);
            let saved = snapshot(&first);
            let child = ok(&[
                "text", "resume", &first, &resumed, "--epochs", "2", "--json",
            ]);
            ok(&["text", "train", &full_prepared, &full, "--json"]);
            assert_eq!(weights(&resumed), weights(&full));
            if recipe == "adamw" {
                assert_eq!(
                    read(&resumed, "optimizer.nstate"),
                    read(&full, "optimizer.nstate")
                );
            } else {
                assert!(!Path::new(&resumed).join("optimizer.nstate").exists());
            }
            assert_eq!(saved, snapshot(&first));
            assert_eq!(
                fs::read(Path::new(&first).join("main.nr")).unwrap(),
                fs::read(Path::new(&resumed).join("main.nr")).unwrap()
            );
            let receipt = read(&resumed, "run.json");
            assert_eq!(receipt["schema_version"], 5);
            assert_eq!(receipt["progress"]["completed_epochs"], 3);
            assert_eq!(receipt["progress"]["epochs_this_run"], 2);
            assert_eq!(receipt["progress"]["parent_run_id"], initial["run_id"]);
            assert_eq!(
                receipt["progress"]["parent_receipt_sha256"],
                digest(&saved["run.json"])
            );
            assert_eq!(receipt["progress"]["parent_device"], initial["device"]);
            assert_eq!(child["device_override"], false);
            assert_eq!(receipt["limits"], read(&first, "run.json")["limits"]);
            assert_eq!(
                read(&resumed, "training-control.nstate")["payload"]["items"],
                json!([{"kind":"i64","value":2},{"kind":"i64","value":1}])
            );
            ok(&["text", "evaluate", &resumed, "--json"]);
        }
    }
}

#[test]
fn resume_failures_preserve_parent_and_never_publish_or_replace() {
    let work = Work::new();
    let prepared = work.path("prepared");
    let first = work.path("first");
    prepare(&prepared, "adamw", "3", "1");
    ok(&["text", "train", &prepared, &first, "--json"]);
    let saved = snapshot(&first);
    for (name, args) in [
        ("missing", vec![]),
        ("zero", vec!["--epochs", "0"]),
        ("overflow", vec!["--epochs", "10000"]),
        ("budget", vec!["--epochs", "1", "--max-total-elements", "1"]),
    ] {
        let destination = work.path(name);
        let mut command = vec!["text", "resume", first.as_str(), destination.as_str()];
        command.extend(args);
        command.push("--json");
        bad(&command, None);
        assert!(!Path::new(&destination).exists());
        assert_eq!(saved, snapshot(&first));
    }
    let existing = work.path("existing");
    fs::create_dir(&existing).unwrap();
    fs::write(Path::new(&existing).join("sentinel"), b"keep").unwrap();
    bad(
        &[
            "text", "resume", &first, &existing, "--epochs", "1", "--json",
        ],
        Some("NR-TEXT-105"),
    );
    assert_eq!(
        fs::read(Path::new(&existing).join("sentinel")).unwrap(),
        b"keep"
    );
    bad(
        &[
            "text",
            "resume",
            &first,
            &format!("{first}/nested"),
            "--epochs",
            "1",
            "--json",
        ],
        Some("NR-TEXT-105"),
    );
    assert_eq!(saved, snapshot(&first));
    let overridden = work.path("overridden");
    let output = ok(&[
        "text",
        "resume",
        &first,
        &overridden,
        "--epochs",
        "1",
        "--device",
        "cpu",
        "--max-steps",
        "9000000",
        "--json",
    ]);
    assert_eq!(output["device_override"], true);
    let receipt = read(&overridden, "run.json");
    assert_eq!(receipt["progress"]["device_override"], true);
    assert_eq!(receipt["limits"]["max_steps"], 9000000);
    assert_eq!(
        receipt["limits"]["max_total_elements"],
        read(&first, "run.json")["limits"]["max_total_elements"]
    );
    assert_eq!(saved, snapshot(&first));
}

#[test]
fn edited_programs_train_but_do_not_claim_generated_resume_contract() {
    let work = Work::new();
    for extra_module in [false, true] {
        let prepared = work.path(if extra_module {
            "extra-prepared"
        } else {
            "edited-prepared"
        });
        let run = work.path(if extra_module {
            "extra-run"
        } else {
            "edited-run"
        });
        prepare(&prepared, "sgd", "3", "1");
        if extra_module {
            fs::write(
                Path::new(&prepared).join("unused.nr"),
                "fn unused() -> i64:\n    return 1\n",
            )
            .unwrap();
        } else {
            let path = Path::new(&prepared).join("main.nr");
            let code = fs::read_to_string(&path)
                .unwrap()
                .replace("training complete", "custom training");
            fs::write(path, code).unwrap();
        }
        let output = ok(&["text", "train", &prepared, &run, "--json"]);
        assert!(output["progress"].is_null());
        let destination = work.path(if extra_module {
            "extra-child"
        } else {
            "edited-child"
        });
        bad(
            &[
                "text",
                "resume",
                &run,
                &destination,
                "--epochs",
                "1",
                "--json",
            ],
            Some("NR-TEXT-113"),
        );
        assert!(!Path::new(&destination).exists());
    }
}

#[test]
fn required_progress_fields_and_coherent_checkpoint_tampering_are_rejected() {
    let work = Work::new();
    let prepared = work.path("prepared");
    let run = work.path("run");
    prepare(&prepared, "adamw", "3", "1");
    ok(&["text", "train", &prepared, &run, "--json"]);
    let original = snapshot(&run);
    // First ensure the independent resealer preserves the normal receipt ID.
    let id = read(&run, "run.json")["run_id"].clone();
    reseal(&run, None);
    assert_eq!(id, read(&run, "run.json")["run_id"]);
    for field in [
        "progress",
        "parent_run_id",
        "parent_receipt_sha256",
        "parent_device",
    ] {
        let mut receipt: Value = serde_json::from_slice(&original["run.json"]).unwrap();
        if field == "progress" {
            receipt.as_object_mut().unwrap().remove(field);
        } else {
            receipt["progress"].as_object_mut().unwrap().remove(field);
        }
        write(&run, "run.json", &receipt);
        bad(&["text", "evaluate", &run, "--json"], None);
    }
    fs::write(Path::new(&run).join("run.json"), &original["run.json"]).unwrap();
    let mut control = read(&run, "training-control.nstate");
    control["payload"]["items"][1]["value"] = json!(2);
    write(&run, "training-control.nstate", &control);
    reseal(&run, Some("training-control.nstate"));
    bad(&["text", "evaluate", &run, "--json"], Some("NR-TEXT-113"));
    for (name, bytes) in &original {
        fs::write(Path::new(&run).join(name), bytes).unwrap();
    }
    let mut state = read(&run, "optimizer.nstate");
    state["payload"]["items"][1]["items"][2]["value"] = json!(999);
    write(&run, "optimizer.nstate", &state);
    reseal(&run, Some("optimizer.nstate"));
    bad(&["text", "evaluate", &run, "--json"], Some("NR-TEXT-113"));
    for (name, bytes) in &original {
        fs::write(Path::new(&run).join(name), bytes).unwrap();
    }
    let mut state = read(&run, "optimizer.nstate");
    let bits = state["payload"]["items"][1]["items"][1]["items"][0]["bits"]
        .as_str()
        .unwrap()
        .to_owned();
    state["payload"]["items"][1]["items"][1]["items"][0]["bits"] =
        json!(format!("bf800000{}", &bits[8..]));
    write(&run, "optimizer.nstate", &state);
    reseal(&run, Some("optimizer.nstate"));
    bad(&["text", "evaluate", &run, "--json"], Some("NR-TEXT-113"));
}

#[cfg(not(feature = "cuda"))]
#[test]
fn explicit_unavailable_resume_device_is_rejected_before_reading_parent() {
    let work = Work::new();
    let missing = work.path("missing-parent");
    let destination = work.path("must-not-publish");
    bad(
        &[
            "text",
            "resume",
            &missing,
            &destination,
            "--epochs",
            "1",
            "--device",
            "cuda",
            "--json",
        ],
        Some("NR-DEVICE-002"),
    );
    assert!(!Path::new(&destination).exists());
}
