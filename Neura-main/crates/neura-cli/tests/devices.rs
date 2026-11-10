use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT: AtomicU64 = AtomicU64::new(0);
fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_owned()
}
struct Fixture {
    path: PathBuf,
    parent: PathBuf,
}
impl Fixture {
    fn new() -> Self {
        let parent = root().join("target").canonicalize().unwrap();
        let path = parent.join(format!(
            "device-cli-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self { path, parent }
    }
    fn arg(&self, name: &str) -> String {
        self.path.join(name).to_string_lossy().into_owned()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if self.path.parent() == Some(self.parent.as_path())
            && self.path.canonicalize().ok().as_deref() == Some(self.path.as_path())
            && self
                .path
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("device-cli-"))
        {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}
fn invoke(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_neura"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}
fn success(args: &[&str]) -> Output {
    let output = invoke(args);
    assert!(
        output.status.success(),
        "{args:?}: {} {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    output
}
fn json_success(args: &[&str]) -> Value {
    let output = success(args);
    assert!(
        output.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn legacy_stdout_is_unchanged_and_explicit_device_report_is_separate_and_no_replace() {
    let fixture = Fixture::new();
    let source = fixture.arg("main.nr");
    let report = fixture.arg("report.json");
    fs::write(&source, "fn main() -> unit:\n    print(17)\n").unwrap();
    let legacy = success(&["run", &source, "--json"]);
    assert_eq!(legacy.stdout, b"17\n");
    assert!(legacy.stderr.is_empty());
    let explicit = success(&[
        "run",
        &source,
        "--json",
        "--device",
        "cpu",
        "--execution-report",
        &report,
    ]);
    assert_eq!(explicit.stdout, legacy.stdout);
    let metadata: Value = serde_json::from_slice(&explicit.stderr).unwrap();
    assert_eq!(metadata["message_type"], "execution_device");
    assert_eq!(metadata["device"]["selected"], "cpu");
    let bytes = fs::read(&report).unwrap();
    let value: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(value["status"], "success");
    assert_eq!(value["device"], metadata["device"]);
    assert_eq!(value["synchronized"], true);
    assert!(
        value["elapsed_ms"]
            .as_f64()
            .is_some_and(|time| time.is_finite() && time >= 0.0)
    );
    assert_eq!(
        value["timing_scope"],
        "synchronized_main_execution_excluding_device_initialization"
    );
    assert_eq!(value["limits"]["max_steps"], 1_000_000);
    assert!(value.get("peak_vram").is_none());
    // Existing report rejection is before any user program I/O.
    fs::write(
        &source,
        "fn main() -> unit:\n    save_state(\"must-not-exist.nstate\", 1)\n",
    )
    .unwrap();
    let repeated = invoke(&["run", &source, "--execution-report", &report, "--json"]);
    assert!(!repeated.status.success());
    assert!(!fixture.path.join("must-not-exist.nstate").exists());
    assert_eq!(fs::read(&report).unwrap(), bytes);
    assert!(fs::read_dir(&fixture.path).unwrap().all(|e| {
        !e.unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".neura-text-")
    }));
}

#[test]
fn doctor_describes_selection_and_auto_fallback_without_claiming_gpu_availability() {
    let cpu = json_success(&["doctor", "--device", "cpu", "--json"]);
    assert_eq!(cpu["message_type"], "device_info");
    assert_eq!(cpu["device"]["requested"], "cpu");
    assert_eq!(cpu["device"]["selected"], "cpu");
    assert_eq!(cpu["device"]["backend"], "candle-cpu");
    let auto = json_success(&["doctor", "--json"]);
    assert_eq!(auto["device"]["requested"], "auto");
    match auto["device"]["selected"].as_str().unwrap() {
        "cpu" => assert!(
            auto["device"]["fallback_reason"]
                .as_str()
                .is_some_and(|reason| !reason.is_empty())
        ),
        "cuda" => {
            assert!(auto["device"]["fallback_reason"].is_null());
            assert_eq!(auto["device"]["ordinal"], 0);
        }
        other => panic!("unknown selected device {other}"),
    }
    for value in ["gpu", "cuda:-1", "cuda:2147483648", "cuda:"] {
        let invalid = invoke(&["doctor", "--device", value, "--json"]);
        assert!(!invalid.status.success());
        assert!(invalid.stdout.is_empty());
        let diagnostic: Value = serde_json::from_slice(&invalid.stderr).unwrap();
        assert_eq!(diagnostic["code"], "NR-DEVICE-001");
    }
}

#[cfg(not(feature = "cuda"))]
#[test]
fn unavailable_strict_cuda_does_not_execute_user_program_or_publish_training() {
    let fixture = Fixture::new();
    let source = fixture.arg("main.nr");
    let report = fixture.arg("report.json");
    fs::write(
        &source,
        "fn main() -> unit:\n    save_state(\"must-not-exist.nstate\", 1)\n",
    )
    .unwrap();
    let output = invoke(&[
        "run",
        &source,
        "--device",
        "cuda:0",
        "--execution-report",
        &report,
        "--json",
    ]);
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    let diagnostic: Value = serde_json::from_slice(&output.stderr).unwrap();
    assert_eq!(diagnostic["code"], "NR-DEVICE-002");
    assert!(!fixture.path.join("must-not-exist.nstate").exists());
    assert!(!Path::new(&report).exists());
    let prepared = fixture.arg("absent-prepared");
    let run = fixture.arg("run");
    let output = invoke(&[
        "text", "train", &prepared, &run, "--device", "cuda", "--json",
    ]);
    let diagnostic: Value = serde_json::from_slice(&output.stderr).unwrap();
    assert_eq!(diagnostic["code"], "NR-DEVICE-002");
    assert!(!Path::new(&run).exists());
}

#[test]
fn text_run_records_actual_device_and_inference_defaults_to_saved_selection() {
    let fixture = Fixture::new();
    let prepared = fixture.arg("prepared");
    let run = fixture.arg("run");
    json_success(&[
        "text",
        "prepare",
        "examples/text_classification/labeled.json",
        &prepared,
        "--epochs",
        "1",
        "--batch",
        "64",
        "--json",
    ]);
    let trained = json_success(&["text", "train", &prepared, &run, "--json"]);
    assert_eq!(trained["device"]["requested"], "cpu");
    assert_eq!(trained["device"]["selected"], "cpu");
    let receipt_path = Path::new(&run).join("run.json");
    let receipt_bytes = fs::read(&receipt_path).unwrap();
    let receipt: Value = serde_json::from_slice(&receipt_bytes).unwrap();
    assert_eq!(receipt["schema_version"], 5);
    assert_eq!(receipt["workflow_version"], "neura-text-v5");
    assert_eq!(receipt["generation_settings"]["schema_version"], 4);
    assert_eq!(
        receipt["generation_settings"]["generated_trainer_version"],
        1
    );
    assert_eq!(receipt["generation_settings"]["accumulation_steps"], 1);
    assert_eq!(receipt["device"], trained["device"]);
    assert!(receipt.get("training_elapsed_ms").is_none());
    let evaluated = json_success(&["text", "evaluate", &run, "--json"]);
    assert_eq!(evaluated["device"]["selected"], "cpu");
    assert_eq!(evaluated["recorded_device"], receipt["device"]);
    assert_eq!(evaluated["device_override"], false);
    let overridden = json_success(&["text", "evaluate", &run, "--device", "cpu", "--json"]);
    assert_eq!(overridden["device_override"], true);
    assert_eq!(overridden["metrics"], evaluated["metrics"]);
    let proposals = fixture.arg("proposals.jsonl");
    let suggested = json_success(&[
        "text",
        "suggest",
        &run,
        "examples/text_classification/unlabeled.json",
        &proposals,
        "--device",
        "cpu",
        "--json",
    ]);
    assert_eq!(suggested["device_override"], true);
    assert_eq!(suggested["recorded_device"], receipt["device"]);
    assert_eq!(fs::read(receipt_path).unwrap(), receipt_bytes);
    let auto_run = fixture.arg("auto-run");
    let auto = json_success(&[
        "text", "train", &prepared, &auto_run, "--device", "auto", "--json",
    ]);
    assert_eq!(auto["device"]["requested"], "auto");
    let auto_eval = json_success(&["text", "evaluate", &auto_run, "--json"]);
    assert_eq!(auto_eval["device"]["selected"], auto["device"]["selected"]);
    assert_eq!(
        auto_eval["device"]["requested"],
        if auto["device"]["selected"] == "cpu" {
            "cpu"
        } else {
            "cuda:0"
        }
    );
    assert_eq!(auto_eval["recorded_device"], auto["device"]);
}
