use serde_json::Value;
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT: AtomicU64 = AtomicU64::new(0);
struct Fixture(PathBuf);
impl Fixture {
    fn new(text: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "neura-cli-stream-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        fs::write(path.join("main.nr"), text).unwrap();
        Self(path)
    }
    fn run(&self, arguments: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_neura"))
            .current_dir(&self.0)
            .args(["run", "main.nr", "--json"])
            .args(arguments)
            .output()
            .unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        for name in ["main.nr", "report.json"] {
            let _ = fs::remove_file(self.0.join(name));
        }
        let _ = fs::remove_dir(&self.0);
    }
}
fn messages(output: &Output) -> Vec<Value> {
    String::from_utf8_lossy(&output.stderr)
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[test]
fn progress_and_metrics_survive_runtime_error_without_publishing_success_report() {
    let fixture = Fixture::new(
        "fn main() -> unit:\n    print(\"epoch started\")\n    emit_metric(\"train.loss\", 0.25, 3)\n    assert(false, \"training stopped\")\n",
    );
    let output = fixture.run(&["--device", "cpu", "--execution-report", "report.json"]);
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(output.stdout, b"epoch started\n");
    let events = messages(&output);
    assert_eq!(events.len(), 3);
    assert_eq!(events[0]["message_type"], "execution_device");
    assert_eq!(events[0]["device"]["selected"], "cpu");
    assert_eq!(events[1]["message_type"], "metric");
    assert_eq!(events[1]["name"], "train.loss");
    assert_eq!(events[1]["value"], 0.25);
    assert_eq!(events[1]["step"], 3);
    assert_eq!(events[2]["code"], "NR-RUNTIME-014");
    assert!(!fixture.0.join("report.json").exists());
}

#[test]
fn metric_function_remains_callable_and_success_report_records_actual_limits() {
    let fixture = Fixture::new(
        "fn metric() -> str:\n    return \"accuracy\"\nfn main() -> unit:\n    print(metric())\n    emit_metric(metric(), 0.75, 1)\n    print(sum(zeros(4)))\n",
    );
    let output = fixture.run(&[
        "--max-tensor-elements",
        "4",
        "--max-total-tensor-elements",
        "100",
        "--execution-report",
        "report.json",
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.stdout, b"accuracy\n0\n");
    assert_eq!(messages(&output).len(), 1);
    assert_eq!(messages(&output)[0]["message_type"], "metric");
    let report: Value =
        serde_json::from_slice(&fs::read(fixture.0.join("report.json")).unwrap()).unwrap();
    assert_eq!(report["status"], "success");
    assert_eq!(report["synchronized"], true);
    assert_eq!(report["device"]["selected"], "cpu");
    assert_eq!(report["limits"]["max_total_elements"], 100);
    assert_eq!(report["limits"]["max_tensor_elements"], 4);
    assert_eq!(
        report["timing_scope"],
        "synchronized_main_execution_excluding_device_initialization"
    );
}

#[test]
fn tensor_budget_and_total_alias_do_not_bypass_other_limits() {
    let fixture = Fixture::new("fn main() -> unit:\n    print(zeros(4))\n");
    let limited = fixture.run(&["--max-tensor-elements", "3"]);
    assert_eq!(limited.status.code(), Some(1));
    assert!(limited.stdout.is_empty());
    assert_eq!(messages(&limited)[0]["code"], "NR-RUNTIME-003");
    for flag in ["--max-total-elements", "--max-total-tensor-elements"] {
        let limited = fixture.run(&[flag, "3", "--max-tensor-elements", "100"]);
        assert_eq!(limited.status.code(), Some(1));
        assert_eq!(messages(&limited)[0]["code"], "NR-RUNTIME-003");
    }
    for args in [
        vec![
            "--max-total-elements",
            "100",
            "--max-total-tensor-elements",
            "200",
        ],
        vec!["--max-tensor-elements", "0"],
        vec!["--max-tensor-elements", "-1"],
        vec!["--max-tensor-elements", "4", "--max-tensor-elements", "8"],
    ] {
        let rejected = fixture.run(&args);
        assert_eq!(rejected.status.code(), Some(2), "{args:?}");
        assert_eq!(messages(&rejected)[0]["code"], "NR-CLI-001");
        assert!(rejected.stdout.is_empty());
    }
}

#[test]
fn human_shape_guards_show_original_file_and_line() {
    let output = Command::new(env!("CARGO_BIN_EXE_neura"))
        .args([
            "check",
            concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/modular"),
        ])
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    let guards = stdout
        .lines()
        .filter(|line| line.contains("runtime guard:"))
        .collect::<Vec<_>>();
    assert!(!guards.is_empty(), "{stdout}");
    assert!(
        guards
            .iter()
            .all(|line| line.contains(".nr:") && !line.contains("::")),
        "{stdout}"
    );
}
