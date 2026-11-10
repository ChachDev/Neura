use serde_json::Value;
use std::{
    fs,
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

struct Fixture {
    directory: PathBuf,
    source: PathBuf,
}

impl Fixture {
    fn new(text: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!(
            "neura-output-{}-{unique}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&directory).unwrap();
        let source = directory.join("main.nr");
        fs::write(&source, text).unwrap();
        Self { directory, source }
    }

    fn spawn(&self, command: &str) -> Child {
        Command::new(env!("CARGO_BIN_EXE_neura"))
            .arg(command)
            .arg(&self.source)
            .arg("--json")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.source);
        let _ = fs::remove_dir(&self.directory);
    }
}

fn large_check_error() -> Fixture {
    // A large diagnostic cannot fit in the child pipe before its reader closes,
    // avoiding a scheduling race where a short-lived CLI already wrote and exited.
    Fixture::new(&format!(
        "fn main() -> unit:\n    let x = missing_{}\n",
        "x".repeat(512 * 1024)
    ))
}

fn assert_output_error(mut child: Child) {
    drop(child.stdout.take().expect("piped stdout"));
    let output = child.wait_with_output().unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    let diagnostic: Value = serde_json::from_slice(&output.stderr).unwrap();
    assert_eq!(diagnostic["message_type"], "diagnostic");
    assert_eq!(diagnostic["schema_version"], 1);
    assert_eq!(diagnostic["code"], "NR-IO-006");
    assert_eq!(diagnostic["phase"], "load");
    assert!(diagnostic["primary_span"].is_null());
}

#[test]
fn broken_check_stdout_is_an_io_error_with_a_json_diagnostic() {
    let fixture = large_check_error();
    assert_output_error(fixture.spawn("check"));
}

#[test]
fn broken_program_stdout_uses_the_same_io_error_contract() {
    let fixture = Fixture::new(&format!(
        "fn main() -> unit:\n    print(\"{}\")\n",
        "x".repeat(512 * 1024)
    ));
    assert_output_error(fixture.spawn("run"));
}

#[test]
fn closed_stderr_does_not_panic_when_reporting_an_output_error() {
    let fixture = large_check_error();
    let mut child = fixture.spawn("check");
    drop(child.stdout.take().expect("piped stdout"));
    drop(child.stderr.take().expect("piped stderr"));
    assert_eq!(child.wait().unwrap().code(), Some(2));
}

#[test]
fn broken_metric_stderr_preserves_cli_io_exit_code() {
    let fixture = Fixture::new(&format!(
        "fn main() -> unit:\n    emit_metric(\"{}\", 0.5, 1)\n",
        "x".repeat(512 * 1024)
    ));
    let mut child = fixture.spawn("run");
    drop(child.stderr.take().expect("piped stderr"));
    let output = child.wait_with_output().unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
}
