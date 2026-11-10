use std::{
    fs,
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};
static NEXT: AtomicU64 = AtomicU64::new(0);

#[test]
fn printed_progress_and_json_metrics_survive_a_later_runtime_error() {
    let directory = std::env::temp_dir().join(format!(
        "neura-cli-stream-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&directory).unwrap();
    let file = directory.join("main.nr");
    fs::write(&file,"fn main() -> unit:\n    print(\"epoch started\")\n    metric(\"train.loss\", 0.25, 3)\n    assert(false, \"training stopped\")\n").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_neura"))
        .args(["run", file.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(String::from_utf8(output.stdout).unwrap(), "epoch started\n");
    let text = String::from_utf8(output.stderr).unwrap();
    let events = text
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(events.len(), 2);
    assert_eq!(events[0]["message_type"], "metric");
    assert_eq!(events[0]["name"], "train.loss");
    assert_eq!(events[0]["value"], 0.25);
    assert_eq!(events[0]["step"], 3);
    assert_eq!(events[1]["code"], "NR-RUNTIME-014");
    let _ = fs::remove_dir_all(directory);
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
