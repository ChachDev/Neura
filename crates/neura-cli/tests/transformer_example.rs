use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

struct Fixture {
    directory: PathBuf,
    temporary: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let temporary = std::env::temp_dir().canonicalize().unwrap();
        let suffix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = temporary.join(format!(
            "neura-transformer-example-{}-{suffix}",
            std::process::id()
        ));
        fs::create_dir(&directory).unwrap();
        let directory = directory.canonicalize().unwrap();
        assert_eq!(directory.parent(), Some(temporary.as_path()));
        Self {
            directory,
            temporary,
        }
    }

    fn project(&self, name: &str, continuous: bool) -> PathBuf {
        let directory = self.directory.join(name);
        fs::create_dir(&directory).unwrap();
        for (name, contents) in [
            (
                "model.nr",
                include_str!("../../../examples/transformer_byte/model.nr"),
            ),
            (
                "main.nr",
                include_str!("../../../examples/transformer_byte/main.nr"),
            ),
            (
                "resume.nr",
                include_str!("../../../examples/transformer_byte/resume.nr"),
            ),
            (
                "corpus.txt",
                include_str!("../../../examples/transformer_byte/corpus.txt"),
            ),
        ] {
            let contents = if continuous && name == "main.nr" {
                assert!(contents.contains("range(32)"));
                contents.replace("range(32)", "range(48)")
            } else {
                contents.to_owned()
            };
            fs::write(directory.join(name), contents).unwrap();
        }
        directory
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        if self.directory.parent() == Some(self.temporary.as_path())
            && self.directory.file_name().is_some_and(|name| {
                name.to_string_lossy()
                    .starts_with("neura-transformer-example-")
            })
        {
            let _ = fs::remove_dir_all(&self.directory);
        }
    }
}

fn invoke(command: &str, path: &Path) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_neura"))
        .arg(command)
        .arg(path)
        .arg("--json")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let started = Instant::now();
    loop {
        if child.try_wait().unwrap().is_some() {
            return child.wait_with_output().unwrap();
        }
        if started.elapsed() >= Duration::from_secs(30) {
            let _ = child.kill();
            let output = child.wait_with_output().unwrap();
            panic!(
                "Transformer example exceeded 30 seconds: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        thread::sleep(Duration::from_millis(10));
    }
}

fn successful(command: &str, path: &Path) -> Output {
    let result = invoke(command, path);
    assert!(
        result.status.success(),
        "{}: {}",
        path.display(),
        String::from_utf8_lossy(&result.stderr)
    );
    result
}

fn metric(output: &Output, name: &str) -> f64 {
    String::from_utf8_lossy(&output.stderr)
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .find(|event| event["message_type"] == "metric" && event["name"] == name)
        .unwrap_or_else(|| panic!("missing metric {name}"))["value"]
        .as_f64()
        .unwrap()
}

#[test]
fn byte_transformer_trains_and_fresh_process_resume_matches_continuous_training() {
    let fixture = Fixture::new();
    let split = fixture.project("split", false);
    let continuous = fixture.project("continuous", true);
    let check = successful("check", &split);
    let summary: Value = serde_json::from_slice(&check.stdout).unwrap();
    // Value-dependent ID/epsilon/optimizer checks remain explicit runtime guards.
    assert!(matches!(
        summary["status"].as_str(),
        Some("verified" | "guarded")
    ));
    assert_eq!(summary["diagnostics"], 0);
    successful("check", &split.join("resume.nr"));

    let trained = successful("run", &split);
    let initial = metric(&trained, "initial_probe_loss");
    let after_32 = metric(&trained, "probe_loss");
    assert!(after_32 < initial);
    assert!(String::from_utf8_lossy(&trained.stdout).contains("checkpoint step: 32"));

    let resumed = successful("run", &split.join("resume.nr"));
    let after_48 = metric(&resumed, "probe_loss");
    assert!(after_48 < after_32);
    assert!(String::from_utf8_lossy(&resumed.stdout).contains("resumed checkpoint step: 32"));
    assert!(String::from_utf8_lossy(&resumed.stdout).contains("checkpoint step: 48"));

    successful("run", &continuous);
    let split_state: Value =
        serde_json::from_slice(&fs::read(split.join("checkpoint.neura.json")).unwrap()).unwrap();
    let continuous_state: Value =
        serde_json::from_slice(&fs::read(continuous.join("checkpoint.neura.json")).unwrap())
            .unwrap();
    assert_eq!(
        split_state["state"], continuous_state["state"],
        "Parameters, AdamW moments, step, epoch, seed and cursor must resume exactly"
    );
    assert_eq!(
        fs::read(split.join("model.safetensors")).unwrap(),
        fs::read(continuous.join("model.safetensors")).unwrap()
    );

    let before = fs::read(split.join("checkpoint.neura.json")).unwrap();
    let mut model = fs::read_to_string(split.join("model.nr")).unwrap();
    model.push_str("\n# A changed model source requires a new checkpoint identity.\n");
    fs::write(split.join("model.nr"), model).unwrap();
    let rejected = invoke("run", &split.join("resume.nr"));
    assert_eq!(rejected.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("NR-CHECKPOINT-001"));
    assert_eq!(
        fs::read(split.join("checkpoint.neura.json")).unwrap(),
        before
    );
}
