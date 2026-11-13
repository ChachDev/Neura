use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "neura-lm-data-cache-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    fn project(&self) -> PathBuf {
        let corpus = self.path("input.jsonl");
        let documents = [
            json!({"split":"train","text":"abab abab abcdef repeated training document"}),
            json!({"split":"train","text":"a second abab document with independent words"}),
            json!({"split":"validation","text":"validation document held apart from training"}),
            json!({"split":"test","text":"test document for a final held-out evaluation"}),
        ];
        fs::write(
            &corpus,
            documents
                .iter()
                .map(|d| format!("{d}\n"))
                .collect::<String>(),
        )
        .unwrap();
        let project = self.path("project");
        good(&[
            "new",
            s(&project),
            "--corpus",
            s(&corpus),
            "--vocab",
            "264",
            "--width",
            "4",
            "--context",
            "8",
            "--heads",
            "2",
            "--accumulate",
            "2",
        ]);
        project
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn s(path: &Path) -> &str {
    path.to_str().unwrap()
}
fn cache(project: &Path) -> PathBuf {
    project.join(".documents.jsonl.neura-token-cache")
}
fn good(args: &[&str]) -> Value {
    let mut child = Command::new(env!("CARGO_BIN_EXE_neura"))
        .arg("lm")
        .args(args)
        .arg("--json")
        .env_remove("NEURA_LM_TEST_FAULT")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let started = Instant::now();
    while child.try_wait().unwrap().is_none() {
        if started.elapsed() > Duration::from_secs(90) {
            let _ = child.kill();
            let output = child.wait_with_output().unwrap();
            panic!(
                "LM cache test timed out: {args:?}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        thread::sleep(Duration::from_millis(10));
    }
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}
fn checkpoint(run: &Path, step: u64) -> Vec<u8> {
    fs::read(run.join(format!("generations/{step:010}/checkpoint.nckpt"))).unwrap()
}

#[test]
fn fresh_process_cache_rebuild_preserves_identity_and_exact_resume() {
    let fixture = Fixture::new();
    let project = fixture.project();
    let before = good(&["plan", s(&project)]);
    let original = fs::read(cache(&project)).unwrap();
    let mut damaged = original.clone();
    *damaged.last_mut().unwrap() ^= 1;
    fs::write(cache(&project), damaged).unwrap();
    let after = good(&["plan", s(&project)]);
    assert_eq!(before["identity"], after["identity"]);
    assert_eq!(fs::read(cache(&project)).unwrap(), original);

    let full = fixture.path("full");
    let part = fixture.path("part");
    let resumed = fixture.path("resumed");
    good(&["train", s(&project), s(&full), "--steps", "4"]);
    good(&["train", s(&project), s(&part), "--steps", "2"]);
    fs::remove_file(cache(&part)).unwrap();
    good(&["resume", s(&part), s(&resumed), "--steps", "2"]);
    assert_eq!(checkpoint(&full, 4), checkpoint(&resumed, 4));
    assert_eq!(fs::read(cache(&resumed)).unwrap(), original);
    let metrics = good(&["evaluate", s(&resumed), "--split", "validation"]);
    assert!(metrics["mean_token_nll"].as_f64().unwrap().is_finite());
}

#[test]
fn blocked_cache_destination_keeps_source_workflow_usable() {
    let fixture = Fixture::new();
    let project = fixture.project();
    let before = good(&["plan", s(&project)]);
    fs::remove_file(cache(&project)).unwrap();
    fs::create_dir(cache(&project)).unwrap();
    let after = good(&["plan", s(&project)]);
    assert_eq!(before["identity"], after["identity"]);
    assert!(cache(&project).is_dir());
    let run = fixture.path("run");
    good(&["train", s(&project), s(&run), "--steps", "1"]);
    assert!(cache(&project).is_dir());
    let metrics = good(&["evaluate", s(&run), "--split", "test"]);
    assert!(metrics["mean_token_nll"].as_f64().unwrap().is_finite());
}
