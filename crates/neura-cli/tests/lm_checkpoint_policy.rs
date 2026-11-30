use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "neura-lm-policy-{}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    fn project(&self) -> PathBuf {
        let path = self.path("project");
        let corpus = self.path("corpus.jsonl");
        fs::write(&corpus, "{\"split\":\"train\",\"text\":\"abcdefghijk\"}\n{\"split\":\"validation\",\"text\":\"validation\"}\n{\"split\":\"test\",\"text\":\"testing\"}\n").unwrap();
        good(&[
            "new",
            s(&path),
            "--corpus",
            s(&corpus),
            "--width",
            "2",
            "--context",
            "4",
            "--accumulate",
            "1",
        ]);
        path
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
fn invoke(args: &[&str], fault: Option<&str>) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_neura"));
    c.arg("lm")
        .args(args)
        .arg("--json")
        .env_remove("NEURA_LM_TEST_FAULT");
    if let Some(fault) = fault {
        c.env("NEURA_LM_TEST_FAULT", fault);
    }
    c.output().unwrap()
}
fn good(args: &[&str]) -> Value {
    let output = invoke(args, None);
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}
fn manifest(path: &Path, step: u64) -> Vec<u8> {
    fs::read(path.join(format!("generations/{step:010}/checkpoint.nckpt"))).unwrap()
}
fn generations(path: &Path) -> Vec<u64> {
    let mut steps = fs::read_dir(path.join("generations"))
        .unwrap()
        .map(|entry| entry.unwrap())
        .filter(|entry| entry.path().join("generation.json").is_file())
        .map(|entry| entry.file_name().to_str().unwrap().parse().unwrap())
        .collect::<Vec<_>>();
    steps.sort();
    steps
}

#[test]
fn sparse_checkpoints_retention_and_resume_preserve_exact_cpu_state() {
    let f = Fixture::new();
    let project = f.project();
    let full = f.path("full");
    let sparse = f.path("sparse");
    good(&["train", s(&project), s(&full), "--steps", "7"]);
    let result = good(&[
        "train",
        s(&project),
        s(&sparse),
        "--steps",
        "7",
        "--checkpoint-every",
        "3",
        "--keep-last",
        "2",
    ]);
    assert_eq!(generations(&sparse), vec![6, 7]);
    assert_eq!(result["pruned_generations"], json!([0, 3]));
    assert_eq!(result["checkpoints_written"], 4);
    assert_eq!(manifest(&sparse, 7), manifest(&full, 7));
    assert_eq!(generations(&full), (0..=7).collect::<Vec<_>>());
    let resumed = f.path("resumed");
    let eight = f.path("eight");
    let result = good(&["resume", s(&sparse), s(&resumed), "--steps", "1"]);
    assert_eq!(result["checkpoint_every"], 3);
    assert_eq!(result["keep_last"], 2);
    assert_eq!(result["parent"]["step"], 7);
    assert_eq!(result["parent"]["device_changed"], false);
    good(&["train", s(&project), s(&eight), "--steps", "8"]);
    assert_eq!(manifest(&resumed, 8), manifest(&eight, 8));
    // Completed-run recovery also validates payloads and does zero updates.
    let recovered = f.path("recovered");
    let result = good(&["recover", s(&sparse), s(&recovered)]);
    assert_eq!(result["updates_executed"], 0);
    assert_eq!(manifest(&recovered, 7), manifest(&full, 7));
}

#[test]
fn interruption_between_saves_and_corrupt_latest_replay_deterministically() {
    let f = Fixture::new();
    let project = f.project();
    let full = f.path("full");
    good(&["train", s(&project), s(&full), "--steps", "5"]);
    for fault in ["after_update:4", "before_publish:3", "after_publish:3"] {
        let label = fault.replace(':', "-");
        let broken = f.path(&label);
        let output = invoke(
            &[
                "train",
                s(&project),
                s(&broken),
                "--steps",
                "5",
                "--checkpoint-every",
                "3",
                "--keep-last",
                "2",
            ],
            Some(fault),
        );
        assert!(!output.status.success());
        let recovered = f.path(&format!("{label}-recovered"));
        let result = good(&["recover", s(&broken), s(&recovered)]);
        assert_eq!(
            result["resumed_from_step"],
            if fault == "before_publish:3" { 0 } else { 3 }
        );
        assert_eq!(manifest(&recovered, 5), manifest(&full, 5));
    }
    let sparse = f.path("sparse");
    good(&[
        "train",
        s(&project),
        s(&sparse),
        "--steps",
        "5",
        "--checkpoint-every",
        "3",
        "--keep-last",
        "2",
    ]);
    fs::write(
        sparse.join("generations/0000000005/checkpoint.nckpt"),
        "broken",
    )
    .unwrap();
    let recovered = f.path("recovered");
    let result = good(&["recover", s(&sparse), s(&recovered)]);
    assert_eq!(result["resumed_from_step"], 3);
    assert_eq!(manifest(&recovered, 5), manifest(&full, 5));
}

#[test]
fn explicit_cpu_inference_and_migration_can_open_foreign_device_metadata() {
    let f = Fixture::new();
    let project = f.project();
    let run = f.path("run");
    good(&["train", s(&project), s(&run), "--steps", "1"]);
    let before = good(&["evaluate", s(&run)]);
    // This is a metadata/selection regression, NOT a CUDA numerical test.
    let path = run.join("run.json");
    let mut record: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    record["device"] = json!({"requested":"cuda:0","selected":"cuda","ordinal":0,"fallback_reason":null,"cuda_compiled":true,"backend":"candle-cuda"});
    fs::write(&path, serde_json::to_vec_pretty(&record).unwrap()).unwrap();
    let after = good(&["evaluate", s(&run), "--device", "cpu"]);
    assert_eq!(after["mean_token_nll"], before["mean_token_nll"]);
    assert_eq!(after["device"]["selected"], "cpu");
    assert_eq!(after["training_device"]["selected"], "cuda");
    let result = good(&[
        "generate",
        s(&run),
        "--prompt",
        "a",
        "--tokens",
        "1",
        "--device",
        "cpu",
    ]);
    assert_eq!(result["training_device"]["selected"], "cuda");
    let migrated = f.path("migrated");
    let result = good(&[
        "resume",
        s(&run),
        s(&migrated),
        "--steps",
        "1",
        "--device",
        "cpu",
    ]);
    assert_eq!(result["parent"]["device_changed"], true);
    assert_eq!(result["parent"]["device"]["selected"], "cuda");
    good(&["evaluate", s(&migrated)]);
    assert_eq!(
        serde_json::from_slice::<Value>(&fs::read(path).unwrap()).unwrap(),
        record
    );
}

#[test]
fn checkpoint_policy_edges_are_bounded_and_final_save_is_mandatory() {
    let f = Fixture::new();
    let project = f.project();
    for (index, policy) in [
        ("--checkpoint-every", "0"),
        ("--checkpoint-every", "100001"),
        ("--keep-last", "1"),
        ("--keep-last", "100002"),
    ]
    .iter()
    .enumerate()
    {
        let run = f.path(&format!("invalid-{index}"));
        assert!(
            !invoke(&["train", s(&project), s(&run), policy.0, policy.1], None)
                .status
                .success()
        );
        assert!(!run.exists());
    }
    for steps in [0, 1] {
        let run = f.path(&format!("steps-{steps}"));
        good(&[
            "train",
            s(&project),
            s(&run),
            "--steps",
            &steps.to_string(),
            "--checkpoint-every",
            "100000",
        ]);
        assert_eq!(
            generations(&run),
            if steps == 0 { vec![0] } else { vec![0, 1] }
        );
    }
}
