use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    time::{SystemTime, UNIX_EPOCH},
};
struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "neura-adapters-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    fn base(&self, rope: bool, bpe: bool) -> PathBuf {
        let p = self.path("project");
        let run = self.path("base");
        let mut args = vec![
            "new",
            s(&p),
            "--width",
            "4",
            "--heads",
            "2",
            "--blocks",
            "2",
            "--context",
            "8",
            "--accumulate",
            "2",
        ];
        if rope {
            args.extend(["--architecture", "rope"]);
        }
        if bpe {
            args.extend(["--vocab", "260"]);
        }
        good(&args);
        good(&["train", s(&p), s(&run), "--steps", "1"]);
        run
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}
fn invoke(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_neura"))
        .arg("lm")
        .args(args)
        .arg("--json")
        .env_remove("NEURA_LM_TEST_FAULT")
        .output()
        .unwrap()
}
fn good(args: &[&str]) -> Value {
    let r = invoke(args);
    assert!(
        r.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    serde_json::from_slice(&r.stdout).unwrap()
}
fn json_file(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}
fn checkpoint(path: &Path, step: usize) -> Value {
    json_file(&path.join(format!("generations/{step:010}/checkpoint.nckpt")))
}
fn field<'a>(node: &'a Value, key: &str) -> &'a Value {
    node["value"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["value"][0]["value"] == key)
        .map(|p| &p["value"][1])
        .unwrap()
}

#[test]
fn adapter_only_updates_preserve_base_resume_exactly_and_merge_standalone() {
    let f = Fixture::new();
    let base = f.base(false, false);
    let project = f.path("adapter");
    let created = good(&[
        "adapt",
        s(&base),
        s(&project),
        "--rank",
        "2",
        "--alpha",
        "4",
    ]);
    assert_eq!(created["trainable_parameters"], 64);
    assert_eq!(created["optimizer_includes_base"], false);
    let plan = good(&["plan", s(&project)]);
    assert_eq!(plan["adamw_moment_bytes"], 512);
    let zero = f.path("zero-adapter");
    good(&["train", s(&project), s(&zero), "--steps", "0"]);
    assert_eq!(
        good(&["evaluate", s(&base)])["mean_token_nll"],
        good(&["evaluate", s(&zero)])["mean_token_nll"]
    );
    let full = f.path("full");
    let part = f.path("part");
    let resumed = f.path("resumed");
    good(&["train", s(&project), s(&full), "--steps", "2"]);
    good(&["train", s(&project), s(&part), "--steps", "1"]);
    good(&["resume", s(&part), s(&resumed), "--steps", "1"]);
    assert_eq!(checkpoint(&full, 2), checkpoint(&resumed, 2));
    let initial = checkpoint(&full, 0);
    let trained = checkpoint(&full, 2);
    let frozen = json_file(&project.join("base.nckpt"));
    assert_eq!(
        field(&initial["state"]["value"][1], "base"),
        &frozen["state"]
    );
    assert_eq!(
        field(&trained["state"]["value"][1], "base"),
        &frozen["state"]
    );
    assert_ne!(
        field(&initial["state"]["value"][1], "adapter"),
        field(&trained["state"]["value"][1], "adapter")
    );
    let initial_b = field(
        field(
            field(field(&initial["state"]["value"][1], "adapter"), "block0"),
            "value",
        ),
        "b",
    );
    let trained_b = field(
        field(
            field(field(&trained["state"]["value"][1], "adapter"), "block0"),
            "value",
        ),
        "b",
    );
    assert_ne!(
        initial_b, trained_b,
        "B starts at zero, so weight decay alone cannot change it"
    );
    // Both moment trees contain block0/block1 directly, never the frozen base.
    for moment in 0..2 {
        let m = &trained["state"]["value"][2]["value"][moment];
        assert_eq!(m["value"].as_array().unwrap().len(), 2);
        assert_eq!(m["value"][0]["value"][0]["value"], "block0");
    }
    let before = good(&["evaluate", s(&full)]);
    let merged = f.path("merged");
    let report = good(&["merge", s(&full), s(&merged)]);
    assert_eq!(report["optimizer_reset"], true);
    assert!(!merged.join("base.nckpt").exists());
    let after = good(&["evaluate", s(&merged)]);
    assert_eq!(before["mean_token_nll"], after["mean_token_nll"]);
    let a = good(&[
        "generate",
        s(&full),
        "--prompt",
        "Ne",
        "--tokens",
        "12",
        "--temperature",
        "0",
    ]);
    let b = good(&[
        "generate",
        s(&merged),
        "--prompt",
        "Ne",
        "--tokens",
        "12",
        "--temperature",
        "0",
    ]);
    assert_eq!(a["generated_tokens"], b["generated_tokens"]);
    let further = f.path("merged-more");
    good(&["resume", s(&merged), s(&further), "--steps", "1"]);
    // Editing the pinned frozen base is rejected before creating a new run.
    fs::write(project.join("base.nckpt"), b"{}").unwrap();
    let bad = f.path("bad");
    assert!(
        !invoke(&["train", s(&project), s(&bad), "--steps", "1"])
            .status
            .success()
    );
    assert!(!bad.exists());
}

#[test]
fn rope_bpe_adaptation_keeps_tokenizer_provenance_with_a_new_corpus() {
    let f = Fixture::new();
    let base = f.base(true, true);
    let corpus = f.path("adapt.jsonl");
    let docs = [
        json!({"split":"train","text":"New adaptation document and new words for learning."}),
        json!({"split":"validation","text":"Independent validation for adapters."}),
        json!({"split":"test","text":"Separate final adapter test."}),
    ];
    fs::write(
        &corpus,
        docs.iter().map(|d| format!("{d}\n")).collect::<String>(),
    )
    .unwrap();
    let project = f.path("adapter");
    good(&[
        "adapt",
        s(&base),
        s(&project),
        "--rank",
        "2",
        "--corpus",
        s(&corpus),
    ]);
    let original = json_file(&base.join("tokenizer.json"));
    let adapted = json_file(&project.join("tokenizer.json"));
    assert_eq!(original["tokenizer"], adapted["tokenizer"]);
    assert_eq!(
        original["training_split_sha256"],
        adapted["training_split_sha256"]
    );
    assert_ne!(
        adapted["active_corpus_train_sha256"],
        adapted["training_split_sha256"]
    );
    let run = f.path("trained");
    good(&["train", s(&project), s(&run), "--steps", "1"]);
    good(&["evaluate", s(&run)]);
    let merged = f.path("merged");
    good(&["merge", s(&run), s(&merged)]);
    good(&["evaluate", s(&merged)]);
}

#[test]
fn rope_long_context_trains_and_invalid_attention_shapes_fail_before_output() {
    let f = Fixture::new();
    let p = f.path("long");
    let run = f.path("run");
    good(&[
        "new",
        s(&p),
        "--architecture",
        "rope",
        "--context",
        "256",
        "--width",
        "4",
        "--heads",
        "1",
        "--accumulate",
        "1",
    ]);
    let plan = good(&["plan", s(&p)]);
    assert_eq!(plan["context"], 256);
    assert_eq!(plan["architecture"], "rope");
    good(&["train", s(&p), s(&run), "--steps", "1"]);
    let result = good(&["evaluate", s(&run), "--batch-size", "2"]);
    assert!(result["mean_token_nll"].as_f64().unwrap().is_finite());
    let too_large = f.path("too-large");
    assert!(
        !invoke(&[
            "new",
            s(&too_large),
            "--architecture",
            "rope",
            "--context",
            "2048",
            "--heads",
            "2"
        ])
        .status
        .success()
    );
    assert!(!too_large.exists());
    let odd = f.path("odd");
    assert!(
        !invoke(&[
            "new",
            s(&odd),
            "--architecture",
            "rope",
            "--width",
            "6",
            "--heads",
            "2"
        ])
        .status
        .success()
    );
    assert!(!odd.exists());
}

#[test]
fn merged_full_optimizer_budget_is_checked_before_creating_output() {
    let f = Fixture::new();
    let base_project = f.path("modern-base-project");
    let base_run = f.path("modern-base-run");
    good(&[
        "new",
        s(&base_project),
        "--architecture",
        "modern",
        "--width",
        "128",
        "--heads",
        "4",
        "--kv-heads",
        "1",
        "--context",
        "2",
        "--blocks",
        "1",
        "--tie-embeddings",
        "on",
        "--memory-budget-mib",
        "16",
    ]);
    good(&[
        "train",
        s(&base_project),
        s(&base_run),
        "--steps",
        "0",
        "--device",
        "portable-cpu",
    ]);
    let adapter_project = f.path("small-budget-adapter");
    good(&[
        "adapt",
        s(&base_run),
        s(&adapter_project),
        "--rank",
        "1",
        "--alpha",
        "1",
        "--device",
        "portable-cpu",
    ]);
    let config_path = adapter_project.join("config.json");
    let mut config = json_file(&config_path);
    config["resources"]["memory_budget_mib"] = json!(1);
    fs::write(&config_path, serde_json::to_vec_pretty(&config).unwrap()).unwrap();
    let adapter_run = f.path("small-budget-run");
    good(&[
        "train",
        s(&adapter_project),
        s(&adapter_run),
        "--steps",
        "0",
        "--device",
        "portable-cpu",
    ]);
    let destination = f.path("must-not-exist");
    let result = invoke(&[
        "merge",
        s(&adapter_run),
        s(&destination),
        "--device",
        "portable-cpu",
    ]);
    assert!(!result.status.success());
    assert!(
        String::from_utf8_lossy(&result.stderr).contains("training tensor storage"),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(
        !destination.exists(),
        "merge must validate its full optimizer budget before writing output"
    );
}
