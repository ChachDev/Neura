use serde_json::{Value, json};
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "neura-lm-scaling-{}-{}",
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
    fn corpus(&self, name: &str, heldout: &str) -> PathBuf {
        let path = self.path(name);
        let documents = [
            json!({"split":"train","group_id":"training-source","text":"abab abab abab abcdef unique train words"}),
            json!({"split":"train","group_id":"training-source","text":"abab abab zz repetition second training document"}),
            json!({"split":"validation","group_id":"validation-source","text":format!("validation {heldout} independent document")}),
            json!({"split":"test","group_id":"test-source","text":format!("test {heldout} another held-out document")}),
        ];
        fs::write(
            &path,
            documents
                .iter()
                .map(|doc| format!("{doc}\n"))
                .collect::<String>(),
        )
        .unwrap();
        path
    }
    fn project(&self, name: &str, corpus: &Path, bpe: bool) -> PathBuf {
        let path = self.path(name);
        let mut args = vec![
            "new",
            s(&path),
            "--corpus",
            s(corpus),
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
        if bpe {
            args.extend(["--vocab", "268"]);
        }
        good(&args);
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
fn invoke(args: &[&str]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_neura"))
        .arg("lm")
        .args(args)
        .arg("--json")
        .env_remove("NEURA_LM_TEST_FAULT")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let start = Instant::now();
    loop {
        if child.try_wait().unwrap().is_some() {
            return child.wait_with_output().unwrap();
        }
        if start.elapsed() > Duration::from_secs(90) {
            let _ = child.kill();
            let output = child.wait_with_output().unwrap();
            panic!(
                "LM command timed out: {args:?}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        thread::sleep(Duration::from_millis(10));
    }
}
fn good(args: &[&str]) -> Value {
    let output = invoke(args);
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-5 + b.abs() * 1e-5, "{a} != {b}");
}
fn generation(path: &Path, step: usize) -> PathBuf {
    path.join(format!("generations/{step:010}"))
}

#[test]
fn bpe_training_excludes_heldout_and_resume_is_exact_in_fresh_process() {
    let f = Fixture::new();
    let first_corpus = f.corpus("first.jsonl", "QQQQQQQQQQQQ");
    let other_corpus = f.corpus("other.jsonl", "RRRRRRRRRRRR different unseen words");
    let first = f.project("first", &first_corpus, true);
    let other = f.project("other", &other_corpus, true);
    let first_tokenizer: Value =
        serde_json::from_slice(&fs::read(first.join("tokenizer.json")).unwrap()).unwrap();
    let other_tokenizer: Value =
        serde_json::from_slice(&fs::read(other.join("tokenizer.json")).unwrap()).unwrap();
    assert_eq!(
        first_tokenizer, other_tokenizer,
        "Held-out text must not affect BPE rules or training provenance"
    );
    let config: Value =
        serde_json::from_slice(&fs::read(first.join("config.json")).unwrap()).unwrap();
    assert!(config["vocab_size"].as_u64().unwrap() > 256);
    let full = f.path("full");
    let part = f.path("part");
    let resumed = f.path("resumed");
    good(&["train", s(&first), s(&full), "--steps", "2"]);
    good(&["train", s(&first), s(&part), "--steps", "1"]);
    good(&["resume", s(&part), s(&resumed), "--steps", "1"]);
    assert_eq!(
        fs::read(generation(&full, 2).join("checkpoint.nckpt")).unwrap(),
        fs::read(generation(&resumed, 2).join("checkpoint.nckpt")).unwrap()
    );
    assert_eq!(
        fs::read(generation(&full, 2).join("weights.nckpt")).unwrap(),
        fs::read(generation(&resumed, 2).join("weights.nckpt")).unwrap()
    );
    // A syntactically valid tokenizer edit still changes the snapshotted identity.
    let tokenizer_path = full.join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&fs::read(&tokenizer_path).unwrap()).unwrap();
    tokenizer["training_sample_bytes"] = json!(1);
    fs::write(
        &tokenizer_path,
        serde_json::to_vec_pretty(&tokenizer).unwrap(),
    )
    .unwrap();
    assert!(!invoke(&["evaluate", s(&full)]).status.success());
    let rejected = f.path("rejected");
    assert!(
        !invoke(&["resume", s(&full), s(&rejected), "--steps", "1"])
            .status
            .success()
    );
    assert!(!rejected.exists());
    // Changing a project's training documents requires retraining its tokenizer.
    let project_corpus = first.join("documents.jsonl");
    let text = fs::read_to_string(&project_corpus)
        .unwrap()
        .replace("unique train words", "new training evidence");
    fs::write(&project_corpus, text).unwrap();
    let output = invoke(&["plan", s(&first)]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("Training documents changed"));
}

#[test]
fn generated_resident_inference_batches_preserve_metrics_and_cache_is_optional() {
    let f = Fixture::new();
    let corpus = f.corpus("documents.jsonl", "independent heldout words");
    let project = f.project("project", &corpus, false);
    let run = f.path("run");
    good(&["train", s(&project), s(&run), "--steps", "1"]);
    let single = good(&[
        "evaluate",
        s(&run),
        "--split",
        "validation",
        "--batch-size",
        "1",
    ]);
    let batched = good(&[
        "evaluate",
        s(&run),
        "--split",
        "validation",
        "--batch-size",
        "3",
    ]);
    assert_eq!(single["tokens"], batched["tokens"]);
    close(
        single["mean_token_nll"].as_f64().unwrap(),
        batched["mean_token_nll"].as_f64().unwrap(),
    );
    close(
        single["negative_log_likelihood_sum"].as_f64().unwrap(),
        batched["negative_log_likelihood_sum"].as_f64().unwrap(),
    );
    // Greedy decoding here is a deterministic fixture, not a general promise
    // that floating-point cache rounding preserves every possible sample.
    let cached = good(&[
        "generate",
        s(&run),
        "--prompt",
        "a",
        "--tokens",
        "12",
        "--temperature",
        "0",
        "--cache",
        "on",
    ]);
    let uncached = good(&[
        "generate",
        s(&run),
        "--prompt",
        "a",
        "--tokens",
        "12",
        "--temperature",
        "0",
        "--cache",
        "off",
    ]);
    assert_eq!(cached["generated_bytes"], uncached["generated_bytes"]);
}

fn tensor_shards(node: &Value, result: &mut HashSet<String>) {
    match node["kind"].as_str() {
        Some("Tensor") => {
            for shard in node["value"]["shards"].as_array().unwrap() {
                result.insert(shard["sha256"].as_str().unwrap().to_owned());
            }
        }
        Some("Tuple" | "List") => {
            for child in node["value"].as_array().unwrap() {
                tensor_shards(child, result);
            }
        }
        _ => {}
    }
}

#[test]
fn weight_only_inference_does_not_load_optimizer_shards() {
    let f = Fixture::new();
    let corpus = f.corpus("documents.jsonl", "heldout data");
    let project = f.project("project", &corpus, false);
    let run = f.path("run");
    good(&["train", s(&project), s(&run), "--steps", "1"]);
    let before = good(&["evaluate", s(&run), "--split", "validation"]);
    let directory = generation(&run, 1);
    let checkpoint: Value =
        serde_json::from_slice(&fs::read(directory.join("checkpoint.nckpt")).unwrap()).unwrap();
    let weights: Value =
        serde_json::from_slice(&fs::read(directory.join("weights.nckpt")).unwrap()).unwrap();
    let mut optimizer_shards = HashSet::new();
    let mut weight_shards = HashSet::new();
    tensor_shards(&checkpoint["state"]["value"][2], &mut optimizer_shards);
    tensor_shards(&weights["state"], &mut weight_shards);
    let optimizer_only = optimizer_shards
        .difference(&weight_shards)
        .next()
        .expect("Fixture has an optimizer-only tensor shard");
    fs::remove_file(
        directory
            .join(".checkpoint.nckpt.blobs")
            .join(format!("{optimizer_only}.bin")),
    )
    .unwrap();
    let after = good(&["evaluate", s(&run), "--split", "validation"]);
    assert_eq!(before["mean_token_nll"], after["mean_token_nll"]);
    good(&["generate", s(&run), "--prompt", "abc", "--tokens", "1"]);
    let rejected = f.path("resume-missing-state");
    assert!(
        !invoke(&["resume", s(&run), s(&rejected), "--steps", "1"])
            .status
            .success()
    );
    assert!(!rejected.exists());
}

#[test]
fn recovery_replays_when_latest_completed_generation_has_a_missing_weights_blob() {
    let f = Fixture::new();
    let corpus = f.corpus("documents.jsonl", "recovery heldout");
    let project = f.project("project", &corpus, false);
    let run = f.path("run");
    good(&["train", s(&project), s(&run), "--steps", "1"]);
    let directory = generation(&run, 1);
    let expected_weights = fs::read(directory.join("weights.nckpt")).unwrap();
    let manifest: Value = serde_json::from_slice(&expected_weights).unwrap();
    let mut shards = HashSet::new();
    tensor_shards(&manifest["state"], &mut shards);
    let shard = shards.iter().next().unwrap();
    fs::remove_file(
        directory
            .join(".weights.nckpt.blobs")
            .join(format!("{shard}.bin")),
    )
    .unwrap();
    assert!(!invoke(&["evaluate", s(&run)]).status.success());
    let recovered = f.path("recovered");
    let report = good(&["recover", s(&run), s(&recovered)]);
    assert_eq!(report["resumed_from_step"], 0);
    assert_eq!(report["updates_executed"], 1);
    assert!(
        !report["recovery_skipped_generations"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        fs::read(generation(&recovered, 1).join("weights.nckpt")).unwrap(),
        expected_weights
    );
    good(&["evaluate", s(&recovered)]);
}

#[test]
fn edited_model_uses_its_actual_forward_and_reports_unoptimized_inference() {
    let f = Fixture::new();
    let corpus = f.corpus("documents.jsonl", "edited model heldout");
    let project = f.project("project", &corpus, false);
    let run = f.path("run");
    let path = project.join("model.nr");
    let model = fs::read_to_string(&path).unwrap();
    let begin = model.find("fn forward(").unwrap();
    let end = model.find("fn loss(").unwrap();
    let edited = format!(
        "{}fn forward(p: Params, ids: Tensor[i64, 1, 8]) -> Tensor[f32, 1, 8, 256]:\n    return zeros(1, 8, 256)\n\n{}",
        &model[..begin],
        &model[end..]
    );
    fs::write(path, edited).unwrap();
    good(&["train", s(&project), s(&run), "--steps", "0"]);
    let evaluated = good(&["evaluate", s(&run), "--batch-size", "3"]);
    assert_eq!(evaluated["batch_size"], 1);
    close(evaluated["mean_token_nll"].as_f64().unwrap(), 256.0f64.ln());
    let generated = good(&[
        "generate",
        s(&run),
        "--prompt",
        "a",
        "--tokens",
        "3",
        "--temperature",
        "0",
        "--cache",
        "on",
    ]);
    assert_eq!(generated["cache_enabled"], false);
    assert_eq!(generated["generated_bytes"], json!([0, 0, 0]));
}
