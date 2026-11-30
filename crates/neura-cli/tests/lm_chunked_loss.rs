use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "neura-chunked-loss-{}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        fs::write(
            path.join("corpus.jsonl"),
            concat!(
                "{\"split\":\"train\",\"text\":\"abcde\"}\n",
                "{\"split\":\"validation\",\"text\":\"uvwx\"}\n",
                "{\"split\":\"test\",\"text\":\"QRST\"}\n"
            ),
        )
        .unwrap();
        Self(path)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    fn project(
        &self,
        name: &str,
        architecture: &str,
        chunk: bool,
        tied: bool,
        extra: &[&str],
    ) -> PathBuf {
        let path = self.path(name);
        let corpus = self.path("corpus.jsonl");
        let mut args = vec![
            "new",
            s(&path),
            "--corpus",
            s(&corpus),
            "--width",
            "4",
            "--heads",
            "2",
            "--context",
            "4",
            "--accumulate",
            "3",
        ];
        if architecture != "default" {
            args.extend(["--architecture", architecture]);
        }
        if architecture == "modern" {
            args.extend(["--kv-heads", "1", "--native-gqa", "on"]);
        }
        if tied {
            args.extend(["--tie-embeddings", "on"]);
        }
        if chunk {
            args.extend(["--loss-chunk-size", "17"]);
        }
        args.extend(extra);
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
fn json_file(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}
fn generation(run: &Path, step: usize) -> PathBuf {
    run.join(format!("generations/{step:010}"))
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-5 + 3e-5 * b.abs(), "{a} != {b}");
}

#[test]
fn all_architectures_train_with_chunked_loss_and_dense_inference_on_cpu_backends() {
    for device in ["cpu", "portable-cpu"] {
        for (architecture, tied) in [
            ("default", false),
            ("rope", false),
            ("modern", false),
            ("modern", true),
        ] {
            let f = Fixture::new();
            let dense = f.project("dense", architecture, false, tied, &[]);
            let chunked = f.project("chunked", architecture, true, tied, &[]);
            let dense_source = fs::read_to_string(dense.join("model.nr")).unwrap();
            let chunked_source = fs::read_to_string(chunked.join("model.nr")).unwrap();
            assert!(!dense_source.contains("encode_hidden"));
            assert!(!dense_source.contains("linear_cross_entropy"));
            assert!(chunked_source.contains("fn encode_hidden("));
            assert!(chunked_source.contains("linear_cross_entropy(encode_hidden(p, ids),"));
            assert!(!chunked_source.contains("cross_entropy(forward(p, ids)"));
            assert!(
                json_file(&dense.join("config.json"))
                    .get("loss_chunk_size")
                    .is_none()
            );
            assert_eq!(
                json_file(&chunked.join("config.json"))["loss_chunk_size"],
                17
            );
            let mut losses = vec![];
            for (name, project) in [("dense-run", &dense), ("chunked-run", &chunked)] {
                let run = f.path(name);
                good(&[
                    "train",
                    s(project),
                    s(&run),
                    "--steps",
                    "1",
                    "--device",
                    device,
                ]);
                let evaluated = good(&["evaluate", s(&run)]);
                assert_eq!(evaluated["tokens"], 3);
                losses.push(evaluated["mean_token_nll"].as_f64().unwrap());
            }
            close(losses[0], losses[1]);
        }
    }
}

#[test]
fn chunked_resume_is_exact_and_config_is_pinned_during_cpu_migration() {
    let f = Fixture::new();
    let project = f.project("project", "modern", true, true, &["--shuffle", "stateless"]);
    let full = f.path("full");
    let part = f.path("part");
    let resumed = f.path("resumed");
    good(&[
        "train",
        s(&project),
        s(&full),
        "--steps",
        "2",
        "--device",
        "portable-cpu",
    ]);
    good(&[
        "train",
        s(&project),
        s(&part),
        "--steps",
        "1",
        "--device",
        "portable-cpu",
    ]);
    good(&["resume", s(&part), s(&resumed), "--steps", "1"]);
    for file in ["checkpoint.nckpt", "weights.nckpt", "generation.json"] {
        assert_eq!(
            fs::read(generation(&full, 2).join(file)).unwrap(),
            fs::read(generation(&resumed, 2).join(file)).unwrap()
        );
    }
    assert_eq!(
        json_file(&generation(&resumed, 2).join("generation.json"))["epoch"],
        6
    );
    let migrated = f.path("migrated");
    good(&[
        "resume",
        s(&part),
        s(&migrated),
        "--steps",
        "1",
        "--device",
        "cpu",
    ]);
    assert_eq!(
        fs::read(part.join("config.json")).unwrap(),
        fs::read(migrated.join("config.json")).unwrap()
    );
    close(
        good(&["evaluate", s(&resumed)])["mean_token_nll"]
            .as_f64()
            .unwrap(),
        good(&["evaluate", s(&migrated)])["mean_token_nll"]
            .as_f64()
            .unwrap(),
    );
    let mut config = json_file(&part.join("config.json"));
    config["loss_chunk_size"] = json!(19);
    fs::write(
        part.join("config.json"),
        serde_json::to_vec_pretty(&config).unwrap(),
    )
    .unwrap();
    let rejected = f.path("rejected");
    assert!(
        !invoke(&["resume", s(&part), s(&rejected), "--steps", "1"])
            .status
            .success()
    );
    assert!(!rejected.exists());
}

#[test]
fn portable_training_can_exceed_dense_logit_budget_without_claiming_dense_evaluation() {
    let f = Fixture::new();
    let project = f.path("project");
    let corpus = f.path("corpus.jsonl");
    good(&[
        "new",
        s(&project),
        "--corpus",
        s(&corpus),
        "--width",
        "4",
        "--heads",
        "2",
        "--context",
        "16",
        "--accumulate",
        "1",
        "--loss-chunk-size",
        "17",
        "--max-tensor-elements",
        "2048",
    ]);
    let plan = good(&["plan", s(&project), "--device", "portable-cpu"]);
    assert_eq!(plan["chunked_loss_execution"], true);
    assert_eq!(plan["training_loss_logit_elements"], 272);
    assert_eq!(plan["chunked_loss_scratch_lower_bound_bytes"], 1344);
    assert_eq!(plan["dense_evaluation_logit_elements_per_window"], 4096);
    assert_eq!(plan["dense_evaluation_within_tensor_budget"], false);
    assert_eq!(plan["training_loss_within_backend_tensor_budget"], true);
    assert_eq!(plan["hardware_probed"], false);
    let candle = good(&["plan", s(&project), "--device", "cpu"]);
    assert_eq!(candle["chunked_loss_execution"], false);
    assert_eq!(candle["training_loss_within_backend_tensor_budget"], false);
    let refused = f.path("refused");
    let output = invoke(&[
        "train",
        s(&project),
        s(&refused),
        "--steps",
        "0",
        "--device",
        "cpu",
    ]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("dense fallback"));
    assert!(!refused.exists());
    let run = f.path("run");
    good(&[
        "train",
        s(&project),
        s(&run),
        "--steps",
        "1",
        "--device",
        "portable-cpu",
    ]);
    let output = invoke(&["evaluate", s(&run)]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("Dense evaluation logits"));
    good(&["generate", s(&run), "--prompt", "ab", "--tokens", "1"]);
    let too_big = f.path("too-big");
    let output = invoke(&[
        "new",
        s(&too_big),
        "--width",
        "4",
        "--context",
        "16",
        "--loss-chunk-size",
        "129",
        "--max-tensor-elements",
        "2048",
    ]);
    assert!(!output.status.success());
    assert!(!too_big.exists());
}

#[test]
fn lora_chunked_loss_reuses_base_loss_and_survives_resume_and_merge() {
    let f = Fixture::new();
    let project = f.project("project", "modern", true, true, &[]);
    let base = f.path("base");
    good(&[
        "train",
        s(&project),
        s(&base),
        "--steps",
        "0",
        "--device",
        "portable-cpu",
    ]);
    let adapter = f.path("adapter");
    good(&["adapt", s(&base), s(&adapter), "--rank", "2"]);
    let source = fs::read_to_string(adapter.join("model.nr")).unwrap();
    assert!(source.contains("return base_loss(merge_adapter(p), ids, labels)"));
    assert!(source.contains("linear_cross_entropy(encode_hidden(p, ids),"));
    let full = f.path("full");
    let first = f.path("first");
    let resumed = f.path("resumed");
    good(&[
        "train",
        s(&adapter),
        s(&full),
        "--steps",
        "2",
        "--device",
        "portable-cpu",
    ]);
    good(&[
        "train",
        s(&adapter),
        s(&first),
        "--steps",
        "1",
        "--device",
        "portable-cpu",
    ]);
    good(&["resume", s(&first), s(&resumed), "--steps", "1"]);
    assert_eq!(
        fs::read(generation(&full, 2).join("checkpoint.nckpt")).unwrap(),
        fs::read(generation(&resumed, 2).join("checkpoint.nckpt")).unwrap()
    );
    let merged = f.path("merged");
    good(&["merge", s(&resumed), s(&merged)]);
    assert_eq!(
        json_file(&merged.join("config.json"))["loss_chunk_size"],
        17
    );
    close(
        good(&["evaluate", s(&resumed)])["mean_token_nll"]
            .as_f64()
            .unwrap(),
        good(&["evaluate", s(&merged)])["mean_token_nll"]
            .as_f64()
            .unwrap(),
    );
}

#[test]
fn long_prompt_chunked_generation_projects_one_row_before_the_head() {
    for architecture in ["learned-absolute", "rope"] {
        let f = Fixture::new();
        let corpus = f.path("corpus.jsonl");
        let mut outputs = Vec::new();
        for (name, cap, chunked) in [("bounded", "2048", true), ("dense", "8192", false)] {
            let project = f.path(name);
            let run = f.path(&format!("{name}-run"));
            let mut args = vec![
                "new",
                s(&project),
                "--corpus",
                s(&corpus),
                "--width",
                "4",
                "--heads",
                "2",
                "--context",
                "16",
                "--accumulate",
                "1",
                "--max-tensor-elements",
                cap,
            ];
            if architecture == "rope" {
                args.extend(["--architecture", "rope"]);
            }
            if chunked {
                args.extend(["--loss-chunk-size", "17"]);
            }
            good(&args);
            // Identical initialized weights isolate inference from possible
            // dense/chunked training-rounding differences.
            good(&[
                "train",
                s(&project),
                s(&run),
                "--steps",
                "0",
                "--device",
                "portable-cpu",
            ]);
            for cache in ["on", "off"] {
                let result = good(&[
                    "generate",
                    s(&run),
                    "--prompt",
                    "abcdefghijkl",
                    "--tokens",
                    "8",
                    "--temperature",
                    "0",
                    "--cache",
                    cache,
                ]);
                if cache == "on" {
                    assert!(result["inference"]["cached_steps"].as_u64().unwrap() > 0);
                    assert!(result["inference"]["cache_rebuilds"].as_u64().unwrap() > 0);
                }
                outputs.push(result["generated_bytes"].clone());
            }
        }
        for output in &outputs[1..] {
            assert_eq!(
                output, &outputs[0],
                "{architecture}: cache/window/budget changed greedy output"
            );
        }
    }
}
