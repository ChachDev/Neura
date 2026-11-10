use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "neura-lm-integration-{}-{}",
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
    fn new_project(&self, name: &str) -> PathBuf {
        let project = self.path(name);
        good(&[
            "new",
            s(&project),
            "--width",
            "2",
            "--context",
            "4",
            "--accumulate",
            "2",
        ]);
        // Unequal document/window lengths exercise padding and token weighting.
        fs::write(
            project.join("documents.jsonl"),
            concat!(
                "{\"split\":\"train\",\"text\":\"abcde\"}\n",
                "{\"split\":\"train\",\"text\":\"xy\"}\n",
                "{\"split\":\"validation\",\"text\":\"unseen!\"}\n",
                "{\"split\":\"test\",\"text\":\"Привет\"}\n"
            ),
        )
        .unwrap();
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
fn invoke(args: &[&str]) -> Output {
    invoke_fault(args, None)
}
fn invoke_fault(args: &[&str], fault: Option<&str>) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_neura"));
    command
        .arg("lm")
        .args(args)
        .arg("--json")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env_remove("NEURA_LM_TEST_FAULT");
    if let Some(fault) = fault {
        command.env("NEURA_LM_TEST_FAULT", fault);
    }
    let mut child = command.spawn().unwrap();
    let started = Instant::now();
    loop {
        if child.try_wait().unwrap().is_some() {
            return child.wait_with_output().unwrap();
        }
        if started.elapsed() > Duration::from_secs(60) {
            let _ = child.kill();
            let o = child.wait_with_output().unwrap();
            panic!(
                "LM exceeded timeout: {}",
                String::from_utf8_lossy(&o.stderr)
            );
        }
        thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn interrupted_before_and_after_publication_recovers_exactly_in_new_process() {
    let f = Fixture::new();
    let p = f.new_project("project");
    let baseline = f.path("baseline");
    good(&["train", s(&p), s(&baseline), "--steps", "2"]);
    for (boundary, expected_start) in [("before_publish", 0), ("after_publish", 1)] {
        let interrupted = f.path(boundary);
        let recovered = f.path(&format!("{boundary}-recovered"));
        let out = invoke_fault(
            &["train", s(&p), s(&interrupted), "--steps", "2"],
            Some(&format!("{boundary}:1")),
        );
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains("Injected LM interruption"));
        let report = good(&["recover", s(&interrupted), s(&recovered)]);
        assert_eq!(report["resumed_from_step"], expected_start);
        assert_eq!(checkpoint(&recovered, 2), checkpoint(&baseline, 2));
        if boundary == "before_publish" {
            assert!(
                !report["recovery_skipped_generations"]
                    .as_array()
                    .unwrap()
                    .is_empty()
            );
        }
    }
}
fn good(args: &[&str]) -> Value {
    let out = invoke(args);
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}
fn checkpoint(path: &Path, step: usize) -> Vec<u8> {
    fs::read(path.join(format!("generations/{step:010}/checkpoint.nckpt"))).unwrap()
}

#[test]
fn fresh_process_resume_and_recovery_match_continuous_updates() {
    let f = Fixture::new();
    let p = f.new_project("project");
    let plan = good(&["plan", s(&p)]);
    assert_eq!(plan["code_executed"], false);
    assert_eq!(plan["memory_fit_verified"], false);
    assert_eq!(plan["windows"]["train"], 2);
    let full = f.path("full");
    let first = f.path("first");
    let resumed = f.path("resumed");
    good(&["train", s(&p), s(&full), "--steps", "2"]);
    good(&["train", s(&p), s(&first), "--steps", "1"]);
    let after = good(&["resume", s(&first), s(&resumed), "--steps", "1"]);
    assert_eq!(after["step"], 2);
    assert_eq!(checkpoint(&full, 2), checkpoint(&resumed, 2));
    let evaluated = good(&["evaluate", s(&full), "--split", "validation"]);
    assert_eq!(evaluated["tokens"], 6);
    assert!(evaluated["mean_token_nll"].as_f64().unwrap().is_finite());
    let a = good(&[
        "generate",
        s(&full),
        "--prompt",
        "Ж",
        "--tokens",
        "3",
        "--seed",
        "19",
    ]);
    let b = good(&[
        "generate",
        s(&resumed),
        "--prompt",
        "Ж",
        "--tokens",
        "3",
        "--seed",
        "19",
    ]);
    assert_eq!(a["generated_bytes"], b["generated_bytes"]);
    assert!(a["text"].as_str().unwrap().starts_with('Ж'));
    // A torn/corrupt newest generation must not silently pass normal resume.
    fs::write(
        full.join("generations/0000000002/checkpoint.nckpt"),
        b"broken",
    )
    .unwrap();
    let rejected = f.path("rejected");
    assert!(
        !invoke(&["resume", s(&full), s(&rejected), "--steps", "1"])
            .status
            .success()
    );
    assert!(!rejected.exists());
    let recovered = f.path("recovered");
    let recovery = good(&["recover", s(&full), s(&recovered)]);
    assert_eq!(recovery["resumed_from_step"], 1);
    assert_eq!(checkpoint(&recovered, 2), checkpoint(&resumed, 2));
    // Changing the copied corpus invalidates the saved model/run identity.
    fs::write(
        first.join("documents.jsonl"),
        fs::read_to_string(first.join("documents.jsonl"))
            .unwrap()
            .replace("abcde", "abcdf"),
    )
    .unwrap();
    assert!(!invoke(&["evaluate", s(&first)]).status.success());
}

#[test]
fn heldout_nll_matches_independent_uniform_reference_and_padding_is_excluded() {
    let f = Fixture::new();
    let p = f.new_project("uniform");
    let model = fs::read_to_string(p.join("model.nr")).unwrap();
    let begin = model.find("fn forward(").unwrap();
    let end = model.find("fn loss(").unwrap();
    let uniform = format!(
        "{}fn forward(p: Params, ids: Tensor[i64, 1, 4]) -> Tensor[f32, 1, 4, 256]:\n    return zeros(1, 4, 256)\n\n{}",
        &model[..begin],
        &model[end..]
    );
    fs::write(p.join("model.nr"), uniform).unwrap();
    let run = f.path("run");
    good(&["train", s(&p), s(&run), "--steps", "0"]);
    let result = good(&["evaluate", s(&run), "--split", "validation"]);
    let expected = 256.0f64.ln();
    assert_eq!(result["tokens"], 6);
    assert!((result["mean_token_nll"].as_f64().unwrap() - expected).abs() < 1e-12);
    assert!(
        (result["negative_log_likelihood_sum"].as_f64().unwrap() - 6.0 * expected).abs() < 1e-12
    );
    assert!((result["perplexity"].as_f64().unwrap() - 256.0).abs() < 1e-9);
    let generated = good(&[
        "generate",
        s(&run),
        "--prompt",
        "🙂",
        "--tokens",
        "8",
        "--temperature",
        "0",
    ]);
    assert_eq!(
        generated["generated_bytes"],
        serde_json::json!([0, 0, 0, 0, 0, 0, 0, 0])
    );
    assert_eq!(generated["utf8_valid"], true);
}

#[test]
fn duplicate_splits_and_unknown_config_are_rejected_before_training() {
    let f = Fixture::new();
    let p = f.new_project("bad");
    let data = fs::read_to_string(p.join("documents.jsonl"))
        .unwrap()
        .replace("unseen!", "abcde");
    fs::write(p.join("documents.jsonl"), data).unwrap();
    let out = invoke(&["plan", s(&p)]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("Duplicate"));
    let p = f.new_project("config");
    let mut config: Value =
        serde_json::from_slice(&fs::read(p.join("config.json")).unwrap()).unwrap();
    config["unknown"] = true.into();
    fs::write(p.join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
    let target = f.path("not-created");
    assert!(!invoke(&["train", s(&p), s(&target)]).status.success());
    assert!(!target.exists());
}

#[test]
fn configurable_multiple_blocks_execute_through_neura_autodiff() {
    let f = Fixture::new();
    let p = f.path("two-blocks");
    let run = f.path("run");
    good(&[
        "new",
        s(&p),
        "--width",
        "4",
        "--context",
        "4",
        "--blocks",
        "2",
        "--heads",
        "2",
        "--accumulate",
        "1",
    ]);
    let plan = good(&["plan", s(&p)]);
    assert_eq!(plan["generated_source_matches"], true);
    let result = good(&["train", s(&p), s(&run), "--steps", "1"]);
    assert_eq!(result["step"], 1);
    let evaluated = good(&["evaluate", s(&run), "--split", "validation"]);
    assert!(evaluated["mean_token_nll"].as_f64().unwrap().is_finite());
    let invalid = f.path("invalid-heads");
    assert!(
        !invoke(&["new", s(&invalid), "--width", "4", "--heads", "3"])
            .status
            .success()
    );
    assert!(!invalid.exists());
}

#[test]
fn imported_model_is_rejected_before_creating_run_directory() {
    let f = Fixture::new();
    let p = f.new_project("imports");
    let model = fs::read_to_string(p.join("model.nr")).unwrap();
    fs::write(
        p.join("model.nr"),
        format!("from helper import unused\n{model}"),
    )
    .unwrap();
    fs::write(p.join("helper.nr"), "fn unused() -> i64:\n    return 1\n").unwrap();
    let run = f.path("not-created");
    let output = invoke(&["train", s(&p), s(&run), "--steps", "1"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("must be self-contained"));
    assert!(!run.exists());
}

#[test]
fn unsupported_autodiff_model_is_rejected_before_creating_run_directory() {
    let f = Fixture::new();
    let p = f.new_project("mutable-forward");
    let model = fs::read_to_string(p.join("model.nr")).unwrap();
    assert!(model.contains("let h0 ="));
    fs::write(p.join("model.nr"), model.replace("let h0 =", "var h0 =")).unwrap();
    let run = f.path("not-created");
    let output = invoke(&["train", s(&p), s(&run), "--steps", "1"]);
    assert!(!output.status.success());
    assert!(!run.exists());
}

#[cfg(not(feature = "cuda"))]
#[test]
fn explicit_cuda_failure_does_not_fall_back_or_create_a_run() {
    let f = Fixture::new();
    let p = f.new_project("project");
    let run = f.path("cuda-run");
    let plan = good(&["plan", s(&p), "--device", "cuda"]);
    assert_eq!(plan["device_supported_by_build"], false);
    assert_eq!(plan["hardware_probed"], false);
    let out = invoke(&["train", s(&p), s(&run), "--device", "cuda", "--steps", "1"]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("CUDA"));
    assert!(!run.exists());
}
