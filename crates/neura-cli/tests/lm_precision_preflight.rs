use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    time::{SystemTime, UNIX_EPOCH},
};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "neura-lm-precision-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn bf16_project(&self) -> PathBuf {
        let project = self.path("bf16-project");
        good(&[
            "new",
            s(&project),
            "--architecture",
            "rope",
            "--precision",
            "bf16-rounded",
            "--width",
            "4",
            "--heads",
            "2",
            "--context",
            "4",
            "--accumulate",
            "1",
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
    let output = invoke(args);
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn inventory(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fn collect(root: &Path, path: &Path, files: &mut BTreeMap<PathBuf, Vec<u8>>) {
        for entry in fs::read_dir(path).unwrap() {
            let entry = entry.unwrap();
            if entry.file_type().unwrap().is_dir() {
                collect(root, &entry.path(), files);
            } else {
                files.insert(
                    entry.path().strip_prefix(root).unwrap().to_path_buf(),
                    fs::read(entry.path()).unwrap(),
                );
            }
        }
    }
    let mut files = BTreeMap::new();
    collect(root, root, &mut files);
    files
}

fn rejects_without_publishing(
    f: &Fixture,
    project: &Path,
    run: &Path,
    device: &str,
    code: Option<&str>,
) {
    let project_before = inventory(project);
    let run_before = inventory(run);
    for operation in ["train", "resume", "recover"] {
        let target = f.path(&format!("rejected-{operation}"));
        let source = if operation == "train" { project } else { run };
        let mut args = vec![operation, s(source), s(&target), "--device", device];
        if operation != "recover" {
            args.extend(["--steps", "1"]);
        }
        let output = invoke(&args);
        assert!(!output.status.success(), "{operation} accepted {device}");
        assert!(output.stdout.is_empty());
        assert!(
            !target.exists(),
            "{operation} published before device/precision preflight"
        );
        let diagnostic: Value = serde_json::from_slice(&output.stderr).unwrap();
        if let Some(code) = code {
            assert_eq!(diagnostic["code"], code);
        }
    }
    for operation in ["evaluate", "generate"] {
        let mut args = vec![operation, s(run), "--device", device];
        if operation == "generate" {
            args.extend(["--prompt", "AZ", "--tokens", "2"]);
        }
        let output = invoke(&args);
        assert!(!output.status.success(), "{operation} accepted {device}");
        assert!(output.stdout.is_empty());
        let diagnostic: Value = serde_json::from_slice(&output.stderr).unwrap();
        if let Some(code) = code {
            assert_eq!(diagnostic["code"], code);
        }
    }
    assert_eq!(inventory(project), project_before);
    assert_eq!(inventory(run), run_before);
}

#[test]
fn starter_projects_remove_temporary_token_cache_on_success_and_failure() {
    let f = Fixture::new();
    let temporary = f.path("temporary");
    fs::create_dir(&temporary).unwrap();
    for (name, bpe) in [("byte", false), ("bpe", true)] {
        let project = f.path(name);
        for success in [true, false] {
            let mut command = Command::new(env!("CARGO_BIN_EXE_neura"));
            command
                .args(["lm", "new", s(&project), "--json"])
                .env("TEMP", &temporary)
                .env("TMP", &temporary)
                .env("TMPDIR", &temporary)
                .env_remove("NEURA_LM_TEST_FAULT");
            if bpe {
                command.args(["--vocab", "260"]);
            }
            let output = command.output().unwrap();
            assert_eq!(
                output.status.success(),
                success,
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(
                fs::read_dir(&temporary).unwrap().next().is_none(),
                "lm new left temporary worker/cache/pending artifacts"
            );
        }
    }
}

#[test]
fn cpu_bf16_preflight_allows_training_resume_recovery_and_inference() {
    let f = Fixture::new();
    let project = f.bf16_project();
    let run = f.path("cpu-run");
    let trained = good(&[
        "train",
        s(&project),
        s(&run),
        "--steps",
        "1",
        "--device",
        "cpu",
    ]);
    assert_eq!(trained["device"]["selected"], "cpu");
    let evaluated = good(&["evaluate", s(&run), "--device", "cpu"]);
    assert!(evaluated["mean_token_nll"].as_f64().unwrap().is_finite());
    let generated = good(&[
        "generate",
        s(&run),
        "--device",
        "cpu",
        "--prompt",
        "AZ",
        "--tokens",
        "2",
    ]);
    assert_eq!(generated["generated_token_count"], 2);
    let resumed = f.path("cpu-resumed");
    assert_eq!(
        good(&[
            "resume",
            s(&run),
            s(&resumed),
            "--steps",
            "1",
            "--device",
            "cpu"
        ])["step"],
        2
    );
    let recovered = f.path("cpu-recovered");
    assert_eq!(
        good(&["recover", s(&run), s(&recovered), "--device", "cpu"])["updates_executed"],
        0
    );
}

#[cfg(not(feature = "cuda"))]
#[test]
fn unavailable_explicit_cuda_never_publishes_a_bf16_run_or_inference_result() {
    let f = Fixture::new();
    let project = f.bf16_project();
    let run = f.path("cpu-run");
    good(&[
        "train",
        s(&project),
        s(&run),
        "--steps",
        "0",
        "--device",
        "cpu",
    ]);
    rejects_without_publishing(&f, &project, &run, "cuda:0", None);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device without full BF16 support; set NEURA_TEST_CUDA_ORDINAL"]
fn unsupported_cuda_bf16_is_rejected_before_publication_and_f32_still_works() {
    let ordinal: usize = std::env::var("NEURA_TEST_CUDA_ORDINAL")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .unwrap();
    let device = format!("cuda:{ordinal}");
    let session =
        neura_runtime::ExecutionSession::new(neura_runtime::DeviceRequest::Cuda { ordinal })
            .unwrap();
    let rejection = session.require_bf16_matmul().expect_err(
        "select a CUDA device/build without the complete BF16 contract for this rejection test",
    );
    assert_eq!(rejection.code, "NR-BF16-001");
    let f = Fixture::new();
    let project = f.bf16_project();
    let run = f.path("cpu-run");
    good(&[
        "train",
        s(&project),
        s(&run),
        "--steps",
        "0",
        "--device",
        "cpu",
    ]);
    rejects_without_publishing(&f, &project, &run, &device, Some("NR-BF16-001"));
    let f32_project = f.path("f32-project");
    good(&[
        "new",
        s(&f32_project),
        "--width",
        "4",
        "--context",
        "4",
        "--accumulate",
        "1",
    ]);
    let f32_run = f.path("f32-cuda-run");
    let report = good(&[
        "train",
        s(&f32_project),
        s(&f32_run),
        "--steps",
        "1",
        "--device",
        &device,
    ]);
    assert_eq!(report["device"]["selected"], "cuda");
    assert!(report["device"]["fallback_reason"].is_null());
}
