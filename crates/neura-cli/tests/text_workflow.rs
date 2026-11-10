use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use serde_json::Value;

static NEXT: AtomicU64 = AtomicU64::new(0);

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_owned()
}

struct Temporary(PathBuf);
impl Temporary {
    fn new() -> Self {
        let path = root().join("target").join(format!(
            "text-integration-{}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn path(&self, name: &str) -> String {
        self.0.join(name).to_string_lossy().into_owned()
    }
}
impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn invoke(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_neura"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn success(args: &[&str]) -> Output {
    let output = invoke(args);
    assert!(
        output.status.success(),
        "{args:?}: {} {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

#[test]
fn cumulative_work_limits_are_independent_and_existing_defaults_remain() {
    let stage = Temporary::new();
    let source = stage.path("budget.nr");
    fs::write(
        &source,
        "fn main() -> unit:\n    var x = zeros(256, 256)\n    for i in range(1100):\n        x = x + 0.0\n    assert(item(sum(x)) == 0.0)\n",
    )
    .unwrap();
    let default = invoke(&["run", &source, "--max-steps", "1000000", "--json"]);
    assert_eq!(default.status.code(), Some(1));
    let diagnostic: Value = serde_json::from_slice(&default.stderr).unwrap();
    assert_eq!(diagnostic["code"], "NR-RUNTIME-003");
    assert!(
        diagnostic["message"]
            .as_str()
            .unwrap()
            .contains("Cumulative")
    );
    success(&[
        "run",
        &source,
        "--max-steps",
        "1000000",
        "--max-total-elements",
        "100000000",
    ]);
    for args in [
        vec!["run", &source, "--max-total-elements", "0"],
        vec!["run", &source, "--max-matmul-work", "nope"],
        vec![
            "run",
            &source,
            "--max-total-elements",
            "1",
            "--max-total-elements",
            "2",
        ],
        vec!["check", &source, "--max-matmul-work", "10"],
    ] {
        assert_eq!(invoke(&args).status.code(), Some(2));
    }
    fs::write(
        &source,
        "fn main() -> unit:\n    let x = tensor([[1.0, 0.0], [0.0, 1.0]])\n    print(x @ x)\n",
    )
    .unwrap();
    assert_eq!(
        invoke(&["run", &source, "--max-matmul-work", "7", "--json"])
            .status
            .code(),
        Some(1)
    );
    success(&["run", &source, "--max-matmul-work", "8"]);
}

#[test]
fn prepared_text_runs_train_predict_and_import_reviewable_proposals() {
    let stage = Temporary::new();
    let prepared = stage.path("prepared");
    let run = stage.path("run");
    let proposals = stage.path("proposals.jsonl");
    let review = stage.path("review.json");
    success(&[
        "text",
        "prepare",
        "examples/text_classification/labeled.json",
        &prepared,
        "--epochs",
        "20",
        "--batch",
        "16",
        "--json",
    ]);
    let manifest: Value =
        serde_json::from_slice(&fs::read(Path::new(&prepared).join("manifest.json")).unwrap())
            .unwrap();
    assert_eq!(manifest["feature_count"], 256);
    assert_eq!(manifest["classes"].as_array().unwrap().len(), 3);
    assert_eq!(manifest["counts"]["included_rows"], 48);
    let program = fs::read_to_string(Path::new(&prepared).join("main.nr")).unwrap();
    assert!(program.contains("fn predict"));
    assert!(program.contains("value_and_grad"));
    assert!(program.contains("cross_entropy(forward(p, x), y)"));
    assert!(program.contains("randn(42, 256, 3)"));
    assert!(program.contains("adamw(p, gradients, optimizer, 0.03)"));
    success(&["check", &prepared, "--json"]);
    success(&["text", "train", &prepared, &run, "--json"]);
    assert!(Path::new(&run).join("model.safetensors").is_file());
    assert!(Path::new(&run).join("optimizer.nstate").is_file());
    assert!(Path::new(&run).join("run.json").is_file());
    let receipt: Value =
        serde_json::from_slice(&fs::read(Path::new(&run).join("run.json")).unwrap()).unwrap();
    assert_eq!(receipt["generation_settings"]["recipe"], "adamw");
    assert_eq!(receipt["generation_settings"]["init_seed"], 42);
    assert!(receipt["files"]["optimizer.nstate"].is_string());
    let repeated = stage.path("repeated-run");
    success(&["text", "train", &prepared, &repeated, "--json"]);
    let repeated_receipt: Value =
        serde_json::from_slice(&fs::read(Path::new(&repeated).join("run.json")).unwrap()).unwrap();
    assert_eq!(receipt["run_id"], repeated_receipt["run_id"]);
    for name in ["model.safetensors", "optimizer.nstate"] {
        assert_eq!(
            fs::read(Path::new(&run).join(name)).unwrap(),
            fs::read(Path::new(&repeated).join(name)).unwrap()
        );
    }
    let state_path = Path::new(&repeated).join("optimizer.nstate");
    let mut changed = fs::read(&state_path).unwrap();
    changed.push(b' ');
    fs::write(state_path, changed).unwrap();
    let rejected = invoke(&["text", "evaluate", &repeated, "--json"]);
    assert!(!rejected.status.success());
    let diagnostic: Value = serde_json::from_slice(&rejected.stderr).unwrap();
    assert_eq!(diagnostic["code"], "NR-TEXT-107");
    success(&["text", "evaluate", &run, "--split", "test", "--json"]);
    fs::copy(
        root().join("examples/text_classification/unlabeled.json"),
        &review,
    )
    .unwrap();
    let before = fs::read(&review).unwrap();
    success(&["text", "suggest", &run, &review, &proposals, "--json"]);
    assert_eq!(fs::read(&review).unwrap(), before);
    let lines = fs::read_to_string(&proposals).unwrap();
    assert_eq!(lines.lines().count(), 6);
    for line in lines.lines() {
        let proposal: Value = serde_json::from_str(line).unwrap();
        assert_eq!(proposal["annotation"]["status"], "proposed");
        assert_eq!(proposal["annotation"]["origin"], "model");
        assert!(proposal["annotation"].get("confidence").is_none());
        assert!(
            proposal["annotation"]["producer"]
                .as_str()
                .unwrap()
                .contains("neura")
        );
    }
    success(&["label", "import-proposals", &review, &proposals, "--json"]);
    let reviewed: Value = serde_json::from_slice(&fs::read(&review).unwrap()).unwrap();
    assert!(
        reviewed["samples"]
            .as_array()
            .unwrap()
            .iter()
            .all(|sample| {
                sample["annotations"].as_array().unwrap().len() == 1
                    && sample["annotations"][0]["status"] == "proposed"
            })
    );
    assert!(
        !invoke(&[
            "text",
            "prepare",
            "examples/text_classification/labeled.json",
            &prepared
        ])
        .status
        .success()
    );
    assert!(!invoke(&["text", "train", &prepared, &run]).status.success());
    assert!(
        !invoke(&["text", "suggest", &run, &review, &proposals])
            .status
            .success()
    );
}

#[test]
fn text_recipes_validate_options_and_keep_the_sgd_baseline_explicit() {
    let stage = Temporary::new();
    let prepared = stage.path("sgd-data");
    let run = stage.path("sgd-run");
    success(&[
        "text",
        "prepare",
        "examples/text_classification/labeled.json",
        &prepared,
        "--recipe",
        "sgd",
        "--epochs",
        "1",
        "--json",
    ]);
    let program = fs::read_to_string(Path::new(&prepared).join("main.nr")).unwrap();
    assert!(program.contains("mse(forward(p, x), y)"));
    assert!(program.contains("sgd(p, gradients, 0.3)"));
    success(&["text", "train", &prepared, &run, "--json"]);
    assert!(!Path::new(&run).join("optimizer.nstate").exists());
    for (flag, value) in [
        ("--recipe", "unknown"),
        ("--init-seed", "-1"),
        ("--init-seed", "9223372036854775808"),
    ] {
        let destination = stage.path(&format!("invalid-{}", flag.trim_start_matches('-')));
        let result = invoke(&[
            "text",
            "prepare",
            "examples/text_classification/labeled.json",
            &destination,
            flag,
            value,
            "--json",
        ]);
        assert!(!result.status.success());
        assert!(!Path::new(&destination).exists());
    }
}

#[test]
fn text_suggest_cannot_publish_inside_its_saved_run_even_through_parent_aliases() {
    fn inventory(path: &Path) -> std::collections::BTreeMap<PathBuf, Option<Vec<u8>>> {
        fn visit(
            root: &Path,
            path: &Path,
            output: &mut std::collections::BTreeMap<PathBuf, Option<Vec<u8>>>,
        ) {
            for entry in fs::read_dir(path).unwrap() {
                let entry = entry.unwrap();
                let path = entry.path();
                let relative = path.strip_prefix(root).unwrap().to_owned();
                if entry.file_type().unwrap().is_dir() {
                    output.insert(relative, None);
                    visit(root, &path, output);
                } else {
                    output.insert(relative, Some(fs::read(path).unwrap()));
                }
            }
        }
        let mut output = std::collections::BTreeMap::new();
        visit(path, path, &mut output);
        output
    }

    let fixture = Temporary::new();
    let prepared = fixture.path("prepared");
    let run = fixture.path("run");
    let target = root()
        .join("examples/text_classification/unlabeled.json")
        .to_string_lossy()
        .into_owned();
    success(&[
        "text",
        "prepare",
        "examples/text_classification/labeled.json",
        &prepared,
        "--epochs",
        "1",
        "--batch",
        "64",
        "--json",
    ]);
    success(&["text", "train", &prepared, &run, "--json"]);
    let run_path = Path::new(&run);
    fs::create_dir(run_path.join("nested")).unwrap();
    let before = inventory(run_path);
    let mut destinations = vec![
        run_path.join("new.nr"),
        run_path.join("nested/new.jsonl"),
        run_path.join("nested/../new.nr"),
    ];
    let alias = fixture.0.join("run-alias");
    #[cfg(windows)]
    let link = std::os::windows::fs::symlink_dir(run_path.join("nested"), &alias);
    #[cfg(unix)]
    let link = std::os::unix::fs::symlink(run_path.join("nested"), &alias);
    #[cfg(any(windows, unix))]
    match link {
        Ok(()) => destinations.push(alias.join("new.nr")),
        #[cfg(windows)]
        Err(error) if error.raw_os_error() == Some(1314) => {
            eprintln!(
                "Skipping only the symlink-alias variant: Windows ERROR_PRIVILEGE_NOT_HELD (1314); direct/nested path guards remain checked. Symlink behavior is not validated on this host: {error}"
            );
        }
        Err(error) => panic!("cannot create parent alias: {error}"),
    }
    for destination in destinations {
        let destination = destination.to_string_lossy();
        // A nonexistent target also proves this path guard runs before project
        // loading or any prediction, instead of noticing contamination later.
        for target in [&target, &fixture.path("missing-project.json")] {
            let output = invoke(&["text", "suggest", &run, target, &destination, "--json"]);
            assert_eq!(output.status.code(), Some(1));
            let diagnostic: Value = serde_json::from_slice(&output.stderr).unwrap();
            assert_eq!(diagnostic["code"], "NR-TEXT-105");
            assert!(diagnostic["message"].as_str().unwrap().contains("outside"));
            assert_eq!(inventory(run_path), before);
        }
    }
    let output = fixture.path("proposals.jsonl");
    success(&["text", "suggest", &run, &target, &output, "--json"]);
    assert_eq!(inventory(run_path), before);
    success(&["text", "evaluate", &run, "--split", "test", "--json"]);
}
