use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_owned()
}

fn invoke(arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_neura"))
        .current_dir(root())
        .args(arguments)
        .output()
        .expect("execute Neura")
}

fn successful_example(path: &str) -> String {
    let output = invoke(&["run", path]);
    assert!(
        output.status.success(),
        "{path}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

#[test]
fn hello_functions_and_tensor_forward_execute() {
    assert_eq!(
        successful_example("examples/hello.nr"),
        "Hello from Neura\n"
    );
    assert!(successful_example("examples/functions.nr").contains("55"));
    assert!(successful_example("examples/tensors.nr").contains("projection"));
}

#[test]
fn scalar_and_mlp_training_complete_their_numeric_assertions() {
    assert!(successful_example("examples/linear_regression.nr").contains("final loss"));
    assert!(successful_example("examples/train_mlp.nr").contains("predictions"));
}

#[test]
fn native_unified_data_program_trains_the_same_model_from_three_formats() {
    assert!(successful_example("examples/unified_data").contains("train the same model"));
}

#[test]
fn unified_scan_preserves_values_and_partial_batches_for_all_table_adapters() {
    for extension in ["csv", "tsv", "jsonl"] {
        let path = format!("examples/unified_data/train.{extension}");
        let output = invoke(&[
            "data",
            "scan",
            &path,
            "--features",
            "x1,x2",
            "--targets",
            "y",
            "--batch",
            "4",
            "--json",
        ]);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let report: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(report["rows"], 5);
        assert_eq!(report["batches"], 2);
        assert_eq!(report["checksum"], 2.5);
    }
    let temp = TemporaryProject::new();
    temp.write("unknown-source", "{\"x\":1}\n{\"x\":2}\n");
    let output = temp.invoke(&[
        "data",
        "scan",
        "unknown-source",
        "--features",
        "x",
        "--targets",
        "x",
        "--format",
        "jsonl",
        "--json",
    ]);
    assert!(output.status.success());
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["format"], "jsonl");
    assert_eq!(report["rows"], 2);
    assert_eq!(report["checksum"], 6.0);
}

#[test]
fn one_input_imports_a_mixed_folder_and_inspection_does_not_fake_decoders() {
    let temp = TemporaryProject::new();
    fs::create_dir(temp.0.join("sources")).unwrap();
    fs::write(
        temp.0.join("sources/notes.txt"),
        "A🙂Б, a text with a comma\nSecond line\n",
    )
    .unwrap();
    fs::copy(
        root().join("examples/labeling/parcel.svg"),
        temp.0.join("sources/photo.svg"),
    )
    .unwrap();
    fs::copy(
        root().join("examples/labeling/tone.wav"),
        temp.0.join("sources/sound.wav"),
    )
    .unwrap();
    fs::copy(
        root().join("examples/labeling/flower.webm"),
        temp.0.join("sources/video.webm"),
    )
    .unwrap();
    let output = temp.invoke(&[
        "label",
        "create",
        "mixed.json",
        "--classes",
        "object,speech",
        "--input",
        "sources",
        "--json",
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let project: Value =
        serde_json::from_slice(&fs::read(temp.0.join("mixed.json")).unwrap()).unwrap();
    let mut kinds: Vec<_> = project["samples"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["kind"].as_str().unwrap())
        .collect();
    kinds.sort();
    assert_eq!(kinds, ["audio", "image", "text", "video"]);
    let again = temp.invoke(&[
        "label",
        "create",
        "mixed.json",
        "--classes",
        "a",
        "--input",
        "sources",
        "--json",
    ]);
    assert!(!again.status.success());
    assert_eq!(
        serde_json::from_slice::<Value>(&fs::read(temp.0.join("mixed.json")).unwrap()).unwrap(),
        project
    );
    temp.write("sources/book.pdf", "%PDF-1.7\nplaceholder, not decoded");
    fs::write(temp.0.join("sources/raw.bin"), [0, 255, 4]).unwrap();
    let inspection = temp.invoke(&["data", "inspect", "sources", "--json"]);
    assert!(inspection.status.success());
    let report: Value = serde_json::from_slice(&inspection.stdout).unwrap();
    assert_eq!(report["files"], 6);
    for format in ["pdf", "unknown"] {
        let source = report["sources"]
            .as_array()
            .unwrap()
            .iter()
            .find(|source| source["format"] == format)
            .unwrap();
        assert_eq!(source["numeric_batches"], false);
        assert_eq!(source["annotation"], false);
    }
    let limited = temp.invoke(&["data", "inspect", "sources", "--limit", "1", "--json"]);
    let limited: Value = serde_json::from_slice(&limited.stdout).unwrap();
    assert_eq!(limited["shown"], 1);
    assert_eq!(limited["truncated"], true);
    let blocked = temp.invoke(&[
        "label",
        "create",
        "blocked.json",
        "--classes",
        "a",
        "--input",
        "sources",
        "--json",
    ]);
    assert!(!blocked.status.success());
    assert!(
        !temp.0.join("blocked.json").exists(),
        "Unsupported folder source must not produce a partial project"
    );
}

#[test]
fn mlp_gradients_match_an_independent_analytic_oracle() {
    assert!(
        successful_example("tests/fixtures/mlp_gradient.nr")
            .contains("match independent reference")
    );
}

#[test]
fn check_json_is_structured_and_known_shape_error_never_runs() {
    let output = invoke(&["check", "examples/shape_error.nr", "--json"]);
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stderr.is_empty());
    let text = String::from_utf8(output.stdout).unwrap();
    let messages: Vec<Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let summary = messages.last().unwrap();
    assert_eq!(summary["message_type"], "summary");
    assert_eq!(summary["status"], "invalid");
    let diagnostic = messages
        .iter()
        .find(|m| m["message_type"] == "diagnostic")
        .expect("shape diagnostic");
    assert!(diagnostic["code"].as_str().unwrap().starts_with("NR-"));
    assert_eq!(diagnostic["phase"], "check");
    assert_eq!(diagnostic["primary_span"]["line_start"], 4);
    assert_eq!(
        diagnostic["primary_span"]["source_sha256"]
            .as_str()
            .unwrap()
            .len(),
        64
    );
    let run = invoke(&["run", "examples/shape_error.nr", "--json"]);
    assert_eq!(run.status.code(), Some(1));
    assert!(run.stdout.is_empty());
    for line in String::from_utf8(run.stderr).unwrap().lines() {
        let _: Value = serde_json::from_str(line).expect("only JSON diagnostics on stderr");
    }
}

#[test]
fn dynamic_shapes_are_reported_and_enforced() {
    let output = invoke(&["check", "examples/dynamic_guard.nr", "--json"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    let text = String::from_utf8(output.stdout).unwrap();
    let last: Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
    assert_eq!(last["status"], "guarded");
    assert!(!last["guards"].as_array().unwrap().is_empty());
    assert_eq!(
        invoke(&["check", "examples/dynamic_guard.nr", "--strict"])
            .status
            .code(),
        Some(1)
    );
    let run = invoke(&["run", "examples/dynamic_guard.nr", "--json"]);
    assert_eq!(run.status.code(), Some(1));
    let diagnostic: Value = serde_json::from_slice(&run.stderr).unwrap();
    assert_eq!(diagnostic["phase"], "runtime");
}

#[test]
fn missing_files_are_source_less_json_errors() {
    let output = invoke(&["check", "tests/fixtures/does-not-exist.nr", "--json"]);
    assert_eq!(output.status.code(), Some(2));
    let text = String::from_utf8(output.stdout).unwrap();
    let diagnostic: Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
    assert_eq!(diagnostic["phase"], "load");
    assert!(diagnostic["primary_span"].is_null());
}

#[test]
fn check_does_not_emit_program_stdout() {
    let output = invoke(&["check", "examples/hello.nr", "--json"]);
    assert!(output.status.success());
    let value: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(value["status"], "verified");
    assert!(
        !String::from_utf8(output.stdout)
            .unwrap()
            .contains("Hello from Neura")
    );
}

#[test]
fn run_step_budget_is_explicit_and_validated() {
    assert!(
        invoke(&["run", "examples/hello.nr", "--max-steps", "1000"])
            .status
            .success()
    );
    let limited = invoke(&["run", "examples/hello.nr", "--max-steps", "1", "--json"]);
    assert_eq!(limited.status.code(), Some(1));
    let error: Value = serde_json::from_slice(&limited.stderr).unwrap();
    assert_eq!(error["code"], "NR-RUNTIME-003");
    assert_eq!(
        invoke(&["run", "examples/hello.nr", "--max-steps", "0"])
            .status
            .code(),
        Some(2)
    );
    assert_eq!(
        invoke(&["check", "examples/hello.nr", "--max-steps", "1000"])
            .status
            .code(),
        Some(2)
    );
}

#[test]
fn run_resource_limits_are_validated_before_execution() {
    for flag in [
        "--max-steps",
        "--max-tensor-elements",
        "--max-total-tensor-elements",
        "--max-matmul-work",
    ] {
        for value in ["0", "-1", "1.5", "18446744073709551616", "invalid"] {
            let result = invoke(&["run", "does-not-exist.nr", flag, value, "--json"]);
            assert_eq!(result.status.code(), Some(2), "{flag} {value}");
            assert!(result.stdout.is_empty());
            let error: Value = serde_json::from_slice(&result.stderr).unwrap();
            assert_eq!(error["code"], "NR-CLI-001", "{flag} {value}");
            assert!(error["message"].as_str().unwrap().contains(flag));
        }
        let missing = invoke(&["run", "does-not-exist.nr", "--json", flag]);
        assert_eq!(missing.status.code(), Some(2));
        let error: Value = serde_json::from_slice(&missing.stderr).unwrap();
        assert_eq!(error["code"], "NR-CLI-001");
        for command in ["check", "new"] {
            let result = invoke(&[command, "does-not-exist.nr", flag, "10", "--json"]);
            assert_eq!(result.status.code(), Some(2));
            let stream = if command == "check" {
                &result.stdout
            } else {
                &result.stderr
            };
            let message = String::from_utf8_lossy(stream);
            let error: Value = serde_json::from_str(message.lines().next().unwrap()).unwrap();
            assert_eq!(error["code"], "NR-CLI-001");
        }
    }
}

#[test]
fn run_resource_limits_constrain_actual_tensor_execution() {
    let temp = TemporaryProject::new();
    temp.write(
        "main.nr",
        "fn main() -> unit:\n    let x = tensor([[1.0, 2.0], [3.0, 4.0]])\n    print(x @ x)\n",
    );
    let default = temp.invoke(&["run", "."]);
    assert!(default.status.success());
    for (flag, value) in [
        ("--max-steps", "1"),
        ("--max-tensor-elements", "3"),
        ("--max-total-tensor-elements", "3"),
        ("--max-matmul-work", "7"),
    ] {
        let result = temp.invoke(&["run", ".", flag, value, "--json"]);
        assert_eq!(result.status.code(), Some(1), "{flag} {value}");
        let error: Value = serde_json::from_slice(&result.stderr).unwrap();
        assert_eq!(error["code"], "NR-RUNTIME-003", "{flag} {value}");
        assert_eq!(error["phase"], "runtime");
    }
    let sufficient = temp.invoke(&[
        "run",
        ".",
        "--max-steps",
        "1000",
        "--max-tensor-elements",
        "4",
        "--max-total-tensor-elements",
        "100",
        "--max-matmul-work",
        "8",
    ]);
    assert!(
        sufficient.status.success(),
        "{}",
        String::from_utf8_lossy(&sufficient.stderr)
    );
    assert_eq!(sufficient.stdout, default.stdout);
}

struct TemporaryProject(PathBuf);

impl TemporaryProject {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "neura-cli-{}-{unique}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn write(&self, name: &str, text: &str) {
        fs::write(self.0.join(name), text).unwrap();
    }
    fn invoke(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_neura"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap()
    }
}

impl Drop for TemporaryProject {
    fn drop(&mut self) {
        // Only this exclusively created temporary directory is owned by the test.
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn annotation_sources_hit_the_builder_budget_before_opening_later_files() {
    let temp = TemporaryProject::new();
    temp.write("large.txt", &"x".repeat(256 * 1024));
    let mut args = vec![
        "label",
        "create",
        "blocked.json",
        "--classes",
        "a",
        "--json",
    ];
    for _ in 0..33 {
        args.extend(["--text", "large.txt"]);
    }
    // A late-only validation would reach this nonexistent source first.
    args.extend(["--text", "never-open-this.txt"]);
    let result = temp.invoke(&args);
    assert_eq!(result.status.code(), Some(1));
    assert!(result.stdout.is_empty());
    let diagnostic: Value = serde_json::from_slice(&result.stderr).unwrap();
    assert_eq!(diagnostic["code"], "NR-LABEL-004");
    assert!(!temp.0.join("blocked.json").exists());
}

#[test]
fn expanding_keyword_rules_refuse_the_budget_without_changing_the_project() {
    let temp = TemporaryProject::new();
    let classes: Vec<_> = (0..128)
        .map(|i| format!("c{i:03}{}", "a".repeat(124)))
        .collect();
    let hash = neura_data::annotations::digest(b"x");
    let samples: Vec<_> = (0..5000)
        .map(|i| {
            serde_json::json!({"id":format!("sample-{i:04}"),"kind":"text",
            "text":"x","sha256":hash,"annotations":[]})
        })
        .collect();
    let project = serde_json::json!({"schema_version":1,"name":"expansion",
        "classes":classes,"samples":samples})
    .to_string();
    temp.write("project.json", &project);
    let rules: serde_json::Map<_, _> = classes
        .iter()
        .map(|name| (name.clone(), serde_json::json!(["x"])))
        .collect();
    temp.write("rules.json", &Value::Object(rules).to_string());
    let result = temp.invoke(&["label", "suggest", "project.json", "rules.json", "--json"]);
    assert_eq!(result.status.code(), Some(1));
    assert!(result.stdout.is_empty());
    let diagnostic: Value = serde_json::from_slice(&result.stderr).unwrap();
    assert_eq!(diagnostic["code"], "NR-LABEL-004");
    assert_eq!(
        fs::read_to_string(temp.0.join("project.json")).unwrap(),
        project
    );
}

#[test]
fn new_project_checks_and_trains_with_spaces_and_unicode_in_its_path() {
    let temp = TemporaryProject::new();
    let name = "моя модель";
    let created = temp.invoke(&["new", name, "--json"]);
    assert!(
        created.status.success(),
        "{}",
        String::from_utf8_lossy(&created.stderr)
    );
    let result: Value = serde_json::from_slice(&created.stdout).unwrap();
    assert_eq!(result["message_type"], "project_created");
    assert_eq!(
        result["files"],
        serde_json::json!([
            "main.nr",
            "model.nr",
            "train.csv",
            "validation.csv",
            "predict.nr",
            "README.md"
        ])
    );
    assert_eq!(
        Path::new(result["path"].as_str().unwrap()),
        fs::canonicalize(temp.0.join(name)).unwrap()
    );
    let checked = temp.invoke(&["check", name, "--json"]);
    assert!(
        checked.status.success(),
        "{}",
        String::from_utf8_lossy(&checked.stdout)
    );
    assert!(!String::from_utf8_lossy(&checked.stdout).contains("initial loss"));
    let trained = temp.invoke(&["run", name]);
    assert!(
        trained.status.success(),
        "{}",
        String::from_utf8_lossy(&trained.stderr)
    );
    let output = String::from_utf8(trained.stdout).unwrap();
    assert!(output.contains("validation MSE:"));
    assert!(output.contains("saved model:"));
    let predicted = temp.invoke(&["run", &format!("{name}/predict.nr")]);
    assert!(
        predicted.status.success(),
        "{}",
        String::from_utf8_lossy(&predicted.stderr)
    );
    assert!(String::from_utf8_lossy(&predicted.stdout).contains("loaded model predictions:"));
}

#[test]
fn generated_training_rejects_empty_inputs_before_replacing_weights() {
    for empty in ["train.csv", "validation.csv", "both"] {
        let temp = TemporaryProject::new();
        assert!(temp.invoke(&["new", "project"]).status.success());
        let old_weights = b"previous model must remain unchanged";
        fs::write(temp.0.join("project/model.safetensors"), old_weights).unwrap();
        for file in ["train.csv", "validation.csv"] {
            if empty == file || empty == "both" {
                temp.write(&format!("project/{file}"), "x1,x2,y\n");
            }
        }
        let result = temp.invoke(&["run", "project", "--json"]);
        assert_eq!(result.status.code(), Some(1), "{empty}");
        let error: Value = serde_json::from_slice(&result.stderr).unwrap();
        assert_eq!(error["code"], "NR-RUNTIME-014", "{empty}: {error}");
        let expected = if empty == "validation.csv" {
            "Validation data must contain at least one row"
        } else {
            "Training data must contain at least one row"
        };
        assert_eq!(error["message"], expected);
        assert_eq!(
            fs::read(temp.0.join("project/model.safetensors")).unwrap(),
            old_weights
        );
    }
}

#[test]
fn next_token_model_trains_and_predicts_in_a_fresh_process() {
    let temp = TemporaryProject::new();
    for file in [
        "model.nr",
        "main.nr",
        "predict.nr",
        "train.csv",
        "validation.csv",
    ] {
        fs::copy(
            root().join("examples/next_token").join(file),
            temp.0.join(file),
        )
        .unwrap();
    }
    for entry in [".", "predict.nr"] {
        let checked = temp.invoke(&["check", entry, "--json"]);
        assert!(
            checked.status.success(),
            "{}",
            String::from_utf8_lossy(&checked.stdout)
        );
    }
    assert!(!temp.0.join("model.safetensors").exists());
    let trained = temp.invoke(&["run", "."]);
    assert!(
        trained.status.success(),
        "{}",
        String::from_utf8_lossy(&trained.stderr)
    );
    assert!(String::from_utf8_lossy(&trained.stdout).contains("validation cross entropy:"));
    assert!(temp.0.join("model.safetensors").is_file());
    let predicted = temp.invoke(&["run", "predict.nr"]);
    assert!(
        predicted.status.success(),
        "{}",
        String::from_utf8_lossy(&predicted.stderr)
    );
    assert!(String::from_utf8_lossy(&predicted.stdout).contains("next-token probabilities:"));
}

#[test]
fn new_refuses_existing_files_and_directories_without_overwriting_them() {
    let temp = TemporaryProject::new();
    temp.write("existing", "user content");
    fs::create_dir(temp.0.join("directory")).unwrap();
    fs::create_dir(temp.0.join("empty")).unwrap();
    temp.write("directory/main.nr", "user program");
    for name in ["existing", "directory", "empty"] {
        let output = temp.invoke(&["new", name, "--json"]);
        assert_eq!(output.status.code(), Some(2));
        assert!(output.stdout.is_empty());
        let error: Value = serde_json::from_slice(&output.stderr).unwrap();
        assert_eq!(error["code"], "NR-IO-003");
    }
    assert_eq!(
        fs::read_to_string(temp.0.join("existing")).unwrap(),
        "user content"
    );
    assert_eq!(
        fs::read_to_string(temp.0.join("directory/main.nr")).unwrap(),
        "user program"
    );
    assert!(!temp.0.join("directory/model.nr").exists());
    assert_eq!(fs::read_dir(temp.0.join("empty")).unwrap().count(), 0);
    let missing_parent = temp.invoke(&["new", "absent/child", "--json"]);
    assert_eq!(missing_parent.status.code(), Some(2));
    assert!(!temp.0.join("absent").exists());
}

#[test]
fn modular_mlp_matches_the_single_file_training_result() {
    assert_eq!(
        successful_example("examples/modular"),
        successful_example("examples/train_mlp.nr")
    );
}

#[test]
fn imported_check_errors_keep_the_original_file_hash_and_local_line() {
    let temp = TemporaryProject::new();
    temp.write(
        "main.nr",
        "from model import bad\nfn main() -> unit:\n    return\n",
    );
    let text = "\u{feff}fn bad() -> i64:\r\n    return true\r\n";
    temp.write("model.nr", text);
    let checked = temp.invoke(&["check", ".", "--json"]);
    assert_eq!(checked.status.code(), Some(1));
    let output = String::from_utf8(checked.stdout).unwrap();
    let error: Value = serde_json::from_str(output.lines().next().unwrap()).unwrap();
    assert_eq!(error["phase"], "check");
    let span = &error["primary_span"];
    assert_eq!(
        Path::new(span["path"].as_str().unwrap()),
        fs::canonicalize(temp.0.join("model.nr")).unwrap()
    );
    assert_eq!(span["line_start"], 2);
    assert_eq!(
        span["source_sha256"],
        neura_core::Source::new("model.nr", text).sha256
    );
    assert!(span["byte_end"].as_u64().unwrap() <= text.len() as u64);
}

#[test]
fn imported_runtime_errors_and_missing_modules_follow_json_stream_contract() {
    let temp = TemporaryProject::new();
    temp.write(
        "main.nr",
        "from model import divide\nfn main() -> unit:\n    print(divide(0))\n",
    );
    let model = "fn divide(n: i64) -> i64:\n    return 10 / n\n";
    temp.write("model.nr", model);
    let run = temp.invoke(&["run", ".", "--json"]);
    assert_eq!(run.status.code(), Some(1));
    assert!(run.stdout.is_empty());
    let error: Value = serde_json::from_slice(&run.stderr).unwrap();
    assert_eq!(error["phase"], "runtime");
    assert_eq!(error["primary_span"]["line_start"], 2);
    assert_eq!(
        error["primary_span"]["source_sha256"],
        neura_core::Source::new("model.nr", model).sha256
    );
    temp.write(
        "main.nr",
        "from absent import missing\nfn main() -> unit:\n    return\n",
    );
    let missing = temp.invoke(&["check", ".", "--json"]);
    assert!(!missing.status.success());
    assert!(missing.stderr.is_empty());
    let output = String::from_utf8(missing.stdout).unwrap();
    let messages: Vec<Value> = output
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(messages[0]["primary_span"]["line_start"], 1);
    assert_eq!(messages.last().unwrap()["status"], "invalid");
}
