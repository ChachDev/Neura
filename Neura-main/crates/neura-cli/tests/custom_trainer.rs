//! Custom models share the same Neura trainer. Each CLI invocation below starts
//! a separate process; no interpreter or optimizer instance survives a load.
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

struct Work {
    path: PathBuf,
    owned_parent: PathBuf,
}

impl Work {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let parent = root().join("target/trainer-chat/custom-trainer-tests");
        fs::create_dir_all(&parent).unwrap();
        let parent = parent.canonicalize().unwrap();
        let path = parent.join(format!(
            "{}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self {
            path: path.canonicalize().unwrap(),
            owned_parent: parent,
        }
    }

    fn example(&self, source: &Path, name: &str) -> PathBuf {
        let destination = self.path.join(name);
        fs::create_dir(&destination).unwrap();
        for entry in fs::read_dir(source).unwrap() {
            let entry = entry.unwrap();
            if entry.file_type().unwrap().is_file() {
                fs::copy(entry.path(), destination.join(entry.file_name())).unwrap();
            }
        }
        destination
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        // This exact directory was created exclusively above. Check the resolved
        // absolute boundary before recursively removing our test-owned files.
        if let Ok(path) = self.path.canonicalize()
            && path.starts_with(&self.owned_parent)
            && path.parent() == Some(self.owned_parent.as_path())
        {
            let _ = fs::remove_dir_all(path);
        }
    }
}

fn examples() -> Vec<PathBuf> {
    let mut directories: Vec<_> = fs::read_dir(root().join("examples/custom-training"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.is_dir() && path.join("model.nr").is_file())
        .collect();
    directories.sort();
    assert_eq!(
        directories.len(),
        2,
        "two independently defined custom models"
    );
    directories
}

fn invoke(directory: &Path, arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_neura"))
        .current_dir(directory)
        .args(arguments)
        .output()
        .unwrap()
}

fn ok(directory: &Path, arguments: &[&str]) -> Output {
    let output = invoke(directory, arguments);
    assert!(
        output.status.success(),
        "{} {arguments:?}: stdout={} stderr={}",
        directory.display(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

fn failed(directory: &Path, arguments: &[&str], code: &str) -> Output {
    let output = invoke(directory, arguments);
    assert!(
        !output.status.success(),
        "unexpected success: {arguments:?}"
    );
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(combined.contains(code), "expected {code}: {combined}");
    assert!(!combined.contains("NR-INTERNAL-001"), "{combined}");
    output
}

fn train(directory: &Path, resume: bool, epochs: u64) {
    fs::write(
        directory.join("test-entry.nr"),
        format!(
            "from main import fit\n\nfn main() -> unit:\n    fit({}, {epochs})\n",
            if resume { "true" } else { "false" }
        ),
    )
    .unwrap();
    ok(directory, &["run", "test-entry.nr", "--json"]);
}

fn epoch(directory: &Path, resume: bool, expected: [i64; 4]) {
    fs::write(
        directory.join("test-entry.nr"),
        format!(
            "from main import fit_epoch\n\nfn main() -> unit:\n    let boundary = fit_epoch({})\n    assert(boundary[0] == {})\n    assert(boundary[1] == {})\n    assert(boundary[2] == {})\n    assert(boundary[3] == {})\n    save_state(\"boundary.nstate\", boundary)\n",
            if resume { "true" } else { "false" },
            expected[0], expected[1], expected[2], expected[3]
        ),
    )
    .unwrap();
    ok(directory, &["check", "test-entry.nr", "--json"]);
    ok(directory, &["run", "test-entry.nr", "--json"]);
    let boundary: Value =
        serde_json::from_slice(&fs::read(directory.join("boundary.nstate")).unwrap()).unwrap();
    for (position, value) in expected.iter().enumerate() {
        assert_eq!(boundary["payload"]["items"][position]["value"], *value);
    }
}

fn read_state(directory: &Path) -> Value {
    serde_json::from_slice(&fs::read(directory.join("training.nstate")).unwrap()).unwrap()
}

fn write_state(directory: &Path, state: &Value) {
    fs::write(
        directory.join("training.nstate"),
        serde_json::to_vec(state).unwrap(),
    )
    .unwrap();
}

fn weights(directory: &Path) -> BTreeMap<String, (Value, Vec<u8>)> {
    let bytes = fs::read(directory.join("model.safetensors")).unwrap();
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + header_len]).unwrap();
    header
        .as_object()
        .unwrap()
        .iter()
        .filter(|(name, _)| name.as_str() != "__metadata__")
        .map(|(name, value)| {
            let start = value["data_offsets"][0].as_u64().unwrap() as usize;
            let end = value["data_offsets"][1].as_u64().unwrap() as usize;
            (
                name.clone(),
                (
                    value["shape"].clone(),
                    bytes[8 + header_len + start..8 + header_len + end].to_vec(),
                ),
            )
        })
        .collect()
}

fn artifact_bytes(directory: &Path) -> (Vec<u8>, Vec<u8>) {
    (
        fs::read(directory.join("training.nstate")).unwrap(),
        fs::read(directory.join("model.safetensors")).unwrap(),
    )
}

fn replace_body(source: &str, function: &str, body: &str) -> String {
    let prefix = format!("fn {function}");
    let start = source.find(&prefix).expect("model function exists");
    let body_start = start + source[start..].find('\n').unwrap() + 1;
    let end = source[body_start..]
        .find("\nfn ")
        .map_or(source.len(), |offset| body_start + offset + 1);
    format!("{}{body}\n{}", &source[..body_start], &source[end..])
}

#[test]
fn scaffold_and_both_models_use_identical_importable_trainer_source() {
    let work = Work::new();
    let created = ok(&work.path, &["new", "моя модель", "--json"]);
    let receipt: Value = serde_json::from_slice(&created.stdout).unwrap();
    assert_eq!(
        receipt["files"],
        json!([
            "main.nr",
            "model.nr",
            "train.csv",
            "validation.csv",
            "predict.nr",
            "README.md"
        ])
    );
    let scaffold = work.path.join("моя модель");
    let shared = fs::read(scaffold.join("main.nr")).unwrap();
    for source in examples() {
        assert_eq!(fs::read(source.join("main.nr")).unwrap(), shared);
    }
    ok(&scaffold, &["check", ".", "--json"]);
    train(&scaffold, false, 1);
    let saved = artifact_bytes(&scaffold);
    train(&scaffold, true, 0);
    assert_eq!(artifact_bytes(&scaffold), saved);
}

#[test]
fn independent_process_resume_and_zero_epoch_roundtrip_match_uninterrupted_training() {
    let work = Work::new();
    for (index, source) in examples().iter().enumerate() {
        let resumed = work.example(source, &format!("{index}-resumed"));
        let reference = work.example(source, &format!("{index}-continuous"));
        train(&resumed, false, 1);
        let first = artifact_bytes(&resumed);
        train(&resumed, true, 0);
        assert_eq!(
            artifact_bytes(&resumed),
            first,
            "zero epochs must preserve every saved bit"
        );
        train(&resumed, true, 1);
        train(&reference, false, 2);
        assert_eq!(
            fs::read(resumed.join("training.nstate")).unwrap(),
            fs::read(reference.join("training.nstate")).unwrap(),
            "parameter bits, AdamW moments, counters and settings must all match"
        );
        assert_eq!(weights(&resumed), weights(&reference));
        assert_eq!(read_state(&resumed)["payload"]["items"][3]["value"], 2);
    }
}

#[test]
fn single_epoch_adapter_reports_a_flushed_boundary_and_matches_uninterrupted_training() {
    let work = Work::new();
    for (index, source) in examples().iter().enumerate() {
        let adapted = work.example(source, &format!("{index}-adapted"));
        let reference = work.example(source, &format!("{index}-reference"));
        epoch(&adapted, false, [1, 2, 9, 0]);
        epoch(&adapted, true, [2, 4, 9, 0]);
        train(&reference, false, 2);
        assert_eq!(artifact_bytes(&adapted), artifact_bytes(&reference));
    }
}

#[test]
fn epoch_adapter_flushes_exact_and_partial_accumulation_windows_for_different_batch_sizes() {
    let work = Work::new();
    for (index, source) in examples().iter().enumerate() {
        for (batch_size, accumulate, updates) in [(3, 1, 3), (3, 3, 1), (2, 3, 2), (20, 10, 1)] {
            let directory =
                work.example(source, &format!("{index}-batch-{batch_size}-{accumulate}"));
            let path = directory.join("model.nr");
            let original = fs::read_to_string(&path).unwrap();
            fs::write(
                path,
                replace_body(
                    &original,
                    "recipe",
                    &format!("    return (0.03, {batch_size}, {accumulate}, 1, 1.0)"),
                ),
            )
            .unwrap();
            epoch(&directory, false, [1, updates, 9, 0]);
            epoch(&directory, true, [2, updates * 2, 9, 0]);
        }
    }
}

#[test]
fn both_default_models_finish_their_validation_assertions_and_predict_in_a_new_process() {
    let work = Work::new();
    for (index, source) in examples().iter().enumerate() {
        let directory = work.example(source, &format!("quality-{index}"));
        ok(&directory, &["check", ".", "--json"]);
        let result = ok(&directory, &["run", ".", "--json"]);
        assert!(String::from_utf8_lossy(&result.stdout).contains("saved model:"));
        assert!(
            read_state(&directory)["payload"]["items"][3]["value"]
                .as_i64()
                .unwrap()
                > 1
        );
        ok(&directory, &["run", "predict.nr", "--json"]);
    }
}

#[test]
fn incompatible_parameter_and_loss_shapes_fail_before_any_training_artifact_is_written() {
    let work = Work::new();
    for (index, source) in examples().iter().enumerate() {
        for (mutation, code) in [("initialize", "NR-TYPE-001"), ("loss", "NR-SHAPE-001")] {
            let directory = work.example(source, &format!("{index}-bad-{mutation}"));
            let path = directory.join("model.nr");
            let original = fs::read_to_string(&path).unwrap();
            let changed = if mutation == "initialize" {
                replace_body(&original, "initialize", "    return (zeros(97),)")
            } else {
                format!(
                    "{original}\nfn incompatible_loss_contract() -> unit:\n    let invalid = loss(initialize(), zeros(2, 97), zeros(2, 89))\n"
                )
            };
            fs::write(path, changed).unwrap();
            failed(&directory, &["check", ".", "--json"], code);
            failed(&directory, &["run", ".", "--json"], code);
            assert!(!directory.join("training.nstate").exists());
            assert!(!directory.join("model.safetensors").exists());
        }
    }
}

#[test]
fn differentiated_model_effects_are_rejected_transitively_before_execution() {
    let work = Work::new();
    for (index, source) in examples().iter().enumerate() {
        let directory = work.example(source, &format!("effect-{index}"));
        let path = directory.join("model.nr");
        let original = fs::read_to_string(&path).unwrap();
        let changed = replace_body(&original, "loss", "    return impure_objective()");
        fs::write(
            path,
            format!("{changed}\nfn impure_objective() -> Tensor[f32]:\n    save_state(\"must-not-write.nstate\", 1)\n    return tensor(0.0)\n"),
        )
        .unwrap();
        failed(&directory, &["check", ".", "--json"], "NR-UNSUPPORTED-012");
        failed(&directory, &["run", ".", "--json"], "NR-UNSUPPORTED-012");
        assert!(!directory.join("must-not-write.nstate").exists());
        assert!(!directory.join("training.nstate").exists());
        assert!(!directory.join("model.safetensors").exists());
    }
}

#[test]
fn all_model_hooks_reject_transitive_io_and_rng_before_any_execution() {
    let work = Work::new();
    for (index, source) in examples().iter().enumerate() {
        for hook in ["initialize", "contract", "recipe", "columns", "metric"] {
            for effect in ["io", "rng"] {
                let directory = work.example(source, &format!("hook-{index}-{hook}-{effect}"));
                let path = directory.join("model.nr");
                let original = fs::read_to_string(&path).unwrap();
                let prefix = format!("fn {hook}");
                let start = original.find(&prefix).unwrap();
                let body_start = start + original[start..].find('\n').unwrap() + 1;
                let body = if effect == "io" {
                    "    save_state(\"must-not-write.nstate\", 1)\n    return zeros()"
                } else {
                    "    return randn(7)"
                };
                let changed = format!(
                    "{}    let hidden = hook_helper()\n{}\nfn hook_helper() -> Tensor[f32]:\n{body}\n",
                    &original[..body_start],
                    &original[body_start..]
                );
                fs::write(path, changed).unwrap();
                failed(&directory, &["check", ".", "--json"], "NR-UNSUPPORTED-012");
                failed(&directory, &["run", ".", "--json"], "NR-UNSUPPORTED-012");
                assert!(!directory.join("must-not-write.nstate").exists());
                assert!(!directory.join("training.nstate").exists());
                assert!(!directory.join("model.safetensors").exists());
            }
        }
    }
}

#[test]
fn mutable_model_configuration_is_rejected_before_training() {
    let work = Work::new();
    for (index, source) in examples().iter().enumerate() {
        let directory = work.example(source, &format!("mutable-hook-{index}"));
        let path = directory.join("model.nr");
        let original = fs::read_to_string(&path).unwrap();
        fs::write(
            path,
            replace_body(
                &original,
                "recipe",
                "    var learning_rate = 0.03\n    learning_rate = learning_rate + 0.01\n    return (learning_rate, 4, 2, 1, 1.0)",
            ),
        )
        .unwrap();
        failed(&directory, &["check", ".", "--json"], "NR-UNSUPPORTED-011");
        failed(&directory, &["run", ".", "--json"], "NR-UNSUPPORTED-011");
        assert!(!directory.join("training.nstate").exists());
        assert!(!directory.join("model.safetensors").exists());
    }
}

#[test]
fn inconsistent_epoch_or_optimizer_counters_are_rejected_even_for_zero_epoch_resume() {
    let work = Work::new();
    for (index, source) in examples().iter().enumerate() {
        let directory = work.example(source, &format!("counter-{index}"));
        train(&directory, false, 1);
        let original = read_state(&directory);
        for (counter, value) in [("epoch", 2), ("step", 3), ("epoch", -1), ("step", -1)] {
            for epochs in [0, 1] {
                let mut changed = original.clone();
                if counter == "epoch" {
                    changed["payload"]["items"][3]["value"] = json!(value);
                } else {
                    changed["payload"]["items"][2]["items"][2]["value"] = json!(value);
                }
                write_state(&directory, &changed);
                let before = artifact_bytes(&directory);
                fs::write(
                    directory.join("test-entry.nr"),
                    format!("from main import fit\nfn main() -> unit:\n    fit(true, {epochs})\n"),
                )
                .unwrap();
                failed(
                    &directory,
                    &["run", "test-entry.nr", "--json"],
                    "NR-RUNTIME-014",
                );
                assert_eq!(
                    artifact_bytes(&directory),
                    before,
                    "{counter}={value}, epochs={epochs}"
                );
            }
        }
        write_state(&directory, &original);
        let data_path = directory.join("train.csv");
        let data = fs::read_to_string(&data_path).unwrap();
        let reduced = data.lines().take(5).collect::<Vec<_>>().join("\n") + "\n";
        fs::write(data_path, reduced).unwrap();
        let before = artifact_bytes(&directory);
        fs::write(
            directory.join("test-entry.nr"),
            "from main import fit\nfn main() -> unit:\n    fit(true, 0)\n",
        )
        .unwrap();
        failed(
            &directory,
            &["run", "test-entry.nr", "--json"],
            "NR-RUNTIME-014",
        );
        assert_eq!(
            artifact_bytes(&directory),
            before,
            "data changed expected updates/epoch"
        );
    }
}

#[test]
fn invalid_native_versions_structure_and_parameter_shapes_preserve_existing_artifacts() {
    let work = Work::new();
    for (index, source) in examples().iter().enumerate() {
        let directory = work.example(source, &format!("native-{index}"));
        train(&directory, false, 1);
        let original = read_state(&directory);
        for mutation in ["version", "structure", "parameter_shape", "optimizer_shape"] {
            let mut changed = original.clone();
            let code = match mutation {
                "version" => {
                    changed["version"] = json!(999);
                    "NR-STATE-002"
                }
                "structure" => {
                    changed["payload"]["items"].as_array_mut().unwrap().pop();
                    "NR-STATE-003"
                }
                "parameter_shape" => {
                    changed["payload"]["items"][1]["items"][0]["shape"][0] = json!(97);
                    "NR-STATE-003"
                }
                "optimizer_shape" => {
                    changed["payload"]["items"][2]["items"][0]["items"][0]["shape"][0] = json!(97);
                    "NR-STATE-003"
                }
                _ => unreachable!(),
            };
            write_state(&directory, &changed);
            let before = artifact_bytes(&directory);
            fs::write(
                directory.join("test-entry.nr"),
                "from main import fit\nfn main() -> unit:\n    fit(true, 1)\n",
            )
            .unwrap();
            failed(&directory, &["run", "test-entry.nr", "--json"], code);
            assert_eq!(
                artifact_bytes(&directory),
                before,
                "{mutation} must fail before saving"
            );
        }
    }
}

#[test]
fn changed_model_contract_and_recipe_are_rejected_before_an_optimizer_update() {
    let work = Work::new();
    for (index, source) in examples().iter().enumerate() {
        let directory = work.example(source, &format!("metadata-{index}"));
        train(&directory, false, 1);
        let original = read_state(&directory);
        // Every declared metadata field is independently guarded: trainer
        // version, model identity/revision, optimizer, data order and RNG kind.
        for position in 0..6 {
            let mut changed = original.clone();
            changed["payload"]["items"][0]["items"][position]["value"] = json!(999);
            write_state(&directory, &changed);
            let before = artifact_bytes(&directory);
            fs::write(
                directory.join("test-entry.nr"),
                "from main import fit\nfn main() -> unit:\n    fit(true, 1)\n",
            )
            .unwrap();
            failed(
                &directory,
                &["run", "test-entry.nr", "--json"],
                "NR-RUNTIME-014",
            );
            assert_eq!(
                artifact_bytes(&directory),
                before,
                "metadata field {position}"
            );
        }
        for position in [5, 6] {
            let mut changed = original.clone();
            changed["payload"]["items"][position]["value"] = json!(999);
            write_state(&directory, &changed);
            let before = artifact_bytes(&directory);
            failed(
                &directory,
                &["run", "test-entry.nr", "--json"],
                "NR-RUNTIME-014",
            );
            assert_eq!(
                artifact_bytes(&directory),
                before,
                "recipe field {position}"
            );
        }
        let mut changed = original.clone();
        changed["payload"]["items"][4]["bits"] = json!("3f800000");
        write_state(&directory, &changed);
        let before = artifact_bytes(&directory);
        failed(
            &directory,
            &["run", "test-entry.nr", "--json"],
            "NR-RUNTIME-014",
        );
        assert_eq!(artifact_bytes(&directory), before, "learning rate mismatch");

        // Change the model's declared contract without altering any Tensor
        // shape: prototype matching alone cannot detect this incompatibility.
        write_state(&directory, &original);
        let path = directory.join("model.nr");
        let model = fs::read_to_string(&path).unwrap();
        let metadata = &original["payload"]["items"][0]["items"];
        let identity = metadata[1]["value"].as_i64().unwrap();
        let revision = metadata[2]["value"].as_i64().unwrap();
        fs::write(
            path,
            replace_body(
                &model,
                "contract",
                &format!("    return (1, {identity}, {}, 1, 1, 0)", revision + 1),
            ),
        )
        .unwrap();
        ok(&directory, &["check", "test-entry.nr", "--json"]);
        let before = artifact_bytes(&directory);
        failed(
            &directory,
            &["run", "test-entry.nr", "--json"],
            "NR-RUNTIME-014",
        );
        assert_eq!(artifact_bytes(&directory), before, "changed model contract");
    }
}

#[test]
fn a_tiny_learning_rate_mismatch_is_rejected_without_squared_difference_underflow() {
    let work = Work::new();
    let directory = work.example(&examples()[0], "tiny-rate");
    let path = directory.join("model.nr");
    let original = fs::read_to_string(&path).unwrap();
    fs::write(
        path,
        replace_body(&original, "recipe", "    return (1e-30, 4, 2, 1, 0.5)"),
    )
    .unwrap();
    train(&directory, false, 0);
    let mut state = read_state(&directory);
    let expected = 1e-30f32;
    let changed = f32::from_bits(expected.to_bits() + 1);
    assert_ne!(expected, changed);
    assert_eq!((expected - changed) * (expected - changed), 0.0);
    state["payload"]["items"][4]["bits"] = json!(format!("{:08x}", changed.to_bits()));
    write_state(&directory, &state);
    let before = artifact_bytes(&directory);
    fs::write(
        directory.join("test-entry.nr"),
        "from main import fit\nfn main() -> unit:\n    fit(true, 1)\n",
    )
    .unwrap();
    failed(
        &directory,
        &["run", "test-entry.nr", "--json"],
        "NR-RUNTIME-014",
    );
    assert_eq!(artifact_bytes(&directory), before);
}

#[test]
fn an_extra_model_contract_member_fails_static_validation_before_execution() {
    let work = Work::new();
    for (index, source) in examples().iter().enumerate() {
        let directory = work.example(source, &format!("extra-contract-{index}"));
        let path = directory.join("model.nr");
        let original = fs::read_to_string(&path).unwrap();
        let changed = replace_body(
            &original,
            "contract",
            "    return (1, 2001, 1, 1, 1, 0, 99)",
        )
        .replacen(
            "fn contract() -> (i64, i64, i64, i64, i64, i64):",
            "fn contract() -> (i64, i64, i64, i64, i64, i64, i64):",
            1,
        );
        fs::write(path, changed).unwrap();
        failed(&directory, &["check", ".", "--json"], "NR-TYPE-001");
        failed(&directory, &["run", ".", "--json"], "NR-TYPE-001");
        assert!(!directory.join("training.nstate").exists());
        assert!(!directory.join("model.safetensors").exists());
    }
}
