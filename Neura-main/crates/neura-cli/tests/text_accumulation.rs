use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

struct Work(PathBuf);
impl Work {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!(
                "text-accumulation-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir(&path).unwrap();
        Self(path.canonicalize().unwrap())
    }
    fn path(&self, name: &str) -> String {
        self.0.join(name).to_string_lossy().into_owned()
    }
}
impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn invoke(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_neura"))
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .args(args)
        .output()
        .unwrap()
}
fn ok(args: &[&str]) -> Value {
    let output = invoke(args);
    assert!(
        output.status.success(),
        "{args:?}: {} {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}
fn read(path: &str, name: &str) -> Value {
    serde_json::from_slice(&fs::read(Path::new(path).join(name)).unwrap()).unwrap()
}
fn prepare(path: &str, recipe: &str, batch: &str, accumulation: &str, epochs: &str) {
    ok(&[
        "text",
        "prepare",
        "examples/text_classification/labeled.json",
        path,
        "--recipe",
        recipe,
        "--batch",
        batch,
        "--accumulate",
        accumulation,
        "--epochs",
        epochs,
        "--json",
    ]);
}
fn close(left: f32, right: f32) {
    assert!(
        left.is_finite()
            && right.is_finite()
            && (left - right).abs() <= 2e-6 + 2e-4 * left.abs().max(right.abs()),
        "{left} != {right}"
    );
}
fn compare_state(left: &Value, right: &Value) {
    assert_eq!(left["kind"], right["kind"]);
    match left["kind"].as_str().unwrap() {
        "tuple" => {
            let a = left["items"].as_array().unwrap();
            let b = right["items"].as_array().unwrap();
            assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(b) {
                compare_state(x, y);
            }
        }
        "i64" => assert_eq!(left["value"], right["value"]),
        "tensor" => {
            assert_eq!(left["shape"], right["shape"]);
            let a = left["bits"].as_str().unwrap();
            let b = right["bits"].as_str().unwrap();
            assert_eq!(a.len(), b.len());
            for i in (0..a.len()).step_by(8) {
                close(
                    f32::from_bits(u32::from_str_radix(&a[i..i + 8], 16).unwrap()),
                    f32::from_bits(u32::from_str_radix(&b[i..i + 8], 16).unwrap()),
                );
            }
        }
        other => panic!("unexpected state {other}"),
    }
}
fn weights(path: &str) -> Vec<f32> {
    let data = fs::read(Path::new(path).join("model.safetensors")).unwrap();
    let header = u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
    data[8 + header..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect()
}

#[test]
fn generated_microbatches_match_full_batches_including_both_epoch_tails() {
    let work = Work::new();
    for recipe in ["adamw", "sgd"] {
        let micro = work.path(&format!("{recipe}-micro"));
        let full = work.path(&format!("{recipe}-full"));
        let micro_run = work.path(&format!("{recipe}-micro-run"));
        let full_run = work.path(&format!("{recipe}-full-run"));
        prepare(&micro, recipe, "4", "3", "2");
        prepare(&full, recipe, "12", "1", "2");
        let rows = read(&micro, "manifest.json")["counts"]["train_rows"]
            .as_u64()
            .unwrap();
        assert!(
            !rows.is_multiple_of(4) && !rows.is_multiple_of(12),
            "Fixture must exercise a short microbatch and short window"
        );
        assert_eq!(
            fs::read(Path::new(&micro).join("train.csv")).unwrap(),
            fs::read(Path::new(&full).join("train.csv")).unwrap()
        );
        let code = fs::read_to_string(Path::new(&micro).join("main.nr")).unwrap();
        assert!(code.contains("dim(x, 0)") && code.contains("if pending > 0:"));
        // An ordinary edited .nr remains the executed program.
        fs::write(
            Path::new(&micro).join("main.nr"),
            code.replace("training complete", "edited accumulation"),
        )
        .unwrap();
        ok(&["text", "train", &micro, &micro_run, "--json"]);
        ok(&["text", "train", &full, &full_run, "--json"]);
        let receipt = read(&micro_run, "run.json");
        assert_eq!(receipt["schema_version"], 5);
        assert_eq!(receipt["generation_settings"]["accumulation_steps"], 3);
        assert_eq!(receipt["program_edited"], true);
        assert_eq!(receipt["program_stdout"], "edited accumulation\n");
        let a = weights(&micro_run);
        let b = weights(&full_run);
        assert_eq!(a.len(), b.len());
        for (x, y) in a.into_iter().zip(b) {
            close(x, y);
        }
        if recipe == "adamw" {
            let a = read(&micro_run, "optimizer.nstate");
            let b = read(&full_run, "optimizer.nstate");
            compare_state(&a["payload"], &b["payload"]);
            assert_eq!(
                a["payload"]["items"][1]["items"][2]["value"],
                2 * rows.div_ceil(12)
            );
        }
        ok(&["text", "evaluate", &micro_run, "--split", "test", "--json"]);
        let proposals = work.path(&format!("{recipe}-proposals.jsonl"));
        ok(&[
            "text",
            "suggest",
            &micro_run,
            "examples/text_classification/unlabeled.json",
            &proposals,
            "--json",
        ]);
        assert_eq!(fs::read_to_string(proposals).unwrap().lines().count(), 6);
    }
}

#[test]
fn windows_larger_than_the_dataset_still_update_once_per_epoch() {
    let work = Work::new();
    let prepared = work.path("data");
    let run = work.path("run");
    prepare(&prepared, "adamw", "4", "1024", "2");
    ok(&["text", "train", &prepared, &run, "--json"]);
    assert_eq!(
        read(&run, "optimizer.nstate")["payload"]["items"][1]["items"][2]["value"],
        2
    );
}

#[test]
fn invalid_accumulation_refuses_publication_and_explicit_one_keeps_default_code() {
    let work = Work::new();
    for (index, value) in ["0", "1025", "-1", "1.5", "18446744073709551616"]
        .iter()
        .enumerate()
    {
        let path = work.path(&format!("invalid-{index}"));
        let output = invoke(&[
            "text",
            "prepare",
            "examples/text_classification/labeled.json",
            &path,
            "--accumulate",
            value,
            "--json",
        ]);
        assert!(!output.status.success());
        assert!(!Path::new(&path).exists());
    }
    let default = work.path("default");
    let explicit = work.path("explicit");
    ok(&[
        "text",
        "prepare",
        "examples/text_classification/labeled.json",
        &default,
        "--epochs",
        "1",
        "--json",
    ]);
    prepare(&explicit, "adamw", "32", "1", "1");
    assert_eq!(
        fs::read(Path::new(&default).join("main.nr")).unwrap(),
        fs::read(Path::new(&explicit).join("main.nr")).unwrap()
    );
    assert!(
        !fs::read_to_string(Path::new(&default).join("main.nr"))
            .unwrap()
            .contains("grad_accum")
    );
    let mut settings = read(&default, "settings.json");
    settings["accumulation_steps"] = 0.into();
    fs::write(
        Path::new(&default).join("settings.json"),
        serde_json::to_vec(&settings).unwrap(),
    )
    .unwrap();
    let run = work.path("rejected-run");
    let output = invoke(&["text", "train", &default, &run, "--json"]);
    assert!(!output.status.success());
    assert!(!Path::new(&run).exists());
    let diagnostic: Value = serde_json::from_slice(&output.stderr).unwrap();
    assert_eq!(diagnostic["code"], "NR-TEXT-106");
}
