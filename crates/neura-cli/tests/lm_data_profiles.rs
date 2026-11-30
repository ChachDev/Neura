use serde_json::Value;
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    process::{Command, Output},
    time::{SystemTime, UNIX_EPOCH},
};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "neura-data-profiles-{}-{}",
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

#[test]
fn corpus_above_legacy_byte_cap_is_streamed_and_preserved_in_a_run() {
    let f = Fixture::new();
    let corpus = f.path("corpus.jsonl");
    let mut writer = BufWriter::new(File::create(&corpus).unwrap());
    // Valid, physically large JSONL with tiny token payload: this exercises the
    // source/snapshot caps without allocating a large model or cache in CI.
    let blank_line = vec![b' '; 1024 * 1024];
    for _ in 0..65 {
        writer.write_all(&blank_line).unwrap();
        writer.write_all(b"\n").unwrap();
    }
    writer
        .write_all(
            concat!(
                "{\"split\":\"train\",\"text\":\"independent training document\"}\n",
                "{\"split\":\"validation\",\"text\":\"separate validation document\"}\n",
                "{\"split\":\"test\",\"text\":\"held out testing document\"}\n"
            )
            .as_bytes(),
        )
        .unwrap();
    writer.flush().unwrap();
    drop(writer);
    let rejected = f.path("default-rejected");
    assert!(
        !invoke(&["new", s(&rejected), "--corpus", s(&corpus)])
            .status
            .success()
    );
    assert!(!rejected.exists());
    let project = f.path("project");
    good(&[
        "new",
        s(&project),
        "--corpus",
        s(&corpus),
        "--corpus-profile",
        "scalable",
        "--max-corpus-mib",
        "66",
        "--max-documents",
        "3",
        "--max-windows",
        "200",
    ]);
    let plan = good(&["plan", s(&project), "--device", "portable-cpu"]);
    assert_eq!(plan["corpus_byte_limit"], 66u64 * 1024 * 1024);
    assert_eq!(plan["document_count_limit"], 3);
    assert_eq!(plan["window_count_limit"], 200);
    let run = f.path("run");
    good(&[
        "train",
        s(&project),
        s(&run),
        "--device",
        "portable-cpu",
        "--steps",
        "0",
    ]);
    assert_eq!(
        fs::metadata(&corpus).unwrap().len(),
        fs::metadata(run.join("documents.jsonl")).unwrap().len()
    );
    assert_eq!(
        fs::read(project.join("config.json")).unwrap(),
        fs::read(run.join("config.json")).unwrap()
    );
    let resumed = f.path("resumed");
    good(&["resume", s(&run), s(&resumed), "--steps", "0"]);
    assert_eq!(
        fs::metadata(&corpus).unwrap().len(),
        fs::metadata(resumed.join("documents.jsonl")).unwrap().len()
    );
}

#[test]
fn custom_document_and_total_window_caps_fail_before_publication() {
    let f = Fixture::new();
    for (name, option, value) in [
        ("documents", "--max-documents", "2"),
        ("windows", "--max-windows", "2"),
    ] {
        let destination = f.path(name);
        let result = invoke(&["new", s(&destination), "--context", "128", option, value]);
        assert!(!result.status.success());
        assert!(
            !destination.exists(),
            "rejected project must not be partially published"
        );
    }
}

#[test]
fn native_gqa_is_opt_in_and_plan_does_not_probe_requested_gpu() {
    let f = Fixture::new();
    let project = f.path("project");
    good(&[
        "new",
        s(&project),
        "--architecture",
        "modern",
        "--width",
        "8",
        "--heads",
        "4",
        "--kv-heads",
        "1",
        "--native-gqa",
        "on",
    ]);
    let source = fs::read_to_string(project.join("model.nr")).unwrap();
    assert!(source.contains("grouped_causal_attention"));
    assert!(!source.contains("expanded_k"));
    let plan = good(&["plan", s(&project), "--device", "wgpu-resident:0"]);
    assert_eq!(plan["native_grouped_attention_requested"], true);
    assert_eq!(plan["compact_kv_attention_execution"], true);
    assert_eq!(plan["memory_fit_verified"], false);
    let cpu = good(&["plan", s(&project), "--device", "cpu"]);
    assert_eq!(cpu["compact_kv_attention_execution"], false);
}

#[test]
fn larger_bpe_vocabulary_survives_project_and_weights_snapshot() {
    let f = Fixture::new();
    let corpus = f.path("vocabulary.jsonl");
    let mut writer = BufWriter::new(File::create(&corpus).unwrap());
    for index in 0..8192 {
        let text = format!(
            "word{index:04x} value{index:04x} word{index:04x} value{index:04x} unique-end-{index:04x}"
        );
        writeln!(
            writer,
            "{}",
            serde_json::json!({"split":"train", "text":text})
        )
        .unwrap();
    }
    for split in ["validation", "test"] {
        writeln!(writer, "{}", serde_json::json!({"split":split, "text":format!("independent {split} words to evaluate this tokenizer")})).unwrap();
    }
    writer.flush().unwrap();
    drop(writer);
    let project = f.path("large-vocab");
    let created = good(&[
        "new",
        s(&project),
        "--corpus",
        s(&corpus),
        "--vocab",
        "8192",
        "--width",
        "2",
        "--context",
        "8",
    ]);
    assert_eq!(created["vocab_size"], 8192);
    let run = f.path("large-vocab-run");
    good(&[
        "train",
        s(&project),
        s(&run),
        "--steps",
        "1",
        "--device",
        "portable-cpu",
    ]);
    assert_eq!(
        fs::read(project.join("tokenizer.json")).unwrap(),
        fs::read(run.join("tokenizer.json")).unwrap()
    );
    assert_eq!(
        good(&["plan", s(&run), "--device", "portable-cpu"])["vocab_size"],
        8192
    );
}
