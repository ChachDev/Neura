use neura_core::{CheckStatus, Diagnostic, Source, check, parse};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT: AtomicU64 = AtomicU64::new(0);

struct Files {
    root: PathBuf,
    temporary: PathBuf,
}

impl Files {
    fn new() -> Self {
        let temporary = std::env::temp_dir().canonicalize().unwrap();
        let root = temporary.join(format!(
            "neura-ml-negative-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        Self { root, temporary }
    }
    fn run(&self, text: &str) -> Result<String, Diagnostic> {
        let source = Source::new(self.root.join("main.nr").to_string_lossy(), text);
        let program = parse(&source).unwrap();
        let result = check(&source, &program);
        assert!(
            matches!(result.status, CheckStatus::Verified | CheckStatus::Guarded),
            "{:?}",
            result.diagnostics
        );
        neura_runtime::run(&source, &program)
    }
    fn save(&self) -> Vec<u8> {
        self.run("fn main() -> unit:\n    save_checkpoint(\"state.json\", tensor([1.0, -0.0]))\n")
            .unwrap();
        fs::read(self.root.join("state.json")).unwrap()
    }
    fn load(&self, prototype: &str) -> Result<String, Diagnostic> {
        self.run(&format!(
            "fn main() -> unit:\n    print(load_checkpoint(\"state.json\", {prototype}))\n"
        ))
    }
    fn mutate(&self, original: &[u8], change: impl FnOnce(&mut Value), rehash: bool) {
        let mut envelope: Value = serde_json::from_slice(original).unwrap();
        change(&mut envelope);
        if rehash {
            envelope["sha256"] = json!(format!(
                "{:x}",
                Sha256::digest(serde_json::to_vec(&envelope["state"]).unwrap())
            ));
        }
        fs::write(
            self.root.join("state.json"),
            serde_json::to_vec(&envelope).unwrap(),
        )
        .unwrap();
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        if self.root.parent() == Some(self.temporary.as_path())
            && self
                .root
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("neura-ml-negative-"))
        {
            let _ = fs::remove_dir_all(&self.root);
        }
    }
}

#[test]
fn checkpoint_version_truncation_checksum_dtype_shape_and_hex_are_checked() {
    let files = Files::new();
    let original = files.save();
    let envelope: Value = serde_json::from_slice(&original).unwrap();
    assert_eq!(envelope["rng_algorithm"], neura_runtime::RANDN_ALGORITHM);
    assert!(files.load("zeros(2)").unwrap().contains("-0.0"));
    assert_eq!(
        files.load("tensor_i64([0, 0])").unwrap_err().code,
        "NR-CHECKPOINT-001"
    );
    assert_eq!(
        files.load("zeros(1, 2)").unwrap_err().code,
        "NR-CHECKPOINT-001"
    );
    files.mutate(&original, |value| value["version"] = json!(2), false);
    assert!(
        files
            .load("zeros(2)")
            .unwrap_err()
            .message
            .contains("version")
    );
    fs::write(
        files.root.join("state.json"),
        &original[..original.len() - 4],
    )
    .unwrap();
    assert_eq!(
        files.load("zeros(2)").unwrap_err().code,
        "NR-CHECKPOINT-001"
    );
    files.mutate(
        &original,
        |value| value["state"][2] = json!("0000000000000000"),
        false,
    );
    assert!(
        files
            .load("zeros(2)")
            .unwrap_err()
            .message
            .contains("checksum")
    );
    for replacement in [
        json!(["tensor_f32", [2], "zzzzzzzz00000000"]),
        json!(["tensor_f32", [2], "7fc0000000000000"]),
        json!(["tensor_f32", [2], "00000000"]),
        json!(["tensor_f32", [1, 2], "0000000000000000"]),
        json!(["tensor_unknown", [2], "0000000000000000"]),
    ] {
        files.mutate(&original, |value| value["state"] = replacement, true);
        assert_eq!(
            files.load("zeros(2)").unwrap_err().code,
            "NR-CHECKPOINT-001"
        );
    }
}

#[test]
fn checkpoint_load_reserves_output_budget_before_opening_the_file() {
    let files = Files::new();
    let source = Source::new(
        files.root.join("main.nr").to_string_lossy(),
        "fn main() -> unit:\n    load_checkpoint(\"missing.json\", zeros(2))\n",
    );
    let program = parse(&source).unwrap();
    let error = neura_runtime::run_with_limits(
        &source,
        &program,
        neura_runtime::ExecutionLimits {
            max_total_elements: 3,
            ..neura_runtime::ExecutionLimits::default()
        },
    )
    .unwrap_err();
    assert_eq!(error.code, "NR-RUNTIME-003");
    assert!(error.message.contains("allocation budget"));
}

#[test]
fn failed_checkpoint_save_preserves_previous_state_and_fingerprint_identity() {
    let files = Files::new();
    let original = files.save();
    assert!(
        files
            .run("fn main() -> unit:\n    save_checkpoint(\"state.json\", tensor(0.0 / 0.0))\n")
            .is_err()
    );
    assert_eq!(fs::read(files.root.join("state.json")).unwrap(), original);
    fs::write(files.root.join("corpus.txt"), "abcdefg").unwrap();
    files.run("fn main() -> unit:\n    save_checkpoint(\"state.json\", (zeros(2), 2, fingerprint(\"corpus.txt\")))\n").unwrap();
    fs::write(files.root.join("corpus.txt"), "abcXefg").unwrap();
    let error = files
        .load("(zeros(2), 0, fingerprint(\"corpus.txt\"))")
        .unwrap_err();
    assert_eq!(error.code, "NR-CHECKPOINT-001");
    assert!(error.message.contains("string identity"));
}

#[test]
fn token_batches_are_replayable_padded_and_reject_invalid_cursors() {
    let files = Files::new();
    fs::write(files.root.join("corpus.txt"), "abcdefg").unwrap();
    let program = "fn main() -> unit:\n    let first = token_batch(\"corpus.txt\", 2, 2, 42, 0)\n    assert(first[2] == 2)\n    print(first)\n    let last = token_batch(\"corpus.txt\", 2, 2, 42, first[2])\n    assert(last[2] == 3)\n    print(last)\n";
    let first = files.run(program).unwrap();
    assert_eq!(first, files.run(program).unwrap());
    assert!(first.contains(", 256, 256]"), "{first}");
    assert!(first.contains(", -1, -1]"), "{first}");
    for cursor in [-1, 3, i64::MAX] {
        let error = files
            .run(&format!(
                "fn main() -> unit:\n    print(token_batch(\"corpus.txt\", 2, 2, 42, {cursor}))\n"
            ))
            .unwrap_err();
        assert_eq!(error.code, "NR-TEXT-001");
    }
    for (sequence, batch) in [(0, 2), (2, 0), (2, 65537)] {
        assert!(files.run(&format!("fn main() -> unit:\n    var sequence = {sequence}\n    var batch = {batch}\n    token_batch(\"corpus.txt\", sequence, batch, 42, 0)\n")).is_err());
    }
}

#[test]
fn byte_tokenizer_roundtrips_unicode_and_rejects_invalid_utf8_and_ids() {
    let files = Files::new();
    files.run("fn main() -> unit:\n    assert(decode_tokens(tokenize(\"Ж🙂\")) == \"Ж🙂\")\n    assert(decode_tokens(tensor_i64([256, 65, 256])) == \"A\")\n").unwrap();
    for ids in ["[208]", "[-1]", "[257]"] {
        assert_eq!(
            files
                .run(&format!(
                    "fn main() -> unit:\n    print(decode_tokens(tensor_i64({ids})))\n"
                ))
                .unwrap_err()
                .code,
            "NR-TEXT-001"
        );
    }
}
