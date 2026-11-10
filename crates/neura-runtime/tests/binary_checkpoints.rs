use neura_core::{Source, check, parse};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
static NEXT: AtomicU64 = AtomicU64::new(0);
struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let p = std::env::temp_dir().canonicalize().unwrap().join(format!(
            "neura-binary-checkpoint-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn run(&self, code: &str) -> Result<String, String> {
        let source = Source::new(self.0.join("main.nr").to_string_lossy(), code);
        let program = parse(&source).map_err(|e| format!("{e:?}"))?;
        let checked = check(&source, &program);
        if !checked.diagnostics.is_empty() {
            return Err(format!("{:?}", checked.diagnostics));
        }
        neura_runtime::run(&source, &program).map_err(|e| e.render())
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let temporary = std::env::temp_dir().canonicalize().unwrap();
        if self.0.parent() == Some(temporary.as_path())
            && self
                .0
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("neura-binary-checkpoint-")
        {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
}

#[test]
fn binary_checkpoint_roundtrips_tree_i64_unicode_and_updates_atomically() {
    let f = Fixture::new();
    let code = r#"fn main() -> unit:
    let p = (("query", tensor([1.25, -2.0])), ("bias", zeros(2)))
    let original = ("модель-v1", p, adamw_init(p), tensor_i64([9223372036854775807, -9223372036854775807]), 7)
    save_checkpoint("state.nckpt", original)
    let restored = load_checkpoint("state.nckpt", original)
    assert(item(mse(restored[1][0][1], p[0][1])) == 0.0)
    assert(restored[4] == 7)
    print(restored[3])
"#;
    let result = f.run(code).unwrap();
    assert!(result.contains("9223372036854775807"));
    let before = fs::read(f.0.join("state.nckpt")).unwrap();
    assert!(f.run("fn main() -> unit:\n    save_checkpoint(\"state.nckpt\", tensor([1e30]) * tensor([1e30]))\n").unwrap_err().contains("non-finite"));
    assert_eq!(before, fs::read(f.0.join("state.nckpt")).unwrap());
    f.run("fn main() -> unit:\n    save_checkpoint(\"state.nckpt\", (tensor([3.0]), 8))\n    let x = load_checkpoint(\"state.nckpt\", (zeros(1), 0))\n    assert(x[1] == 8)\n").unwrap();
}

#[test]
fn binary_checkpoint_passes_old_aggregate_limit_and_splits_large_tensor() {
    let f = Fixture::new();
    // Five million scalar elements in total exceed the old .nstate aggregate
    // limit. One leaf crosses the 4 MiB physical shard boundary.
    f.run(
        r#"fn main() -> unit:
    let t = zeros(1048577)
    let tree = (t, t, t, t, t)
    save_checkpoint("large.nckpt", tree)
    let copy = load_checkpoint("large.nckpt", tree)
    assert_finite(copy)
"#,
    )
    .unwrap();
    assert!(fs::metadata(f.0.join("large.nckpt")).unwrap().len() < 10000);
    let blobs: Vec<_> = fs::read_dir(f.0.join(".large.nckpt.blobs"))
        .unwrap()
        .collect();
    assert_eq!(
        blobs.len(),
        2,
        "Identical immutable shards are deduplicated"
    );
    assert!(
        blobs
            .iter()
            .all(|v| v.as_ref().unwrap().metadata().unwrap().len() <= 4 * 1024 * 1024)
    );
}

#[test]
fn corrupt_missing_and_renamed_checkpoint_data_are_rejected() {
    let f = Fixture::new();
    f.run("fn main() -> unit:\n    save_checkpoint(\"state.nckpt\", (\"model-v1\", tensor([1.0, 2.0])))\n").unwrap();
    let load = "fn main() -> unit:\n    let state = load_checkpoint(\"state.nckpt\", (\"model-v1\", zeros(2)))\n";
    assert!(
        f.run(&load.replace("model-v1", "model-v2"))
            .unwrap_err()
            .contains("identity")
    );
    let shard = fs::read_dir(f.0.join(".state.nckpt.blobs"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let bytes = fs::read(&shard).unwrap();
    fs::write(&shard, vec![0u8; bytes.len()]).unwrap();
    assert!(f.run(load).unwrap_err().contains("checksum"));
    fs::remove_file(&shard).unwrap();
    assert!(f.run(load).is_err());
    fs::write(&shard, bytes).unwrap();
    let manifest = f.0.join("state.nckpt");
    let mut value: serde_json::Value =
        serde_json::from_slice(&fs::read(&manifest).unwrap()).unwrap();
    value["state"]["value"][0]["value"] = serde_json::json!("changed");
    fs::write(manifest, serde_json::to_vec(&value).unwrap()).unwrap();
    assert!(f.run(load).unwrap_err().contains("checksum"));
}
