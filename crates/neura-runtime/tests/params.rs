use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use neura_core::{CheckStatus, Diagnostic, Source, check, modules, parse};
use serde_json::json;

static NEXT: AtomicU64 = AtomicU64::new(0);

#[test]
fn narrow_and_strided_views_roundtrip_all_host_serialization_boundaries() {
    let fixture = Fixture::new();
    let output = fixture
        .run(
            r#"fn main() -> unit:
    let base = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    let view = narrow(transpose(base), 0, 1, 2)
    save_tensors("view.safetensors", view)
    let weights = load_tensors("view.safetensors", zeros(2, 2))
    save_state("view.nstate", (view, 3))
    let restored = load_state("view.nstate", (zeros(2, 2), 0))
    save_checkpoint("view.json", (view, narrow(tensor_i64([99, 7, 8, 99]), 0, 1, 2)))
    let checkpoint = load_checkpoint("view.json", (zeros(2, 2), tensor_i64([0, 0])))
    assert(item(mse(weights, view)) == 0.0)
    assert(item(mse(restored[0], view)) == 0.0)
    assert(item(mse(checkpoint[0], view)) == 0.0)
    assert(restored[1] == 3)
    print(checkpoint[1])
    print(item(reshape(narrow(reshape(base, 6), 0, 4, 1))))
    print(decode_tokens(narrow(tokenize("xABz"), 0, 1, 2)))
"#,
        )
        .unwrap();
    assert_eq!(output, "Tensor(shape=[2], values=[7, 8])\n5\nAB\n");
}

struct Fixture {
    root: PathBuf,
    temporary: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let temporary = std::env::temp_dir().canonicalize().unwrap();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = temporary.join(format!(
            "neura-runtime-weights-{}-{}-{now}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        let root = root.canonicalize().unwrap();
        assert_eq!(root.parent(), Some(temporary.as_path()));
        Self { root, temporary }
    }
    fn write(&self, name: &str, text: &str) -> PathBuf {
        let path = self.root.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, text).unwrap();
        path.canonicalize().unwrap()
    }
    fn run(&self, text: &str) -> Result<String, Diagnostic> {
        let source = Source::new(self.root.join("main.nr").to_string_lossy(), text);
        let program = parse(&source).unwrap();
        let checked = check(&source, &program);
        assert!(
            matches!(checked.status, CheckStatus::Verified | CheckStatus::Guarded),
            "{:?}",
            checked.diagnostics
        );
        neura_runtime::run(&source, &program)
    }
    fn raw_file(&self, name: &str, header: serde_json::Value, payload: &[u8]) {
        let mut header = serde_json::to_vec(&header).unwrap();
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend_from_slice(payload);
        fs::write(self.root.join(name), bytes).unwrap();
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        if self.root.parent() == Some(self.temporary.as_path())
            && self
                .root
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("neura-runtime-weights-"))
        {
            let _ = fs::remove_dir_all(&self.root);
        }
    }
}

#[test]
fn tensor_scalar_empty_and_flat_tuple_roundtrip_preserve_prototypes() {
    let fixture = Fixture::new();
    fixture.run("fn main() -> unit:\n    let p = (tensor([[1.0, 2.0], [3.0, 4.0]]), tensor(5.0), zeros(0, 2))\n    save_tensors(\"tuple.safetensors\", p)\n    let prototype = (zeros(2, 2), tensor(0.0), zeros(0, 2))\n    let loaded = load_tensors(\"tuple.safetensors\", prototype)\n    assert(item(sum(loaded[0])) == 10.0)\n    assert(item(loaded[1]) == 5.0)\n    assert(item(sum(loaded[2])) == 0.0)\n    assert(item(sum(prototype[0])) == 0.0)\n    assert(item(prototype[1]) == 0.0)\n    save_tensors(\"scalar.safetensors\", tensor(3.0))\n    assert(item(load_tensors(\"scalar.safetensors\", tensor(0.0))) == 3.0)\n").unwrap();
}

#[test]
fn repeated_save_replaces_atomically_and_is_deterministic() {
    let fixture = Fixture::new();
    fixture.run("fn main() -> unit:\n    save_tensors(\"p.safetensors\", (tensor([2.0]), tensor(3.0)))\n    save_tensors(\"copy.safetensors\", (tensor([2.0]), tensor(3.0)))\n").unwrap();
    assert_eq!(
        fs::read(fixture.root.join("p.safetensors")).unwrap(),
        fs::read(fixture.root.join("copy.safetensors")).unwrap()
    );
    fixture.run("fn main() -> unit:\n    save_tensors(\"p.safetensors\", (tensor([4.0]), tensor(5.0)))\n    let loaded = load_tensors(\"p.safetensors\", (zeros(1), tensor(0.0)))\n    assert(item(sum(loaded[0])) == 4.0)\n    assert(item(loaded[1]) == 5.0)\n").unwrap();
    assert!(fs::read_dir(&fixture.root).unwrap().all(|entry| {
        !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .ends_with(".tmp")
    }));
}

#[test]
fn prototype_kind_shape_and_exact_key_mismatches_are_rejected() {
    let fixture = Fixture::new();
    fixture
        .run("fn main() -> unit:\n    save_tensors(\"p.safetensors\", tensor([1.0, 2.0]))\n")
        .unwrap();
    for prototype in [
        "zeros(1)",
        "zeros(1, 2)",
        "(zeros(2),)",
        "(zeros(2), zeros(1))",
    ] {
        let error = fixture.run(&format!("fn main() -> unit:\n    let loaded = load_tensors(\"p.safetensors\", {prototype})\n")).unwrap_err();
        assert_eq!(error.code, "NR-PARAMS-003");
    }
    fixture.raw_file("extra.safetensors", json!({"tensor":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"unexpected":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}), &[0;8]);
    assert_eq!(fixture.run("fn main() -> unit:\n    let loaded = load_tensors(\"extra.safetensors\", zeros(1))\n").unwrap_err().code, "NR-PARAMS-003");
}

#[test]
fn malformed_dtype_offsets_and_oversized_files_are_bounded_errors() {
    let fixture = Fixture::new();
    for (name, content) in [
        ("empty.safetensors", Vec::new()),
        ("huge-header.safetensors", u64::MAX.to_le_bytes().to_vec()),
        ("truncated.safetensors", 200u64.to_le_bytes().to_vec()),
    ] {
        fs::write(fixture.root.join(name), content).unwrap();
        assert_eq!(
            fixture
                .run(&format!(
                    "fn main() -> unit:\n    let loaded = load_tensors(\"{name}\", zeros(1))\n"
                ))
                .unwrap_err()
                .code,
            "NR-PARAMS-002"
        );
    }
    fixture.raw_file(
        "f64.safetensors",
        json!({"tensor":{"dtype":"F64","shape":[1],"data_offsets":[0,8]}}),
        &[0; 8],
    );
    assert_eq!(
        fixture
            .run(
                "fn main() -> unit:\n    let loaded = load_tensors(\"f64.safetensors\", zeros(1))\n"
            )
            .unwrap_err()
            .code,
        "NR-PARAMS-003"
    );
    fixture.raw_file(
        "offset.safetensors",
        json!({"tensor":{"dtype":"F32","shape":[1],"data_offsets":[0,8]}}),
        &[0; 8],
    );
    assert_eq!(fixture.run("fn main() -> unit:\n    let loaded = load_tensors(\"offset.safetensors\", zeros(1))\n").unwrap_err().code, "NR-PARAMS-002");
    let file = File::create(fixture.root.join("large.safetensors")).unwrap();
    file.set_len(64 * 1024 * 1024 + 1).unwrap();
    drop(file);
    assert_eq!(fixture.run("fn main() -> unit:\n    let loaded = load_tensors(\"large.safetensors\", zeros(1))\n").unwrap_err().code, "NR-PARAMS-004");
}

#[test]
fn io_errors_keep_source_coordinates_and_failed_save_preserves_existing_weights() {
    let fixture = Fixture::new();
    let source_text =
        "fn main() -> unit:\n    let loaded = load_tensors(\"missing.safetensors\", zeros(1))\n";
    let error = fixture.run(source_text).unwrap_err();
    assert_eq!(error.code, "NR-PARAMS-001");
    let span = error.primary_span.as_ref().unwrap();
    assert_eq!(Path::new(&span.path), fixture.root.join("main.nr"));
    assert_eq!(span.byte_start, source_text.find("load_tensors").unwrap());
    assert_eq!(
        error.actual.as_ref().unwrap()["path"],
        fixture
            .root
            .join("missing.safetensors")
            .to_string_lossy()
            .as_ref()
    );
    fs::create_dir(fixture.root.join("occupied.safetensors")).unwrap();
    fs::write(fixture.root.join("occupied.safetensors/keep"), "untouched").unwrap();
    assert_eq!(
        fixture
            .run("fn main() -> unit:\n    save_tensors(\"occupied.safetensors\", zeros(1))\n")
            .unwrap_err()
            .code,
        "NR-PARAMS-001"
    );
    assert_eq!(
        fs::read_to_string(fixture.root.join("occupied.safetensors/keep")).unwrap(),
        "untouched"
    );
    assert!(fs::read_dir(&fixture.root).unwrap().all(|entry| {
        !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .ends_with(".tmp")
    }));
}

#[test]
fn imported_weight_paths_follow_the_operation_source_and_gradients_can_use_loaded_weights() {
    let fixture = Fixture::new();
    fixture.write("model/weights.nr", "fn store() -> unit:\n    save_tensors(\"p.safetensors\", tensor([2.0, 3.0]))\nfn restore() -> Tensor[f32, 2]:\n    return load_tensors(\"p.safetensors\", zeros(2))\n");
    fixture.write("main.nr", "from model.weights import store, restore\nfn loss(p: Tensor[f32, 2]) -> Tensor[f32]:\n    return sum(p * p)\nfn main() -> unit:\n    store()\n    let weights = restore()\n    let (value, gradient) = value_and_grad(loss, weights)\n    assert(item(value) == 13.0)\n    assert(item(sum(gradient)) == 10.0)\n    assert(item(sum(weights)) == 5.0)\n");
    let loaded = modules::load(fixture.root.join("main.nr")).unwrap();
    let checked = check(&loaded.source, &loaded.program);
    assert!(
        matches!(checked.status, CheckStatus::Verified | CheckStatus::Guarded),
        "{:?}",
        checked.diagnostics
    );
    neura_runtime::run(&loaded.source, &loaded.program).unwrap();
    assert!(fixture.root.join("model/p.safetensors").is_file());
    assert!(!fixture.root.join("p.safetensors").exists());
}

#[test]
fn runtime_defensively_rejects_weight_io_in_grad_without_type_check() {
    let fixture = Fixture::new();
    for operation in [
        "save_tensors(\"p.safetensors\", p)",
        "load_tensors(\"p.safetensors\", p)",
    ] {
        let source = Source::new(
            fixture.root.join("main.nr").to_string_lossy(),
            format!(
                "fn helper(p: Tensor[f32, 1]) -> Tensor[f32]:\n    let unused = {operation}\n    return sum(p)\nfn main() -> unit:\n    let result = value_and_grad(helper, zeros(1))\n"
            ),
        );
        let program = parse(&source).unwrap();
        assert_eq!(
            neura_runtime::run(&source, &program).unwrap_err().code,
            "NR-GRAD-109"
        );
        assert!(!fixture.root.join("p.safetensors").exists());
    }
}

#[test]
fn named_weight_trees_restore_by_identity_after_same_shape_reordering() {
    let fixture = Fixture::new();
    fixture.run("fn main() -> unit:\n    let p = ((\"left\", tensor([2.0])), (\"right\", tensor([10.0])))\n    save_tensors(\"named.safetensors\", p)\n    let loaded = load_tensors(\"named.safetensors\", ((\"right\", zeros(1)), (\"left\", zeros(1))))\n    assert(loaded[0][0] == \"right\")\n    assert(item(sum(loaded[0][1])) == 10.0)\n    assert(item(sum(loaded[1][1])) == 2.0)\n    let nested = (\"layer\", ((\"weight\", tensor([3.0])), (\"bias\", tensor(4.0))))\n    save_tensors(\"nested.safetensors\", nested)\n    let restored = load_tensors(\"nested.safetensors\", (\"layer\", ((\"bias\", tensor(0.0)), (\"weight\", zeros(1)))))\n    assert(item(restored[1][0][1]) == 4.0)\n    assert(item(sum(restored[1][1][1])) == 3.0)\n").unwrap();
    let error = fixture.run("fn main() -> unit:\n    load_tensors(\"named.safetensors\", ((\"renamed\", zeros(1)), (\"right\", zeros(1))))\n").unwrap_err();
    assert_eq!(error.code, "NR-PARAMS-003");
    let error = fixture.run("fn main() -> unit:\n    save_tensors(\"duplicate.safetensors\", ((\"same\", zeros(1)), (\"same\", zeros(1))))\n").unwrap_err();
    assert_eq!(error.code, "NR-PARAMS-005");
    assert!(!fixture.root.join("duplicate.safetensors").exists());
    fixture.run("fn main() -> unit:\n    save_tensors(\"root.safetensors\", (\"weight\", tensor([2.0])))\n").unwrap();
    let error = fixture.run("fn main() -> unit:\n    load_tensors(\"root.safetensors\", ((\"weight\", zeros(1)),))\n").unwrap_err();
    assert_eq!(error.code, "NR-PARAMS-003");
}
