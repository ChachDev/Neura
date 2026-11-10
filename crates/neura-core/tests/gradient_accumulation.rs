use neura_core::{CheckResult, CheckStatus, Source, check, load, parse};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

fn checked(code: &str) -> CheckResult {
    let source = Source::new("gradient-accumulation.nr", code);
    check(&source, &parse(&source).unwrap())
}

fn valid(code: &str) -> CheckResult {
    let result = checked(code);
    assert!(
        matches!(result.status, CheckStatus::Verified | CheckStatus::Guarded),
        "{:?}",
        result.diagnostics
    );
    result
}

fn invalid(code: &str) -> CheckResult {
    let result = checked(code);
    assert_eq!(
        result.status,
        CheckStatus::Invalid,
        "{:?}",
        result.diagnostics
    );
    result
}

#[test]
fn tensor_axis_metadata_has_an_integer_type_and_validates_rank_without_execution() {
    let result = valid(
        "fn main() -> unit:\n    let empty_axis: i64 = dim(zeros(0, 3), 0)\n    let columns: i64 = dim(zeros(2, 3), 2 - 1)\n",
    );
    assert_eq!(result.status, CheckStatus::Verified);
    let dynamic =
        valid("fn axis[B](x: Tensor[f32, B, 3], axis: i64) -> i64:\n    return dim(x, axis)\n");
    assert!(
        dynamic
            .guards
            .iter()
            .any(|guard| guard.kind == "tensor_axis")
    );
    for expression in [
        "dim()",
        "dim(zeros(2))",
        "dim(zeros(2), 0, 1)",
        "dim(1, 0)",
        "dim(zeros(2), 0.0)",
        "dim(zeros(2), false)",
        "dim(zeros(2), -1)",
        "dim(zeros(2), 1)",
        "dim(zeros(2, 3), 2)",
        "dim(tensor(0.0), 0)",
    ] {
        invalid(&format!(
            "fn main() -> unit:\n    let result = {expression}\n"
        ));
    }
    let scalar =
        invalid("fn scalar_axis(x: Tensor[f32], axis: i64) -> i64:\n    return dim(x, axis)\n");
    assert!(scalar.diagnostics.iter().any(|d| d.code == "NR-SHAPE-114"));
}

#[test]
fn accumulator_state_preserves_scalar_empty_and_flat_tuple_tensor_types() {
    let initialized = valid(
        "fn main() -> unit:\n    let scalar: (Tensor[f32], i64) = grad_accum_init(tensor(0.0))\n    let empty: (Tensor[f32, 0, 3], i64) = grad_accum_init(zeros(0, 3))\n    let tuple: ((Tensor[f32, 2, 3], Tensor[f32, 3]), i64) = grad_accum_init((zeros(2, 3), zeros(3)))\n",
    );
    // init only reads prototype shapes; there is no false finite-value proof
    // or filesystem/device access in static analysis.
    assert_eq!(initialized.status, CheckStatus::Verified);
    let result = valid(
        "fn main() -> unit:\n    let p = (zeros(2, 3), zeros(3))\n    let state = grad_accum_init(p)\n    let (means, count) = grad_accum_add(state, p, 4)\n    let gradient: (Tensor[f32, 2, 3], Tensor[f32, 3]) = grad_accum_mean((means, count))\n    let next = sgd(p, gradient, 0.1)\n    let output: Tensor[f32, 2, 3] = next[0] + next[1]\n",
    );
    assert!(result.guards.iter().any(|g| g.kind == "grad_accum_add"));
    assert!(result.guards.iter().any(|g| g.kind == "grad_accum_mean"));
}

#[test]
fn accumulator_arity_structure_counts_and_exact_shapes_are_checked() {
    for expression in [
        "grad_accum_init()",
        "grad_accum_init(zeros(1), 0)",
        "grad_accum_init(1)",
        "grad_accum_init(())",
        "grad_accum_init([zeros(1)])",
        "grad_accum_init(((zeros(1),),))",
        "grad_accum_add(s, p)",
        "grad_accum_add(s, p, 1, 1)",
        "grad_accum_add(s, p, 1.0)",
        "grad_accum_add(s, p, 0)",
        "grad_accum_add(s, p, -1)",
        "grad_accum_add(s, zeros(1, 3), 1)",
        "grad_accum_add(s, zeros(2, 1), 1)",
        "grad_accum_add(s, (p,), 1)",
        "grad_accum_add((p, false), p, 1)",
        "grad_accum_add((p, p, 0), p, 1)",
        "grad_accum_add((p, -1), p, 1)",
        "grad_accum_add((p, 9223372036854775807), p, 1)",
        "grad_accum_mean()",
        "grad_accum_mean(s, p)",
        "grad_accum_mean(p)",
        "grad_accum_mean((p, 0))",
        "grad_accum_mean((p, -1))",
        "grad_accum_mean(grad_accum_init(p))",
    ] {
        invalid(&format!(
            "fn main() -> unit:\n    let p = zeros(2, 3)\n    let s = grad_accum_init(p)\n    let result = {expression}\n"
        ));
    }
    valid(
        "fn main() -> unit:\n    let p = zeros(2, 3)\n    let gradient = grad_accum_mean(grad_accum_add(grad_accum_init(p), p, 1))\n",
    );
}

#[test]
fn symbolic_accumulator_shapes_become_exact_callsite_constraints() {
    let definition = "fn combine[A, B](s: (Tensor[f32, A, 3], i64), g: Tensor[f32, B, 3], n: i64) -> (Tensor[f32, A, 3], i64):\n    return grad_accum_add(s, g, n)\n";
    let guarded = valid(definition);
    assert!(
        guarded
            .guards
            .iter()
            .any(|g| g.kind == "dimension_equality")
    );
    valid(&format!(
        "{definition}fn main() -> unit:\n    let result = combine((zeros(2, 3), 0), zeros(2, 3), 2)\n"
    ));
    let wrong = invalid(&format!(
        "{definition}fn main() -> unit:\n    let result = combine((zeros(2, 3), 0), zeros(4, 3), 2)\n"
    ));
    assert!(wrong.diagnostics.iter().any(|d| d.code == "NR-SHAPE-001"));
}

#[test]
fn dataset_tail_size_and_weighted_gradient_types_are_filesystem_free() {
    let result = valid(
        "fn loss[B](p: Tensor[f32, 2, 1], x: Tensor[f32, B, 2], y: Tensor[f32, B, 1]) -> Tensor[f32]:\n    return mse(x @ p, y)\nfn main() -> unit:\n    let dataset = data_batches(\"definitely-missing.jsonl\", \"a,b\", \"target\", 3)\n    let p = zeros(2, 1)\n    var accumulator = grad_accum_init(p)\n    for batch in dataset:\n        let (x, y) = batch\n        let (value, gradient) = value_and_grad(loss, p, x, y)\n        accumulator = grad_accum_add(accumulator, gradient, dim(x, 0))\n    let averaged: Tensor[f32, 2, 1] = grad_accum_mean(accumulator)\n",
    );
    assert_eq!(result.status, CheckStatus::Guarded);
    assert!(result.diagnostics.is_empty());
}

#[test]
fn metadata_and_accumulator_calls_are_forbidden_through_differentiated_helpers() {
    for operation in [
        "dim(p, 0)",
        "grad_accum_init(p)",
        "grad_accum_add((p, 0), p, 1)",
        "grad_accum_mean((p, 1))",
    ] {
        let result = checked(&format!(
            "fn helper(p: Tensor[f32, 1]) -> Tensor[f32]:\n    let unused = {operation}\n    return sum(p)\nfn loss(p: Tensor[f32, 1]) -> Tensor[f32]:\n    return helper(p)\nfn main() -> unit:\n    let result = value_and_grad(loss, zeros(1))\n"
        ));
        assert_eq!(
            result.status,
            CheckStatus::Unsupported,
            "{operation}: {:?}",
            result.diagnostics
        );
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.code == "NR-UNSUPPORTED-012")
        );
    }
}

struct Files {
    root: PathBuf,
}
impl Files {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "neura-gradient-accumulation-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        Self { root }
    }
    fn write(&self, name: &str, text: &str) {
        fs::write(self.root.join(name), text).unwrap();
    }
}
impl Drop for Files {
    fn drop(&mut self) {
        for name in ["main.nr", "model.nr"] {
            let _ = fs::remove_file(self.root.join(name));
        }
        let _ = fs::remove_dir(&self.root);
    }
}

#[test]
fn imported_accumulator_calls_resolve_and_new_builtin_aliases_are_reserved() {
    let files = Files::new();
    files.write("model.nr", "fn average(p: Tensor[f32, 2]) -> Tensor[f32, 2]:\n    let accumulator = grad_accum_add(grad_accum_init(p), p, dim(p, 0))\n    return grad_accum_mean(accumulator)\n");
    files.write("main.nr", "from model import average\nfn main() -> unit:\n    let result: Tensor[f32, 2] = average(zeros(2))\n");
    let loaded = load(files.root.join("main.nr")).unwrap();
    let result = check(&loaded.source, &loaded.program);
    assert_eq!(
        result.status,
        CheckStatus::Guarded,
        "{:?}",
        result.diagnostics
    );
    for builtin in [
        "dim",
        "grad_accum_init",
        "grad_accum_add",
        "grad_accum_mean",
    ] {
        let result = invalid(&format!("fn {builtin}() -> unit:\n    return\n"));
        assert!(result.diagnostics.iter().any(|d| d.code == "NR-NAME-003"));
        files.write(
            "main.nr",
            &format!("from model import average as {builtin}\nfn main() -> unit:\n    return\n"),
        );
        let errors = match load(files.root.join("main.nr")) {
            Ok(_) => panic!("builtin import alias {builtin} was accepted"),
            Err(errors) => errors,
        };
        assert!(errors.iter().any(|d| d.code == "NR-MODULE-008"));
    }
}
