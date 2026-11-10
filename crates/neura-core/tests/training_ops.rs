use neura_core::{CheckResult, CheckStatus, Source, check, load, parse};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

fn checked(code: &str) -> CheckResult {
    let source = Source::new("training-contract.nr", code);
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
    assert!(!result.diagnostics.is_empty());
    result
}

#[test]
fn seeded_random_shapes_and_scalar_seed_contract_are_checked_without_execution() {
    let result = valid(
        "fn main() -> unit:\n    let scalar: Tensor[f32] = randn(0)\n    let x: Tensor[f32, 2, 3] = randn(42, 2, 3)\n    let empty: Tensor[f32, 0] = randn(9, 0)\n    let y: Tensor[f32, 2, 4] = x @ zeros(3, 4)\n",
    );
    assert_eq!(result.status, CheckStatus::Verified);
    let dynamic = valid(
        "fn sample(seed: i64, width: i64) -> Tensor[f32, *]:\n    return randn(seed, width)\nfn main() -> unit:\n    let x = sample(42, 3)\n",
    );
    assert!(
        dynamic
            .guards
            .iter()
            .any(|guard| guard.kind == "random_seed")
    );
    assert!(dynamic.guards.iter().any(|guard| guard.kind == "dimension"));
    for expression in [
        "randn()",
        "randn(1.0, 2)",
        "randn(true)",
        "randn(1, 2.0)",
        "randn(1, -1)",
    ] {
        invalid(&format!("fn main() -> unit:\n    let x = {expression}\n"));
    }
    let negative = invalid("fn main() -> unit:\n    let x = randn(-1, 2)\n");
    assert!(
        negative
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "NR-RANDOM-101")
    );
    invalid("fn main() -> unit:\n    let bad: Tensor[f32, 3, 2] = randn(3, 2, 3)\n");
}

#[test]
fn cross_entropy_requires_exact_nonempty_rank_two_shapes_and_preserves_soft_target_gradients() {
    let result = valid(
        "fn objective[B, C](p: (Tensor[f32, B, C], Tensor[f32, B, C])) -> Tensor[f32]:\n    return cross_entropy(p[0], p[1])\nfn main() -> unit:\n    let p = (zeros(2, 3), tensor([[0.2, 0.3, 0.5], [0.1, 0.4, 0.5]]))\n    let (loss, g) = value_and_grad(objective, p)\n    let logits_grad: Tensor[f32, 2, 3] = g[0]\n    let target_grad: Tensor[f32, 2, 3] = g[1]\n",
    );
    assert!(
        result
            .guards
            .iter()
            .any(|guard| guard.kind == "probability_rows")
    );
    assert!(
        result
            .guards
            .iter()
            .any(|guard| guard.kind == "nonempty_reduction")
    );
    for expression in [
        "cross_entropy()",
        "cross_entropy(zeros(2, 3))",
        "cross_entropy(zeros(2, 3), zeros(2, 3), 1.0)",
        "cross_entropy(zeros(3), zeros(3))",
        "cross_entropy(tensor(1.0), tensor(1.0))",
        "cross_entropy(zeros(2, 3), zeros(1, 3))",
        "cross_entropy(zeros(2, 3), zeros(2, 1))",
        "cross_entropy(zeros(0, 3), zeros(0, 3))",
        "cross_entropy(zeros(2, 0), zeros(2, 0))",
        "cross_entropy(zeros(2, 3), 1.0)",
    ] {
        invalid(&format!(
            "fn main() -> unit:\n    let loss = {expression}\n"
        ));
    }
    let zero_call = invalid(
        "fn loss[B, C](x: Tensor[f32, B, C], y: Tensor[f32, B, C]) -> Tensor[f32]:\n    return cross_entropy(x, y)\nfn main() -> unit:\n    let result = loss(zeros(0, 3), zeros(0, 3))\n",
    );
    assert!(
        zero_call
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "NR-SHAPE-001")
    );
    // Probability values are a runtime contract, not a false static proof.
    let values =
        valid("fn main() -> unit:\n    let loss = cross_entropy(zeros(2, 3), zeros(2, 3))\n");
    assert_eq!(values.status, CheckStatus::Guarded);
}

#[test]
fn adamw_state_is_an_ordinary_tuple_and_both_call_forms_preserve_parameter_shapes() {
    let result = valid(
        "fn main() -> unit:\n    let p = (randn(42, 2, 3), zeros(3))\n    let state = adamw_init(p)\n    let (m, v, step) = state\n    let step_number: i64 = step + 1\n    let moment: Tensor[f32, 2, 3] = m[0]\n    let (updated, next) = adamw(p, p, state, 0.01)\n    let (again, final) = adamw(updated, p, next, 0.01, 0.9, 0.999, 0.00000001, 0.01)\n    let output: Tensor[f32, 2, 3] = zeros(2, 2) @ again[0] + again[1]\n    let scalar_state: (Tensor[f32], Tensor[f32], i64) = adamw_init(tensor(0.0))\n",
    );
    assert!(
        result
            .guards
            .iter()
            .any(|guard| guard.kind == "adamw_values")
    );
    invalid(
        "fn main() -> unit:\n    let p = zeros(2, 3)\n    let (q, state) = adamw(p, p, adamw_init(p), 0.1)\n    let wrong = zeros(2, 4) @ q\n",
    );
    for expression in [
        "adamw_init()",
        "adamw_init(1)",
        "adamw_init(())",
        "adamw_init([zeros(1)])",
    ] {
        invalid(&format!(
            "fn main() -> unit:\n    let result = {expression}\n"
        ));
    }
}

#[test]
fn adamw_rejects_broadcast_gradients_malformed_moments_and_wrong_hyperparameter_types() {
    for expression in [
        "adamw(p, p, s)",
        "adamw(p, p, s, 0.1, 0.9)",
        "adamw(p, zeros(1, 3), s, 0.1)",
        "adamw(p, p, (zeros(1, 3), p, 0), 0.1)",
        "adamw(p, p, (p, zeros(2, 1), 0), 0.1)",
        "adamw(p, p, (p, p, 0.0), 0.1)",
        "adamw(p, p, (p, p), 0.1)",
        "adamw(p, p, s, 1)",
        "adamw(p, p, s, 0.1, 1, 0.999, 0.00000001, 0.01)",
        "adamw(p, p, s, 0.1, 0.9, 0.999, 0.00000001, false)",
    ] {
        invalid(&format!(
            "fn main() -> unit:\n    let p = zeros(2, 3)\n    let s = adamw_init(p)\n    let result = {expression}\n"
        ));
    }
    let guarded = valid(
        "fn update(p: Tensor[f32, *, 3], g: Tensor[f32, *, 3], state: (Tensor[f32, *, 3], Tensor[f32, *, 3], i64)) -> (Tensor[f32, *, 3], (Tensor[f32, *, 3], Tensor[f32, *, 3], i64)):\n    return adamw(p, g, state, 0.01)\nfn main() -> unit:\n    let p = zeros(2, 3)\n    let result = update(p, p, adamw_init(p))\n",
    );
    assert!(
        guarded
            .guards
            .iter()
            .any(|guard| guard.kind == "dimension_equality")
    );
}

#[test]
fn recursive_adamw_parameter_groups_preserve_nested_moment_types() {
    let result = valid(
        "fn main() -> unit:\n    let p = ((zeros(1),),)\n    let state = adamw_init(p)\n    let first_moment: Tensor[f32, 1] = state[0][0][0]\n    let second_moment: Tensor[f32, 1] = state[1][0][0]\n    let (next, updated) = adamw(p, p, state, 0.01)\n    let weight: Tensor[f32, 1] = next[0][0]\n",
    );
    assert_eq!(result.status, CheckStatus::Guarded);
    assert!(
        result
            .guards
            .iter()
            .any(|guard| guard.kind == "adamw_values")
    );
}

#[test]
fn nested_checkpoint_types_are_preserved_without_touching_missing_files() {
    let result = valid(
        "fn main() -> unit:\n    let p = (zeros(2, 3), zeros(3))\n    let state = adamw_init(p)\n    let original = (p, state, (42, tensor(0.5)))\n    save_state(\"nonexistent/directory/checkpoint\", original)\n    let restored = load_state(\"also-definitely-missing\", original)\n    let counter: i64 = restored[2][0]\n    let output: Tensor[f32, 2, 3] = zeros(2, 2) @ restored[0][0]\n    let (next, updated_state) = adamw(restored[0], p, restored[1], 0.01)\n",
    );
    assert_eq!(result.status, CheckStatus::Guarded);
    let integer = valid(
        "fn main() -> unit:\n    let count: i64 = load_state(\"missing\", 0)\n    save_state(\"missing\", count)\n",
    );
    assert_eq!(integer.status, CheckStatus::Verified);
    for value in [
        "()",
        "true",
        "1.0",
        "\"text\"",
        "[zeros(1)]",
        "(zeros(1), ())",
        "(1, false)",
    ] {
        for name in ["save_state", "load_state"] {
            invalid(&format!(
                "fn main() -> unit:\n    let value = {name}(\"missing\", {value})\n"
            ));
        }
    }
    for expression in [
        "save_state(1, zeros(1))",
        "load_state(\"missing\")",
        "save_state(\"missing\", zeros(1), 0)",
    ] {
        invalid(&format!(
            "fn main() -> unit:\n    let value = {expression}\n"
        ));
    }
}

#[test]
fn checkpoint_tree_depth_and_leaf_limits_match_the_runtime_boundary() {
    let nested = |depth| (0..depth).fold("0".to_owned(), |value, _| format!("({value},)"));
    valid(&format!(
        "fn main() -> unit:\n    save_state(\"missing\", {})\n",
        nested(16)
    ));
    invalid(&format!(
        "fn main() -> unit:\n    save_state(\"missing\", {})\n",
        nested(17)
    ));
    let flat = |count| format!("({},)", vec!["0"; count].join(","));
    valid(&format!(
        "fn main() -> unit:\n    let x = load_state(\"missing\", {})\n",
        flat(1024)
    ));
    invalid(&format!(
        "fn main() -> unit:\n    let x = load_state(\"missing\", {})\n",
        flat(1025)
    ));
}

#[test]
fn random_optimizer_and_checkpoint_effects_are_rejected_through_differentiated_helpers() {
    for operation in [
        "randn(42, 1)",
        "adamw_init(p)",
        "adamw(p, p, (p, p, 0), 0.1)",
        "save_state(\"missing\", (p, 0))",
        "load_state(\"missing\", (p, 0))",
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
                .any(|diagnostic| diagnostic.code == "NR-UNSUPPORTED-012"),
            "{operation}"
        );
    }
}

struct Files {
    root: PathBuf,
    paths: Vec<PathBuf>,
}
impl Files {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().canonicalize().unwrap().join(format!(
            "neura-training-ops-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        Self {
            root,
            paths: Vec::new(),
        }
    }
    fn write(&mut self, name: &str, text: &str) {
        let path = self.root.join(name);
        fs::write(&path, text).unwrap();
        if !self.paths.contains(&path) {
            self.paths.push(path);
        }
    }
}
impl Drop for Files {
    fn drop(&mut self) {
        for path in &self.paths {
            let _ = fs::remove_file(path);
        }
        let _ = fs::remove_dir(&self.root);
    }
}

#[test]
fn imported_functions_keep_builtin_calls_and_cannot_shadow_new_operation_names() {
    let mut files = Files::new();
    files.write("model.nr", "fn objective() -> Tensor[f32]:\n    let p = randn(42, 2, 3)\n    let state = adamw_init(p)\n    let (next, moments) = adamw(p, p, state, 0.01)\n    save_state(\"nonexistent\", (next, moments))\n    let restored = load_state(\"nonexistent\", (next, moments))\n    return cross_entropy(restored[0], zeros(2, 3))\n");
    files.write(
        "main.nr",
        "from model import objective\nfn main() -> unit:\n    let loss = objective()\n",
    );
    let loaded = load(files.root.join("main.nr")).unwrap();
    let result = check(&loaded.source, &loaded.program);
    assert_eq!(
        result.status,
        CheckStatus::Guarded,
        "{:?}",
        result.diagnostics
    );
    for builtin in [
        "randn",
        "cross_entropy",
        "adamw_init",
        "adamw",
        "save_state",
        "load_state",
    ] {
        files.write(
            "main.nr",
            &format!("from model import objective as {builtin}\nfn main() -> unit:\n    return\n"),
        );
        let errors = match load(files.root.join("main.nr")) {
            Ok(_) => panic!("reserved import {builtin} accepted"),
            Err(errors) => errors,
        };
        assert!(
            errors
                .iter()
                .any(|diagnostic| diagnostic.code == "NR-MODULE-008"),
            "{builtin}"
        );
        let direct = invalid(&format!(
            "fn {builtin}() -> unit:\n    return\nfn main() -> unit:\n    return\n"
        ));
        assert!(
            direct
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.code == "NR-NAME-003")
        );
    }
}
