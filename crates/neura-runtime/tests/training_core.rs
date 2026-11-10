use neura_core::{CheckStatus, Diagnostic, Source, check, parse};
use neura_runtime::{ExecutionLimits, run, run_with_limits};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

fn execute(text: &str, checked: bool) -> Result<String, Diagnostic> {
    let source = Source::new("training.nr", text);
    let program = parse(&source).unwrap();
    if checked {
        let result = check(&source, &program);
        assert!(
            matches!(result.status, CheckStatus::Verified | CheckStatus::Guarded),
            "{:?}",
            result.diagnostics
        );
    }
    run(&source, &program)
}

#[test]
fn seeded_randn_is_explicit_repeatable_and_supports_scalar_and_empty_shapes() {
    execute("fn main() -> unit:\n    let a = randn(42, 2, 3)\n    let b = randn(42, 2, 3)\n    let c = randn(43, 2, 3)\n    assert(item(mse(a, b)) == 0.0)\n    assert(item(mse(a, c)) > 0.0)\n    assert(item(randn(0)) < 0.0)\n    assert(item(sum(randn(0, 0, 4))) == 0.0)\n    let d = randn(9223372036854775807, 1)\n", true).unwrap();
    assert_eq!(
        execute("fn main() -> unit:\n    let x = randn(-1, 2)\n", false)
            .unwrap_err()
            .code,
        "NR-RANDOM-101"
    );
    assert_eq!(
        execute("fn main() -> unit:\n    let x = randn(1, 4194305)\n", false)
            .unwrap_err()
            .code,
        "NR-RUNTIME-003"
    );
}

#[test]
fn cross_entropy_differentiates_logits_and_soft_targets_through_named_functions() {
    let output = execute("fn loss(p: (Tensor[f32, 2, 2], Tensor[f32, 2, 2])) -> Tensor[f32]:\n    return cross_entropy(p[0], p[1])\nfn main() -> unit:\n    let p = (tensor([[0.0, 0.0], [0.0, 0.0]]), tensor([[0.25, 0.75], [1.0, 0.0]]))\n    let (loss_value, g) = value_and_grad(loss, p)\n    assert(item(mse(g[0], tensor([[0.125, -0.125], [-0.25, 0.25]]))) < 0.00000001)\n    assert(item(mse(g[1], tensor([[0.3465736, 0.3465736], [0.3465736, 0.3465736]]))) < 0.00000001)\n    print(item(loss_value))\n", true).unwrap();
    let value: f32 = output.trim().parse().unwrap();
    assert!((value - std::f32::consts::LN_2).abs() < 1e-6);
}

#[test]
fn cross_entropy_validates_distribution_shapes_and_finite_range() {
    for (expression, code) in [
        ("cross_entropy(zeros(0, 2), zeros(0, 2))", "NR-LOSS-101"),
        ("cross_entropy(zeros(2), zeros(2))", "NR-LOSS-101"),
        ("cross_entropy(zeros(1, 2), zeros(2, 1))", "NR-LOSS-101"),
        (
            "cross_entropy(tensor([[1.0 / 0.0, 0.0]]), tensor([[1.0, 0.0]]))",
            "NR-LOSS-102",
        ),
        (
            "cross_entropy(zeros(1, 2), tensor([[-0.1, 1.1]]))",
            "NR-LOSS-103",
        ),
        (
            "cross_entropy(zeros(1, 2), tensor([[0.2, 0.3]]))",
            "NR-LOSS-103",
        ),
        (
            "cross_entropy(tensor([[3.4028235e38, -3.4028235e38]]), tensor([[0.0, 1.0]]))",
            "NR-LOSS-104",
        ),
    ] {
        let error = execute(
            &format!("fn main() -> unit:\n    let loss = {expression}\n"),
            false,
        )
        .unwrap_err();
        assert_eq!(error.code, code, "{expression}: {}", error.message);
        assert!(error.primary_span.is_some());
    }
    execute("fn main() -> unit:\n    let value = cross_entropy(zeros(1, 2), tensor([[0.5, 0.500005]]))\n    assert(item(value) > 0.6931472)\n", true).unwrap();
}

#[test]
fn checked_ce_gradients_reject_soft_target_overflow_without_changing_legacy_ieee() {
    execute("fn loss(p: Tensor[f32, 1, 2], y: Tensor[f32, 1, 2]) -> Tensor[f32]:\n    return cross_entropy(p, y)\nfn main() -> unit:\n    let (loss_value, g) = value_and_grad(loss, tensor([[3.4028235e38, -3.4028235e38]]), tensor([[1.0, 0.0]]))\n    assert(item(loss_value) == 0.0)\n    assert(item(sum(g)) == 0.0)\n", true).unwrap();
    let error = execute("fn loss(p: (Tensor[f32, 1, 2], Tensor[f32, 1, 2])) -> Tensor[f32]:\n    return cross_entropy(p[0], p[1])\nfn main() -> unit:\n    let result = value_and_grad(loss, (tensor([[3.4028235e38, -3.4028235e38]]), tensor([[1.0, 0.0]])))\n", true).unwrap_err();
    assert_eq!(error.code, "NR-LOSS-105");
    assert_eq!(error.actual.as_ref().unwrap()["parameter_index"], 1);
    let output = execute("fn loss(p: Tensor[f32]) -> Tensor[f32]:\n    return p * 1.0 / 0.0\nfn main() -> unit:\n    let (value, gradient) = value_and_grad(loss, tensor(1.0))\n    print(item(gradient))\n", true).unwrap();
    assert_eq!(output, "inf\n");
}

#[test]
fn adamw_bias_correction_decay_and_old_values_are_explicit() {
    execute("fn main() -> unit:\n    let p = tensor([2.0])\n    let state = adamw_init(p)\n    let (q, next) = adamw(p, tensor([0.5]), state, 0.2, 0.5, 0.5, 0.25, 0.1)\n    assert(item(mse(q, tensor([1.8266667]))) < 0.00000001)\n    assert(item(mse(next[0], tensor([0.25]))) == 0.0)\n    assert(item(mse(next[1], tensor([0.125]))) == 0.0)\n    assert(next[2] == 1)\n    assert(state[2] == 0)\n    assert(item(mse(p, tensor([2.0]))) == 0.0)\n    assert(item(sum(state[0])) == 0.0)\n    let empty = adamw_init(zeros(0))\n    let (z, zs) = adamw(zeros(0), zeros(0), empty, 0.1)\n    assert(item(sum(z)) == 0.0)\n    assert(zs[2] == 1)\n", true).unwrap();
}

#[test]
fn adamw_rejects_bad_states_hyperparameters_and_unrepresentable_outputs() {
    for (expression, code) in [
        (
            "adamw(tensor([1.0]), tensor([1.0]), (zeros(1), zeros(1), -1), 0.1)",
            "NR-OPTIM-102",
        ),
        (
            "adamw(tensor([1.0]), tensor([1.0]), (zeros(1), zeros(1), 9223372036854775807), 0.1)",
            "NR-OPTIM-102",
        ),
        (
            "adamw(tensor([1.0]), tensor([1.0]), (zeros(2), zeros(1), 0), 0.1)",
            "NR-OPTIM-102",
        ),
        (
            "adamw(tensor([1.0]), tensor([1.0]), (zeros(1), tensor([-1.0]), 0), 0.1)",
            "NR-OPTIM-102",
        ),
        (
            "adamw(tensor([1.0]), tensor([1.0]), (zeros(1), zeros(1), 0), 0.1, 1.0, 0.999, 0.00000001, 0.01)",
            "NR-OPTIM-103",
        ),
        (
            "adamw(tensor([1.0]), tensor([1.0]), (zeros(1), zeros(1), 0), 0.0)",
            "NR-OPTIM-103",
        ),
        (
            "adamw(tensor([1.0]), tensor([1.0]), (zeros(1), zeros(1), 0), 1)",
            "NR-RUNTIME-004",
        ),
        (
            "adamw(tensor([1.0]), tensor([1.0 / 0.0]), (zeros(1), zeros(1), 0), 0.1)",
            "NR-OPTIM-104",
        ),
        (
            "adamw(tensor([1.0]), tensor([3.4028235e38]), (zeros(1), zeros(1), 0), 0.1)",
            "NR-OPTIM-104",
        ),
    ] {
        let error = execute(
            &format!("fn main() -> unit:\n    let value = {expression}\n"),
            false,
        )
        .unwrap_err();
        assert_eq!(error.code, code, "{expression}: {}", error.message);
    }
}

#[test]
fn new_effects_are_rejected_transitively_before_execution_when_checker_is_bypassed() {
    for call in [
        "randn(42)",
        "adamw_init(p)",
        "adamw(p, p, (p, p, 0), 0.1)",
        "save_state(\"must-not-write.nstate\", p)",
        "load_state(\"missing.nstate\", p)",
    ] {
        let text = format!(
            "fn helper(p: Tensor[f32]) -> Tensor[f32]:\n    let value = {call}\n    return p\nfn loss(p: Tensor[f32]) -> Tensor[f32]:\n    return helper(p)\nfn main() -> unit:\n    let result = value_and_grad(loss, tensor(1.0))\n"
        );
        assert!(
            execute(&text, false)
                .unwrap_err()
                .code
                .starts_with("NR-GRAD-")
        );
    }
}

static NEXT: AtomicU64 = AtomicU64::new(0);
struct Fixture {
    root: PathBuf,
    parent: PathBuf,
}
impl Fixture {
    fn new() -> Self {
        let parent = std::env::temp_dir().canonicalize().unwrap();
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = parent.join(format!(
            "neura-training-{}-{}-{nonce}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        Self {
            root: root.canonicalize().unwrap(),
            parent,
        }
    }
    fn run(&self, text: &str, limits: ExecutionLimits) -> Result<String, Diagnostic> {
        let source = Source::new(self.root.join("main.nr").to_string_lossy(), text);
        let program = parse(&source).unwrap();
        let checked = check(&source, &program);
        assert!(
            matches!(checked.status, CheckStatus::Verified | CheckStatus::Guarded),
            "{:?}",
            checked.diagnostics
        );
        run_with_limits(&source, &program, limits)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if self.root.parent() == Some(self.parent.as_path())
            && self
                .root
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("neura-training-"))
        {
            let _ = fs::remove_dir_all(&self.root);
        }
    }
}

const LOSS: &str = "fn loss(p: (Tensor[f32, 2], Tensor[f32])) -> Tensor[f32]:\n    return sum(p[0] * p[0]) + p[1] * p[1]\n";

#[test]
fn adamw_state_roundtrip_resumes_exactly_across_fresh_interpreters() {
    let fixture = Fixture::new();
    for (steps, filename) in [(2, "continuous.nstate"), (1, "interrupted.nstate")] {
        fixture.run(&format!("{LOSS}fn main() -> unit:\n    var p = (randn(7, 2), tensor(1.0))\n    var state = adamw_init(p)\n    for step in range({steps}):\n        let (value, gradient) = value_and_grad(loss, p)\n        let (next_p, next_state) = adamw(p, gradient, state, 0.03)\n        p = next_p\n        state = next_state\n    save_state(\"{filename}\", (p, state))\n"), ExecutionLimits::default()).unwrap();
    }
    fixture.run(&format!("{LOSS}fn main() -> unit:\n    let prototype = (zeros(2), tensor(0.0))\n    let (p, state) = load_state(\"interrupted.nstate\", (prototype, adamw_init(prototype)))\n    let (value, gradient) = value_and_grad(loss, p)\n    let (next_p, next_state) = adamw(p, gradient, state, 0.03)\n    save_state(\"resumed.nstate\", (next_p, next_state))\n"), ExecutionLimits::default()).unwrap();
    assert_eq!(
        fs::read(fixture.root.join("continuous.nstate")).unwrap(),
        fs::read(fixture.root.join("resumed.nstate")).unwrap()
    );
}

#[test]
fn state_output_budget_is_reserved_before_file_io_and_charged_exactly_twice() {
    let fixture = Fixture::new();
    fixture
        .run(
            "fn main() -> unit:\n    save_state(\"values.nstate\", tensor([1.0, 2.0]))\n",
            ExecutionLimits::default(),
        )
        .unwrap();
    let low = ExecutionLimits {
        max_total_elements: 5,
        ..ExecutionLimits::default()
    };
    let error = fixture
        .run(
            "fn main() -> unit:\n    let values = load_state(\"missing.nstate\", zeros(2))\n",
            low,
        )
        .unwrap_err();
    assert_eq!(error.code, "NR-RUNTIME-003");
    fixture
        .run(
            "fn main() -> unit:\n    let values = load_state(\"values.nstate\", zeros(2))\n",
            ExecutionLimits {
                max_total_elements: 6,
                ..low
            },
        )
        .unwrap();
}

#[test]
fn state_type_bounds_and_nonfinite_failures_do_not_create_files() {
    let fixture = Fixture::new();
    for payload in ["true", "()", "[1, 2]", "tensor(1.0) / 0.0"] {
        let source = Source::new(
            fixture.root.join("main.nr").to_string_lossy(),
            format!("fn main() -> unit:\n    save_state(\"invalid.nstate\", {payload})\n"),
        );
        let error = run(&source, &parse(&source).unwrap()).unwrap_err();
        assert_eq!(error.code, "NR-STATE-002");
        assert!(!fixture.root.join("invalid.nstate").exists());
    }
    let source = Source::new(
        fixture.root.join("main.nr").to_string_lossy(),
        "fn main() -> unit:\n    let value = load_state(\"missing.nstate\", (zeros(2097153), zeros(2097153)))\n",
    );
    assert_eq!(
        run(&source, &parse(&source).unwrap()).unwrap_err().code,
        "NR-STATE-004"
    );
}
