use neura_core::{CheckStatus, Diagnostic, Source, check, parse};
use neura_runtime::{DeviceRequest, ExecutionLimits, ExecutionSession};

fn execute_with(
    session: &ExecutionSession,
    text: &str,
    checked: bool,
    limits: ExecutionLimits,
) -> Result<String, Diagnostic> {
    let source = Source::new("accumulation.nr", text);
    let program = parse(&source).unwrap();
    if checked {
        let result = check(&source, &program);
        assert!(
            matches!(result.status, CheckStatus::Verified | CheckStatus::Guarded),
            "{:?}",
            result.diagnostics
        );
    }
    session.run(&source, &program, limits)
}

fn execute(text: &str, checked: bool) -> Result<String, Diagnostic> {
    execute_with(
        &ExecutionSession::new(DeviceRequest::Cpu).unwrap(),
        text,
        checked,
        ExecutionLimits::default(),
    )
}

#[test]
fn dim_reads_real_metadata_including_tail_and_zero_axes_without_tensor_allocation() {
    let text = "fn main() -> unit:\n    let x = zeros(2, 3)\n    assert(dim(x, 0) == 2)\n    assert(dim(x, 1) == 3)\n";
    execute_with(
        &ExecutionSession::new(DeviceRequest::Cpu).unwrap(),
        text,
        true,
        ExecutionLimits {
            max_total_elements: 6,
            ..ExecutionLimits::default()
        },
    )
    .unwrap();
    execute("fn main() -> unit:\n    assert(dim(zeros(0, 4), 0) == 0)\n    assert(dim(zeros(0, 4), 1) == 4)\n", true).unwrap();
    for expression in ["dim(zeros(2), -1)", "dim(zeros(2), 1)", "dim(zeros(), 0)"] {
        let error = execute(
            &format!("fn main() -> unit:\n    let n = {expression}\n"),
            false,
        )
        .unwrap_err();
        assert_eq!(error.code, "NR-SHAPE-114");
        assert!(error.primary_span.is_some());
    }
}

const WEIGHTED: &str = "fn main() -> unit:\n    let p = (tensor([9.0, -7.0]), tensor(2.0))\n    let initial = grad_accum_init(p)\n    assert(initial[1] == 0)\n    assert(item(sum(initial[0][0])) == 0.0)\n    let g = (tensor([1.0, -3.0]), tensor(5.0))\n    let first = grad_accum_add(initial, g, 4)\n    let second = grad_accum_add(first, (tensor([6.0, 2.0]), tensor(-5.0)), 1)\n    let mean = grad_accum_mean(second)\n    assert(second[1] == 5)\n    assert(item(mse(mean[0], tensor([2.0, -2.0]))) == 0.0)\n    assert(item(mean[1]) == 3.0)\n    assert(initial[1] == 0)\n    assert(first[1] == 4)\n    assert(item(mse(first[0][0], g[0])) == 0.0)\n    assert(item(mse(p[0], tensor([9.0, -7.0]))) == 0.0)\n    assert(item(p[1]) == 2.0)\n    let extreme = grad_accum_add((tensor([3.4028235e38, -3.4028235e38]), 4), tensor([3.4028235e38, 3.4028235e38]), 1)\n    assert(item(sum(extreme[0] / 3.4028235e38)) > 0.39)\n    assert(item(sum(extreme[0] / 3.4028235e38)) < 0.41)\n";

const NAMED_TOKEN_NORMALIZATION: &str = r#"fn normalized(p: Tensor[f32, 2]) -> Tensor[f32]:
    return sum(layer_norm(p) * tensor([1.0, -1.0]))
fn main() -> unit:
    let (loss, gradient) = value_and_grad(normalized, tensor([3e38, 3e38]))
    assert(item(loss) == 0.0)
    assert_finite(gradient)
    assert(item(mse(gradient, tensor([316.22778, -316.22778]))) < 0.000001)
    assert(item(mse(layer_norm(tensor([1e20, -1e20])), tensor([1.0, -1.0]))) < 0.0000001)
    let labels = tensor_i64([[1, -1], [0, 2]])
    let p = (("left", tensor([0.0])), ("right", tensor([0.0])))
    let initial = grad_accum_init(p)
    let first = grad_accum_add(initial, (("right", tensor([2.0])), ("left", tensor([4.0]))), count_valid(labels, -1))
    let second = grad_accum_add(first, (("left", tensor([0.0])), ("right", tensor([6.0]))), 1)
    let result = grad_accum_mean(second)
    assert(second[1] == 4)
    assert(item(sum(result[0][1])) == 3.0)
    assert(item(sum(result[1][1])) == 3.0)
"#;

#[test]
fn future_cuda_named_token_and_extreme_normalization_gate_runs_on_cpu() {
    execute(NAMED_TOKEN_NORMALIZATION, true).unwrap();
}

#[test]
fn weighted_tuple_mean_preserves_inputs_and_avoids_weighted_sum_overflow() {
    execute(WEIGHTED, true).unwrap();
}

#[test]
fn init_reads_only_prototype_shapes_and_empty_leaves_need_no_reduction() {
    execute("fn main() -> unit:\n    let p = (tensor(1.0 / 0.0), zeros(0, 2))\n    let initial = grad_accum_init(p)\n    assert(item(initial[0][0]) == 0.0)\n    let state = grad_accum_add(initial, (tensor(3.0), zeros(0, 2)), 7)\n    let mean = grad_accum_mean(state)\n    assert(item(mean[0]) == 3.0)\n    assert(dim(mean[1], 0) == 0)\n    assert(state[1] == 7)\n", true).unwrap();
}

#[test]
fn strided_gradients_and_each_add_f32_rounding_follow_independent_expected_values() {
    execute("fn main() -> unit:\n    let a = transpose(tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))\n    let b = transpose(tensor([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]))\n    let state = grad_accum_add((a, 2), b, 1)\n    assert(item(mse(grad_accum_mean(state), tensor([[3.0, 5.0, 7.0], [4.0, 6.0, 8.0]]))) == 0.0)\n    let first = grad_accum_add((tensor(16777216.0), 1), tensor(16777218.0), 1)\n    assert(item(first[0]) == 16777216.0)\n    let second = grad_accum_add(first, tensor(16777218.0), 1)\n    assert(item(second[0]) == 16777216.0)\n", true).unwrap();
}

const LOSS: &str = "fn ce[B](p: (Tensor[f32, 2, 2], Tensor[f32, 2]), x: Tensor[f32, B, 2], y: Tensor[f32, B, 2]) -> Tensor[f32]:\n    return cross_entropy(x @ p[0] + p[1], y)\nfn squared[B](p: (Tensor[f32, 2, 2], Tensor[f32, 2]), x: Tensor[f32, B, 2], y: Tensor[f32, B, 2]) -> Tensor[f32]:\n    return mse(x @ p[0] + p[1], y)\n";

fn full_batch_program(loss: &str) -> String {
    format!(
        "{LOSS}fn main() -> unit:\n    let p = (tensor([[0.2, -0.3], [0.1, 0.4]]), tensor([0.05, -0.1]))\n    let x = tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.5], [0.25, -0.5]])\n    let y = tensor([[1.0, 0.0], [0.0, 1.0], [0.2, 0.8], [0.7, 0.3], [0.0, 1.0]])\n    let a = tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.5]])\n    let ya = tensor([[1.0, 0.0], [0.0, 1.0], [0.2, 0.8], [0.7, 0.3]])\n    let b = tensor([[0.25, -0.5]])\n    let yb = tensor([[0.0, 1.0]])\n    let (value, full) = value_and_grad({loss}, p, x, y)\n    let (va, ga) = value_and_grad({loss}, p, a, ya)\n    let (vb, gb) = value_and_grad({loss}, p, b, yb)\n    let initial = grad_accum_init(p)\n    let state = grad_accum_add(grad_accum_add(initial, ga, dim(a, 0)), gb, dim(b, 0))\n    let g = grad_accum_mean(state)\n    assert(state[1] == 5)\n    assert(item(mse(g[0], full[0])) < 0.00000000000001)\n    assert(item(mse(g[1], full[1])) < 0.00000000000001)\n    let sgd_full = sgd(p, full, 0.03)\n    let sgd_micro = sgd(p, g, 0.03)\n    assert(item(mse(sgd_full[0], sgd_micro[0])) < 0.00000000000001)\n    assert(item(mse(sgd_full[1], sgd_micro[1])) < 0.00000000000001)\n    let opt = adamw_init(p)\n    let (adam_full, opt_full) = adamw(p, full, opt, 0.03)\n    let (adam_micro, opt_micro) = adamw(p, g, opt, 0.03)\n    assert(opt_full[2] == 1)\n    assert(opt_micro[2] == 1)\n    assert(item(mse(adam_full[0], adam_micro[0])) < 0.00000000000001)\n    assert(item(mse(adam_full[1], adam_micro[1])) < 0.00000000000001)\n    assert(item(mse(opt_full[0][0], opt_micro[0][0])) < 0.00000000000001)\n    assert(item(mse(opt_full[1][0], opt_micro[1][0])) < 0.00000000000001)\n"
    )
}

#[test]
fn uneven_microbatches_match_full_batch_ce_mse_and_one_optimizer_step() {
    for loss in ["ce", "squared"] {
        execute(&full_batch_program(loss), true).unwrap();
    }
}

#[test]
fn padded_microbatches_weight_tokens_and_match_named_tree_gradients_and_adamw() {
    execute(
        r#"fn loss[B, T](p: (str, ((str, Tensor[f32, 2, 2]), (str, Tensor[f32, 2]))), x: Tensor[f32, B, T, 2], y: Tensor[i64, B, T]) -> Tensor[f32]:
    return cross_entropy(x @ p[1][0][1] + p[1][1][1], y, -1)
fn main() -> unit:
    let p = ("projection", (("weight", tensor([[0.2, -0.3], [0.1, 0.4]])), ("bias", tensor([0.05, -0.1]))))
    let x = tensor([[[1.0, 0.0], [0.0, 1.0]], [[1.0, 1.0], [-1.0, 0.5]], [[0.25, -0.5], [0.8, 0.2]]])
    let y = tensor_i64([[0, -1], [1, 0], [1, -1]])
    let xa = tensor([[[1.0, 0.0], [0.0, 1.0]], [[1.0, 1.0], [-1.0, 0.5]]])
    let ya = tensor_i64([[0, -1], [1, 0]])
    let xb = tensor([[[0.25, -0.5], [0.8, 0.2]]])
    let yb = tensor_i64([[1, -1]])
    let (value, full) = value_and_grad(loss, p, x, y)
    let (va, ga) = value_and_grad(loss, p, xa, ya)
    let (vb, gb) = value_and_grad(loss, p, xb, yb)
    assert(count_valid(ya, -1) == 3)
    assert(count_valid(yb, -1) == 1)
    let state = grad_accum_add(grad_accum_add(grad_accum_init(p), ga, count_valid(ya, -1)), gb, count_valid(yb, -1))
    let g = grad_accum_mean(state)
    assert(state[1] == 4)
    assert(g[0] == "projection")
    assert(g[1][0][0] == "weight")
    assert(item(mse(g[1][0][1], full[1][0][1])) < 0.00000000000001)
    assert(item(mse(g[1][1][1], full[1][1][1])) < 0.00000000000001)
    let wrong = grad_accum_mean(grad_accum_add(grad_accum_add(grad_accum_init(p), ga, 2), gb, 1))
    assert(item(mse(wrong[1][0][1], full[1][0][1])) > 0.000001)
    let opt = adamw_init(p)
    let (adam_full, opt_full) = adamw(p, full, opt, 0.03)
    let (adam_micro, opt_micro) = adamw(p, g, opt, 0.03)
    assert(opt_full[2] == 1)
    assert(opt_micro[2] == 1)
    assert(item(mse(adam_full[1][0][1], adam_micro[1][0][1])) < 0.00000000000001)
    assert(item(mse(adam_full[1][1][1], adam_micro[1][1][1])) < 0.00000000000001)
    assert(item(mse(opt_full[0][1][0][1], opt_micro[0][1][0][1])) < 0.00000000000001)
    assert(item(mse(opt_full[1][1][1][1], opt_micro[1][1][1][1])) < 0.00000000000001)
"#,
        true,
    )
    .unwrap();
}

#[test]
fn accumulation_matches_named_leaves_by_name_and_preserves_prototype_order() {
    execute(
        r#"fn main() -> unit:
    let p = (("left", (tensor([1.0]),)), ("right", (tensor([2.0]),)))
    let initial = grad_accum_init(p)
    let g = (("right", (tensor([7.0]),)), ("left", (tensor([3.0]),)))
    let state = grad_accum_add(initial, g, 2)
    let mean = grad_accum_mean(state)
    assert(mean[0][0] == "left")
    assert(mean[1][0] == "right")
    assert(item(sum(mean[0][1][0])) == 3.0)
    assert(item(sum(mean[1][1][0])) == 7.0)
"#,
        true,
    )
    .unwrap();
    for gradient in [
        "((\"left\", (zeros(1),)), (\"missing\", (zeros(1),)))",
        "((\"left\", (zeros(1),)), (\"left\", (zeros(1),)))",
        "((\"left\", (zeros(2),)), (\"right\", (zeros(1),)))",
        "((\"left\", zeros(1)), (\"right\", (zeros(1),)))",
        "((\"left\", (tensor_i64([0]),)), (\"right\", (zeros(1),)))",
    ] {
        let program = format!(
            "fn main() -> unit:\n    let p = ((\"left\", (zeros(1),)), (\"right\", (zeros(1),)))\n    let result = grad_accum_add(grad_accum_init(p), {gradient}, 1)\n"
        );
        let error = execute(&program, false).unwrap_err();
        assert_eq!(error.code, "NR-ACCUM-101", "{gradient}: {}", error.message);
    }
}

#[test]
fn valid_token_count_handles_arbitrary_ignore_values_empty_and_strided_labels() {
    execute(
        r#"fn main() -> unit:
    assert(count_valid(tensor_i64([[-1, 4], [7, -1]]), -1) == 2)
    assert(count_valid(transpose(tensor_i64([[8, 4], [7, 8]])), 8) == 2)
    assert(count_valid(tensor_i64([-1, -1]), -1) == 0)
    assert(count_valid(tensor_i64([]), -1) == 0)
    assert(count_valid(tensor_i64(4), -1) == 1)
"#,
        true,
    )
    .unwrap();
    let program = "fn main() -> unit:\n    print(count_valid(tensor_i64([0, -1]), -1))\n";
    let session = ExecutionSession::new(DeviceRequest::Cpu).unwrap();
    // The integer input uses four units, flatten + Vec copies eight, and the
    // i64 scalar two: the count must reserve all fourteen before reading.
    for (budget, succeeds) in [(13, false), (14, true)] {
        let result = execute_with(
            &session,
            program,
            true,
            ExecutionLimits {
                max_total_elements: budget,
                ..ExecutionLimits::default()
            },
        );
        if succeeds {
            assert_eq!(result.unwrap(), "1\n");
        } else {
            assert_eq!(result.unwrap_err().code, "NR-RUNTIME-003");
        }
    }
}

#[test]
fn malformed_counts_structures_and_nonfinite_values_fail_at_original_call() {
    for (expression, code) in [
        ("grad_accum_init(())", "NR-ACCUM-101"),
        ("grad_accum_init((zeros(1), 0))", "NR-ACCUM-101"),
        ("grad_accum_mean(zeros(1))", "NR-ACCUM-101"),
        ("grad_accum_mean((zeros(1), 0))", "NR-ACCUM-102"),
        ("grad_accum_mean((zeros(1), -1))", "NR-ACCUM-102"),
        ("grad_accum_mean((zeros(1), 1.0))", "NR-ACCUM-101"),
        ("grad_accum_add((zeros(1), 1), zeros(1), 0)", "NR-ACCUM-102"),
        (
            "grad_accum_add((zeros(1), 1), zeros(1), -1)",
            "NR-ACCUM-102",
        ),
        (
            "grad_accum_add((zeros(1), 9223372036854775807), zeros(1), 1)",
            "NR-ACCUM-102",
        ),
        ("grad_accum_add((zeros(1), 1), zeros(2), 1)", "NR-ACCUM-101"),
        (
            "grad_accum_add((zeros(1), 1), (zeros(1),), 1)",
            "NR-ACCUM-101",
        ),
        (
            "grad_accum_add((tensor(1.0 / 0.0), 0), tensor(1.0), 1)",
            "NR-ACCUM-103",
        ),
        (
            "grad_accum_add((tensor(1.0), 1), tensor(0.0 / 0.0), 1)",
            "NR-ACCUM-103",
        ),
        ("grad_accum_mean((tensor(1.0 / 0.0), 1))", "NR-ACCUM-103"),
    ] {
        let error = execute(
            &format!("fn main() -> unit:\n    let value = {expression}\n"),
            false,
        )
        .unwrap_err();
        assert_eq!(error.code, code, "{expression}: {}", error.message);
        assert_eq!(error.phase, "runtime");
        assert!(error.primary_span.is_some());
    }
}

#[test]
fn all_new_operations_are_rejected_transitively_before_grad_execution() {
    for expression in [
        "dim(p, 0)",
        "count_valid(tensor_i64([0, -1]), -1)",
        "grad_accum_init(p)",
        "grad_accum_add((p, 0), p, 1)",
        "grad_accum_mean((p, 1))",
    ] {
        let text = format!(
            "fn helper(p: Tensor[f32, 1]) -> Tensor[f32]:\n    let value = {expression}\n    return sum(p)\nfn loss(p: Tensor[f32, 1]) -> Tensor[f32]:\n    return helper(p)\nfn main() -> unit:\n    let result = value_and_grad(loss, zeros(1))\n"
        );
        assert_eq!(execute(&text, false).unwrap_err().code, "NR-GRAD-109");
    }
}

#[test]
fn cumulative_budget_covers_initialization_validation_and_each_blend_before_backend_work() {
    let session = ExecutionSession::new(DeviceRequest::Cpu).unwrap();
    for (body, required) in [
        ("let result = grad_accum_init(zeros(2))", 4),
        (
            "let result = grad_accum_add((zeros(2), 0), zeros(2), 1)",
            22,
        ),
        (
            "let result = grad_accum_add((zeros(2), 1), zeros(2), 1)",
            56,
        ),
        ("let result = grad_accum_mean((zeros(2), 1))", 12),
    ] {
        let text = format!("fn main() -> unit:\n    {body}\n");
        for (budget, succeeds) in [(required - 1, false), (required, true)] {
            let result = execute_with(
                &session,
                &text,
                true,
                ExecutionLimits {
                    max_total_elements: budget,
                    ..ExecutionLimits::default()
                },
            );
            if succeeds {
                result.unwrap();
            } else {
                assert_eq!(result.unwrap_err().code, "NR-RUNTIME-003");
            }
        }
    }
    let text = "fn main() -> unit:\n    let result = grad_accum_add((tensor(1.0 / 0.0), 1), tensor(1.0), 1)\n";
    let error = execute_with(
        &session,
        text,
        true,
        ExecutionLimits {
            max_total_elements: 3,
            ..ExecutionLimits::default()
        },
    )
    .unwrap_err();
    assert_eq!(error.code, "NR-RUNTIME-003");
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires explicitly requested working CUDA hardware; unavailable CUDA must fail"]
fn cuda_accumulation_remains_resident_and_matches_full_batch_updates() {
    let ordinal = std::env::var("NEURA_TEST_CUDA_ORDINAL")
        .map(|value| value.parse().expect("integer CUDA ordinal"))
        .unwrap_or(0);
    let session = ExecutionSession::new(DeviceRequest::Cuda { ordinal })
        .expect("explicit accumulation parity requires CUDA");
    assert_eq!(session.info().selected, "cuda");
    for text in [
        WEIGHTED.to_owned(),
        NAMED_TOKEN_NORMALIZATION.to_owned(),
        full_batch_program("ce"),
        full_batch_program("squared"),
    ] {
        execute_with(&session, &text, true, ExecutionLimits::default()).unwrap();
    }
    execute_with(&session, "fn main() -> unit:\n    let state = grad_accum_add(grad_accum_init(zeros(0, 2)), zeros(0, 2), 3)\n    assert(dim(grad_accum_mean(state), 0) == 0)\n", true, ExecutionLimits::default()).unwrap();
}
