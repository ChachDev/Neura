use neura_core::{CheckStatus, Source, check, parse};

fn execute(text: &str) -> Result<String, neura_core::Diagnostic> {
    let source = Source::new("numerics.nr", text);
    let program = parse(&source).unwrap();
    let result = check(&source, &program);
    assert!(
        matches!(result.status, CheckStatus::Verified | CheckStatus::Guarded),
        "{:?}",
        result.diagnostics
    );
    neura_runtime::run(&source, &program)
}

fn tensor(values: &[f64], shape: &[usize]) -> String {
    let values = values
        .iter()
        .map(|value| format!("{value:.9}"))
        .collect::<Vec<_>>()
        .join(", ");
    let dimensions = shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    format!("reshape(tensor([{values}]), {dimensions})")
}

fn tensor_values(output: &str) -> Vec<f64> {
    output
        .split("values=[")
        .skip(1)
        .flat_map(|part| {
            part.split(']')
                .next()
                .unwrap()
                .split(',')
                .filter(|value| !value.trim().is_empty())
                .map(|value| value.trim().parse::<f64>().unwrap())
        })
        .collect()
}

fn finite_difference(loss: &str, input: &[f64], expression: impl Fn(&[f64]) -> String) {
    let output = execute(&format!(
        "{loss}\nfn main() -> unit:\n    print(value_and_grad(loss, {}))\n",
        expression(input)
    ))
    .unwrap();
    let result = tensor_values(&output);
    assert_eq!(result.len(), input.len(), "{output}");
    assert!(result.iter().all(|value| value.is_finite()), "{output}");
    let evaluate = |values: &[f64]| {
        let output = execute(&format!(
            "{loss}\nfn main() -> unit:\n    print(loss({}))\n",
            expression(values)
        ))
        .unwrap();
        output.trim().parse::<f64>().unwrap()
    };
    let epsilon = 0.001;
    for index in 0..input.len() {
        let mut plus = input.to_vec();
        let mut minus = input.to_vec();
        plus[index] += epsilon;
        minus[index] -= epsilon;
        let expected = (evaluate(&plus) - evaluate(&minus)) / (2.0 * epsilon);
        let actual = result[index];
        assert!(
            (actual - expected).abs() <= 0.002 + expected.abs() * 0.005,
            "parameter {index}: autodiff {actual}, finite difference {expected}; {loss}"
        );
    }
}

#[test]
fn layer_norm_all_input_gradients_match_finite_differences() {
    finite_difference(
        "fn loss(p: Tensor[f32, 2, 3]) -> Tensor[f32]:\n    return sum(layer_norm(p, 0.01) * tensor([[1.0, -0.5, 0.3], [-0.2, 0.7, 1.4]]))",
        &[0.2, -0.7, 1.3, 1.2, 0.5, -0.2],
        |values| tensor(values, &[2, 3]),
    );
    let output = execute("fn main() -> unit:\n    assert_finite(layer_norm(tensor([[4.0, 4.0, 4.0]])))\n    print(layer_norm(tensor([[4.0, 4.0, 4.0]])))\n").unwrap();
    assert_eq!(tensor_values(&output), vec![0.0, 0.0, 0.0]);
}

#[test]
fn layer_norm_wide_intermediates_are_reserved_before_backend_arithmetic() {
    use neura_runtime::{ExecutionLimits, run_with_limits};
    let source = Source::new(
        "layer-norm-budget.nr",
        "fn main() -> unit:\n    let result = layer_norm(tensor([1e20, -1e20]))\n",
    );
    let program = parse(&source).unwrap();
    // Input two + seventeen f32-equivalent normalization copies of two.
    let error = run_with_limits(
        &source,
        &program,
        ExecutionLimits {
            max_total_elements: 35,
            ..ExecutionLimits::default()
        },
    )
    .unwrap_err();
    assert_eq!(error.code, "NR-RUNTIME-003");
    run_with_limits(
        &source,
        &program,
        ExecutionLimits {
            max_total_elements: 36,
            ..ExecutionLimits::default()
        },
    )
    .unwrap();
}

#[test]
fn attention_all_query_key_value_gradients_match_finite_differences() {
    finite_difference(
        "fn loss(p: (Tensor[f32, 2, 2], Tensor[f32, 2, 2], Tensor[f32, 2, 2])) -> Tensor[f32]:\n    return sum(causal_attention(p[0], p[1], p[2]) * tensor([[0.2, -0.3], [0.7, 1.1]]))",
        &[
            0.2, 0.7, -0.3, 0.4, 0.5, -0.8, 0.9, 0.1, 1.2, -0.5, 0.3, 0.8,
        ],
        |values| {
            format!(
                "({}, {}, {})",
                tensor(&values[..4], &[2, 2]),
                tensor(&values[4..8], &[2, 2]),
                tensor(&values[8..], &[2, 2])
            )
        },
    );
}

#[test]
fn batched_broadcast_matmul_gradients_sum_over_repeated_batches() {
    let values = (0..18)
        .map(|index| (index as f64 - 7.0) * 0.13)
        .collect::<Vec<_>>();
    finite_difference(
        "fn loss(p: (Tensor[f32, 2, 2, 3], Tensor[f32, 1, 3, 2])) -> Tensor[f32]:\n    let output = p[0] @ p[1]\n    return sum(output * output)",
        &values,
        |values| {
            format!(
                "({}, {})",
                tensor(&values[..12], &[2, 2, 3]),
                tensor(&values[12..], &[1, 3, 2])
            )
        },
    );
}

#[test]
fn cross_entropy_gradients_and_ignored_rows_match_finite_differences() {
    finite_difference(
        "fn loss(p: Tensor[f32, 2, 3]) -> Tensor[f32]:\n    return cross_entropy(p, tensor_i64([2, -1]), -1)",
        &[0.2, -0.7, 1.3, 1.2, 0.5, -0.2],
        |values| tensor(values, &[2, 3]),
    );
}

#[test]
fn ml_value_contracts_fail_with_diagnostics() {
    for expression in [
        "embedding(zeros(2, 3), tensor_i64([-1]))",
        "embedding(zeros(2, 3), tensor_i64([2]))",
        "cross_entropy(zeros(2, 3), tensor_i64([0, 3]))",
        "cross_entropy(zeros(2, 3), tensor_i64([-1, -1]), -1)",
        "layer_norm(zeros(2, 3), 0.0)",
        "layer_norm(zeros(2, 3), -0.01)",
    ] {
        assert!(
            execute(&format!("fn main() -> unit:\n    print({expression})\n")).is_err(),
            "{expression}"
        );
    }
}

#[test]
fn ignored_nonfinite_logits_do_not_contaminate_loss_or_gradients() {
    let output = execute("fn loss(p: Tensor[f32, 2, 3]) -> Tensor[f32]:\n    let nan = 0.0 / 0.0\n    let logits = p + tensor([[0.0, 0.0, 0.0], [nan, nan, nan]])\n    return cross_entropy(logits, tensor_i64([2, -1]), -1)\nfn main() -> unit:\n    let p = tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])\n    let result = value_and_grad(loss, p)\n    assert_finite(result)\n    print(result)\n").unwrap();
    let values = tensor_values(&output);
    assert_eq!(&values[3..], &[0.0, 0.0, 0.0]);
}

#[test]
fn empty_attention_batches_skip_the_mask_and_preserve_zero_gradients() {
    use neura_runtime::{ExecutionOptions, run_with_options};
    let source = Source::new(
        "empty-attention.nr",
        "fn loss(p: Tensor[f32, 0, 3, 1]) -> Tensor[f32]:\n    return sum(causal_attention(p, p, p))\nfn main() -> unit:\n    let q = zeros(0, 3, 1)\n    let empty = causal_attention(q, q, q)\n    assert(dim(empty, 0) == 0)\n    assert(dim(empty, 1) == 3)\n    let (value, gradient) = value_and_grad(loss, q)\n    assert(item(value) == 0.0)\n    assert(item(sum(gradient)) == 0.0)\n",
    );
    let program = parse(&source).unwrap();
    // The logical mask would contain 9 elements, exceeding this cap. No mask
    // is needed for an empty result, and all actual tensors fit the cap.
    run_with_options(
        &source,
        &program,
        ExecutionOptions {
            max_tensor_elements: 4,
            ..ExecutionOptions::default()
        },
        None,
    )
    .unwrap();
}

#[test]
fn attention_mask_counts_towards_the_cumulative_budget() {
    use neura_runtime::{ExecutionLimits, run_with_limits};
    let source = Source::new(
        "attention-budget.nr",
        "fn main() -> unit:\n    let q = zeros(1, 2, 1)\n    let result = causal_attention(q, q, q)\n",
    );
    let program = parse(&source).unwrap();
    // Input 2 + output 2 + mask 4 + seven scores of 4 + three inputs of 2.
    let error = run_with_limits(
        &source,
        &program,
        ExecutionLimits {
            max_total_elements: 41,
            ..ExecutionLimits::default()
        },
    )
    .unwrap_err();
    assert_eq!(error.code, "NR-RUNTIME-003");
    run_with_limits(
        &source,
        &program,
        ExecutionLimits {
            max_total_elements: 42,
            ..ExecutionLimits::default()
        },
    )
    .unwrap();
}
