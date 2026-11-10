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
