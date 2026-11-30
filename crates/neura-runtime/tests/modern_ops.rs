use neura_core::{Source, check, parse};
use neura_runtime::{DeviceRequest, ExecutionLimits, ExecutionSession, TensorData};

fn call(code: &str, function: &str, shape: &[usize], values: &[f32]) -> Vec<f32> {
    let source = Source::new("modern-ops.nr", code);
    let program = parse(&source).unwrap();
    let checked = check(&source, &program);
    assert!(checked.diagnostics.is_empty(), "{:?}", checked.diagnostics);
    ExecutionSession::new(DeviceRequest::Cpu)
        .unwrap()
        .call_tensor_function(
            &source,
            &program,
            function,
            &TensorData {
                shape: shape.to_vec(),
                values: values.to_vec(),
            },
            ExecutionLimits::default(),
        )
        .unwrap()
        .values
}
fn close(a: f32, b: f64) {
    assert!(
        (f64::from(a) - b).abs() <= 2e-6 + 2e-6 * b.abs(),
        "{a} != {b}"
    );
}
#[test]
fn rms_norm_forward_and_weighted_gradient_match_independent_formula() {
    let code = "fn forward(x: Tensor[f32, 2, 3]) -> Tensor[f32, 2, 3]:\n    return rms_norm(x, 0.001)\nfn loss(x: Tensor[f32, 2, 3]) -> Tensor[f32]:\n    return sum(forward(x) * tensor([[1.0, -2.0, 0.5], [0.25, 3.0, -1.0]]))\nfn gradient(x: Tensor[f32, 2, 3]) -> Tensor[f32, 2, 3]:\n    let (loss, gradient) = value_and_grad(loss, x)\n    return gradient\n";
    let x = [0.0f32, -0.7, 1.2, 2.5, -0.3, 0.2];
    let weights = [1.0, -2.0, 0.5, 0.25, 3.0, -1.0];
    let y = call(code, "forward", &[2, 3], &x);
    let g = call(code, "gradient", &[2, 3], &x);
    for row in 0..2 {
        let xs = &x[row * 3..row * 3 + 3];
        let ws = &weights[row * 3..row * 3 + 3];
        let rms = (xs.iter().map(|&n| f64::from(n).powi(2)).sum::<f64>() / 3.0
            + f64::from(0.001f32))
        .sqrt();
        let dot = xs
            .iter()
            .zip(ws)
            .map(|(&x, &w)| f64::from(x) * w)
            .sum::<f64>();
        for col in 0..3 {
            close(y[row * 3 + col], f64::from(xs[col]) / rms);
            close(
                g[row * 3 + col],
                ws[col] / rms - f64::from(xs[col]) * dot / (3.0 * rms.powi(3)),
            );
        }
    }
}
#[test]
fn silu_forward_and_gradient_are_stable_at_zero_and_saturation() {
    let code = "fn forward(x: Tensor[f32, 7]) -> Tensor[f32, 7]:\n    return silu(x)\nfn loss(x: Tensor[f32, 7]) -> Tensor[f32]:\n    return sum(silu(x))\nfn gradient(x: Tensor[f32, 7]) -> Tensor[f32, 7]:\n    let (loss, gradient) = value_and_grad(loss, x)\n    return gradient\n";
    let x = [-1e30, -80.0, -2.0, 0.0, 1.2, 80.0, 1e30];
    let y = call(code, "forward", &[7], &x);
    let g = call(code, "gradient", &[7], &x);
    for i in 0..x.len() {
        let value = f64::from(x[i]);
        let s = 1.0 / (1.0 + (-value).exp());
        close(y[i], value * s);
        close(g[i], s + value * s * (1.0 - s));
    }
    assert_eq!(g[3], 0.5);
}
#[test]
fn rms_norm_widens_square_and_respects_noncontiguous_last_axis() {
    let code = "fn forward(x: Tensor[f32, 2, 2]) -> Tensor[f32, 2, 2]:\n    return rms_norm(transpose(x))\n";
    let y = call(code, "forward", &[2, 2], &[1e30, -1e30, 1e30, 1e30]);
    for (actual, expected) in y.into_iter().zip([1.0, 1.0, -1.0, 1.0]) {
        close(actual, expected);
    }
}
#[test]
fn modern_ops_are_checked_and_available_inside_autodiff() {
    for expression in [
        "rms_norm(tensor(1.0))",
        "rms_norm(zeros(2,0))",
        "silu(tensor_i64([1,2]))",
    ] {
        let source = Source::new(
            "invalid-modern.nr",
            format!("fn main() -> unit:\n    print({expression})\n"),
        );
        let program = parse(&source).unwrap();
        assert!(
            !check(&source, &program).diagnostics.is_empty(),
            "{expression}"
        );
    }
}
#[test]
fn modern_ops_charge_intermediates_before_allocation() {
    for expression in ["rms_norm(zeros(2,3))", "silu(zeros(2,3))"] {
        let source = Source::new(
            "budget-modern.nr",
            format!("fn main() -> unit:\n    print({expression})\n"),
        );
        let program = parse(&source).unwrap();
        assert_eq!(
            neura_runtime::run_with_limits(
                &source,
                &program,
                ExecutionLimits {
                    max_total_elements: 12,
                    ..Default::default()
                }
            )
            .unwrap_err()
            .code,
            "NR-RUNTIME-003"
        );
    }
}

#[test]
fn rms_norm_rejects_runtime_nonpositive_epsilon() {
    let source = Source::new(
        "invalid-epsilon.nr",
        "fn normalize(x: Tensor[f32, 2, 3], eps: f32) -> Tensor[f32, 2, 3]:\n    return rms_norm(x, eps)\nfn main() -> unit:\n    print(normalize(zeros(2,3),0.0))\n",
    );
    let program = parse(&source).unwrap();
    assert!(check(&source, &program).diagnostics.is_empty());
    assert!(neura_runtime::run(&source, &program).is_err());
}
