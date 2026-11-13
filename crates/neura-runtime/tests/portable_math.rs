use neura_core::{Source, check, parse};
use neura_runtime::{DeviceRequest, ExecutionLimits, ExecutionSession, TensorData};

fn call(source: &str, function: &str, input: TensorData) -> TensorData {
    let source = Source::new("portable-math.nr", source);
    let program = parse(&source).unwrap();
    assert!(
        check(&source, &program).diagnostics.is_empty(),
        "{:?}",
        check(&source, &program).diagnostics
    );
    ExecutionSession::new(DeviceRequest::Cpu)
        .unwrap()
        .call_tensor_function(
            &source,
            &program,
            function,
            &input,
            ExecutionLimits::default(),
        )
        .unwrap()
}

fn bf16(value: f32) -> f32 {
    let bits = value.to_bits();
    f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff0000)
}

#[test]
fn bf16_matrix_product_rounds_both_inputs_and_output_and_preserves_f32_boundary() {
    let code = "fn forward(x: Tensor[f32,2,2]) -> Tensor[f32,2,2]:\n    return matmul_bf16(x, tensor([[2.01, 0.7], [-3.02, 1.3]]))\n";
    // Exact halfway cases: round to an even BF16 mantissa in both directions.
    let values = vec![257.0 / 256.0, 259.0 / 256.0, -0.78, 0.007];
    let result = call(
        code,
        "forward",
        TensorData {
            shape: vec![2, 2],
            values: values.clone(),
        },
    );
    let weights = [2.01f32, 0.7, -3.02, 1.3];
    for row in 0..2 {
        for column in 0..2 {
            let expected = bf16(
                bf16(values[row * 2]) * bf16(weights[column])
                    + bf16(values[row * 2 + 1]) * bf16(weights[column + 2]),
            );
            assert_eq!(result.values[row * 2 + column], expected);
        }
    }
}

#[test]
fn bf16_cast_surrogate_gradient_matches_rounded_matrix_chain_rule() {
    let code = "fn loss(x: Tensor[f32,2,2]) -> Tensor[f32]:\n    return sum(matmul_bf16(x, tensor([[2.01, 0.7], [-3.02, 1.3]])))\nfn gradients(x: Tensor[f32,2,2]) -> Tensor[f32,2,2]:\n    let (value, gradient) = value_and_grad(loss, x)\n    return gradient\n";
    let result = call(
        code,
        "gradients",
        TensorData {
            shape: vec![2, 2],
            values: vec![1.0; 4],
        },
    );
    let expected = [bf16(bf16(2.01) + bf16(0.7)), bf16(bf16(-3.02) + bf16(1.3))];
    assert_eq!(result.values, [expected, expected].concat());
}

#[test]
fn bf16_batch_broadcast_and_empty_contractions_work() {
    let code = "fn forward(x: Tensor[f32,2,2,2]) -> Tensor[f32,2,2,2]:\n    return matmul_bf16(x, tensor([[1.0, 0.0], [0.0, 1.0]]))\n";
    let values = (1..=8).map(|x| x as f32).collect::<Vec<_>>();
    assert_eq!(
        call(
            code,
            "forward",
            TensorData {
                shape: vec![2, 2, 2],
                values: values.clone()
            }
        )
        .values,
        values
    );
    let code = "fn forward(x: Tensor[f32,2,0]) -> Tensor[f32,2,3]:\n    return matmul_bf16(x,zeros(0,3))\n";
    assert_eq!(
        call(
            code,
            "forward",
            TensorData {
                shape: vec![2, 0],
                values: vec![]
            }
        )
        .values,
        vec![0.0; 6]
    );
}

#[test]
fn rope_forward_and_weighted_gradient_match_independent_rotations() {
    for offset in [0, 3, 999_999] {
        let code = format!(
            "fn loss(x: Tensor[f32,2,2,1,4]) -> Tensor[f32]:\n    return sum(rope(x, {offset}, 10000.0) * reshape(tensor([1.0, -2.0, 3.0, -4.0]),1,1,1,4))\nfn gradients(x: Tensor[f32,2,2,1,4]) -> Tensor[f32,2,2,1,4]:\n    let (value, gradient) = value_and_grad(loss,x)\n    return gradient\nfn forward(x: Tensor[f32,2,2,1,4]) -> Tensor[f32,2,2,1,4]:\n    return rope(x,{offset},10000.0)\n"
        );
        let values = (0..16).map(|x| x as f32 / 5.0 - 1.0).collect::<Vec<_>>();
        let input = TensorData {
            shape: vec![2, 2, 1, 4],
            values: values.clone(),
        };
        let output = call(&code, "forward", input.clone());
        let gradient = call(&code, "gradients", input);
        for head in 0..4 {
            for pair in 0..2 {
                let angle = offset as f64 * 10000.0f64.powf(-(pair as f64) / 2.0);
                let (s, c) = (angle.sin() as f32, angle.cos() as f32);
                let index = head * 4 + pair * 2;
                let (x, y) = (values[index], values[index + 1]);
                let (a, b) = if pair == 0 { (1.0, -2.0) } else { (3.0, -4.0) };
                for (actual, expected) in [
                    (output.values[index], c * x - s * y),
                    (output.values[index + 1], s * x + c * y),
                    (gradient.values[index], c * a + s * b),
                    (gradient.values[index + 1], -s * a + c * b),
                ] {
                    assert!(
                        (actual - expected).abs() < 2e-6,
                        "offset {offset}: {actual} vs {expected}"
                    );
                }
            }
        }
    }
}

#[test]
fn rope_transposed_input_and_position_boundaries_are_checked() {
    let code = "fn forward(x: Tensor[f32,1,1,4,2]) -> Tensor[f32,1,1,2,4]:\n    return rope(transpose(x,2,3),2,10000.0)\n";
    let result = call(
        code,
        "forward",
        TensorData {
            shape: vec![1, 1, 4, 2],
            values: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        },
    );
    let expected = 1.0f32 * 2.0f32.cos() - 3.0 * 2.0f32.sin();
    assert!((result.values[0] - expected).abs() < 1e-6);
    for (offset, theta) in [(1_000_000, "10000.0"), (-1, "10000.0"), (0, "1.0")] {
        let source = Source::new(
            "invalid-rope.nr",
            format!(
                "fn rotate(x: Tensor[f32,1,1,1,2], start:i64, theta:f32) -> Tensor[f32,1,1,1,2]:\n    return rope(x,start,theta)\nfn main() -> unit:\n    print(rotate(zeros(1,1,1,2),{offset},{theta}))\n"
            ),
        );
        let program = parse(&source).unwrap();
        assert!(check(&source, &program).diagnostics.is_empty());
        assert_eq!(
            neura_runtime::run(&source, &program).unwrap_err().code,
            "NR-ROPE-101"
        );
    }
}

#[test]
fn new_math_respects_allocation_and_matmul_work_limits() {
    for expression in [
        "rope(zeros(1,1,1,4),0,10000.0)",
        "matmul_bf16(zeros(2,2),zeros(2,2))",
    ] {
        let source = Source::new(
            "budget.nr",
            format!("fn main() -> unit:\n    print({expression})\n"),
        );
        let program = parse(&source).unwrap();
        let limits = ExecutionLimits {
            max_total_elements: 10,
            ..Default::default()
        };
        assert_eq!(
            neura_runtime::run_with_limits(&source, &program, limits)
                .unwrap_err()
                .code,
            "NR-RUNTIME-003"
        );
    }
}
