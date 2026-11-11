use neura_core::{Source, check, parse};

fn execute(code: &str) -> String {
    let source = Source::new("sequence.nr", code);
    let program = parse(&source).unwrap();
    assert!(check(&source, &program).diagnostics.is_empty());
    neura_runtime::run(&source, &program).unwrap()
}

#[test]
fn overlapping_slices_and_concat_accumulate_the_independent_gradient() {
    let result = execute(
        "fn loss(p: Tensor[f32, 4]) -> Tensor[f32]:\n    let a = narrow(p, 0, 0, 3)\n    let b = narrow(p, 0, 1, 3)\n    let q = concat(a, b, -1)\n    return sum(q * tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))\nfn main() -> unit:\n    let (loss, g) = value_and_grad(loss, tensor([10.0, 20.0, 30.0, 40.0]))\n    assert(item(loss) == 610.0)\n    assert(item(sum((g - tensor([1.0, 6.0, 8.0, 6.0])) * (g - tensor([1.0, 6.0, 8.0, 6.0])))) == 0.0)\n    print(g)\n",
    );
    assert!(result.contains("1.0, 6.0, 8.0, 6.0"), "{result}");
}

#[test]
fn integer_empty_and_strided_slices_keep_values() {
    let output = execute(
        "fn main() -> unit:\n    let x = transpose(tensor_i64([[1, 2, 3], [4, 5, 6]]))\n    let a = narrow(x, 0, 1, 2)\n    let empty = narrow(x, 0, 3, 0)\n    print(concat(empty, a, 0))\n",
    );
    assert!(output.contains("values=[2, 5, 3, 6]"), "{output}");
}

#[test]
fn known_invalid_shapes_are_rejected_before_execution() {
    for expression in [
        "narrow(zeros(2), 0, 1, 2)",
        "narrow(zeros(2), 0, -1, 1)",
        "concat(zeros(2, 3), zeros(2, 4), 0)",
        "concat(zeros(2), tensor_i64([1]), 0)",
        "narrow(zeros(2), 4, 0, 1)",
    ] {
        let source = Source::new(
            "bad.nr",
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
fn dynamic_bounds_and_allocation_limits_still_apply() {
    let source = Source::new(
        "dynamic.nr",
        "fn slice(x: Tensor[f32, *], start: i64) -> Tensor[f32, *]:\n    return narrow(x, 0, start, 2)\nfn main() -> unit:\n    print(slice(zeros(3), 2))\n",
    );
    let program = parse(&source).unwrap();
    assert!(check(&source, &program).diagnostics.is_empty());
    assert_eq!(
        neura_runtime::run(&source, &program).unwrap_err().code,
        "NR-SHAPE-121"
    );
    let source = Source::new(
        "budget.nr",
        "fn main() -> unit:\n    print(concat(zeros(3), zeros(3), 0))\n",
    );
    let program = parse(&source).unwrap();
    let limits = neura_runtime::ExecutionLimits {
        max_total_elements: 7,
        ..Default::default()
    };
    assert!(neura_runtime::run_with_limits(&source, &program, limits).is_err());
}

#[test]
fn tiny_views_reserve_large_input_gradients_before_backward() {
    let mut text = String::from("fn loss(p: Tensor[f32, 100]) -> Tensor[f32]:\n");
    for index in 0..8 {
        text.push_str(&format!(
            "    let x{index} = sum(narrow(p, 0, {index}, 1))\n"
        ));
    }
    text.push_str("    return x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7\nfn main() -> unit:\n    let (loss, g) = value_and_grad(loss, zeros(100))\n    assert(item(sum(g)) == 8.0)\n");
    let source = Source::new("narrow-budget.nr", text);
    let program = parse(&source).unwrap();
    assert!(check(&source, &program).diagnostics.is_empty());
    let mut limits = neura_runtime::ExecutionLimits {
        max_total_elements: 2_000,
        ..Default::default()
    };
    assert_eq!(
        neura_runtime::run_with_limits(&source, &program, limits)
            .unwrap_err()
            .code,
        "NR-RUNTIME-003"
    );
    limits.max_total_elements = 20_000;
    neura_runtime::run_with_limits(&source, &program, limits).unwrap();
}
