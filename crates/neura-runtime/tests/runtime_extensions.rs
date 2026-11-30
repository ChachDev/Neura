use neura_core::{Diagnostic, Source, parse};
use neura_runtime::{ExecutionLimits, RuntimeEvent, run, run_with_limits, run_with_observer};

fn execute(text: &str) -> Result<String, Diagnostic> {
    let source = Source::new("training-runtime.nr", text);
    let program = parse(&source).unwrap();
    run(&source, &program)
}

#[test]
fn list_assignments_preserve_every_element_and_nested_length_without_checker() {
    for text in [
        "fn main() -> unit:\n    var values = [1, 2]\n    values = [1, 2, 3]\n",
        "fn main() -> unit:\n    var values = [[1, 2], [3, 4]]\n    values = [[1, 2], [3]]\n",
        "fn main() -> unit:\n    var values = [1, 2]\n    values = [1, true]\n",
    ] {
        assert_eq!(execute(text).unwrap_err().code, "NR-RUNTIME-004");
    }
    execute("fn main() -> unit:\n    var values = [[1, 2], [3, 4]]\n    values = [[5, 6], [7, 8]]\n    assert(values[1][1] == 8)\n").unwrap();
}

#[test]
fn keepdims_preserves_shape_broadcast_gradients_and_empty_axes() {
    execute("fn loss(p: Tensor[f32, 2, 3]) -> Tensor[f32]:\n    return sum(mean(p, -1, true) * tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))\nfn main() -> unit:\n    let p = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])\n    assert(item(mse(sum(p, 1, true), tensor([[6.0], [15.0]]))) == 0.0)\n    assert(item(mse(mean(p, 0, true), tensor([[2.5, 3.5, 4.5]]))) == 0.0)\n    assert(item(mse(sum(p, 1, false), tensor([6.0, 15.0]))) == 0.0)\n    let (v, g) = value_and_grad(loss, p)\n    assert(item(v) == 87.0)\n    assert(item(mse(g, tensor([[2.0, 2.0, 2.0], [5.0, 5.0, 5.0]]))) == 0.0)\n    assert(item(mse(sum(zeros(2, 0), 1, true), zeros(2, 1))) == 0.0)\n    assert(item(sum(mean(zeros(0, 2), 1, true))) == 0.0)\n").unwrap();
    assert_eq!(
        execute("fn main() -> unit:\n    sum(zeros(2), 0, 1)\n")
            .unwrap_err()
            .code,
        "NR-RUNTIME-004"
    );
}

#[test]
fn finite_checks_report_nested_path_and_first_tensor_element() {
    execute("fn main() -> unit:\n    assert_finite((1, 2.0, [zeros(0), tensor([1.0, -2.0])]))\n")
        .unwrap();
    let error = execute(
        "fn main() -> unit:\n    assert_finite((1.0, [tensor([1.0]), tensor([2.0, 0.0 / 0.0])]))\n",
    )
    .unwrap_err();
    assert_eq!(error.code, "NR-NUMERIC-001");
    let actual = error.actual.as_ref().unwrap();
    assert_eq!(actual["path"], "value[1][1]");
    assert_eq!(actual["flat_index"], 1);
    assert_eq!(actual["shape"], serde_json::json!([2]));
    let error = execute("fn main() -> unit:\n    assert_finite(1.0 / 0.0)\n").unwrap_err();
    assert_eq!(error.code, "NR-NUMERIC-001");
    assert_eq!(error.actual.as_ref().unwrap()["path"], "value");
}

#[test]
fn observers_keep_prints_and_metrics_before_a_later_failure() {
    let source = Source::new(
        "observer.nr",
        "fn main() -> unit:\n    print(\"started\")\n    emit_metric(\"loss\", 0.25, 3)\n    assert(false, \"later failure\")\n",
    );
    let program = parse(&source).unwrap();
    let mut events = Vec::new();
    let error = run_with_observer(
        &source,
        &program,
        ExecutionLimits::default(),
        &mut |event| {
            events.push(event.clone());
            Ok(())
        },
    )
    .unwrap_err();
    assert_eq!(error.code, "NR-RUNTIME-014");
    assert_eq!(
        events,
        vec![
            RuntimeEvent::Print {
                text: "started\n".into()
            },
            RuntimeEvent::Metric {
                name: "loss".into(),
                value: 0.25,
                step: 3
            },
        ]
    );
    assert_eq!(
        execute("fn main() -> unit:\n    emit_metric(\"loss\", 0.25, 3)\n").unwrap(),
        ""
    );
}

#[test]
fn observers_fail_cleanly_and_do_not_emit_over_budget_output() {
    let source = Source::new(
        "observer.nr",
        "fn main() -> unit:\n    print(\"one\")\n    print(\"two\")\n",
    );
    let program = parse(&source).unwrap();
    let mut count = 0;
    let error = run_with_observer(&source, &program, ExecutionLimits::default(), &mut |_| {
        count += 1;
        Err("consumer closed".into())
    })
    .unwrap_err();
    assert_eq!(count, 1);
    assert_eq!(error.code, "NR-RUNTIME-018");
    assert!(error.message.contains("consumer closed"));
    let source = Source::new(
        "output-limit.nr",
        format!(
            "fn main() -> unit:\n    let text = \"{}\"\n    print(text)\n    print(text)\n",
            "a".repeat(524_288)
        ),
    );
    let program = parse(&source).unwrap();
    let mut count = 0;
    let error = run_with_observer(&source, &program, ExecutionLimits::default(), &mut |_| {
        count += 1;
        Ok(())
    })
    .unwrap_err();
    assert_eq!(count, 1);
    assert_eq!(error.code, "NR-RUNTIME-003");
    assert!(error.message.contains("limit 1048576"));
}

#[test]
fn invalid_metrics_do_not_emit_an_event() {
    for operation in [
        "emit_metric(\"loss\", 0.0 / 0.0, 0)",
        "emit_metric(\"loss\", 1.0, -1)",
        "emit_metric(\"\", 1.0, 0)",
    ] {
        let source = Source::new(
            "invalid-metric.nr",
            format!("fn main() -> unit:\n    {operation}\n"),
        );
        let program = parse(&source).unwrap();
        let mut count = 0;
        assert!(
            run_with_observer(&source, &program, ExecutionLimits::default(), &mut |_| {
                count += 1;
                Ok(())
            })
            .is_err()
        );
        assert_eq!(count, 0);
    }
}

#[test]
fn budget_diagnostics_report_usage_and_relevant_cli_flags() {
    let source = Source::new(
        "budget.nr",
        "fn main() -> unit:\n    let a = zeros(2)\n    let b = zeros(2)\n",
    );
    let program = parse(&source).unwrap();
    let error = run_with_limits(
        &source,
        &program,
        ExecutionLimits {
            max_total_elements: 3,
            ..ExecutionLimits::default()
        },
    )
    .unwrap_err();
    assert!(error.message.contains("used 2, requested 2, limit 3"));
    assert!(error.message.contains("--max-total-tensor-elements"));
    let error = run_with_limits(
        &source,
        &program,
        ExecutionLimits {
            max_steps: 0,
            ..ExecutionLimits::default()
        },
    )
    .unwrap_err();
    assert!(error.message.contains("used 0, requested 1, limit 0"));
    assert!(error.message.contains("--max-steps"));
    let source = Source::new(
        "matmul-budget.nr",
        "fn main() -> unit:\n    let result = zeros(2, 3) @ zeros(3, 4)\n",
    );
    let program = parse(&source).unwrap();
    let error = run_with_limits(
        &source,
        &program,
        ExecutionLimits {
            max_matmul_work: 20,
            ..ExecutionLimits::default()
        },
    )
    .unwrap_err();
    assert!(error.message.contains("used 0, requested 24, limit 20"));
    assert!(error.message.contains("--max-matmul-work"));
}

#[test]
fn recursive_named_parameters_keep_structure_through_autodiff_and_sgd() {
    execute("fn loss(p: ((str, Tensor[f32, 2]), (str, (Tensor[f32, 1], Tensor[f32, 1])))) -> Tensor[f32]:\n    return sum(p[0][1] * p[0][1]) + sum(p[1][1][0] * p[1][1][1])\nfn main() -> unit:\n    let p = ((\"weights\", tensor([2.0, 3.0])), (\"layer\", (tensor([4.0]), tensor([5.0]))))\n    let (v, g) = value_and_grad(loss, p)\n    assert(item(v) == 33.0)\n    assert(g[0][0] == \"weights\")\n    assert(g[1][0] == \"layer\")\n    assert(item(mse(g[0][1], tensor([4.0, 6.0]))) == 0.0)\n    assert(item(sum(g[1][1][0])) == 5.0)\n    assert(item(sum(g[1][1][1])) == 4.0)\n    let next = sgd(p, g, 0.1)\n    assert(item(mse(next[0][1], tensor([1.6, 2.4]))) < 0.0000001)\n    assert(item(sum(p[0][1])) == 5.0)\n    assert_finite(next)\n").unwrap();
    let error = execute("fn loss(p: ((str, Tensor[f32, 1]), (str, Tensor[f32, 1]))) -> Tensor[f32]:\n    return sum(p[0][1] + p[1][1])\nfn main() -> unit:\n    let w = tensor([1.0])\n    value_and_grad(loss, ((\"a\", w), (\"b\", w)))\n").unwrap_err();
    assert_eq!(error.code, "NR-GRAD-104");
}

#[test]
fn optimizer_state_and_gradient_clipping_are_explicit_and_immutable() {
    execute("fn loss(p: (str, Tensor[f32, 2])) -> Tensor[f32]:\n    return sum(p[1] * p[1])\nfn main() -> unit:\n    let p = (\"weights\", tensor([1.0, -2.0]))\n    let state = adamw_init(p)\n    let (v, g) = value_and_grad(loss, p)\n    let (next, next_state) = adamw(p, g, state, 0.1, 0.9, 0.999, 0.00000001, 0.01)\n    assert(next[0] == \"weights\")\n    assert(next_state[2] == 1)\n    assert(state[2] == 0)\n    assert(item(sum(state[0][1])) == 0.0)\n    assert(item(mse(next[1], tensor([0.899, -1.898]))) < 0.00000001)\n    assert(item(mse(p[1], tensor([1.0, -2.0]))) == 0.0)\n    let gradients = ((\"a\", tensor([3.0])), (\"b\", tensor([4.0])))\n    let clipped = clip_grad_norm(gradients, 1.0)\n    assert(item(mse(clipped[0][1], tensor([0.6]))) < 0.00000001)\n    assert(item(mse(clipped[1][1], tensor([0.8]))) < 0.00000001)\n    assert(item(sum(gradients[0][1])) == 3.0)\n").unwrap();
    for operation in [
        "adamw(p, p, state, 0.1, 1.0, 0.999, 0.00000001, 0.01)",
        "adamw(p, p, (state[0], state[1], -1), 0.1, 0.9, 0.999, 0.00000001, 0.01)",
        "clip_grad_norm(p, 0.0)",
    ] {
        assert!(execute(&format!("fn main() -> unit:\n    let p = tensor([1.0])\n    let state = adamw_init(p)\n    {operation}\n")).is_err());
    }
}

#[test]
fn explicit_finite_checks_leave_legacy_ieee_training_behavior_intact() {
    execute("fn loss(p: Tensor[f32, 1]) -> Tensor[f32]:\n    return sum(p * p)\nfn main() -> unit:\n    let result = value_and_grad(loss, tensor([1.0 / 0.0]))\n    let next = sgd(tensor([1.0]), tensor([2.0]), 0.0 / 0.0)\n    print(result, next)\n").unwrap();
    let error = execute(
        "fn main() -> unit:\n    assert_finite((\"projection\", tensor([1.0, 0.0 / 0.0])))\n",
    )
    .unwrap_err();
    assert_eq!(error.code, "NR-NUMERIC-001");
    assert_eq!(
        error.actual.as_ref().unwrap()["path"],
        "value[\"projection\"]"
    );
}

#[test]
fn options_tensor_cap_preserves_legacy_execution_limits_api() {
    use neura_runtime::{ExecutionOptions, run_with_options};
    let source = Source::new("limit.nr", "fn main() -> unit:\n    print(zeros(3))\n");
    let program = parse(&source).unwrap();
    let limits = ExecutionLimits {
        max_steps: 1000,
        max_total_elements: 100,
        max_matmul_work: 100,
    };
    run_with_limits(&source, &program, limits).unwrap();
    let error = run_with_options(
        &source,
        &program,
        ExecutionOptions {
            limits,
            max_tensor_elements: 2,
            ..ExecutionOptions::default()
        },
        None,
    )
    .unwrap_err();
    assert_eq!(error.code, "NR-RUNTIME-003");
    assert!(error.message.contains("--max-tensor-elements"));
}
