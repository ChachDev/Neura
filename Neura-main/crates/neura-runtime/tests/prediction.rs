use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use neura_core::{CheckStatus, Diagnostic, Source, ast::Program, check, parse};
use neura_runtime::{ExecutionLimits, TensorData, call_tensor_function, run, run_with_limits};

fn checked(text: &str) -> (Source, Program) {
    let source = Source::new("predict.nr", text);
    let program = parse(&source).unwrap();
    let result = check(&source, &program);
    assert!(
        matches!(result.status, CheckStatus::Verified | CheckStatus::Guarded),
        "{:?}",
        result.diagnostics
    );
    (source, program)
}

fn call(text: &str, input: &TensorData) -> Result<TensorData, Diagnostic> {
    let (source, program) = checked(text);
    call_tensor_function(
        &source,
        &program,
        "predict",
        input,
        ExecutionLimits::default(),
    )
}

fn input(shape: &[usize], values: &[f32]) -> TensorData {
    TensorData {
        shape: shape.to_vec(),
        values: values.to_vec(),
    }
}

const IDENTITY: &str = "fn predict[B](x: Tensor[f32, B, 2]) -> Tensor[f32, B, 2]:\n    return x\n";

#[test]
fn calls_actual_neura_forward_with_dynamic_batch_and_owned_values() {
    let text = "fn forward[B](x: Tensor[f32, B, 2], w: Tensor[f32, 2, 2]) -> Tensor[f32, B, 2]:\n    return x @ w + tensor([1.0, -1.0])\nfn predict[B](x: Tensor[f32, B, 2]) -> Tensor[f32, B, 2]:\n    let w = tensor([[2.0, 0.0], [-1.0, 3.0]])\n    return forward(x, w)\nfn main() -> unit:\n    assert(false)\n";
    let original = input(&[3, 2], &[1.0, 2.0, -1.0, 0.5, 0.0, 0.0]);
    let snapshot = original.clone();
    let mut output = call(text, &original).unwrap();
    assert_eq!(output, input(&[3, 2], &[1.0, 5.0, -1.5, 0.5, 1.0, -1.0]));
    output.values[0] = 100.0;
    assert_eq!(original, snapshot);
    assert_eq!(
        call(text, &input(&[0, 2], &[])).unwrap(),
        input(&[0, 2], &[])
    );
}

#[test]
fn boundary_preserves_scalar_and_noncontiguous_row_major_output() {
    assert_eq!(
        call(
            "fn predict(x: Tensor[f32]) -> Tensor[f32]:\n    return x + 1.0\n",
            &input(&[], &[2.0])
        )
        .unwrap(),
        input(&[], &[3.0])
    );
    assert_eq!(
        call(
            "fn predict(x: Tensor[f32, 2, 3]) -> Tensor[f32, 3, 2]:\n    return transpose(x)\n",
            &input(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        )
        .unwrap(),
        input(&[3, 2], &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0])
    );
}

#[test]
fn malformed_tensor_data_is_rejected_before_copying_values() {
    for malformed in [input(&[2, 2], &[1.0, 2.0, 3.0]), input(&[], &[])] {
        assert_eq!(call(IDENTITY, &malformed).unwrap_err().code, "NR-SHAPE-113");
    }
    for shape in [vec![usize::MAX, 2], vec![0, usize::MAX, 2]] {
        assert_eq!(
            call(IDENTITY, &input(&shape, &[])).unwrap_err().code,
            "NR-RUNTIME-005"
        );
    }
    for shape in [vec![4_194_305], vec![0; 17]] {
        assert_eq!(
            call(IDENTITY, &input(&shape, &[])).unwrap_err().code,
            "NR-RUNTIME-003"
        );
    }
}

#[test]
fn rejects_nonfinite_boundary_values_without_changing_language_ieee_semantics() {
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let error = call(IDENTITY, &input(&[1, 2], &[1.0, value])).unwrap_err();
        assert_eq!(error.code, "NR-RUNTIME-016");
        assert_eq!(error.actual.as_ref().unwrap()["boundary"], "input");
        assert_eq!(error.actual.as_ref().unwrap()["index"], 1);
    }
    for value in [0.0, 1.0] {
        let source = "fn predict(x: Tensor[f32]) -> Tensor[f32]:\n    return x / 0.0\n";
        let error = call(source, &input(&[], &[value])).unwrap_err();
        assert_eq!(error.code, "NR-RUNTIME-016");
        assert_eq!(error.actual.as_ref().unwrap()["boundary"], "output");
    }
    let (source, program) = checked("fn main() -> unit:\n    print(item(tensor(1.0) / 0.0))\n");
    assert_eq!(run(&source, &program).unwrap(), "inf\n");
}

#[test]
fn applies_function_input_and_return_guards_and_requires_tensor_output() {
    let error = call(IDENTITY, &input(&[1, 3], &[1.0, 2.0, 3.0])).unwrap_err();
    assert_eq!(error.code, "NR-SHAPE-101");
    assert_eq!(error.primary_span.as_ref().unwrap().path, "predict.nr");

    let text = "fn predict[B](x: Tensor[f32, B, *]) -> Tensor[f32, B, 2]:\n    return x\n";
    let (source, program) = checked(text);
    let error = call_tensor_function(
        &source,
        &program,
        "predict",
        &input(&[1, 3], &[1.0, 2.0, 3.0]),
        ExecutionLimits::default(),
    )
    .unwrap_err();
    assert_eq!(error.code, "NR-SHAPE-101");
    assert_eq!(
        error.primary_span.as_ref().unwrap().byte_start,
        program.functions[0].return_type.span.start
    );
    assert_eq!(
        call(
            "fn predict[B](x: Tensor[f32, B, 2]) -> f32:\n    return 0.0\n",
            &input(&[1, 2], &[1.0, 2.0])
        )
        .unwrap_err()
        .code,
        "NR-RUNTIME-004"
    );
}

#[test]
fn both_boundary_copies_are_charged_and_no_import_or_function_is_silently_ignored() {
    let (source, program) = checked(IDENTITY);
    let limits = ExecutionLimits {
        max_total_elements: 3,
        ..ExecutionLimits::default()
    };
    let error = call_tensor_function(
        &source,
        &program,
        "predict",
        &input(&[1, 2], &[1.0, 2.0]),
        limits,
    )
    .unwrap_err();
    assert_eq!(error.code, "NR-RUNTIME-003");
    assert_eq!(error.actual.as_ref().unwrap()["previous_total_elements"], 2);
    assert_eq!(
        call_tensor_function(
            &source,
            &program,
            "predict",
            &input(&[1, 2], &[1.0, 2.0]),
            ExecutionLimits {
                max_total_elements: 4,
                ..limits
            },
        )
        .unwrap(),
        input(&[1, 2], &[1.0, 2.0])
    );
    assert_eq!(
        call_tensor_function(&source, &program, "missing", &input(&[], &[0.0]), limits)
            .unwrap_err()
            .code,
        "NR-RUNTIME-006"
    );
    let source = Source::new(
        "import.nr",
        format!("from missing import other\n{IDENTITY}"),
    );
    let program = parse(&source).unwrap();
    assert_eq!(
        call_tensor_function(&source, &program, "predict", &input(&[], &[0.0]), limits)
            .unwrap_err()
            .code,
        "NR-RUNTIME-015"
    );
    assert_eq!(
        run_with_limits(&source, &program, limits).unwrap_err().code,
        "NR-RUNTIME-015"
    );
}

#[test]
fn typed_calls_enforce_step_and_matmul_budgets() {
    let (source, program) = checked(
        "fn predict(x: Tensor[f32, 2, 2]) -> Tensor[f32, 2, 2]:\n    return x @ tensor([[1.0, 0.0], [0.0, 1.0]])\n",
    );
    let batch = input(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    for limits in [
        ExecutionLimits {
            max_steps: 0,
            ..ExecutionLimits::default()
        },
        ExecutionLimits {
            max_matmul_work: 7,
            ..ExecutionLimits::default()
        },
    ] {
        assert_eq!(
            call_tensor_function(&source, &program, "predict", &batch, limits)
                .unwrap_err()
                .code,
            "NR-RUNTIME-003"
        );
    }
    assert_eq!(
        call_tensor_function(
            &source,
            &program,
            "predict",
            &batch,
            ExecutionLimits {
                max_matmul_work: 8,
                ..ExecutionLimits::default()
            }
        )
        .unwrap(),
        batch
    );
}

#[test]
fn cumulative_elements_and_matmul_budgets_can_be_raised_independently() {
    let (source, program) = checked(
        "fn main() -> unit:\n    var x = zeros(2)\n    for step in range(8):\n        x = x + 1.0\n    print(item(sum(x)))\n",
    );
    // CPU: zeros(2) + eight (lifted scalar(1) + result(2)) + sum scalar(1).
    // The complete execution therefore requires 27 logical elements.
    let limits = ExecutionLimits {
        max_total_elements: 26,
        ..ExecutionLimits::default()
    };
    let error = run_with_limits(&source, &program, limits).unwrap_err();
    assert_eq!(error.code, "NR-RUNTIME-003");
    assert_eq!(error.expected.as_ref().unwrap()["max_total_elements"], 26);
    assert_eq!(
        error.actual.as_ref().unwrap()["previous_total_elements"],
        26
    );
    assert_eq!(
        error.actual.as_ref().unwrap()["requested_charge_elements"],
        1
    );
    let raised = ExecutionLimits {
        max_total_elements: 27,
        ..limits
    };
    assert_eq!(run_with_limits(&source, &program, raised).unwrap(), "16\n");
    assert_eq!(
        run(&source, &program).unwrap(),
        neura_runtime::run_with_limit(&source, &program, 1_000_000).unwrap()
    );

    let (source, program) = checked(
        "fn main() -> unit:\n    let w = tensor([[1.0, 0.0], [0.0, 1.0]])\n    let y = w @ w\n    let z = y @ w\n    print(item(sum(z)))\n",
    );
    let limits = ExecutionLimits {
        max_matmul_work: 15,
        ..ExecutionLimits::default()
    };
    let error = run_with_limits(&source, &program, limits).unwrap_err();
    assert_eq!(error.code, "NR-RUNTIME-003");
    assert_eq!(error.expected.as_ref().unwrap()["max_matmul_work"], 15);
    assert_eq!(
        run_with_limits(
            &source,
            &program,
            ExecutionLimits {
                max_matmul_work: 16,
                ..limits
            }
        )
        .unwrap(),
        "2\n"
    );
    assert!(
        run_with_limits(
            &source,
            &program,
            ExecutionLimits {
                max_steps: 0,
                ..ExecutionLimits::default()
            }
        )
        .unwrap_err()
        .message
        .contains("step budget")
    );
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
            "neura-predict-{}-{}-{nonce}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        Self {
            root: root.canonicalize().unwrap(),
            parent,
        }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        if self.root.parent() == Some(self.parent.as_path())
            && self
                .root
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("neura-predict-"))
        {
            let _ = fs::remove_dir_all(&self.root);
        }
    }
}

#[test]
fn prediction_loads_actual_weights_relative_to_source_in_fresh_calls() {
    let fixture = Fixture::new();
    let source = Source::new(
        fixture.root.join("train.nr").to_string_lossy(),
        "fn main() -> unit:\n    save_tensors(\"model.safetensors\", (tensor([[2.0], [-1.0]]), tensor([0.5])))\n",
    );
    let program = parse(&source).unwrap();
    assert_eq!(check(&source, &program).status, CheckStatus::Verified);
    run(&source, &program).unwrap();

    let source = Source::new(
        fixture.root.join("predict.nr").to_string_lossy(),
        "fn predict[B](x: Tensor[f32, B, 2]) -> Tensor[f32, B, 1]:\n    let (w, b) = load_tensors(\"model.safetensors\", (zeros(2, 1), zeros(1)))\n    return x @ w + b\n",
    );
    let program = parse(&source).unwrap();
    assert!(matches!(
        check(&source, &program).status,
        CheckStatus::Verified | CheckStatus::Guarded
    ));
    let batch = input(&[2, 2], &[1.0, 2.0, 3.0, 1.0]);
    for _ in 0..2 {
        let output = call_tensor_function(
            &source,
            &program,
            "predict",
            &batch,
            ExecutionLimits::default(),
        )
        .unwrap();
        assert_eq!(output, input(&[2, 1], &[0.5, 5.5]));
    }
}
