//! Opt-in real-device tests: `cargo test -p neura-runtime --features cuda
//! --test cuda_parity -- --ignored`. Unavailable CUDA is a failure, never a skip.

use neura_core::{CheckStatus, Source, check, parse};
use neura_runtime::{DeviceRequest, ExecutionLimits, ExecutionSession};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

#[cfg(feature = "cuda")]
fn gpu() -> ExecutionSession {
    let ordinal = std::env::var("NEURA_TEST_CUDA_ORDINAL")
        .map(|value| {
            value
                .parse::<usize>()
                .expect("NEURA_TEST_CUDA_ORDINAL must be an integer")
        })
        .unwrap_or(0);
    let session = ExecutionSession::new(DeviceRequest::Cuda { ordinal })
        .expect("these explicitly requested tests require a working CUDA device");
    assert_eq!(session.info().selected, "cuda");
    assert_eq!(session.info().ordinal, Some(ordinal));
    assert!(session.info().fallback_reason.is_none());
    session
}

fn run(session: &ExecutionSession, source: &Source) -> Result<String, neura_core::Diagnostic> {
    let program = parse(source).unwrap();
    let checked = check(source, &program);
    assert!(
        matches!(checked.status, CheckStatus::Verified | CheckStatus::Guarded),
        "{:?}",
        checked.diagnostics
    );
    session.run(source, &program, ExecutionLimits::default())
}

static NEXT: AtomicU64 = AtomicU64::new(0);
struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "neura-cuda-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path.canonicalize().unwrap())
    }
    fn source(&self, text: impl Into<String>) -> Source {
        Source::new(self.0.join("main.nr").to_string_lossy(), text)
    }
    fn state(&self, filename: &str) -> Vec<f32> {
        fn collect(value: &serde_json::Value, output: &mut Vec<f32>) {
            match value["kind"].as_str().unwrap() {
                "tensor" => {
                    for bits in value["bits"]
                        .as_str()
                        .unwrap()
                        .as_bytes()
                        .as_chunks::<8>()
                        .0
                    {
                        output.push(f32::from_bits(
                            u32::from_str_radix(std::str::from_utf8(bits).unwrap(), 16).unwrap(),
                        ));
                    }
                }
                "tuple" => {
                    for item in value["items"].as_array().unwrap() {
                        collect(item, output);
                    }
                }
                "i64" => assert!(value["value"].as_i64().unwrap() >= 0),
                _ => panic!("unexpected state value"),
            }
        }
        let json: serde_json::Value =
            serde_json::from_slice(&fs::read(self.0.join(filename)).unwrap()).unwrap();
        let mut result = Vec::new();
        collect(&json["payload"], &mut result);
        result
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const TRAINING: &str = "fn loss(p: (Tensor[f32, 2, 3], Tensor[f32, 3]), x: Tensor[f32, 4, 2], y: Tensor[f32, 4, 3]) -> Tensor[f32]:\n    return cross_entropy(tanh(x @ p[0] + p[1]), y)\n";
fn training_body(steps: usize, initial: &str, output: &str) -> String {
    format!(
        "{TRAINING}fn main() -> unit:\n    {initial}\n    let x = tensor([[1.0, -1.0], [0.5, 1.0], [-1.0, 0.5], [0.0, 1.0]])\n    let y = tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.25, 0.25, 0.5]])\n    for step in range({steps}):\n        let (value, gradient) = value_and_grad(loss, p, x, y)\n        let (next_p, next_state) = adamw(p, gradient, state, 0.03)\n        p = next_p\n        state = next_state\n    save_state(\"{output}\", (p, state))\n    save_tensors(\"weights.safetensors\", p)\n"
    )
}
const INITIAL: &str = "var p = (randn(7, 2, 3) * 0.1, zeros(3))\n    var state = adamw_init(p)";

#[test]
fn parity_fixtures_check_and_execute_on_cpu() {
    let cpu = ExecutionSession::new(DeviceRequest::Cpu).unwrap();
    let files = Fixture::new();
    run(&cpu, &files.source(training_body(1, INITIAL, "cpu.nstate"))).unwrap();
    assert_eq!(files.state("cpu.nstate").len(), 27);
    run(&cpu, &relu_source()).unwrap();
}

fn cached_attention_layout_source() -> Source {
    Source::new(
        "cached_attention_layout.nr",
        r#"fn cached_heads(past: Tensor[f32, 2, 4], next: Tensor[f32, 1, 4]) -> Tensor[f32, 1, 2, 3, 2]:
    let cached = transpose(reshape(past, 1, 2, 2, 2), 1, 2)
    let appended = transpose(reshape(next, 1, 1, 2, 2), 1, 2)
    return concat(cached, appended, 2)
fn weighted_scores(p: (Tensor[f32, 2, 4], Tensor[f32, 1, 4], Tensor[f32, 1, 4])) -> Tensor[f32]:
    let query = transpose(reshape(p[2], 1, 1, 2, 2), 1, 2)
    let keys = cached_heads(p[0], p[1])
    let scores = query @ transpose(keys, 2, 3)
    return sum(scores * tensor([[[[1.0, 2.0, 3.0]], [[4.0, 5.0, 6.0]]]]))
fn weighted_values(p: (Tensor[f32, 2, 4], Tensor[f32, 1, 4], Tensor[f32, 1, 3])) -> Tensor[f32]:
    let probabilities = reshape(p[2], 1, 1, 1, 3)
    let attended = probabilities @ cached_heads(p[0], p[1])
    return sum(attended * tensor([[[[1.0, 2.0]], [[3.0, 4.0]]]]))
fn main() -> unit:
    let past = tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
    let next = tensor([[9.0, 10.0, 11.0, 12.0]])
    let query = tensor([[1.0, 2.0, 3.0, 4.0]])
    let cached = transpose(reshape(past, 1, 2, 2, 2), 1, 2)
    let appended = transpose(reshape(next, 1, 1, 2, 2), 1, 2)
    let keys = concat(cached, appended, 2)
    let q = transpose(reshape(query, 1, 1, 2, 2), 1, 2)
    let scores = q @ transpose(keys, 2, 3)
    assert(item(mse(scores, tensor([[[[5.0, 17.0, 29.0]], [[25.0, 53.0, 81.0]]]]))) == 0.0)
    let probabilities = tensor([[[[0.25, 0.25, 0.5]], [[0.25, 0.25, 0.5]]]])
    let attended = probabilities @ keys
    assert(item(mse(attended, tensor([[[[6.0, 7.0]], [[8.0, 9.0]]]]))) == 0.0)
    let (score_value, score_gradient) = value_and_grad(weighted_scores, (past, next, query))
    assert(item(score_value) == 977.0)
    assert(item(mse(score_gradient[0], tensor([[1.0, 2.0, 12.0, 16.0], [2.0, 4.0, 15.0, 20.0]]))) == 0.0)
    assert(item(mse(score_gradient[1], tensor([[3.0, 6.0, 18.0, 24.0]]))) == 0.0)
    assert(item(mse(score_gradient[2], tensor([[38.0, 44.0, 113.0, 128.0]]))) == 0.0)
    let (value, gradient) = value_and_grad(weighted_values, (past, next, tensor([[0.25, 0.25, 0.5]])))
    assert(item(value) == 80.0)
    assert(item(mse(gradient[0], tensor([[0.25, 0.5, 0.75, 1.0], [0.25, 0.5, 0.75, 1.0]]))) == 0.0)
    assert(item(mse(gradient[1], tensor([[0.5, 1.0, 1.5, 2.0]]))) == 0.0)
    assert(item(mse(gradient[2], tensor([[30.0, 70.0, 110.0]]))) == 0.0)
"#,
    )
}

#[test]
fn cached_attention_layouts_and_weighted_gradients_execute_on_cpu() {
    let cpu = ExecutionSession::new(DeviceRequest::Cpu).unwrap();
    run(&cpu, &cached_attention_layout_source()).unwrap();
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires explicitly requested working CUDA hardware"]
fn cuda_cached_attention_layouts_and_weighted_gradients_match_independent_values() {
    // QK uses dL/dQ = W K and dL/dK = W^T Q. V uses dL/dV = P^T W;
    // its shared probabilities must reduce dL/dP = W V^T over both heads.
    // Integer and binary-fraction inputs make every expected value exact f32.
    run(&gpu(), &cached_attention_layout_source()).unwrap();
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires explicitly requested working CUDA hardware"]
fn cuda_rank_two_layout_copies_are_reserved_before_matmul() {
    let gpu = gpu();
    for (left, right, views, expected) in [
        (
            "transpose(tensor([[1.0, 2.0], [3.0, 4.0]]))",
            "tensor([[5.0, 6.0], [7.0, 8.0]])",
            1u64,
            "Tensor(shape=[2, 2], values=[26.0, 30.0, 38.0, 44.0])\n",
        ),
        (
            "tensor([[1.0, 2.0], [3.0, 4.0]])",
            "transpose(tensor([[5.0, 6.0], [7.0, 8.0]]))",
            1,
            "Tensor(shape=[2, 2], values=[17.0, 23.0, 39.0, 53.0])\n",
        ),
        (
            "transpose(tensor([[1.0, 2.0], [3.0, 4.0]]))",
            "transpose(tensor([[5.0, 6.0], [7.0, 8.0]]))",
            2,
            "Tensor(shape=[2, 2], values=[23.0, 31.0, 34.0, 46.0])\n",
        ),
    ] {
        let body = format!(
            "fn main() -> unit:\n    let left = {left}\n    let right = {right}\n    let product = left @ right\n"
        );
        let source = Source::new("layout_budget.nr", format!("{body}    print(\"done\")\n"));
        let program = parse(&source).unwrap();
        assert!(matches!(
            check(&source, &program).status,
            CheckStatus::Verified | CheckStatus::Guarded
        ));
        // Both literals reserve four host and four uploaded elements: 16.
        // Every transpose view reserves four more, then the output reserves 4.
        // CUDA additionally materializes each strided operand: 4 per view.
        let output_budget = 20 + 4 * views;
        let required = output_budget + 4 * views;
        for budget in [output_budget, required - 1] {
            let error = gpu
                .run(
                    &source,
                    &program,
                    ExecutionLimits {
                        max_total_elements: budget,
                        ..ExecutionLimits::default()
                    },
                )
                .unwrap_err();
            assert_eq!(error.code, "NR-RUNTIME-003", "{left} @ {right}");
            assert_eq!(error.primary_span.as_ref().unwrap().line_start, 4);
            let actual = error.actual.as_ref().unwrap();
            let previous = output_budget + (budget - output_budget) / 4 * 4;
            assert_eq!(actual["previous_total_elements"], previous);
            assert_eq!(actual["requested_charge_elements"], 4);
        }
        assert_eq!(
            gpu.run(
                &source,
                &program,
                ExecutionLimits {
                    max_total_elements: required,
                    ..ExecutionLimits::default()
                },
            )
            .unwrap(),
            "done\n"
        );
        let source = Source::new("layout_values.nr", format!("{body}    print(product)\n"));
        let program = parse(&source).unwrap();
        // Printing four CUDA values reserves three four-element host copies.
        assert_eq!(
            gpu.run(
                &source,
                &program,
                ExecutionLimits {
                    max_total_elements: required + 12,
                    ..ExecutionLimits::default()
                },
            )
            .unwrap(),
            expected
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires explicitly requested working CUDA hardware"]
fn cuda_training_matches_cpu_and_resumes_exactly_on_same_device() {
    let gpu = gpu();
    let cpu = ExecutionSession::new(DeviceRequest::Cpu).unwrap();
    let identity = Source::new(
        "identity.nr",
        "fn predict(x: Tensor[f32, 2]) -> Tensor[f32, 2]:\n    return x\n",
    );
    let program = parse(&identity).unwrap();
    let input = neura_runtime::TensorData {
        shape: vec![2],
        values: vec![1.0, -2.0],
    };
    // Two input copies and three exact-sized export copies of two elements.
    for budget in [3, 9] {
        let limits = ExecutionLimits {
            max_total_elements: budget,
            ..ExecutionLimits::default()
        };
        assert_eq!(
            gpu.call_tensor_function(&identity, &program, "predict", &input, limits)
                .unwrap_err()
                .code,
            "NR-RUNTIME-003"
        );
    }
    let output = gpu
        .call_tensor_function(
            &identity,
            &program,
            "predict",
            &input,
            ExecutionLimits {
                max_total_elements: 10,
                ..ExecutionLimits::default()
            },
        )
        .unwrap();
    assert_eq!(output, input);
    let gpu_files = Fixture::new();
    let cpu_files = Fixture::new();
    fs::write(gpu_files.0.join("budget.csv"), "x,y\n1,2\n").unwrap();
    for (body, required) in [
        ("    let p = randn(42, 2)\n", 4),
        ("    let p = tensor([1.0, 2.0])\n", 4),
        (
            "    let data = csv_batches(\"budget.csv\", \"x\", \"y\", 1)\n    for batch in data:\n        let (x, y) = batch\n",
            4,
        ),
        (
            "    let p = transpose(tensor([[1.0, 2.0], [3.0, 4.0]]))\n    save_tensors(\"strided.safetensors\", p)\n",
            24,
        ),
    ] {
        let source = gpu_files.source(format!("fn main() -> unit:\n{body}"));
        let program = parse(&source).unwrap();
        assert!(matches!(
            check(&source, &program).status,
            CheckStatus::Verified | CheckStatus::Guarded
        ));
        let limits = ExecutionLimits {
            max_total_elements: required - 1,
            ..ExecutionLimits::default()
        };
        assert_eq!(
            gpu.run(&source, &program, limits).unwrap_err().code,
            "NR-RUNTIME-003"
        );
        gpu.run(
            &source,
            &program,
            ExecutionLimits {
                max_total_elements: required,
                ..limits
            },
        )
        .unwrap();
    }
    run(
        &gpu,
        &gpu_files.source(training_body(5, INITIAL, "continuous.nstate")),
    )
    .unwrap();
    run(
        &cpu,
        &cpu_files.source(training_body(5, INITIAL, "continuous.nstate")),
    )
    .unwrap();
    let expected = cpu_files.state("continuous.nstate");
    let actual = gpu_files.state("continuous.nstate");
    assert_eq!(actual.len(), 27); // 9 parameters plus both 9-element moments.
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 2e-5 * expected.abs().max(1.0),
            "element {index}: {actual} != {expected}"
        );
    }
    run(
        &gpu,
        &gpu_files.source(training_body(2, INITIAL, "interrupted.nstate")),
    )
    .unwrap();
    let resume = "let prototype = (zeros(2, 3), zeros(3))\n    let (loaded_p, loaded_state) = load_state(\"interrupted.nstate\", (prototype, adamw_init(prototype)))\n    var p = loaded_p\n    var state = loaded_state";
    run(
        &gpu,
        &gpu_files.source(training_body(3, resume, "resumed.nstate")),
    )
    .unwrap();
    assert_eq!(
        fs::read(gpu_files.0.join("continuous.nstate")).unwrap(),
        fs::read(gpu_files.0.join("resumed.nstate")).unwrap()
    );
    // A newly created interpreter loads the host weight codec onto CUDA before
    // actual Neura arithmetic; the public typed boundary is still owned CPU data.
    let source = gpu_files.source("fn predict[B](x: Tensor[f32, B, 2]) -> Tensor[f32, B, 3]:\n    let p = load_tensors(\"weights.safetensors\", (zeros(2, 3), zeros(3)))\n    return tanh(x @ p[0] + p[1])\n");
    let program = parse(&source).unwrap();
    assert!(matches!(
        check(&source, &program).status,
        CheckStatus::Verified | CheckStatus::Guarded
    ));
    let input = neura_runtime::TensorData {
        shape: vec![2, 2],
        values: vec![1.0, -1.0, 0.5, 1.0],
    };
    let actual = gpu
        .call_tensor_function(
            &source,
            &program,
            "predict",
            &input,
            ExecutionLimits::default(),
        )
        .unwrap();
    let expected = cpu
        .call_tensor_function(
            &source,
            &program,
            "predict",
            &input,
            ExecutionLimits::default(),
        )
        .unwrap();
    assert_eq!(actual.shape, vec![2, 3]);
    for (a, b) in actual.values.iter().zip(expected.values) {
        assert!((a - b).abs() < 2e-5);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires explicitly requested working CUDA hardware"]
fn cuda_loss_validation_and_gradient_overflow_keep_source_diagnostics() {
    let gpu = gpu();
    for (expression, expected) in [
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
    ] {
        let source = Source::new(
            "invalid.nr",
            format!("fn main() -> unit:\n    let value = {expression}\n"),
        );
        let error = run(&gpu, &source).unwrap_err();
        assert_eq!(error.code, expected);
        assert!(error.primary_span.is_some());
    }
    for (expression, expected) in [
        (
            "adamw(tensor([1.0]), tensor([1.0]), (zeros(1), tensor([-1.0]), 0), 0.1)",
            "NR-OPTIM-102",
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
        let source = Source::new(
            "optimizer.nr",
            format!("fn main() -> unit:\n    let result = {expression}\n"),
        );
        let error = run(&gpu, &source).unwrap_err();
        assert_eq!(error.code, expected);
        assert!(error.primary_span.is_some());
    }
    let source = Source::new(
        "overflow.nr",
        "fn loss(p: (Tensor[f32, 1, 2], Tensor[f32, 1, 2])) -> Tensor[f32]:\n    return cross_entropy(p[0], p[1])\nfn main() -> unit:\n    let result = value_and_grad(loss, (tensor([[3.4028235e38, -3.4028235e38]]), tensor([[1.0, 0.0]])))\n",
    );
    let error = run(&gpu, &source).unwrap_err();
    assert_eq!(error.code, "NR-LOSS-105");
    assert_eq!(error.actual.as_ref().unwrap()["parameter_index"], 1);
}

fn relu_source() -> Source {
    Source::new(
        "relu.nr",
        r#"fn loss(p: Tensor[f32, 2, 3]) -> Tensor[f32]:
    return sum(relu(transpose(p)))
fn scalar_loss(p: Tensor[f32]) -> Tensor[f32]:
    return relu(p)
fn main() -> unit:
    let p = tensor([[-1.0, 2.0, 0.0], [-2.0, 3.0, 4.0]])
    let (value, g) = value_and_grad(loss, p)
    assert(item(mse(g, tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 1.0]]))) == 0.0)
    assert(item(mse(sgd(p, g, 0.1), p - g * 0.1)) < 0.00000001)
    let (bad, bad_g) = value_and_grad(scalar_loss, tensor(0.0) / 0.0)
    assert(item(bad) != item(bad))
    assert(item(bad_g) != item(bad_g))
    let (negative_inf, negative_g) = value_and_grad(scalar_loss, tensor(-1.0) / 0.0)
    assert(item(negative_inf) == 0.0)
    assert(item(negative_g) == 0.0)
    let (positive_inf, positive_g) = value_and_grad(scalar_loss, tensor(1.0) / 0.0)
    assert(item(positive_inf) > 3.4028234e38)
    assert(item(positive_g) == 1.0)
    assert(item(sum(relu(zeros(0, 3)))) == 0.0)
    let empty = zeros(0, 2)
    let (next, state) = adamw(empty, empty, adamw_init(empty), 0.03)
    assert(item(sum(next)) == 0.0)
    assert(state[2] == 1)
"#,
    )
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires explicitly requested working CUDA hardware"]
fn cuda_relu_noncontiguous_zero_nan_and_sgd_have_cpu_conventions() {
    run(&gpu(), &relu_source()).unwrap();
}
