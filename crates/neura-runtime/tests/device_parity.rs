//! CPU validates this fixture on every build. CUDA parity is an explicit GPU-host gate,
//! not evidence that the backend has been exercised on machines without NVIDIA hardware.
use neura_core::{CheckStatus, Source, check, parse};
use neura_runtime::{DeviceSpec, RuntimeOptions, run_with_options};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT: AtomicU64 = AtomicU64::new(0);

const PROGRAM: &str = r#"
fn loss(p: (Tensor[f32, 5, 3], Tensor[f32, 3, 5]), ids: Tensor[i64, 2, 2], labels: Tensor[i64, 2, 2]) -> Tensor[f32]:
    let encoded = embedding(p[0], ids)
    let attended = causal_attention(encoded, encoded, encoded)
    let hidden = relu(layer_norm(encoded + attended))
    return cross_entropy(hidden @ p[1], labels, -1)

fn main() -> unit:
    let ids = tensor_i64([[0, 1], [1, 2]])
    let labels = tensor_i64([[1, 2], [2, -1]])
    let p = (randn(11, 5, 3) * 0.2, randn(12, 3, 5) * 0.2)
    let (value, gradients) = value_and_grad(loss, p, ids, labels)
    assert_finite(gradients)
    let optimizer = adamw_init(p)
    let (next, next_optimizer) = adamw(p, clip_grad_norm(gradients, 1.0), optimizer, 0.01, 0.9, 0.999, 0.00000001, 0.01)
    save_checkpoint("state.json", (next, next_optimizer, ids))
    let restored = load_checkpoint("state.json", (p, optimizer, ids))
    save_tensors("weights.safetensors", next)
    let weights = load_tensors("weights.safetensors", p)
    assert_finite(restored)
    print(value)
    print(gradients)
    print(next)
    print(restored)
    print(loss(weights, ids, labels))
    print(loss(restored[0], ids, labels))
    print(restored[2])
"#;

const RELOAD: &str = r#"
fn main() -> unit:
    let p = (zeros(5, 3), zeros(3, 5))
    let ids = tensor_i64([[0, 1], [1, 2]])
    let labels = tensor_i64([[1, 2], [2, -1]])
    let restored = load_checkpoint("state.json", (p, adamw_init(p), ids))
    let weights = load_tensors("weights.safetensors", p)
    let (value, gradients) = value_and_grad(loss, restored[0], restored[2], labels)
    let (next, optimizer) = adamw(restored[0], clip_grad_norm(gradients, 1.0), restored[1], 0.01, 0.9, 0.999, 0.00000001, 0.01)
    assert_finite(next)
    print(value)
    print(next)
    print(optimizer)
    print(loss(weights, ids, labels))
"#;

struct Files {
    root: PathBuf,
    temporary: PathBuf,
}

impl Files {
    fn new() -> Self {
        let temporary = std::env::temp_dir().canonicalize().unwrap();
        let root = temporary.join(format!(
            "neura-device-parity-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        Self { root, temporary }
    }

    fn run(&self, device: DeviceSpec) -> String {
        self.run_source(PROGRAM, device)
    }

    fn reload(&self, device: DeviceSpec) -> String {
        let loss = PROGRAM.split("fn main()").next().unwrap();
        self.run_source(&format!("{loss}{RELOAD}"), device)
    }

    fn run_source(&self, text: &str, device: DeviceSpec) -> String {
        let source = Source::new(self.root.join("main.nr").to_string_lossy(), text);
        let program = parse(&source).unwrap();
        let checked = check(&source, &program);
        assert!(
            matches!(checked.status, CheckStatus::Verified | CheckStatus::Guarded),
            "{:?}",
            checked.diagnostics
        );
        run_with_options(
            &source,
            &program,
            RuntimeOptions {
                device,
                ..RuntimeOptions::default()
            },
            None,
        )
        .unwrap()
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        if self.root.parent() == Some(self.temporary.as_path())
            && self
                .root
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("neura-device-parity-"))
        {
            let _ = fs::remove_dir_all(&self.root);
        }
    }
}

fn numbers(output: &str) -> Vec<f64> {
    output
        .split(|character: char| !(character.is_ascii_alphanumeric() || ".-+".contains(character)))
        .filter_map(|value| value.parse().ok())
        .collect()
}

#[test]
fn training_and_checkpoint_parity_fixture_runs_on_cpu() {
    let files = Files::new();
    let output = files.run(DeviceSpec::Cpu);
    assert!(numbers(&output).iter().all(|value| value.is_finite()));
    assert_eq!(output.lines().count(), 7);
    let lines = output.lines().collect::<Vec<_>>();
    assert_eq!(
        lines[4], lines[5],
        "weight and checkpoint reload must preserve the same loss"
    );
    assert!(
        numbers(&files.reload(DeviceSpec::Cpu))
            .iter()
            .all(|value| value.is_finite())
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA GPU, CUDA toolkit and driver; run explicitly with --ignored"]
fn cuda_training_gradients_and_checkpoint_match_cpu() {
    let ordinal = std::env::var("NEURA_CUDA_DEVICE")
        .unwrap_or_else(|_| "0".to_owned())
        .parse::<usize>()
        .expect("NEURA_CUDA_DEVICE must be a nonnegative device ordinal");
    let files = Files::new();
    let cpu = numbers(&files.run(DeviceSpec::Cpu));
    let cpu_checkpoint = numbers(&files.reload(DeviceSpec::Cpu));
    let cpu_to_gpu = numbers(&files.reload(DeviceSpec::Cuda(ordinal)));
    let gpu = numbers(&files.run(DeviceSpec::Cuda(ordinal)));
    let gpu_checkpoint = numbers(&files.reload(DeviceSpec::Cuda(ordinal)));
    let gpu_to_cpu = numbers(&files.reload(DeviceSpec::Cpu));
    for (expected, actual) in [
        (cpu, gpu),
        (cpu_checkpoint, cpu_to_gpu),
        (gpu_checkpoint, gpu_to_cpu),
    ] {
        assert_eq!(expected.len(), actual.len());
        for (index, (expected, actual)) in expected.iter().zip(&actual).enumerate() {
            assert!(actual.is_finite());
            assert!(
                (expected - actual).abs() <= 2e-5 + expected.abs() * 2e-4,
                "field {index}: reference={expected}, transferred={actual}"
            );
        }
    }
}
