//! Portable reference acceptance. No test enumerates or creates a GPU adapter.
use neura_core::{Source, parse};
use neura_runtime::{
    DeviceRequest, ExecutionOptions, ExecutionSession, IntTensorData, PreparedProgram,
    ResidentInput as Input, ResidentValue, TensorData,
};
fn setup(text: &str) -> (ExecutionSession, PreparedProgram) {
    let session = ExecutionSession::new(DeviceRequest::PortableCpu).unwrap();
    let source = Source::new("portable-test.nr", text);
    let program = session.prepare(&source, &parse(&source).unwrap()).unwrap();
    (session, program)
}
fn call(
    s: &ExecutionSession,
    p: &PreparedProgram,
    name: &str,
    args: &[Input<'_>],
) -> ResidentValue {
    s.call_prepared(p, name, args, ExecutionOptions::default(), None)
        .unwrap()
}
fn floats(s: &ExecutionSession, v: &ResidentValue) -> Vec<f32> {
    s.export_f32(v, ExecutionOptions::default()).unwrap().values
}
const TRAIN: &str = r#"type P = (("weight", Tensor[f32, 2]),)
type S = (P, (P, P, i64))
fn loss(p: P, y: Tensor[f32, 2]) -> Tensor[f32]:
    return mse(p.weight, y)
fn init() -> S:
    let p = (("weight", tensor([2.0, -1.0])),)
    return (p, adamw_init(p))
fn update(s: S, y: Tensor[f32, 2]) -> S:
    let (value, g) = value_and_grad(loss, s[0], y)
    return adamw(s[0], g, s[1], 0.1, 0.0, 0.0, 0.1, 0.2)
fn full(y: Tensor[f32, 2]) -> S:
    var s: S = init()
    for n in range(3):
        s = update(s, y)
    return s
fn store(path: str, s: S) -> unit:
    save_checkpoint(path, s)
fn restore(path: str) -> S:
    return load_checkpoint(path, init())
"#;
fn weights(state: &ResidentValue) -> ResidentValue {
    state.get(0).unwrap().get(0).unwrap().get(1).unwrap()
}
#[test]
fn adamw_matches_independent_first_step_and_preserves_input() {
    let (s, p) = setup(TRAIN);
    let initial = call(&s, &p, "init", &[]);
    let target = TensorData {
        shape: vec![2],
        values: vec![0.0, 0.0],
    };
    let next = call(
        &s,
        &p,
        "update",
        &[Input::Value(&initial), Input::F32Tensor(&target)],
    );
    for (actual, expected) in floats(&s, &weights(&next))
        .iter()
        .zip([1.864_762, -0.889_090_9])
    {
        assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
    }
    assert_eq!(floats(&s, &weights(&initial)), vec![2.0, -1.0]);
    assert_eq!(next.get(1).unwrap().get(2).unwrap().as_i64(), Some(1));
    let mut current = initial.clone();
    for _ in 0..3 {
        current = call(
            &s,
            &p,
            "update",
            &[Input::Value(&current), Input::F32Tensor(&target)],
        );
    }
    let full = call(&s, &p, "full", &[Input::F32Tensor(&target)]);
    assert_eq!(floats(&s, &weights(&current)), floats(&s, &weights(&full)));
}
#[test]
fn metadata_is_transfer_free_and_integer_ids_remain_exact() {
    let (s, p) = setup(
        "fn retain(x: Tensor[i64, 3]) -> (Tensor[i64, 3], i64):\n    return (x, count_valid(x, -1))\n",
    );
    let input = IntTensorData {
        shape: vec![3],
        values: vec![-1, i64::MAX, i64::MIN],
    };
    let value = call(&s, &p, "retain", &[Input::I64Tensor(&input)]);
    let before = s.portable_stats().unwrap();
    assert_eq!(value.len(), Some(2));
    assert_eq!(value.get(1).unwrap().as_i64(), Some(2));
    let tensor = value.get(0).unwrap();
    assert_eq!(tensor.tensor_shape(), Some(&[3][..]));
    assert_eq!(tensor.tensor_dtype(), Some("i64"));
    let _ = format!("{value:?}");
    assert_eq!(
        s.portable_stats().unwrap().host_download_bytes,
        before.host_download_bytes
    );
    assert_eq!(
        s.export_i64(&tensor, ExecutionOptions::default()).unwrap(),
        input
    );
}
#[test]
fn session_and_shape_contracts_do_not_fall_back() {
    let (s, p) = setup(
        "fn identity[N](x: Tensor[f32, N], y: Tensor[f32, N]) -> Tensor[f32, N]:\n    return x + y\n",
    );
    let x = TensorData {
        shape: vec![2],
        values: vec![1.0; 2],
    };
    let y = TensorData {
        shape: vec![1],
        values: vec![2.0],
    };
    assert!(
        s.call_prepared(
            &p,
            "identity",
            &[Input::F32Tensor(&x), Input::F32Tensor(&y)],
            ExecutionOptions::default(),
            None
        )
        .is_err()
    );
    let other = ExecutionSession::new(DeviceRequest::PortableCpu).unwrap();
    assert!(
        other
            .call_prepared(&p, "identity", &[], ExecutionOptions::default(), None)
            .is_err()
    );
    let info = s.capabilities();
    assert_eq!(info.numerical_contract, "neura.portable-f32.v1");
    assert!(!info.full_gpu_execution);
    assert!(!info.error_fallback);
    assert_eq!(info.tensor_storage, "cpu");
    assert!(s.require_bf16_matmul().is_err());
}
#[test]
fn unsupported_effect_is_rejected_before_any_execution() {
    let session = ExecutionSession::new(DeviceRequest::PortableCpu).unwrap();
    let source = Source::new(
        "effects.nr",
        "fn main() -> unit:\n    print(\"must not execute\")\n    save_tensors(\"unwritten.safetensors\", tensor([1.0]))\n",
    );
    let program = parse(&source).unwrap();
    let mut events = Vec::new();
    assert!(
        session
            .run_with_options(
                &source,
                &program,
                ExecutionOptions::default(),
                Some(&mut |e| {
                    events.push(e.clone());
                    Ok(())
                })
            )
            .is_err()
    );
    assert!(events.is_empty());
}
#[test]
fn failed_budget_releases_new_allocations_and_retains_old_state() {
    let (s, p) = setup(TRAIN);
    let value = call(&s, &p, "init", &[]);
    let live = s.portable_stats().unwrap().live_bytes;
    let target = TensorData {
        shape: vec![2],
        values: vec![0.0; 2],
    };
    let options = ExecutionOptions {
        max_live_tensor_bytes: Some(live + 8),
        ..ExecutionOptions::default()
    };
    assert!(
        s.call_prepared(
            &p,
            "update",
            &[Input::Value(&value), Input::F32Tensor(&target)],
            options,
            None
        )
        .is_err()
    );
    assert_eq!(s.portable_stats().unwrap().live_bytes, live);
    assert_eq!(floats(&s, &weights(&value)), vec![2.0, -1.0]);
}
#[test]
fn accumulation_reorders_named_parameters_and_weights_counts() {
    let text = r#"fn result() -> (Tensor[f32, 1], Tensor[f32, 1]):
    let p = (("left", tensor([0.0])), ("right", tensor([0.0])))
    let a = grad_accum_add(grad_accum_init(p), (("right", tensor([8.0])), ("left", tensor([2.0]))), 3)
    let b = grad_accum_add(a, (("left", tensor([6.0])), ("right", tensor([4.0]))), 1)
    let mean = grad_accum_mean(b)
    return (mean.left, mean.right)
"#;
    let (s, p) = setup(text);
    let value = call(&s, &p, "result", &[]);
    assert_eq!(floats(&s, &value.get(0).unwrap()), vec![3.0]);
    assert_eq!(floats(&s, &value.get(1).unwrap()), vec![7.0]);
}
#[test]
fn portable_checkpoint_roundtrip_is_candle_v2_compatible() {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target")
        .join(format!("portable-checkpoint-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let file = directory.join("state.nckpt");
    let path = file.to_str().unwrap();
    let (s, p) = setup(TRAIN);
    let initial = call(&s, &p, "init", &[]);
    call(&s, &p, "store", &[Input::Str(path), Input::Value(&initial)]);
    let restored = call(&s, &p, "restore", &[Input::Str(path)]);
    assert_eq!(floats(&s, &weights(&restored)), vec![2.0, -1.0]);
    let cpu = ExecutionSession::new(DeviceRequest::Cpu).unwrap();
    let source = Source::new("portable-test.nr", TRAIN);
    let cp = cpu.prepare(&source, &parse(&source).unwrap()).unwrap();
    let from_portable = call(&cpu, &cp, "restore", &[Input::Str(path)]);
    assert_eq!(floats(&cpu, &weights(&from_portable)), vec![2.0, -1.0]);
    call(
        &cpu,
        &cp,
        "store",
        &[Input::Str(path), Input::Value(&from_portable)],
    );
    let from_cpu = call(&s, &p, "restore", &[Input::Str(path)]);
    assert_eq!(floats(&s, &weights(&from_cpu)), vec![2.0, -1.0]);
}

#[test]
fn unused_parameters_have_zero_gradients_for_constant_losses() {
    let (s, p) = setup(
        "fn constant(x: Tensor[f32, 2]) -> Tensor[f32]:\n    return tensor(7.0)\nfn run() -> (Tensor[f32], Tensor[f32, 2]):\n    return value_and_grad(constant, tensor([2.0, 3.0]))\n",
    );
    let result = call(&s, &p, "run", &[]);
    assert_eq!(floats(&s, &result.get(0).unwrap()), vec![7.0]);
    assert_eq!(floats(&s, &result.get(1).unwrap()), vec![0.0, 0.0]);
}

#[test]
fn wrong_export_dtype_does_not_download_payload() {
    let (s, p) = setup("fn make() -> Tensor[i64, 3]:\n    return tensor_i64([1, 2, 3])\n");
    let value = call(&s, &p, "make", &[]);
    let before = s.portable_stats().unwrap().host_download_bytes;
    assert!(s.export_f32(&value, ExecutionOptions::default()).is_err());
    assert_eq!(s.portable_stats().unwrap().host_download_bytes, before);
}
#[test]
fn combined_inputs_are_bounded_before_any_upload() {
    let (s, p) = setup(
        "fn combine(x: Tensor[f32, 3], y: Tensor[f32, 3]) -> Tensor[f32, 3]:\n    return x + y\n",
    );
    let x = TensorData {
        shape: vec![3],
        values: vec![1.0; 3],
    };
    let options = ExecutionOptions {
        limits: neura_runtime::ExecutionLimits {
            max_total_elements: 5,
            ..Default::default()
        },
        ..Default::default()
    };
    assert!(
        s.call_prepared(
            &p,
            "combine",
            &[Input::F32Tensor(&x), Input::F32Tensor(&x)],
            options,
            None
        )
        .is_err()
    );
    assert_eq!(s.portable_stats().unwrap().host_upload_bytes, 0);
    assert_eq!(s.portable_stats().unwrap().live_bytes, 0);
}
#[test]
fn combined_resident_strings_share_one_boundary_budget() {
    let (s, p) = setup(
        "fn retain(x: str) -> str:\n    return x\nfn combine(x: str, y: str) -> unit:\n    return\n",
    );
    let text = "a".repeat(600_000);
    let a = call(&s, &p, "retain", &[Input::Str(&text)]);
    let b = call(&s, &p, "retain", &[Input::Str(&text)]);
    let result = s.call_prepared(
        &p,
        "combine",
        &[Input::Value(&a), Input::Value(&b)],
        ExecutionOptions::default(),
        None,
    );
    assert!(result.unwrap_err().message.contains("string budget"));
}
#[test]
fn literal_state_contract_is_checked_after_direct_streaming_load() {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target")
        .join(format!("portable-validator-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let file = directory.join("state.nckpt");
    let path = file.to_str().unwrap();
    let (s, p) = setup(
        "fn store(path: str) -> unit:\n    save_checkpoint(path, (\"wrong\", tensor([1.0, 2.0])))\nfn validate(x: (str, Tensor[f32, 2])) -> Tensor[f32, 2]:\n    assert(x[0] == \"expected\")\n    return x[1]\n",
    );
    call(&s, &p, "store", &[Input::Str(path)]);
    let before = s.portable_stats().unwrap().live_bytes;
    assert!(
        s.load_checkpoint_prepared(&p, "validate", path, ExecutionOptions::default())
            .is_err()
    );
    assert_eq!(s.portable_stats().unwrap().live_bytes, before);
}

#[test]
fn portable_device_metadata_is_canonical_and_never_claims_reference_gpu() {
    for (selector, canonical) in [
        ("portable-cpu", "portable-cpu"),
        ("wgpu-resident", "wgpu-resident:0"),
        ("wgpu-resident:0007", "wgpu-resident:7"),
    ] {
        assert_eq!(
            DeviceRequest::parse(selector).unwrap().to_string(),
            canonical
        );
    }
    for selector in [
        "portable-cpu:0",
        "wgpu-resident:-1",
        "wgpu-resident:",
        "wgpu-resident:+1",
        "wgpu-resident:2147483648",
    ] {
        assert!(DeviceRequest::parse(selector).is_err());
    }
    let mut info = neura_runtime::DeviceInfo {
        requested: "wgpu-resident:3".into(),
        selected: "wgpu-resident".into(),
        ordinal: Some(3),
        fallback_reason: None,
        cuda_compiled: false,
        backend: "neura-wgpu-resident".into(),
    };
    neura_runtime::validate_device_info(&info).unwrap();
    info.backend = "candle-cpu".into();
    assert!(neura_runtime::validate_device_info(&info).is_err());
    #[cfg(not(feature = "wgpu"))]
    assert_eq!(
        ExecutionSession::new(DeviceRequest::WgpuResident { ordinal: 0 })
            .unwrap_err()
            .code,
        "NR-DEVICE-006"
    );
}

#[test]
fn export_applies_its_own_memory_budget_to_readback() {
    let (s, p) = setup("fn make() -> Tensor[f32, 2]:\n    return tensor([2.0, 3.0])\n");
    let value = call(&s, &p, "make", &[]);
    let before = s.portable_stats().unwrap();
    let too_small = ExecutionOptions {
        max_live_tensor_bytes: Some(before.live_bytes + 7),
        ..Default::default()
    };
    assert!(s.export_f32(&value, too_small).is_err());
    let after = s.portable_stats().unwrap();
    assert_eq!(after.live_bytes, before.live_bytes);
    assert_eq!(after.host_download_bytes, before.host_download_bytes);
    let sufficient = ExecutionOptions {
        max_live_tensor_bytes: Some(before.live_bytes + 8),
        ..Default::default()
    };
    assert_eq!(
        s.export_f32(&value, sufficient).unwrap().values,
        vec![2.0, 3.0]
    );
    assert_eq!(s.portable_stats().unwrap().live_bytes, before.live_bytes);
}
