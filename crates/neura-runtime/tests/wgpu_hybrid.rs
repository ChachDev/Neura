#![cfg(feature = "wgpu")]
use neura_core::{Source, check, parse};
use neura_runtime::{DeviceRequest, ExecutionLimits, ExecutionSession, TensorData};

fn hardware() -> ExecutionSession {
    let ordinal = std::env::var("NEURA_TEST_WGPU_ORDINAL")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .unwrap();
    let session = ExecutionSession::new(DeviceRequest::WgpuHybrid { ordinal }).unwrap();
    let capabilities = session.capabilities();
    let adapter = capabilities.adapter.as_ref().unwrap();
    assert_ne!(
        adapter.vendor_id, 0x10de,
        "This acceptance suite intentionally excludes NVIDIA hardware"
    );
    assert_ne!(adapter.device_type, "Cpu");
    assert_eq!(capabilities.tensor_storage, "cpu");
    assert_eq!(capabilities.matmul_backward_execution, "wgpu");
    assert_eq!(capabilities.optimizer_execution, "cpu");
    assert!(!capabilities.full_gpu_execution);
    eprintln!("adapter: {adapter:?}");
    session
}

fn call(
    session: &ExecutionSession,
    text: &str,
    name: &str,
    shape: Vec<usize>,
    values: Vec<f32>,
) -> TensorData {
    let source = Source::new("wgpu-parity.nr", text);
    let program = parse(&source).unwrap();
    assert!(check(&source, &program).diagnostics.is_empty());
    session
        .call_tensor_function(
            &source,
            &program,
            name,
            &TensorData { shape, values },
            ExecutionLimits::default(),
        )
        .unwrap()
}

#[test]
#[ignore = "requires explicitly selected non-NVIDIA WGPU hardware"]
fn hardware_products_gradients_attention_and_bf16_match_cpu_reference() {
    let gpu = hardware();
    let cpu = ExecutionSession::new(DeviceRequest::Cpu).unwrap();
    let code = "fn loss(p:Tensor[f32,2,3]) -> Tensor[f32]:\n    let a=reshape(tensor([1.0,2.0,-3.0,0.5]),2,2) @ p\n    return sum(a*a)\nfn gradients(p:Tensor[f32,2,3]) -> Tensor[f32,2,3]:\n    let (loss,gradient)=value_and_grad(loss,p)\n    return gradient\nfn bf16(p:Tensor[f32,2,3]) -> Tensor[f32,2,3]:\n    return matmul_bf16(tensor([[1.01,2.02],[-3.03,0.55]]),p)\nfn attention(p:Tensor[f32,2,3]) -> Tensor[f32,2,3]:\n    return causal_attention(p,p,p)\nfn broadcast(p:Tensor[f32,2,3]) -> Tensor[f32,2,2,3]:\n    return reshape(tensor([1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0]),2,2,2) @ p\n";
    let code = format!(
        "{code}fn attention_loss(p:Tensor[f32,2,3]) -> Tensor[f32]:\n    return sum(causal_attention(p,p,p))\nfn attention_gradients(p:Tensor[f32,2,3]) -> Tensor[f32,2,3]:\n    let (value,gradient)=value_and_grad(attention_loss,p)\n    return gradient\nfn strided(p:Tensor[f32,2,3]) -> Tensor[f32,3,3]:\n    return transpose(p) @ p\nfn narrow_view(p:Tensor[f32,2,3]) -> Tensor[f32,1,1]:\n    let row=narrow(p,0,1,1)\n    return row @ transpose(row)\n"
    );
    for function in [
        "gradients",
        "bf16",
        "attention",
        "broadcast",
        "attention_gradients",
        "strided",
        "narrow_view",
    ] {
        let values = vec![0.1, 0.2, 0.3, -0.4, 0.5, -0.6];
        let expected = call(&cpu, &code, function, vec![2, 3], values.clone());
        let actual = call(&gpu, &code, function, vec![2, 3], values);
        assert_eq!(actual.shape, expected.shape);
        for (actual, expected) in actual.values.iter().zip(expected.values) {
            assert!(
                (actual - expected).abs() <= 1e-4 * (1.0 + expected.abs()),
                "{function}: {actual} vs {expected}"
            );
        }
    }
    let stats = gpu.backend_stats();
    // gradient forward+2 backward, BF16, 2 attention, broadcast.
    assert!(stats.gpu_matmul_dispatches >= 7, "{stats:?}");
    assert!(stats.host_upload_bytes > 0 && stats.host_download_bytes > 0);
    assert_eq!(cpu.backend_stats().gpu_matmul_dispatches, 0);

    let code = "fn loss(p:Tensor[f32,1,1]) -> Tensor[f32]:\n    return sum(matmul_bf16(p,tensor([[[1.1]],[[1.2]]])) * 1.2)\nfn gradients(p:Tensor[f32,1,1]) -> Tensor[f32,1,1]:\n    let (value,gradient)=value_and_grad(loss,p)\n    return gradient\n";
    let expected = call(&cpu, code, "gradients", vec![1, 1], vec![1.0]);
    let actual = call(&gpu, code, "gradients", vec![1, 1], vec![1.0]);
    assert_eq!(expected.values, vec![2.78125]);
    assert_eq!(
        actual.values, expected.values,
        "BF16 gradient must round before broadcast reduction"
    );
}

#[test]
#[ignore = "requires explicitly selected non-NVIDIA WGPU hardware"]
fn unsupported_hardware_dispatch_fails_without_cpu_retry() {
    let gpu = hardware();
    let source = Source::new(
        "wgpu-dispatch-limit.nr",
        "fn main() -> unit:\n    print(zeros(65536,1,1) @ zeros(65536,1,1))\n",
    );
    let program = parse(&source).unwrap();
    let result = gpu.run(&source, &program, ExecutionLimits::default());
    // A device may support larger dispatch dimensions than the WebGPU minimum;
    // the portable executor explicitly requests the default 65535 limit.
    let error = result.unwrap_err();
    assert!(error.message.contains("workgroup limits"), "{error:?}");
    assert_eq!(gpu.backend_stats().gpu_matmul_dispatches, 0);
}
