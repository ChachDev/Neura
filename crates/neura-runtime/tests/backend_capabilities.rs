use neura_runtime::{
    DeviceInfo, DeviceRequest, ExecutionSession, WGPU_COMPILED, available_backends,
    validate_device_info,
};

#[test]
fn hybrid_selection_is_explicit_and_historical_metadata_is_portable() {
    for value in ["wgpu-hybrid", "wgpu-hybrid:0"] {
        assert_eq!(
            DeviceRequest::parse(value).unwrap(),
            DeviceRequest::WgpuHybrid { ordinal: 0 }
        );
    }
    assert_eq!(
        DeviceRequest::parse("wgpu-hybrid:12").unwrap().to_string(),
        "wgpu-hybrid:12"
    );
    for value in [
        "wgpu",
        "vulkan",
        "wgpu-hybrid:-1",
        "wgpu-hybrid:",
        "wgpu-hybrid:+1",
        "wgpu-hybrid:2147483648",
    ] {
        assert!(DeviceRequest::parse(value).is_err(), "{value}");
    }
    let mut info = DeviceInfo {
        requested: "wgpu-hybrid:2".into(),
        selected: "wgpu-hybrid".into(),
        ordinal: Some(2),
        fallback_reason: None,
        cuda_compiled: false,
        backend: "candle-cpu+wgpu-matmul".into(),
    };
    validate_device_info(&info).unwrap();
    info.backend = "candle-cpu".into();
    assert!(validate_device_info(&info).is_err());
    info.backend = "candle-cpu+wgpu-matmul".into();
    info.requested = "auto".into();
    assert!(validate_device_info(&info).is_err());
}

#[test]
fn build_registry_and_cpu_session_do_not_claim_hardware_execution() {
    let registry = available_backends();
    assert!(registry[0].compiled);
    assert_eq!(registry[2].compiled, WGPU_COMPILED);
    let session = ExecutionSession::new(DeviceRequest::Cpu).unwrap();
    let capabilities = session.capabilities();
    assert_eq!(capabilities.tensor_storage, "cpu");
    assert_eq!(capabilities.matmul_execution, "cpu");
    assert!(!capabilities.full_gpu_execution);
    assert!(!capabilities.error_fallback);
    assert_eq!(session.backend_stats().gpu_matmul_dispatches, 0);
    #[cfg(not(feature = "wgpu"))]
    assert_eq!(
        ExecutionSession::new(DeviceRequest::WgpuHybrid { ordinal: 0 })
            .unwrap_err()
            .code,
        "NR-DEVICE-006"
    );
}
