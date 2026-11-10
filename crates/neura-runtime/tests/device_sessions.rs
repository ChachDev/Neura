use neura_core::{CheckStatus, Source, check, parse};
use neura_runtime::{
    CUDA_COMPILED, DeviceInfo, DeviceRequest, ExecutionLimits, ExecutionSession, TensorData,
    inspect_device, validate_device_info,
};
use serde_json::json;

#[test]
fn device_requests_are_explicit_canonical_and_reject_malformed_ordinals() {
    assert_eq!(DeviceRequest::default(), DeviceRequest::Cpu);
    for (text, request, canonical) in [
        ("cpu", DeviceRequest::Cpu, "cpu"),
        ("auto", DeviceRequest::Auto, "auto"),
        ("cuda", DeviceRequest::Cuda { ordinal: 0 }, "cuda:0"),
        ("cuda:7", DeviceRequest::Cuda { ordinal: 7 }, "cuda:7"),
        ("cuda:0007", DeviceRequest::Cuda { ordinal: 7 }, "cuda:7"),
    ] {
        assert_eq!(DeviceRequest::parse(text).unwrap(), request);
        assert_eq!(text.parse::<DeviceRequest>().unwrap(), request);
        assert_eq!(request.to_string(), canonical);
    }
    for text in [
        "",
        "CPU",
        " cpu",
        "cpu ",
        "metal",
        "rocm",
        "cuda:",
        "cuda:-1",
        "cuda:+1",
        "cuda:1:2",
        "cuda: 1",
        "cuda:１",
        "cuda:2147483648",
        "cuda:18446744073709551616",
    ] {
        let error = DeviceRequest::parse(text).unwrap_err();
        assert_eq!(error.code, "NR-DEVICE-001", "{text}");
        assert_eq!(error.phase, "load");
        assert!(error.primary_span.is_none());
    }
}

#[test]
fn cpu_selection_is_no_probe_and_metadata_is_strict_portable_json() {
    let session = ExecutionSession::new(DeviceRequest::Cpu).unwrap();
    let info = session.info();
    assert_eq!(info.requested, "cpu");
    assert_eq!(info.selected, "cpu");
    assert_eq!(info.backend, "candle-cpu");
    assert_eq!(info.cuda_compiled, CUDA_COMPILED);
    assert_eq!(info.ordinal, None);
    assert_eq!(info.fallback_reason, None);
    session.synchronize().unwrap();
    validate_device_info(info).unwrap();
    assert_eq!(inspect_device(DeviceRequest::Cpu).unwrap(), *info);
    let encoded = serde_json::to_value(info).unwrap();
    assert!(encoded.get("ordinal").unwrap().is_null());
    assert!(encoded.get("fallback_reason").unwrap().is_null());
    assert_eq!(
        serde_json::from_value::<DeviceInfo>(encoded.clone()).unwrap(),
        *info
    );
    let mut unknown = encoded.clone();
    unknown["gpu_model"] = "invented".into();
    assert!(serde_json::from_value::<DeviceInfo>(unknown).is_err());
    for field in [
        "ordinal",
        "fallback_reason",
        "requested",
        "selected",
        "backend",
        "cuda_compiled",
    ] {
        let mut missing = encoded.clone();
        missing.as_object_mut().unwrap().remove(field);
        assert!(
            serde_json::from_value::<DeviceInfo>(missing).is_err(),
            "missing {field}"
        );
    }
    // Historical metadata validation never probes the current build/machine.
    let historical = DeviceInfo {
        requested: "cuda:3".into(),
        selected: "cuda".into(),
        ordinal: Some(3),
        fallback_reason: None,
        cuda_compiled: true,
        backend: "candle-cuda".into(),
    };
    validate_device_info(&historical).unwrap();
}

#[test]
fn malformed_device_metadata_cannot_claim_a_different_backend_or_silent_fallback() {
    let cpu = inspect_device(DeviceRequest::Cpu).unwrap();
    for (field, value) in [
        ("requested", json!("cuda")),
        ("requested", json!("cuda:0")),
        ("requested", json!("auto")),
        ("selected", json!("metal")),
        ("backend", json!("candle-cuda")),
        ("ordinal", json!(0)),
        ("fallback_reason", json!("unexpected fallback")),
    ] {
        let mut encoded = serde_json::to_value(&cpu).unwrap();
        encoded[field] = value;
        let info: DeviceInfo = serde_json::from_value(encoded).unwrap();
        assert_eq!(
            validate_device_info(&info).unwrap_err().code,
            "NR-DEVICE-005",
            "{field}"
        );
    }
    let mut automatic = DeviceInfo {
        requested: "auto".into(),
        selected: "cpu".into(),
        ordinal: None,
        fallback_reason: Some("CUDA initialization unavailable".into()),
        cuda_compiled: true,
        backend: "candle-cpu".into(),
    };
    validate_device_info(&automatic).unwrap();
    for reason in [" ".to_owned(), "я".repeat(2049)] {
        automatic.fallback_reason = Some(reason);
        assert!(validate_device_info(&automatic).is_err());
    }
    let mut cuda = DeviceInfo {
        requested: "cuda:1".into(),
        selected: "cuda".into(),
        ordinal: Some(0),
        fallback_reason: None,
        cuda_compiled: true,
        backend: "candle-cuda".into(),
    };
    assert!(validate_device_info(&cuda).is_err());
    cuda.ordinal = Some(1);
    cuda.cuda_compiled = false;
    assert!(validate_device_info(&cuda).is_err());
}

#[cfg(not(feature = "cuda"))]
#[test]
fn cpu_only_build_has_explicit_auto_reason_and_never_silently_accepts_strict_cuda() {
    let automatic = ExecutionSession::new(DeviceRequest::Auto).unwrap();
    assert_eq!(automatic.info().requested, "auto");
    assert_eq!(automatic.info().selected, "cpu");
    assert!(!automatic.info().cuda_compiled);
    assert!(
        automatic
            .info()
            .fallback_reason
            .as_ref()
            .unwrap()
            .contains("not compiled")
    );
    validate_device_info(automatic.info()).unwrap();
    for ordinal in [0, 4] {
        let error = match ExecutionSession::new(DeviceRequest::Cuda { ordinal }) {
            Ok(_) => panic!("Strict CUDA silently selected CPU"),
            Err(error) => error,
        };
        assert_eq!(error.code, "NR-DEVICE-002");
        assert_eq!(error.actual.as_ref().unwrap()["cuda_compiled"], false);
    }
    let invalid = match ExecutionSession::new(DeviceRequest::Cuda {
        ordinal: usize::MAX,
    }) {
        Ok(_) => panic!("Out-of-range CUDA ordinal accepted"),
        Err(error) => error,
    };
    assert_eq!(invalid.code, "NR-DEVICE-001");
}

#[test]
fn session_reuses_selection_but_function_calls_have_fresh_budgets_and_owned_cpu_values() {
    let source = Source::new(
        "device-session.nr",
        "fn apply[B](x: Tensor[f32, B, 2]) -> Tensor[f32, B, 2]:\n    return relu(x)\nfn main() -> unit:\n    let x = zeros(2, 2) @ zeros(2, 2)\n    print(\"session complete\")\n",
    );
    let program = parse(&source).unwrap();
    assert_eq!(check(&source, &program).status, CheckStatus::Verified);
    let first = ExecutionSession::new(DeviceRequest::Cpu).unwrap();
    let second = ExecutionSession::new(DeviceRequest::Cpu).unwrap();
    let initial_info = first.info().clone();
    let tiny = ExecutionLimits {
        max_steps: 1,
        ..ExecutionLimits::default()
    };
    assert_eq!(
        first.run(&source, &program, tiny).unwrap_err().code,
        "NR-RUNTIME-003"
    );
    assert_eq!(
        first
            .run(&source, &program, ExecutionLimits::default())
            .unwrap(),
        "session complete\n"
    );
    assert_eq!(
        neura_runtime::run(&source, &program).unwrap(),
        "session complete\n"
    );
    let input = TensorData {
        shape: vec![2, 2],
        values: vec![-1., 2., 3., -4.],
    };
    let mut output = first
        .call_tensor_function(
            &source,
            &program,
            "apply",
            &input,
            ExecutionLimits::default(),
        )
        .unwrap();
    assert_eq!(output.shape, [2, 2]);
    assert_eq!(output.values, [0., 2., 3., 0.]);
    output.values[1] = 999.;
    let repeated = first
        .call_tensor_function(
            &source,
            &program,
            "apply",
            &input,
            ExecutionLimits::default(),
        )
        .unwrap();
    assert_eq!(repeated.values, [0., 2., 3., 0.]);
    assert_eq!(
        second
            .call_tensor_function(
                &source,
                &program,
                "apply",
                &input,
                ExecutionLimits::default()
            )
            .unwrap(),
        repeated
    );
    assert_eq!(input.values, [-1., 2., 3., -4.]);
    assert_eq!(first.info(), &initial_info);
    first.synchronize().unwrap();
}
