use neura_core::{Source, parse};
use neura_runtime::{
    DeviceSpec, RuntimeEvent, RuntimeLimits, RuntimeOptions, run, run_with_options,
};

#[test]
fn explicit_cpu_options_preserve_capture_and_streaming_apis() {
    let source = Source::new(
        "device.nr",
        "fn main() -> unit:\n    let p = randn(42, 2, 3)\n    assert_finite(p)\n    print(zeros(2, 3) + p)\n    metric(\"loss\", 0.25, 7)\n",
    );
    let program = parse(&source).unwrap();
    assert_eq!(RuntimeOptions::default().device, DeviceSpec::Cpu);
    let expected = run(&source, &program).unwrap();
    let mut events = Vec::new();
    let output = run_with_options(
        &source,
        &program,
        RuntimeOptions::default(),
        Some(&mut |event| {
            events.push(event.clone());
            Ok(())
        }),
    )
    .unwrap();
    assert_eq!(output, expected);
    assert!(
        matches!(&events[..], [RuntimeEvent::Print { .. }, RuntimeEvent::Metric { name, value, step }] if name == "loss" && *value == 0.25 && *step == 7)
    );
    let error = run_with_options(
        &source,
        &program,
        RuntimeOptions {
            device: DeviceSpec::Cpu,
            limits: RuntimeLimits {
                max_steps: 0,
                ..RuntimeLimits::default()
            },
        },
        None,
    )
    .unwrap_err();
    assert_eq!(error.code, "NR-RUNTIME-003");
}

#[cfg(not(feature = "cuda"))]
#[test]
fn unavailable_cuda_is_rejected_before_main_without_cpu_fallback() {
    let source = Source::new(
        "device.nr",
        "fn main() -> unit:\n    print(\"must not execute\")\n    assert(false, \"main must not execute\")\n",
    );
    let program = parse(&source).unwrap();
    let mut delivered = 0;
    let error = run_with_options(
        &source,
        &program,
        RuntimeOptions {
            device: DeviceSpec::Cuda(0),
            ..RuntimeOptions::default()
        },
        Some(&mut |_| {
            delivered += 1;
            Ok(())
        }),
    )
    .unwrap_err();
    assert_eq!(error.code, "NR-DEVICE-001");
    assert!(error.message.contains("--features cuda"));
    assert!(error.message.contains("Execution has not started"));
    assert_eq!(delivered, 0);
}
