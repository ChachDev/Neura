//! Interpreter with a CPU default and an optional, explicit CUDA device.
//!
//! Resource budgets are conservative execution limits, not a process sandbox. All tensor
//! values exposed to the language are immutable; differentiable calls use fresh leaves.
mod checkpoint;
mod interpreter;
mod ml;
mod params;
mod tensor;
mod training;

use neura_core::{Diagnostic, Source, ast::Program};

/// An output event delivered immediately, including when execution later fails.
#[derive(Clone, Debug, PartialEq)]
pub enum RuntimeEvent {
    /// User output, including its terminating newline.
    Print { text: String },
    /// A finite training measurement at a nonnegative step.
    Metric { name: String, value: f32, step: i64 },
}

/// Return an error to stop execution when an output consumer cannot accept an event.
pub type RuntimeObserver<'a> = dyn FnMut(&RuntimeEvent) -> Result<(), String> + 'a;

/// The requested execution device. CUDA requires the `cuda` Cargo feature and
/// a working NVIDIA driver/runtime; a failed request never falls back to CPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DeviceSpec {
    #[default]
    Cpu,
    Cuda(usize),
}

/// Device selection and independent execution budgets for one invocation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RuntimeOptions {
    pub limits: RuntimeLimits,
    pub device: DeviceSpec,
}

/// Explicit execution budgets. Raising one budget does not disable the others.
///
/// Tensor totals count cumulative work, not live memory. Backend allocations are
/// estimated conservatively; these limits are not a process memory sandbox.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RuntimeLimits {
    pub max_steps: u64,
    pub max_tensor_elements: usize,
    pub max_total_tensor_elements: u64,
    pub max_matmul_work: u64,
}

impl Default for RuntimeLimits {
    fn default() -> Self {
        Self {
            max_steps: 1_000_000,
            max_tensor_elements: 4_194_304,
            max_total_tensor_elements: 67_108_864,
            max_matmul_work: 200_000_000,
        }
    }
}

/// Execute `fn main() -> unit`, capturing the program's `print` output.
pub fn run(source: &Source, program: &Program) -> Result<String, Diagnostic> {
    run_with_limits(source, program, RuntimeLimits::default())
}

/// As `run`, with a bound on evaluated expressions, statements and loop iterations.
/// Tensor allocation/work/output and call-depth limits are enforced independently.
pub fn run_with_limit(
    source: &Source,
    program: &Program,
    max_steps: u64,
) -> Result<String, Diagnostic> {
    run_with_limits(
        source,
        program,
        RuntimeLimits {
            max_steps,
            ..RuntimeLimits::default()
        },
    )
}

/// Execute with explicit cumulative work and tensor-size limits.
/// Zero budgets are accepted here and prohibit the corresponding work; the CLI
/// requires positive values to catch accidental configuration mistakes.
pub fn run_with_limits(
    source: &Source,
    program: &Program,
    limits: RuntimeLimits,
) -> Result<String, Diagnostic> {
    run_with_options(
        source,
        program,
        RuntimeOptions {
            limits,
            device: DeviceSpec::Cpu,
        },
        None,
    )
}

/// Execute with immediate output events while retaining the bounded captured output.
/// Events already delivered remain available to the observer if execution fails.
/// Consumers that stream events should not print the returned capture a second time.
pub fn run_with_observer(
    source: &Source,
    program: &Program,
    limits: RuntimeLimits,
    observer: &mut RuntimeObserver<'_>,
) -> Result<String, Diagnostic> {
    run_with_options(
        source,
        program,
        RuntimeOptions {
            limits,
            device: DeviceSpec::Cpu,
        },
        Some(observer),
    )
}

/// Execute on the explicitly requested device, optionally streaming output.
/// CPU remains the default of every older API. Device initialization happens
/// before `main`, so an unavailable CUDA device cannot cause partial execution.
pub fn run_with_options(
    source: &Source,
    program: &Program,
    options: RuntimeOptions,
    observer: Option<&mut RuntimeObserver<'_>>,
) -> Result<String, Diagnostic> {
    validate_resolved_imports(source, program)?;
    let device = initialize_device(source, options.device)?;
    let interpreter =
        interpreter::Interpreter::new(source, program, options.limits).with_device(device);
    match observer {
        Some(observer) => interpreter.with_observer(observer).run(),
        None => interpreter.run(),
    }
}

fn initialize_device(
    source: &Source,
    specification: DeviceSpec,
) -> Result<candle_core::Device, Diagnostic> {
    match specification {
        DeviceSpec::Cpu => Ok(candle_core::Device::Cpu),
        DeviceSpec::Cuda(ordinal) => {
            #[cfg(feature = "cuda")]
            {
                initialize_cuda(source, ordinal, candle_core::Device::new_cuda)
            }
            #[cfg(not(feature = "cuda"))]
            {
                Err(Diagnostic::error(
                    source,
                    neura_core::Span::default(),
                    "NR-DEVICE-001",
                    "runtime",
                    format!(
                        "CUDA device {ordinal} was requested, but this build has no CUDA support; rebuild with --features cuda on a machine with the CUDA toolkit. Execution has not started"
                    ),
                ))
            }
        }
    }
}

// cudarc dynamically loads the driver and BLAS libraries, and reports missing
// libraries/symbols with a panic rather than its Result type. Contain that panic
// at the device boundary without changing the embedding application's panic hook.
#[cfg(any(feature = "cuda", test))]
fn initialize_cuda(
    source: &Source,
    ordinal: usize,
    initialize: impl FnOnce(usize) -> candle_core::Result<candle_core::Device> + std::panic::UnwindSafe,
) -> Result<candle_core::Device, Diagnostic> {
    let error = match std::panic::catch_unwind(|| initialize(ordinal)) {
        Ok(Ok(device)) => return Ok(device),
        Ok(Err(error)) => error.to_string(),
        Err(payload) => payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied())
            .unwrap_or("CUDA backend initialization panicked")
            .to_owned(),
    };
    Err(Diagnostic::error(
        source,
        neura_core::Span::default(),
        "NR-DEVICE-002",
        "runtime",
        format!(
            "Cannot initialize requested CUDA device {ordinal}: {error}; execution has not started"
        ),
    ))
}

fn validate_resolved_imports(source: &Source, program: &Program) -> Result<(), Diagnostic> {
    if let Some(import) = program.imports.first() {
        return Err(Diagnostic::error(
            source,
            import.span,
            "NR-RUNTIME-015",
            "runtime",
            "Unresolved imports require the module loader; use modules::load before run",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod device_initialization_tests {
    use super::*;

    #[test]
    fn cuda_initialization_results_keep_device_specific_diagnostics() {
        let source = Source::new("device.nr", "");
        let device = initialize_cuda(&source, 7, |ordinal| {
            assert_eq!(ordinal, 7);
            Ok(candle_core::Device::Cpu)
        })
        .unwrap();
        assert!(device.is_cpu());
        let error = initialize_cuda(&source, 7, |_| {
            Err(candle_core::Error::Msg("invalid device ordinal".to_owned()))
        })
        .unwrap_err();
        assert_eq!(error.code, "NR-DEVICE-002");
        assert!(error.message.contains("CUDA device 7"));
        assert!(error.message.contains("invalid device ordinal"));
        assert!(error.message.contains("execution has not started"));
    }

    #[test]
    fn cuda_library_loading_panics_are_contained_at_the_device_boundary() {
        let source = Source::new("device.nr", "");
        let error =
            initialize_cuda(&source, 0, |_| panic!("missing NVIDIA driver library")).unwrap_err();
        assert_eq!(error.code, "NR-DEVICE-002");
        assert!(error.message.contains("missing NVIDIA driver library"));
        let error = initialize_cuda(&source, 0, |_| {
            std::panic::panic_any(String::from("missing CUDA symbol"))
        })
        .unwrap_err();
        assert_eq!(error.code, "NR-DEVICE-002");
        assert!(error.message.contains("missing CUDA symbol"));
    }
}
