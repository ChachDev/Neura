//! Interpreter with CPU-compatible entry points and explicit device sessions.
//!
//! Resource budgets are conservative execution limits, not a process sandbox. All tensor
//! values exposed to the language are immutable; differentiable calls use fresh leaves.
mod backend;
mod bf16;
mod checkpoint;
mod device;
mod interpreter;
mod io;
mod ml;
mod optimizer;
mod params;
pub mod portable;
mod rng;
mod rope;
mod state;
mod tensor;
#[cfg(feature = "wgpu")]
mod wgpu_backend;

pub use backend::{
    AdapterDetails, BackendAvailability, BackendCapabilities, BackendStats, available_backends,
};

pub use device::{
    CUDA_COMPILED, DeviceInfo, DeviceRequest, ExecutionSession, WGPU_COMPILED, inspect_device,
    validate_device_info,
};
pub use interpreter::resident::{IntTensorData, PreparedProgram, ResidentInput, ResidentValue};
use neura_core::{Diagnostic, Source, ast::Program};

/// Versioned stateless normal sampler. Native f64 transcendental implementations
/// may differ across platforms; bitwise cross-platform identity is not promised.
pub const RANDN_ALGORITHM: &str = rng::ALGORITHM;

/// Immediately delivered output. Earlier events remain observable after a later failure.
#[derive(Clone, Debug, PartialEq)]
pub enum RuntimeEvent {
    Print { text: String },
    Metric { name: String, value: f32, step: i64 },
}

/// Return an error to stop when the consumer cannot accept an event.
pub type RuntimeObserver<'a> = dyn FnMut(&RuntimeEvent) -> Result<(), String> + 'a;

/// Optional per-tensor cap without changing the existing ExecutionLimits API.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExecutionOptions {
    pub limits: ExecutionLimits,
    pub max_tensor_elements: usize,
    /// Optional live portable tensor/workspace cap in bytes; independent of cumulative work.
    pub max_live_tensor_bytes: Option<u64>,
}

impl Default for ExecutionOptions {
    fn default() -> Self {
        Self {
            limits: ExecutionLimits::default(),
            max_tensor_elements: 4_194_304,
            max_live_tensor_bytes: None,
        }
    }
}

/// Conservative cumulative execution budgets, not measurements of live RAM.
/// Per-tensor, native call-depth and captured-output bounds remain independent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExecutionLimits {
    /// Expression/statement/iteration charges and projected dataset cells.
    pub max_steps: u64,
    /// Cumulative logical tensor elements, with the existing factor of eight in AD.
    /// Views and typed boundary copies are charged too; this is not peak memory.
    pub max_total_elements: u64,
    /// Cumulative M*K*N estimates, with the existing factor of three in AD.
    pub max_matmul_work: u64,
}

impl Default for ExecutionLimits {
    fn default() -> Self {
        Self {
            max_steps: 1_000_000,
            max_total_elements: 67_108_864,
            max_matmul_work: 200_000_000,
        }
    }
}

/// Owned, row-major CPU f32 values crossing the typed call boundary.
/// A scalar has an empty shape and exactly one value.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorData {
    pub shape: Vec<usize>,
    pub values: Vec<f32>,
}

/// Execute `fn main() -> unit`, capturing the program's `print` output.
pub fn run(source: &Source, program: &Program) -> Result<String, Diagnostic> {
    run_with_limits(source, program, ExecutionLimits::default())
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
        ExecutionLimits {
            max_steps,
            ..ExecutionLimits::default()
        },
    )
}

/// As `run`, with independently selected cumulative step, element and matmul budgets.
/// Callers must check the resolved program before execution, as with `run`.
pub fn run_with_limits(
    source: &Source,
    program: &Program,
    limits: ExecutionLimits,
) -> Result<String, Diagnostic> {
    ExecutionSession::new(DeviceRequest::Cpu)?.run(source, program, limits)
}

/// CPU execution with immediate events and the original bounded print capture.
/// Consumers streaming Print events must not print the capture a second time.
pub fn run_with_observer(
    source: &Source,
    program: &Program,
    limits: ExecutionLimits,
    observer: &mut RuntimeObserver<'_>,
) -> Result<String, Diagnostic> {
    ExecutionSession::new(DeviceRequest::Cpu)?.run_with_observer(source, program, limits, observer)
}

pub fn run_with_options(
    source: &Source,
    program: &Program,
    options: ExecutionOptions,
    observer: Option<&mut RuntimeObserver<'_>>,
) -> Result<String, Diagnostic> {
    ExecutionSession::new(DeviceRequest::Cpu)?.run_with_options(source, program, options, observer)
}

/// Call one resolved Neura function with an owned-copy tensor input and output.
/// The caller checks the program; runtime function/operation guards still apply.
/// Both boundary copies consume the cumulative element budget. Inputs and outputs
/// must be finite CPU f32 tensors. Program I/O is permitted: this is not a sandbox.
/// Program `print` output remains bounded and is not included in the returned data.
pub fn call_tensor_function(
    source: &Source,
    program: &Program,
    name: &str,
    input: &TensorData,
    limits: ExecutionLimits,
) -> Result<TensorData, Diagnostic> {
    ExecutionSession::new(DeviceRequest::Cpu)?
        .call_tensor_function(source, program, name, input, limits)
}

fn reject_imports(source: &Source, program: &Program) -> Result<(), Diagnostic> {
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
