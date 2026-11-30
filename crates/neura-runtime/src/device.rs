//! One explicit device selection per session; no fallback during execution.
use crate::{
    ExecutionLimits, ExecutionOptions, RuntimeObserver, TensorData,
    backend::{BackendCapabilities, BackendStats, MatmulExecutor},
    interpreter::Interpreter,
    reject_imports,
};
use candle_core::Device;
use neura_core::{Diagnostic, Source, ast::Program};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{fmt, str::FromStr, sync::Arc};

pub const CUDA_COMPILED: bool = cfg!(feature = "cuda");
pub const WGPU_COMPILED: bool = cfg!(feature = "wgpu");
const MAX_CUDA_ORDINAL: usize = i32::MAX as usize;
const MAX_FALLBACK_BYTES: usize = 4096;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DeviceRequest {
    #[default]
    Cpu,
    Auto,
    PortableCpu,
    WgpuResident {
        ordinal: usize,
    },
    Cuda {
        ordinal: usize,
    },
    WgpuHybrid {
        ordinal: usize,
    },
}

impl DeviceRequest {
    pub fn parse(value: &str) -> Result<Self, Diagnostic> {
        match value {
            "cpu" => Ok(Self::Cpu),
            "portable-cpu" => Ok(Self::PortableCpu),
            "wgpu-resident" => Ok(Self::WgpuResident { ordinal: 0 }),
            "auto" => Ok(Self::Auto),
            "cuda" => Ok(Self::Cuda { ordinal: 0 }),
            "wgpu-hybrid" => Ok(Self::WgpuHybrid { ordinal: 0 }),
            _ => {
                if let Some(number) = value.strip_prefix("wgpu-resident:")
                    && !number.is_empty()
                    && number.bytes().all(|byte| byte.is_ascii_digit())
                    && let Ok(ordinal) = number.parse::<usize>()
                    && ordinal <= MAX_CUDA_ORDINAL
                {
                    return Ok(Self::WgpuResident { ordinal });
                }
                if let Some(number) = value.strip_prefix("cuda:")
                    && !number.is_empty()
                    && number.bytes().all(|byte| byte.is_ascii_digit())
                    && let Ok(ordinal) = number.parse::<usize>()
                    && ordinal <= MAX_CUDA_ORDINAL
                {
                    return Ok(Self::Cuda { ordinal });
                }
                if let Some(number) = value.strip_prefix("wgpu-hybrid:")
                    && !number.is_empty()
                    && number.bytes().all(|byte| byte.is_ascii_digit())
                    && let Ok(ordinal) = number.parse::<usize>()
                    && ordinal <= MAX_CUDA_ORDINAL
                {
                    return Ok(Self::WgpuHybrid { ordinal });
                }
                Err(problem(
                    "NR-DEVICE-001",
                    "Device must be cpu, portable-cpu, auto, cuda:N, wgpu-hybrid:N or wgpu-resident:N with a nonnegative ordinal",
                    json!({"requested":value}),
                ))
            }
        }
    }
}
impl FromStr for DeviceRequest {
    type Err = Diagnostic;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::parse(value)
    }
}
impl fmt::Display for DeviceRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => f.write_str("cpu"),
            Self::PortableCpu => f.write_str("portable-cpu"),
            Self::WgpuResident { ordinal } => write!(f, "wgpu-resident:{ordinal}"),
            Self::Auto => f.write_str("auto"),
            Self::Cuda { ordinal } => write!(f, "cuda:{ordinal}"),
            Self::WgpuHybrid { ordinal } => write!(f, "wgpu-hybrid:{ordinal}"),
        }
    }
}

/// Portable facts about this session, not an enumeration of every GPU or a
/// hardware model claim. `cuda_compiled` describes the binary, not availability.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeviceInfo {
    pub requested: String,
    pub selected: String,
    #[serde(deserialize_with = "required_option")]
    pub ordinal: Option<usize>,
    #[serde(deserialize_with = "required_option")]
    pub fallback_reason: Option<String>,
    pub cuda_compiled: bool,
    pub backend: String,
}

fn required_option<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer)
}

fn problem(code: &str, message: impl Into<String>, actual: serde_json::Value) -> Diagnostic {
    let mut diagnostic = Diagnostic::external(code, "load", message);
    diagnostic.actual = Some(actual);
    diagnostic
}

/// Validate stored device metadata independently of the current machine/build.
/// Selection for a new execution always happens through a new session instead.
pub fn validate_device_info(info: &DeviceInfo) -> Result<(), Diagnostic> {
    let invalid = || {
        problem(
            "NR-DEVICE-005",
            "Device metadata is internally inconsistent",
            json!({"device":info}),
        )
    };
    let requested = DeviceRequest::parse(&info.requested).map_err(|_| invalid())?;
    if requested.to_string() != info.requested {
        return Err(invalid());
    }
    let selection_valid = match info.selected.as_str() {
        "cpu" => info.backend == "candle-cpu" && info.ordinal.is_none(),
        "portable-cpu" => info.backend == "neura-portable-cpu" && info.ordinal.is_none(),
        "wgpu-resident" => {
            info.backend == "neura-wgpu-resident"
                && info.ordinal.is_some_and(|n| n <= MAX_CUDA_ORDINAL)
        }
        "cuda" => {
            info.backend == "candle-cuda"
                && info.cuda_compiled
                && info
                    .ordinal
                    .is_some_and(|ordinal| ordinal <= MAX_CUDA_ORDINAL)
        }
        "wgpu-hybrid" => {
            info.backend == "candle-cpu+wgpu-matmul"
                && info
                    .ordinal
                    .is_some_and(|ordinal| ordinal <= MAX_CUDA_ORDINAL)
        }
        _ => false,
    };
    let request_valid = match requested {
        DeviceRequest::Cpu => info.selected == "cpu" && info.fallback_reason.is_none(),
        DeviceRequest::PortableCpu => {
            info.selected == "portable-cpu" && info.fallback_reason.is_none()
        }
        DeviceRequest::WgpuResident { ordinal } => {
            info.selected == "wgpu-resident"
                && info.ordinal == Some(ordinal)
                && info.fallback_reason.is_none()
        }
        DeviceRequest::Cuda { ordinal } => {
            info.selected == "cuda"
                && info.ordinal == Some(ordinal)
                && info.fallback_reason.is_none()
        }
        DeviceRequest::WgpuHybrid { ordinal } => {
            info.selected == "wgpu-hybrid"
                && info.ordinal == Some(ordinal)
                && info.fallback_reason.is_none()
        }
        DeviceRequest::Auto if info.selected == "cuda" => {
            info.ordinal == Some(0) && info.fallback_reason.is_none()
        }
        DeviceRequest::Auto => {
            info.selected == "cpu"
                && info.fallback_reason.as_ref().is_some_and(|reason| {
                    !reason.trim().is_empty() && reason.len() <= MAX_FALLBACK_BYTES
                })
        }
    };
    if !selection_valid || !request_valid {
        return Err(invalid());
    }
    Ok(())
}

/// Owns one Candle device/context, reused across runs and typed function calls.
/// Each call gets a fresh execution budget. Prepared calls can retain immutable
/// model tensors in session-bound handles. Failed operations never change device.
#[derive(Debug)]
pub struct ExecutionSession {
    pub(crate) device: Device,
    pub(crate) resident_identity: Arc<()>,
    pub(crate) matmul: MatmulExecutor,
    pub(crate) bf16_support: Arc<crate::bf16::Bf16Support>,
    info: DeviceInfo,
    pub(crate) portable: Option<crate::portable::graph::Context>,
    portable_adapter: Option<crate::AdapterDetails>,
}

impl ExecutionSession {
    pub fn new(request: DeviceRequest) -> Result<Self, Diagnostic> {
        Self::new_with_memory_limit(request, 8 * 1024 * 1024 * 1024)
    }

    /// Hard cap for live portable backend allocations, including shader workspace.
    /// Per-call limits can further restrict it. This does not claim physical VRAM fit.
    pub fn new_with_memory_limit(
        request: DeviceRequest,
        max_live_bytes: u64,
    ) -> Result<Self, Diagnostic> {
        if let DeviceRequest::Cuda { ordinal }
        | DeviceRequest::WgpuHybrid { ordinal }
        | DeviceRequest::WgpuResident { ordinal } = request
            && ordinal > MAX_CUDA_ORDINAL
        {
            return Err(problem(
                "NR-DEVICE-001",
                "Device ordinal exceeds the supported ordinal range",
                json!({"requested":request.to_string()}),
            ));
        }
        if matches!(
            request,
            DeviceRequest::PortableCpu | DeviceRequest::WgpuResident { .. }
        ) {
            if max_live_bytes == 0 {
                return Err(problem(
                    "NR-DEVICE-001",
                    "Portable memory limit must be positive",
                    json!({}),
                ));
            }
            let (backend, adapter): (Arc<dyn crate::portable::kernel::Backend>, _) = match request {
                DeviceRequest::PortableCpu => (
                    Arc::new(crate::portable::reference::ReferenceBackend::new(
                        max_live_bytes,
                    )),
                    None,
                ),
                DeviceRequest::WgpuResident { ordinal } => {
                    initialize_resident_wgpu(ordinal, max_live_bytes)?
                }
                _ => unreachable!(),
            };
            let gpu = matches!(request, DeviceRequest::WgpuResident { .. });
            let info = DeviceInfo {
                requested: request.to_string(),
                selected: if gpu { "wgpu-resident" } else { "portable-cpu" }.into(),
                ordinal: match request {
                    DeviceRequest::WgpuResident { ordinal } => Some(ordinal),
                    _ => None,
                },
                fallback_reason: None,
                cuda_compiled: CUDA_COMPILED,
                backend: if gpu {
                    "neura-wgpu-resident"
                } else {
                    "neura-portable-cpu"
                }
                .into(),
            };
            validate_device_info(&info)?;
            return Ok(Self {
                device: Device::Cpu,
                resident_identity: Arc::new(()),
                matmul: MatmulExecutor::Candle,
                bf16_support: Arc::new(crate::bf16::Bf16Support::default()),
                info,
                portable: Some(crate::portable::graph::Context::new(backend)),
                portable_adapter: adapter,
            });
        }
        let (device, fallback_reason, matmul) = match request {
            DeviceRequest::PortableCpu | DeviceRequest::WgpuResident { .. } => unreachable!(),
            DeviceRequest::Cpu => (Device::Cpu, None, MatmulExecutor::Candle),
            DeviceRequest::Cuda { ordinal } => {
                (initialize_cuda(ordinal)?, None, MatmulExecutor::Candle)
            }
            DeviceRequest::WgpuHybrid { ordinal } => (Device::Cpu, None, initialize_wgpu(ordinal)?),
            DeviceRequest::Auto => match initialize_cuda(0) {
                Ok(device) => (device, None, MatmulExecutor::Candle),
                Err(error) => (
                    Device::Cpu,
                    Some(bounded_reason(error.message.as_str())),
                    MatmulExecutor::Candle,
                ),
            },
        };
        let cuda = device.is_cuda();
        let info = DeviceInfo {
            requested: request.to_string(),
            selected: if matmul.is_hybrid() {
                "wgpu-hybrid"
            } else if cuda {
                "cuda"
            } else {
                "cpu"
            }
            .into(),
            ordinal: if cuda || matmul.is_hybrid() {
                Some(match request {
                    DeviceRequest::Cuda { ordinal } | DeviceRequest::WgpuHybrid { ordinal } => {
                        ordinal
                    }
                    _ => 0,
                })
            } else {
                None
            },
            fallback_reason,
            cuda_compiled: CUDA_COMPILED,
            backend: if matmul.is_hybrid() {
                "candle-cpu+wgpu-matmul"
            } else if cuda {
                "candle-cuda"
            } else {
                "candle-cpu"
            }
            .into(),
        };
        validate_device_info(&info)?;
        Ok(Self {
            device,
            info,
            portable: None,
            portable_adapter: None,
            resident_identity: Arc::new(()),
            matmul,
            bf16_support: Arc::new(crate::bf16::Bf16Support::default()),
        })
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    pub fn capabilities(&self) -> BackendCapabilities {
        if self.portable.is_some() {
            let gpu = self.info.selected == "wgpu-resident";
            let location = if gpu { "wgpu" } else { "cpu" };
            return BackendCapabilities {
                schema_version: 1,
                tensor_storage: location.into(),
                matmul_execution: location.into(),
                matmul_backward_execution: location.into(),
                other_operations_execution: location.into(),
                optimizer_execution: location.into(),
                numerical_contract: crate::portable::NUMERICAL_CONTRACT.into(),
                bf16_matmul: "unsupported".into(),
                full_gpu_execution: gpu,
                error_fallback: false,
                adapter: self.portable_adapter.clone(),
            };
        }
        self.matmul.capabilities(
            self.device.is_cuda(),
            self.bf16_support.capability(&self.device),
        )
    }

    /// Require the complete BF16 matmul contract, including broadcasting and
    /// gradients, on this session's existing device. Results are cached; an
    /// unsupported BF16 graph never changes the f32 session's selected device.
    pub fn require_bf16_matmul(&self) -> Result<(), Diagnostic> {
        if self.portable.is_some() {
            return Err(problem(
                "NR-BF16-001",
                "The portable-f32 contract does not implement Candle BF16 rounding and backward semantics; use f32",
                json!({"device":self.info}),
            ));
        }
        self.bf16_support.require(&self.device).map_err(|reason| {
            problem(
                "NR-BF16-001",
                crate::bf16::unavailable_message(&reason),
                json!({"device":self.info,"operation":"matmul_bf16","reason":reason}),
            )
        })
    }

    pub fn backend_stats(&self) -> BackendStats {
        if let Some(context) = &self.portable {
            let stats = context.stats();
            return BackendStats {
                gpu_matmul_dispatches: 0,
                host_upload_bytes: stats.host_upload_bytes,
                host_download_bytes: stats.host_download_bytes,
            };
        }
        self.matmul.stats()
    }

    pub fn portable_stats(&self) -> Option<crate::portable::kernel::BackendStats> {
        self.portable.as_ref().map(|context| context.stats())
    }

    pub(crate) fn portable_context(
        &self,
        options: ExecutionOptions,
    ) -> crate::portable::graph::Context {
        self.portable
            .as_ref()
            .expect("portable session")
            .with_limits(crate::portable::graph::Limits {
                max_tensor_elements: options.max_tensor_elements,
                max_total_elements: options.limits.max_total_elements,
                max_matmul_work: options.limits.max_matmul_work,
                max_live_bytes: options
                    .max_live_tensor_bytes
                    .unwrap_or(2 * 1024 * 1024 * 1024),
            })
    }

    pub fn synchronize(&self) -> Result<(), Diagnostic> {
        if let Some(context) = &self.portable {
            return context.backend().synchronize().map_err(|reason| {
                problem(
                    "NR-DEVICE-004",
                    format!("Portable synchronization failed: {reason}"),
                    json!({"device":self.info}),
                )
            });
        }
        self.device.synchronize().map_err(|error| {
            problem(
                "NR-DEVICE-004",
                format!("Device synchronization failed: {error}"),
                json!({"device":self.info}),
            )
        })
    }

    /// Execute a checked/resolved program on the selected device. Completion is
    /// synchronized so asynchronous backend errors cannot become a success.
    pub fn run(
        &self,
        source: &Source,
        program: &Program,
        limits: ExecutionLimits,
    ) -> Result<String, Diagnostic> {
        self.run_with_options(
            source,
            program,
            ExecutionOptions {
                limits,
                ..ExecutionOptions::default()
            },
            None,
        )
    }

    pub fn run_with_observer(
        &self,
        source: &Source,
        program: &Program,
        limits: ExecutionLimits,
        observer: &mut RuntimeObserver<'_>,
    ) -> Result<String, Diagnostic> {
        self.run_with_options(
            source,
            program,
            ExecutionOptions {
                limits,
                ..ExecutionOptions::default()
            },
            Some(observer),
        )
    }

    /// Like run, with an independent tensor cap and an optional live output sink.
    pub fn run_with_options(
        &self,
        source: &Source,
        program: &Program,
        options: ExecutionOptions,
        observer: Option<&mut RuntimeObserver<'_>>,
    ) -> Result<String, Diagnostic> {
        reject_imports(source, program)?;
        if self.portable.is_some() {
            crate::portable::vm::validate_program(source, program)?;
            let result = crate::portable::vm::Vm::new(
                source,
                program,
                self.portable_context(options),
                options,
                observer,
            )
            .run()?;
            self.synchronize()?;
            return Ok(result);
        }
        let runtime = Interpreter::with_device(source, program, options.limits, &self.device)
            .with_matmul_executor(self.matmul.clone())
            .with_bf16_support(self.bf16_support.clone())
            .with_tensor_limit(options.max_tensor_elements);
        let result = match observer {
            Some(observer) => runtime.with_observer(observer).run()?,
            None => runtime.run()?,
        };
        self.synchronize()?;
        Ok(result)
    }

    /// The public boundary remains owned CPU f32 input/output; transfer is
    /// explicit inside the interpreter, with its normal copy/budget guards.
    pub fn call_tensor_function(
        &self,
        source: &Source,
        program: &Program,
        name: &str,
        input: &TensorData,
        limits: ExecutionLimits,
    ) -> Result<TensorData, Diagnostic> {
        reject_imports(source, program)?;
        if self.portable.is_some() {
            let prepared = self.prepare(source, program)?;
            let options = ExecutionOptions {
                limits,
                ..ExecutionOptions::default()
            };
            let value = self.call_prepared(
                &prepared,
                name,
                &[crate::ResidentInput::F32Tensor(input)],
                options,
                None,
            )?;
            return self.export_f32(&value, options);
        }
        let result = Interpreter::with_device(source, program, limits, &self.device)
            .with_matmul_executor(self.matmul.clone())
            .with_bf16_support(self.bf16_support.clone())
            .call_tensor(name, input)?;
        self.synchronize()?;
        Ok(result)
    }
}

/// Inspect a requested selection once. Auto probes only ordinal zero; this API
/// does not advertise enumeration or infer capabilities from machine names.
pub fn inspect_device(request: DeviceRequest) -> Result<DeviceInfo, Diagnostic> {
    Ok(ExecutionSession::new(request)?.info().clone())
}

fn bounded_reason(message: &str) -> String {
    let mut end = message.len().min(MAX_FALLBACK_BYTES);
    while !message.is_char_boundary(end) {
        end -= 1;
    }
    message[..end].to_owned()
}

#[cfg(not(feature = "wgpu"))]
fn initialize_wgpu(ordinal: usize) -> Result<MatmulExecutor, Diagnostic> {
    Err(problem(
        "NR-DEVICE-006",
        "WGPU hybrid support is not compiled into this Neura build",
        json!({"requested":format!("wgpu-hybrid:{ordinal}"),"wgpu_compiled":false}),
    ))
}

#[cfg(feature = "wgpu")]
fn initialize_wgpu(ordinal: usize) -> Result<MatmulExecutor, Diagnostic> {
    let result = std::panic::catch_unwind(|| crate::wgpu_backend::WgpuMatmul::new(ordinal));
    match result {
        Ok(Ok(executor)) => Ok(MatmulExecutor::Wgpu(Arc::new(executor))),
        Ok(Err(reason)) => Err(problem(
            "NR-DEVICE-007",
            format!(
                "Cannot initialize WGPU hybrid adapter {ordinal}: {}",
                bounded_reason(&reason)
            ),
            json!({"requested":format!("wgpu-hybrid:{ordinal}"),"wgpu_compiled":true}),
        )),
        Err(_) => Err(problem(
            "NR-DEVICE-007",
            "WGPU hybrid initialization panicked; no CPU retry was performed",
            json!({"requested":format!("wgpu-hybrid:{ordinal}"),"wgpu_compiled":true}),
        )),
    }
}

#[cfg(not(feature = "cuda"))]
fn initialize_cuda(ordinal: usize) -> Result<Device, Diagnostic> {
    Err(problem(
        "NR-DEVICE-002",
        "CUDA support is not compiled into this Neura build",
        json!({"requested":format!("cuda:{ordinal}"),"cuda_compiled":false}),
    ))
}

#[cfg(feature = "cuda")]
fn initialize_cuda(ordinal: usize) -> Result<Device, Diagnostic> {
    // Some backend initialization failures are panics rather than returned
    // Candle errors. Never convert these into a silent strict-CUDA CPU run.
    match std::panic::catch_unwind(|| Device::new_cuda(ordinal)) {
        Ok(Ok(device)) => Ok(device),
        Ok(Err(error)) => Err(problem(
            "NR-DEVICE-003",
            format!("Cannot initialize CUDA ordinal {ordinal}: {error}"),
            json!({"requested":format!("cuda:{ordinal}"),"cuda_compiled":true}),
        )),
        Err(payload) => {
            let reason = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or("backend initialization panicked");
            Err(problem(
                "NR-DEVICE-003",
                format!(
                    "Cannot initialize CUDA ordinal {ordinal}: {}",
                    bounded_reason(reason)
                ),
                json!({"requested":format!("cuda:{ordinal}"),"cuda_compiled":true}),
            ))
        }
    }
}

type PortableBackendSelection = (
    Arc<dyn crate::portable::kernel::Backend>,
    Option<crate::AdapterDetails>,
);
#[cfg(not(feature = "wgpu"))]
fn initialize_resident_wgpu(
    ordinal: usize,
    _max_live_bytes: u64,
) -> Result<PortableBackendSelection, Diagnostic> {
    Err(problem(
        "NR-DEVICE-006",
        "WGPU resident support is not compiled into this Neura build",
        json!({"requested":format!("wgpu-resident:{ordinal}"),"wgpu_compiled":false}),
    ))
}
#[cfg(feature = "wgpu")]
fn initialize_resident_wgpu(
    ordinal: usize,
    max_live_bytes: u64,
) -> Result<PortableBackendSelection, Diagnostic> {
    match std::panic::catch_unwind(|| {
        crate::portable::wgpu::WgpuBackend::new(ordinal, max_live_bytes)
    }) {
        Ok(Ok(backend)) => {
            let adapter = backend.adapter().clone();
            Ok((Arc::new(backend), Some(adapter)))
        }
        Ok(Err(reason)) => Err(problem(
            "NR-DEVICE-007",
            format!(
                "Cannot initialize resident WGPU adapter: {}",
                bounded_reason(&reason)
            ),
            json!({"ordinal":ordinal}),
        )),
        Err(_) => Err(problem(
            "NR-DEVICE-007",
            "Resident WGPU initialization panicked; no CPU fallback",
            json!({"ordinal":ordinal}),
        )),
    }
}
