//! Explicit resident GPU execution. Construction alone enumerates hardware.
//! Payloads stay on device; explicit reads/checkpoints and four-byte index
//! validation status are the only download boundaries.
use super::kernel::*;
use crate::backend::AdapterDetails;
use std::{
    any::Any,
    collections::HashMap,
    io::Read,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};
const SHADER: &str = include_str!("shaders/resident.wgsl");
const VALIDATE_SHADER: &str = include_str!("shaders/validate_ids.wgsl");
const LINEAR_VALIDATE_SHADER: &str = include_str!("shaders/linear_ce_validate.wgsl");
const CHUNK_BYTES: usize = 4 * 1024 * 1024;
const ENTRIES: &[&str] = &[
    "elementwise",
    "norm",
    "matmul",
    "log_softmax",
    "ce_rows",
    "ce_reduce",
    "count_valid",
    "attention",
    "attention_aux",
    "attention_backward",
    "embedding_sort_init",
    "embedding_sort_step",
    "embedding_ranges",
    "embedding_backward",
    "reduce_axis",
    "reduce_blocks",
    "linear_ce_project",
    "linear_ce_rows",
    "linear_ce_summary",
    "linear_ce_dlogits",
    "linear_ce_grad_hidden",
    "linear_ce_grad_weight",
    "linear_ce_grad_bias",
];

#[derive(Debug)]
struct Accounting {
    limit: u64,
    live: AtomicU64,
    peak: AtomicU64,
    allocations: AtomicU64,
    dispatches: AtomicU64,
    uploaded: AtomicU64,
    downloaded: AtomicU64,
}
impl Accounting {
    fn new(limit: u64) -> Self {
        Self {
            limit,
            live: 0.into(),
            peak: 0.into(),
            allocations: 0.into(),
            dispatches: 0.into(),
            uploaded: 0.into(),
            downloaded: 0.into(),
        }
    }
    fn reserve(self: &Arc<Self>, bytes: u64) -> Result<Lease> {
        self.reserve_limited(bytes, self.limit)
    }
    fn reserve_limited(self: &Arc<Self>, bytes: u64, operation_limit: u64) -> Result<Lease> {
        let limit = self.limit.min(operation_limit);
        let mut old = self.live.load(Ordering::Relaxed);
        loop {
            let next = old
                .checked_add(bytes)
                .ok_or("Resident allocation size overflow")?;
            if next > limit {
                return Err(format!(
                    "Resident buffer budget exceeded: {old} + {bytes} > {} bytes",
                    limit
                ));
            }
            match self
                .live
                .compare_exchange_weak(old, next, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => {
                    self.peak.fetch_max(next, Ordering::Relaxed);
                    self.allocations.fetch_add(1, Ordering::Relaxed);
                    return Ok(Lease {
                        accounting: self.clone(),
                        bytes,
                    });
                }
                Err(current) => old = current,
            }
        }
    }
    fn stats(&self) -> BackendStats {
        BackendStats {
            live_bytes: self.live.load(Ordering::Relaxed),
            peak_bytes: self.peak.load(Ordering::Relaxed),
            allocations: self.allocations.load(Ordering::Relaxed),
            dispatches: self.dispatches.load(Ordering::Relaxed),
            host_upload_bytes: self.uploaded.load(Ordering::Relaxed),
            host_download_bytes: self.downloaded.load(Ordering::Relaxed),
        }
    }
}
#[derive(Debug)]
struct Lease {
    accounting: Arc<Accounting>,
    bytes: u64,
}
impl Drop for Lease {
    fn drop(&mut self) {
        self.accounting.live.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}
#[derive(Debug)]
struct GpuStorage {
    buffer: wgpu::Buffer,
    logical_bytes: usize,
    _lease: Lease,
}
impl Storage for GpuStorage {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn byte_len(&self) -> usize {
        self.logical_bytes
    }
}
#[derive(Clone, Debug)]
struct Parameters([u32; 192]);
impl Parameters {
    fn new(inputs: &[RawTensor], output: &TensorSpec) -> Result<Self> {
        if inputs.len() > 6 {
            return Err("Resident kernel exceeds six inputs".into());
        }
        let mut p = Self([0; 192]);
        for slot in 0..7 {
            p.spec(
                slot,
                &TensorSpec {
                    shape: vec![],
                    dtype: DType::F32,
                },
            )?;
        }
        for (slot, input) in inputs.iter().enumerate() {
            p.spec(slot, &input.spec)?;
        }
        p.spec(6, output)?;
        p.0[1] = u32_checked(output.elements()?)?;
        Ok(p)
    }
    fn spec(&mut self, slot: usize, spec: &TensorSpec) -> Result<()> {
        let count = spec.elements()?;
        let base = 32 + slot * 20;
        self.0[base] = u32_checked(spec.shape.len())?;
        self.0[base + 1] = u32_checked(count)?;
        self.0[base + 2..base + 10].fill(1);
        self.0[base + 10..base + 18].fill(u32_checked(count.max(1))?);
        let padding = 8 - spec.shape.len();
        for (i, (&dim, stride)) in spec.shape.iter().zip(strides(&spec.shape)).enumerate() {
            self.0[base + 2 + padding + i] = u32_checked(dim)?;
            self.0[base + 10 + padding + i] = u32_checked(stride)?;
        }
        self.0[base + 18] = u32::from(spec.dtype == DType::I64);
        Ok(())
    }
    fn bytes(&self) -> Vec<u8> {
        self.0.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
}
fn u32_checked(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| "Resident indexing exceeds u32".into())
}
fn dispatch_shape(groups: usize, limit: u32) -> Result<[u32; 3]> {
    if groups == 0 {
        return Ok([0, 0, 1]);
    }
    if limit == 0 {
        return Err("Adapter has no compute dispatch capacity".into());
    }
    let x = groups.min(limit as usize);
    let y = groups.div_ceil(x);
    if y > limit as usize {
        return Err("Resident dispatch exceeds adapter workgroup limits".into());
    }
    u32_checked(groups)?;
    Ok([x as u32, y as u32, 1])
}
fn words_i64(value: i64) -> [u32; 2] {
    let bits = value as u64;
    [bits as u32, (bits >> 32) as u32]
}
fn binding(binding: u32, read_only: Option<bool>) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: read_only.map_or(wgpu::BufferBindingType::Uniform, |read_only| {
                wgpu::BufferBindingType::Storage { read_only }
            }),
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
/// Budget includes tracked tensor/scratch/uniform/readback buffers, not driver
/// pipeline allocations. Commands synchronize for reliable error attribution.
/// This implementation makes no asynchronous throughput claim; tensors exceeding
/// a single adapter binding are rejected explicitly, never offloaded to CPU.
#[derive(Clone, Debug)]
pub struct WgpuBackend {
    id: u64,
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter: AdapterDetails,
    pipelines: HashMap<&'static str, wgpu::ComputePipeline>,
    layout: wgpu::BindGroupLayout,
    validation_pipeline: wgpu::ComputePipeline,
    validation_layout: wgpu::BindGroupLayout,
    dummy: Arc<GpuStorage>,
    accounting: Arc<Accounting>,
    commands: Arc<Mutex<()>>,
    operation_limit: u64,
}
impl WgpuBackend {
    pub fn new(ordinal: usize, max_live_bytes: u64) -> Result<Self> {
        if max_live_bytes < 8 {
            return Err("Resident buffer budget must be at least 8 bytes".into());
        }
        let backends = wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL;
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });
        let mut adapters: Vec<_> = instance
            .enumerate_adapters(backends)
            .into_iter()
            .filter(|a| {
                matches!(
                    a.get_info().device_type,
                    wgpu::DeviceType::DiscreteGpu
                        | wgpu::DeviceType::IntegratedGpu
                        | wgpu::DeviceType::VirtualGpu
                )
            })
            .collect();
        adapters.sort_by_key(|a| {
            let info = a.get_info();
            let api = match info.backend {
                wgpu::Backend::Vulkan => 0,
                wgpu::Backend::Metal => 1,
                _ => 2,
            };
            (api, info.vendor, info.device, info.name)
        });
        if ordinal >= adapters.len() {
            return Err(format!(
                "Resident adapter ordinal {ordinal} unavailable; {} hardware API/adapter pairs found; no CPU fallback",
                adapters.len()
            ));
        }
        let adapter = adapters.remove(ordinal);
        let info = adapter.get_info();
        let details = AdapterDetails {
            ordinal,
            name: info.name,
            graphics_api: format!("{:?}", info.backend).to_lowercase(),
            vendor_id: info.vendor,
            device_id: info.device,
            device_type: format!("{:?}", info.device_type),
        };
        let available = adapter.limits();
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: available.max_storage_buffer_binding_size,
            max_buffer_size: available.max_buffer_size,
            max_compute_workgroups_per_dimension: available.max_compute_workgroups_per_dimension,
            max_storage_buffers_per_shader_stage: 7,
            ..wgpu::Limits::default()
        };
        if available.max_storage_buffers_per_shader_stage < 7
            || available.max_compute_invocations_per_workgroup < 256
            || available.max_compute_workgroup_size_x < 64
            || available.max_compute_workgroup_size_y < 16
            || available.max_uniform_buffer_binding_size < 768
        {
            return Err(
                "Selected adapter cannot execute resident portable kernels; no CPU fallback".into(),
            );
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Neura resident portable-f32-v1"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| format!("Resident device request failed: {e}; no CPU fallback"))?;
        device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let entries: Vec<_> = (0..6)
            .map(|i| binding(i, Some(true)))
            .chain([binding(6, Some(false)), binding(7, None)])
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Neura resident operands"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Neura resident pipeline layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Neura resident kernels"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let mut pipelines = HashMap::new();
        for &entry in ENTRIES {
            pipelines.insert(
                entry,
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                }),
            );
        }
        let finite_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Neura linear CE finite checks"),
            source: wgpu::ShaderSource::Wgsl(LINEAR_VALIDATE_SHADER.into()),
        });
        pipelines.insert(
            "linear_ce_validate",
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("linear_ce_validate"),
                layout: Some(&pipeline_layout),
                module: &finite_module,
                entry_point: Some("linear_ce_validate"),
                compilation_options: Default::default(),
                cache: None,
            }),
        );
        let validation_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Neura integer bounds layout"),
            entries: &[
                binding(0, Some(true)),
                binding(1, Some(false)),
                binding(2, None),
            ],
        });
        let validation_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Neura integer bounds pipeline"),
                bind_group_layouts: &[&validation_layout],
                push_constant_ranges: &[],
            });
        let validation_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Neura integer bounds"),
            source: wgpu::ShaderSource::Wgsl(VALIDATE_SHADER.into()),
        });
        let validation_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Neura integer bounds"),
                layout: Some(&validation_pipeline_layout),
                module: &validation_module,
                entry_point: Some("validate_ids"),
                compilation_options: Default::default(),
                cache: None,
            });
        let accounting = Arc::new(Accounting::new(max_live_bytes));
        let lease = accounting.reserve(8)?;
        let dummy = Arc::new(GpuStorage {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Neura empty operand"),
                size: 8,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            logical_bytes: 8,
            _lease: lease,
        });
        let polling = device.poll(wgpu::PollType::Wait);
        let validation = pollster::block_on(device.pop_error_scope());
        let memory = pollster::block_on(device.pop_error_scope());
        polling.map_err(|e| e.to_string())?;
        if let Some(e) = validation.or(memory) {
            return Err(format!("Resident pipeline initialization failed: {e}"));
        }
        Ok(Self {
            id: next_backend_id(),
            device,
            queue,
            adapter: details,
            pipelines,
            layout,
            validation_pipeline,
            validation_layout,
            dummy,
            accounting,
            commands: Arc::new(Mutex::new(())),
            operation_limit: max_live_bytes,
        })
    }
    pub fn adapter(&self) -> &AdapterDetails {
        &self.adapter
    }
    pub fn max_tensor_bytes(&self) -> u64 {
        let limits = self.device.limits();
        limits
            .max_buffer_size
            .min(u64::from(limits.max_storage_buffer_binding_size))
    }
    fn storage<'a>(&self, t: &'a RawTensor) -> Result<&'a GpuStorage> {
        if t.backend_id != self.id {
            return Err("Resident tensor belongs to another backend".into());
        }
        let storage = t
            .storage
            .as_any()
            .downcast_ref::<GpuStorage>()
            .ok_or("Resident tensor does not contain a GPU buffer")?;
        if t.spec.bytes()? != storage.logical_bytes {
            return Err("Resident tensor storage/shape mismatch".into());
        }
        Ok(storage)
    }
    fn allocate(&self, bytes: usize, usage: wgpu::BufferUsages) -> Result<Arc<GpuStorage>> {
        let allocated = (bytes as u64).max(4);
        let limit = if usage.contains(wgpu::BufferUsages::STORAGE) {
            self.max_tensor_bytes()
        } else {
            self.device.limits().max_buffer_size
        };
        if allocated > limit {
            return Err(format!(
                "Resident buffer needs {allocated} bytes; adapter binding/buffer limit is {limit}; tensor sharding is not implemented"
            ));
        }
        let lease = self
            .accounting
            .reserve_limited(allocated, self.operation_limit)?;
        Ok(Arc::new(GpuStorage {
            buffer: self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Neura resident buffer"),
                size: allocated,
                usage,
                mapped_at_creation: false,
            }),
            logical_bytes: bytes,
            _lease: lease,
        }))
    }
    fn tensor(&self, spec: &TensorSpec) -> Result<RawTensor> {
        Parameters::new(&[], spec)?;
        let storage = self.allocate(
            spec.bytes()?,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        )?;
        Ok(RawTensor {
            storage,
            spec: spec.clone(),
            backend_id: self.id,
        })
    }
    fn scoped<T>(&self, operation: impl FnOnce() -> Result<T>) -> Result<T> {
        let _lock = self
            .commands
            .lock()
            .map_err(|_| "Resident command lock poisoned")?;
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(operation))
            .unwrap_or_else(|_| Err("Resident GPU command panicked; no CPU fallback".into()));
        let poll = self.device.poll(wgpu::PollType::Wait);
        let validation = pollster::block_on(self.device.pop_error_scope());
        let memory = pollster::block_on(self.device.pop_error_scope());
        poll.map_err(|e| format!("Resident synchronization failed: {e}"))?;
        if let Some(e) = validation.or(memory) {
            return Err(format!("Resident GPU command failed: {e}; no CPU fallback"));
        }
        result
    }
    fn submit(&self, encoder: wgpu::CommandEncoder) -> Result<()> {
        self.queue.submit([encoder.finish()]);
        self.device
            .poll(wgpu::PollType::Wait)
            .map_err(|e| e.to_string())?;
        Ok(())
    }
    fn upload(&self, storage: &GpuStorage, offset: u64, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        // Explicit staging makes upload workspace visible to both the session
        // cap and this immutable per-call allocation handle.
        let staging = self.allocate(
            bytes.len(),
            wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
        )?;
        let slice = staging.buffer.slice(..bytes.len() as u64);
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Write, move |result| {
            let _ = sender.send(result);
        });
        self.device
            .poll(wgpu::PollType::Wait)
            .map_err(|e| e.to_string())?;
        receiver
            .recv_timeout(Duration::from_secs(30))
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let mut mapped = slice.get_mapped_range_mut();
        mapped.copy_from_slice(bytes);
        drop(mapped);
        staging.buffer.unmap();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Neura accounted upload"),
            });
        encoder.copy_buffer_to_buffer(
            &staging.buffer,
            0,
            &storage.buffer,
            offset,
            bytes.len() as u64,
        );
        self.submit(encoder)?;
        self.accounting
            .uploaded
            .fetch_add(bytes.len() as u64, Ordering::Relaxed);
        Ok(())
    }
    fn read_bytes(&self, storage: &GpuStorage, offset: usize, length: usize) -> Result<Vec<u8>> {
        if length == 0 {
            return Ok(vec![]);
        }
        if offset
            .checked_add(length)
            .is_none_or(|end| end > storage.logical_bytes)
            || !offset.is_multiple_of(4)
            || !length.is_multiple_of(4)
        {
            return Err("Resident read range invalid".into());
        }
        let staging = self.allocate(
            length,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        )?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Neura explicit readback"),
            });
        encoder.copy_buffer_to_buffer(
            &storage.buffer,
            offset as u64,
            &staging.buffer,
            0,
            length as u64,
        );
        self.queue.submit([encoder.finish()]);
        let slice = staging.buffer.slice(..length as u64);
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.device
            .poll(wgpu::PollType::Wait)
            .map_err(|e| e.to_string())?;
        receiver
            .recv_timeout(Duration::from_secs(30))
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let mapped = slice.get_mapped_range();
        let bytes = mapped.to_vec();
        drop(mapped);
        staging.buffer.unmap();
        self.accounting
            .downloaded
            .fetch_add(length as u64, Ordering::Relaxed);
        Ok(bytes)
    }
    fn dispatch(
        &self,
        entry: &str,
        inputs: &[RawTensor],
        out: &RawTensor,
        mut p: Parameters,
        groups: usize,
    ) -> Result<()> {
        if groups == 0 {
            return Ok(());
        }
        if inputs.len() > 6 {
            return Err("Resident dispatch operand limit exceeded".into());
        }
        let shape = dispatch_shape(
            groups,
            self.device.limits().max_compute_workgroups_per_dimension,
        )?;
        p.0[2] = shape[0];
        let bytes = p.bytes();
        let uniform = self.allocate(
            bytes.len(),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;
        self.upload(&uniform, 0, &bytes)?;
        let mut entries = Vec::with_capacity(8);
        for i in 0..6 {
            let storage = if i < inputs.len() {
                self.storage(&inputs[i])?
            } else {
                &self.dummy
            };
            entries.push(wgpu::BindGroupEntry {
                binding: i as u32,
                resource: storage.buffer.as_entire_binding(),
            });
        }
        entries.push(wgpu::BindGroupEntry {
            binding: 6,
            resource: self.storage(out)?.buffer.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 7,
            resource: uniform.buffer.as_entire_binding(),
        });
        let bindings = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Neura resident operands"),
            layout: &self.layout,
            entries: &entries,
        });
        let pipeline = self
            .pipelines
            .get(entry)
            .ok_or("Unknown resident entrypoint")?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(entry) });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(entry),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bindings, &[]);
            pass.dispatch_workgroups(shape[0], shape[1], shape[2]);
        }
        self.submit(encoder)?;
        self.accounting.dispatches.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    fn validate_ids(&self, ids: &RawTensor, classes: usize, ignore: Option<i64>) -> Result<()> {
        let count = ids.spec.elements()?;
        if count == 0 {
            return Ok(());
        }
        let shape = dispatch_shape(
            count.div_ceil(64),
            self.device.limits().max_compute_workgroups_per_dimension,
        )?;
        let sentinel = words_i64(ignore.unwrap_or(0));
        let words = [
            u32_checked(count)?,
            u32_checked(classes)?,
            sentinel[0],
            sentinel[1],
            u32::from(ignore.is_some()),
            shape[0],
            0,
            0,
        ];
        let bytes: Vec<_> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
        let flag = self.allocate(
            4,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )?;
        let uniform = self.allocate(
            bytes.len(),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;
        self.upload(&uniform, 0, &bytes)?;
        let bindings = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Neura exact integer validation"),
            layout: &self.validation_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.storage(ids)?.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: flag.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform.buffer.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Neura token validation"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Neura token validation"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.validation_pipeline);
            pass.set_bind_group(0, &bindings, &[]);
            pass.dispatch_workgroups(shape[0], shape[1], 1);
        }
        self.submit(encoder)?;
        self.accounting.dispatches.fetch_add(1, Ordering::Relaxed);
        let bytes = self.read_bytes(&flag, 0, 4)?;
        if u32::from_le_bytes(bytes.try_into().map_err(|_| "Invalid token status size")?) != 0 {
            return Err(format!(
                "Token ID outside [0,{classes}) and not equal to ignore_index"
            ));
        }
        Ok(())
    }

    fn execute_inner(
        &self,
        kernel: &Kernel,
        inputs: &[RawTensor],
        output: &TensorSpec,
    ) -> Result<RawTensor> {
        validate_kernel(kernel, inputs, output)?;
        for input in inputs {
            self.storage(input)?;
            Parameters::new(&[], &input.spec)?;
        }
        match kernel {
            Kernel::Embedding => self.validate_ids(&inputs[1], inputs[0].spec.shape[0], None)?,
            Kernel::EmbeddingBackward => self.validate_ids(&inputs[0], output.shape[0], None)?,
            Kernel::CrossEntropy { ignore_index }
            | Kernel::CrossEntropyBackward { ignore_index } => self.validate_ids(
                &inputs[1],
                *inputs[0].spec.shape.last().unwrap(),
                Some(*ignore_index),
            )?,
            _ => {}
        }
        let out = self.tensor(output)?;
        match kernel {
            Kernel::LinearCrossEntropy {
                chunk_size,
                ignore_index,
            } => {
                self.linear_cross_entropy(inputs, &out, *chunk_size, *ignore_index, None)?;
                return Ok(out);
            }
            Kernel::LinearCrossEntropyBackward {
                chunk_size,
                ignore_index,
                input,
            } => {
                self.linear_cross_entropy(inputs, &out, *chunk_size, *ignore_index, Some(*input))?;
                return Ok(out);
            }
            _ => {}
        }
        let count = output.elements()?;
        if count == 0 {
            return Ok(out);
        }
        if let Kernel::Concat { axis } = kernel {
            let inner = output.shape[axis + 1..].iter().product::<usize>() * output.dtype.bytes();
            let outer = output.shape[..*axis].iter().product::<usize>();
            let output_row = output.shape[*axis] * inner;
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Neura resident concat"),
                });
            let mut offset = 0usize;
            for input in inputs {
                let row = input.spec.shape[*axis] * inner;
                if row != 0 {
                    for batch in 0..outer {
                        encoder.copy_buffer_to_buffer(
                            &self.storage(input)?.buffer,
                            (batch * row) as u64,
                            &self.storage(&out)?.buffer,
                            (batch * output_row + offset) as u64,
                            row as u64,
                        );
                    }
                }
                offset += row;
            }
            self.submit(encoder)?;
            return Ok(out);
        }
        let mut p = Parameters::new(inputs, output)?;
        let mut entry = "elementwise";
        let mut groups = count.div_ceil(64);
        match kernel {
            Kernel::Fill { value } => {
                p.0[0] = 0;
                p.0[4] = value.to_bits();
            }
            Kernel::Binary(op) => {
                p.0[0] = 1;
                p.0[4] = match op {
                    BinaryOp::Add => 0,
                    BinaryOp::Sub => 1,
                    BinaryOp::Mul => 2,
                    BinaryOp::Div => 3,
                };
            }
            Kernel::Unary(op) | Kernel::UnaryBackward(op) => {
                p.0[0] = if matches!(kernel, Kernel::Unary(_)) {
                    2
                } else {
                    3
                };
                p.0[4] = match op {
                    UnaryOp::Neg => 0,
                    UnaryOp::Exp => 1,
                    UnaryOp::Log => 2,
                    UnaryOp::Sqrt => 3,
                    UnaryOp::Rsqrt => 4,
                    UnaryOp::Tanh => 5,
                    UnaryOp::Relu => 6,
                    UnaryOp::Silu => 7,
                    UnaryOp::Abs => 8,
                    UnaryOp::Bf16Round => 9,
                };
            }
            Kernel::Broadcast => p.0[0] = 4,
            Kernel::SumTo => p.0[0] = 5,
            Kernel::Transpose { axis1, axis2 } => {
                p.0[0] = 6;
                p.0[4] = u32_checked(8 - output.shape.len() + axis1)?;
                p.0[5] = u32_checked(8 - output.shape.len() + axis2)?;
            }
            Kernel::Narrow { axis, start } | Kernel::NarrowBackward { axis, start } => {
                p.0[0] = if matches!(kernel, Kernel::Narrow { .. }) {
                    7
                } else {
                    8
                };
                p.0[4] = u32_checked(8 - output.shape.len() + axis)?;
                p.0[5] = u32_checked(*start)?;
            }
            Kernel::Reduce { op, axis, .. } => {
                if axis.is_none() {
                    self.reduce_whole(&inputs[0], &out, *op)?;
                    return Ok(out);
                }
                entry = "reduce_axis";
                groups = count;
                p.0[0] = 9;
                p.0[4] = match op {
                    ReduceOp::Sum => 0,
                    ReduceOp::Mean => 1,
                    ReduceOp::MaxAbs => 2,
                    ReduceOp::AllFinite => 3,
                };
                p.0[5] = u32_checked(axis.map_or(inputs[0].spec.elements()?, |axis| {
                    inputs[0].spec.shape[axis]
                }))?;
                p.0[6] = u32_checked(
                    axis.map_or(1, |axis| inputs[0].spec.shape[axis + 1..].iter().product()),
                )?;
            }
            Kernel::Embedding => p.0[0] = 10,
            Kernel::EmbeddingBackward => {
                self.embedding_backward(inputs, &out)?;
                return Ok(out);
            }
            Kernel::Rope {
                offset,
                theta,
                inverse,
            } => {
                p.0[0] = 11;
                p.0[4] = u32_checked(output.shape[3])?;
                p.0[5] = u32_checked(output.shape[2])?;
                p.0[6] = u32_checked(*offset)?;
                p.0[7] = theta.to_bits();
                p.0[8] = u32::from(*inverse);
            }
            Kernel::LayerNorm { eps }
            | Kernel::LayerNormBackward { eps }
            | Kernel::RmsNorm { eps }
            | Kernel::RmsNormBackward { eps } => {
                entry = "norm";
                let width = *output.shape.last().unwrap();
                groups = count / width;
                p.0[4] = u32_checked(width)?;
                p.0[5] = u32::from(matches!(
                    kernel,
                    Kernel::RmsNorm { .. } | Kernel::RmsNormBackward { .. }
                ));
                p.0[6] = eps.to_bits();
                p.0[7] = u32::from(inputs.len() == 2);
            }
            Kernel::Matmul => {
                entry = "matmul";
                let rank = output.shape.len();
                let m = output.shape[rank - 2];
                let n = output.shape[rank - 1];
                let k = *inputs[0].spec.shape.last().unwrap();
                let batches = output.shape[..rank - 2].iter().product::<usize>();
                p.0[4] = u32_checked(m)?;
                p.0[5] = u32_checked(k)?;
                p.0[6] = u32_checked(n)?;
                p.0[7] = u32_checked(batches)?;
                groups = batches
                    .checked_mul(m.div_ceil(16))
                    .and_then(|v| v.checked_mul(n.div_ceil(16)))
                    .ok_or("Matmul dispatch overflow")?;
            }
            Kernel::LogSoftmax { axis } => {
                entry = "log_softmax";
                let width = output.shape[*axis];
                groups = count / width;
                p.0[4] = u32_checked(width)?;
                p.0[5] = u32_checked(output.shape[axis + 1..].iter().product())?;
            }
            Kernel::CountValid { ignore_index } => {
                entry = "count_valid";
                groups = 1;
                let sentinel = words_i64(*ignore_index);
                p.0[4] = sentinel[0];
                p.0[5] = sentinel[1];
            }
            Kernel::CrossEntropy { ignore_index }
            | Kernel::CrossEntropyBackward { ignore_index } => {
                self.cross_entropy(inputs, &out, *ignore_index, inputs.len() == 3)?;
                return Ok(out);
            }
            Kernel::Attention { causal }
            | Kernel::AttentionBackward { causal, .. }
            | Kernel::GroupedAttention { causal }
            | Kernel::GroupedAttentionBackward { causal, .. } => {
                let q = &inputs[0].spec.shape;
                let k = &inputs[1].spec.shape;
                let v = &inputs[2].spec.shape;
                p.0[4] = u32_checked(q[2])?;
                p.0[5] = u32_checked(k[2])?;
                p.0[6] = u32_checked(q[3])?;
                p.0[7] = u32_checked(v[3])?;
                p.0[8] = u32::from(*causal);
                p.0[9] = u32_checked(q[0] * q[1])?;
                p.0[11] = u32_checked(q[1])?;
                p.0[12] = u32_checked(k[1])?;
                if let Kernel::AttentionBackward { input, .. }
                | Kernel::GroupedAttentionBackward { input, .. } = kernel
                {
                    let aux = self.tensor(&TensorSpec {
                        shape: vec![q[0] * q[1] * q[2], 3],
                        dtype: DType::F32,
                    })?;
                    let mut ap = p.clone();
                    ap.spec(6, &aux.spec)?;
                    self.dispatch("attention_aux", inputs, &aux, ap, q[0] * q[1] * q[2])?;
                    let mut all = inputs.to_vec();
                    all.push(aux);
                    p.spec(4, &all[4].spec)?;
                    p.0[10] = u32_checked(*input)?;
                    groups = if *input == 0 {
                        q[0] * q[1] * q[2]
                    } else {
                        k[0] * k[1] * k[2]
                    };
                    self.dispatch("attention_backward", &all, &out, p, groups)?;
                    return Ok(out);
                }
                entry = "attention";
                groups = q[0] * q[1] * q[2];
            }
            Kernel::Concat { .. }
            | Kernel::LinearCrossEntropy { .. }
            | Kernel::LinearCrossEntropyBackward { .. } => unreachable!(),
        }
        self.dispatch(entry, inputs, &out, p, groups)?;
        Ok(out)
    }

    fn reduce_whole(&self, input: &RawTensor, out: &RawTensor, op: ReduceOp) -> Result<()> {
        let mut current = input.clone();
        let mut mode = match op {
            ReduceOp::Sum => 0,
            ReduceOp::Mean => 1,
            ReduceOp::MaxAbs => 2,
            ReduceOp::AllFinite => 3,
        };
        let denominator = input.spec.elements()?;
        loop {
            let groups = current.spec.elements()?.div_ceil(4096).max(1);
            let next = if groups == 1 {
                out.clone()
            } else {
                self.tensor(&TensorSpec {
                    shape: vec![groups],
                    dtype: DType::F32,
                })?
            };
            let mut p = Parameters::new(std::slice::from_ref(&current), &next.spec)?;
            p.0[4] = mode;
            p.0[5] = u32_checked(denominator)?;
            self.dispatch(
                "reduce_blocks",
                std::slice::from_ref(&current),
                &next,
                p,
                groups,
            )?;
            if groups == 1 {
                return Ok(());
            }
            current = next;
            if mode == 1 {
                mode = 0;
            } else if mode == 3 {
                mode = 4;
            }
        }
    }

    /// Constant-memory finite scan. Only a four-byte diagnostic status is read
    /// by the host; operands, projections and derivatives remain on the device.
    fn linear_ce_validate_finite(
        &self,
        inputs: &[RawTensor],
        output_only: bool,
        backward: bool,
    ) -> Result<()> {
        let count = if output_only {
            inputs[0].spec.elements()?
        } else {
            inputs[..3]
                .iter()
                .map(|t| t.spec.elements())
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .max()
                .unwrap_or(0)
                .max(usize::from(backward))
        };
        if count == 0 {
            return Ok(());
        }
        let flag = self.tensor(&TensorSpec {
            shape: vec![],
            dtype: DType::F32,
        })?;
        let mut p = Parameters::new(inputs, &flag.spec)?;
        p.0[1] = u32_checked(count)?;
        p.0[4] = u32::from(output_only);
        p.0[5] = u32::from(backward);
        self.dispatch("linear_ce_validate", inputs, &flag, p, count.div_ceil(64))?;
        let bytes = self.read_bytes(self.storage(&flag)?, 0, 4)?;
        let flags = u32::from_le_bytes(
            bytes
                .try_into()
                .map_err(|_| "Invalid linear CE status size")?,
        );
        if flags != 0 {
            let message = if output_only {
                "gradient"
            } else if flags & 1 != 0 {
                "hidden input"
            } else if flags & 2 != 0 {
                "projection weight"
            } else if flags & 4 != 0 {
                "projection bias"
            } else {
                "upstream gradient"
            };
            return Err(format!(
                "Linear cross entropy {message} contains nonfinite values"
            ));
        }
        Ok(())
    }

    /// Fixed workspace beyond the public output: logits [R,C], online row
    /// statistics [R,4], 12-byte summary and bounded uniforms/upload staging.
    /// Projection is tiled once per chunk/pass. Gradients use matrix products,
    /// not a repeated feature dot inside each individual derivative element.
    fn linear_cross_entropy(
        &self,
        inputs: &[RawTensor],
        out: &RawTensor,
        chunk_size: usize,
        ignore_index: i64,
        backward: Option<usize>,
    ) -> Result<()> {
        let (rows, features, vocabulary) = linear_cross_entropy_shape(
            &inputs[0].spec.shape,
            &inputs[1].spec.shape,
            &inputs[2].spec.shape,
            &inputs[3].spec.shape,
            chunk_size,
        )?;
        self.linear_ce_validate_finite(inputs, false, backward.is_some())?;
        self.validate_ids(&inputs[3], vocabulary, Some(ignore_index))?;
        // WGPU buffers are zero-initialized. Empty batches still validate all
        // model inputs and scalar G before returning scalar/gradient zeros.
        if rows == 0 {
            return Ok(());
        }
        let capacity = chunk_size.min(vocabulary);
        let logits = self.tensor(&TensorSpec {
            shape: vec![rows, capacity],
            dtype: DType::F32,
        })?;
        let stats = self.tensor(&TensorSpec {
            shape: vec![rows, 4],
            dtype: DType::F32,
        })?;
        let summary = self.tensor(&TensorSpec {
            shape: vec![3],
            dtype: DType::F32,
        })?;
        let sentinel = words_i64(ignore_index);
        let parameters = |operands: &[RawTensor],
                          destination: &TensorSpec,
                          start: usize,
                          length: usize|
         -> Result<Parameters> {
            let mut p = Parameters::new(operands, destination)?;
            p.0[4] = u32_checked(rows)?;
            p.0[5] = u32_checked(features)?;
            p.0[6] = u32_checked(vocabulary)?;
            p.0[7] = u32_checked(capacity)?;
            p.0[8] = u32_checked(start)?;
            p.0[9] = u32_checked(length)?;
            p.0[10] = sentinel[0];
            p.0[11] = sentinel[1];
            Ok(p)
        };
        let tiles = |a: usize, b: usize| {
            a.div_ceil(16)
                .checked_mul(b.div_ceil(16))
                .ok_or_else(|| "Linear CE dispatch size overflow".to_owned())
        };
        let row_inputs = [logits.clone(), inputs[3].clone()];
        for start in (0..vocabulary).step_by(capacity) {
            let length = capacity.min(vocabulary - start);
            self.dispatch(
                "linear_ce_project",
                &inputs[..3],
                &logits,
                parameters(&inputs[..3], &logits.spec, start, length)?,
                tiles(rows, length)?,
            )?;
            self.dispatch(
                "linear_ce_rows",
                &row_inputs,
                &stats,
                parameters(&row_inputs, &stats.spec, start, length)?,
                rows,
            )?;
        }
        let summary_inputs = [stats.clone(), inputs[3].clone()];
        self.dispatch(
            "linear_ce_summary",
            &summary_inputs,
            &summary,
            parameters(&summary_inputs, &summary.spec, 0, capacity)?,
            1,
        )?;
        let bytes = self.read_bytes(self.storage(&summary)?, 8, 4)?;
        let flags = u32::from_le_bytes(
            bytes
                .try_into()
                .map_err(|_| "Invalid linear CE projection status size")?,
        );
        if flags & 1 != 0 {
            return Err("Linear cross entropy projection contains nonfinite values".into());
        }
        let Some(which) = backward else {
            if flags & 2 != 0 {
                return Err("Linear cross entropy loss is nonfinite".into());
            }
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Neura resident linear CE scalar"),
                });
            encoder.copy_buffer_to_buffer(
                &self.storage(&summary)?.buffer,
                0,
                &self.storage(out)?.buffer,
                0,
                4,
            );
            return self.submit(encoder);
        };
        let derivative_inputs = [
            stats.clone(),
            inputs[3].clone(),
            summary.clone(),
            inputs[4].clone(),
        ];
        for start in (0..vocabulary).step_by(capacity) {
            let length = capacity.min(vocabulary - start);
            self.dispatch(
                "linear_ce_project",
                &inputs[..3],
                &logits,
                parameters(&inputs[..3], &logits.spec, start, length)?,
                tiles(rows, length)?,
            )?;
            self.dispatch(
                "linear_ce_dlogits",
                &derivative_inputs,
                &logits,
                parameters(&derivative_inputs, &logits.spec, start, length)?,
                logits.spec.elements()?.div_ceil(64),
            )?;
            match which {
                0 => {
                    let operands = [logits.clone(), inputs[1].clone()];
                    self.dispatch(
                        "linear_ce_grad_hidden",
                        &operands,
                        out,
                        parameters(&operands, &out.spec, start, length)?,
                        tiles(rows, features)?,
                    )?;
                }
                1 => {
                    let operands = [inputs[0].clone(), logits.clone()];
                    self.dispatch(
                        "linear_ce_grad_weight",
                        &operands,
                        out,
                        parameters(&operands, &out.spec, start, length)?,
                        tiles(features, length)?,
                    )?;
                }
                2 => self.dispatch(
                    "linear_ce_grad_bias",
                    std::slice::from_ref(&logits),
                    out,
                    parameters(std::slice::from_ref(&logits), &out.spec, start, length)?,
                    length,
                )?,
                _ => return Err("Invalid linear CE gradient operand".into()),
            }
        }
        // Release the chunk workspace before the final status scan so it does
        // not artificially raise peak live memory for explicit validation.
        drop(derivative_inputs);
        drop(summary_inputs);
        drop(row_inputs);
        drop(logits);
        drop(stats);
        drop(summary);
        self.linear_ce_validate_finite(std::slice::from_ref(out), true, false)
    }

    fn cross_entropy(
        &self,
        inputs: &[RawTensor],
        out: &RawTensor,
        ignore: i64,
        backward: bool,
    ) -> Result<()> {
        let classes = *inputs[0].spec.shape.last().unwrap();
        let rows = inputs[1].spec.elements()?;
        let aux = self.tensor(&TensorSpec {
            shape: vec![rows, 3],
            dtype: DType::F32,
        })?;
        let sentinel = words_i64(ignore);
        let mut p = Parameters::new(&inputs[..2], &aux.spec)?;
        p.0[4] = u32_checked(classes)?;
        p.0[5] = sentinel[0];
        p.0[6] = sentinel[1];
        p.0[7] = u32_checked(rows)?;
        p.0[8] = u32::from(backward);
        self.dispatch("ce_rows", &inputs[..2], &aux, p, rows)?;
        if backward {
            let valid = self.tensor(&TensorSpec {
                shape: vec![],
                dtype: DType::F32,
            })?;
            let mut p = Parameters::new(std::slice::from_ref(&aux), &valid.spec)?;
            p.0[4] = u32_checked(rows)?;
            p.0[5] = 1;
            self.dispatch("ce_reduce", std::slice::from_ref(&aux), &valid, p, 1)?;
            let mut all = inputs.to_vec();
            all.push(aux);
            all.push(valid);
            let mut p = Parameters::new(&all, &out.spec)?;
            p.0[0] = 13;
            p.0[4] = u32_checked(classes)?;
            p.0[5] = sentinel[0];
            p.0[6] = sentinel[1];
            self.dispatch(
                "elementwise",
                &all,
                out,
                p,
                out.spec.elements()?.div_ceil(64),
            )
        } else {
            let mut p = Parameters::new(std::slice::from_ref(&aux), &out.spec)?;
            p.0[4] = u32_checked(rows)?;
            self.dispatch("ce_reduce", &[aux], out, p, 1)
        }
    }
    fn embedding_backward(&self, inputs: &[RawTensor], out: &RawTensor) -> Result<()> {
        let tokens = inputs[0].spec.elements()?;
        let padded = tokens
            .max(1)
            .checked_next_power_of_two()
            .ok_or("Embedding index workspace overflow")?;
        // I64-sized storage holds integer (ID, original position) pairs without
        // converting either word to f32. Sorting never aliases readonly inputs.
        let pairs = self.tensor(&TensorSpec {
            shape: vec![padded],
            dtype: DType::I64,
        })?;
        let mut p = Parameters::new(&inputs[..1], &pairs.spec)?;
        p.0[1] = u32_checked(padded)?;
        self.dispatch(
            "embedding_sort_init",
            &inputs[..1],
            &pairs,
            p,
            padded.div_ceil(64),
        )?;
        let mut stage = 2usize;
        while stage <= padded {
            let mut stride = stage / 2;
            while stride > 0 {
                let mut p = Parameters::new(&[], &pairs.spec)?;
                p.0[4] = u32_checked(stride)?;
                p.0[5] = u32_checked(stage)?;
                self.dispatch("embedding_sort_step", &[], &pairs, p, padded.div_ceil(64))?;
                stride /= 2;
            }
            stage = stage
                .checked_mul(2)
                .ok_or("Embedding sort stage overflow")?;
        }
        let ranges = self.tensor(&TensorSpec {
            shape: vec![out.spec.shape[0]],
            dtype: DType::I64,
        })?;
        let mut p = Parameters::new(std::slice::from_ref(&pairs), &ranges.spec)?;
        p.0[4] = u32_checked(tokens)?;
        self.dispatch(
            "embedding_ranges",
            std::slice::from_ref(&pairs),
            &ranges,
            p,
            out.spec.shape[0].div_ceil(64),
        )?;
        let all = [inputs[1].clone(), pairs, ranges];
        let mut p = Parameters::new(&all, &out.spec)?;
        p.0[4] = u32_checked(out.spec.shape[1])?;
        self.dispatch(
            "embedding_backward",
            &all,
            out,
            p,
            out.spec.elements()?.div_ceil(64),
        )
    }
}
impl Backend for WgpuBackend {
    fn with_memory_limit(&self, max_live_bytes: u64) -> Arc<dyn Backend> {
        Arc::new(Self {
            operation_limit: max_live_bytes,
            ..self.clone()
        })
    }
    fn id(&self) -> u64 {
        self.id
    }
    fn name(&self) -> &str {
        "wgpu-resident/portable-f32-v1"
    }
    fn upload_host(&self, data: &HostData, spec: &TensorSpec) -> Result<RawTensor> {
        if data.dtype() != spec.dtype || data.len() != spec.elements()? {
            return Err("Resident upload dtype/shape mismatch".into());
        }
        self.scoped(|| {
            let out = self.tensor(spec)?;
            let storage = self.storage(&out)?;
            match data {
                HostData::F32(values) => {
                    for (chunk, values) in values.chunks(CHUNK_BYTES / 4).enumerate() {
                        let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
                        self.upload(storage, (chunk * CHUNK_BYTES) as u64, &bytes)?;
                    }
                }
                HostData::I64(values) => {
                    for (chunk, values) in values.chunks(CHUNK_BYTES / 8).enumerate() {
                        let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
                        self.upload(storage, (chunk * CHUNK_BYTES) as u64, &bytes)?;
                    }
                }
            }
            Ok(out)
        })
    }
    fn upload_reader(&self, spec: &TensorSpec, reader: &mut dyn Read) -> Result<RawTensor> {
        self.scoped(|| {
            let out = self.tensor(spec)?;
            let storage = self.storage(&out)?;
            let bytes = spec.bytes()?;
            let mut chunk = vec![0u8; bytes.min(CHUNK_BYTES)];
            let mut offset = 0usize;
            while offset < bytes {
                let length = chunk.len().min(bytes - offset);
                reader
                    .read_exact(&mut chunk[..length])
                    .map_err(|e| format!("Resident streaming upload: {e}"))?;
                self.upload(storage, offset as u64, &chunk[..length])?;
                offset += length;
            }
            Ok(out)
        })
    }
    fn read_range(&self, tensor: &RawTensor, start: usize, count: usize) -> Result<HostData> {
        let elements = tensor.spec.elements()?;
        if start.checked_add(count).is_none_or(|end| end > elements) {
            return Err("Resident tensor read range exceeds shape".into());
        }
        self.scoped(|| {
            let storage = self.storage(tensor)?;
            let width = tensor.spec.dtype.bytes();
            let bytes = self.read_bytes(storage, start * width, count * width)?;
            Ok(match tensor.spec.dtype {
                DType::F32 => HostData::F32(
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|v| f32::from_le_bytes(*v))
                        .collect(),
                ),
                DType::I64 => HostData::I64(
                    bytes
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|v| i64::from_le_bytes(*v))
                        .collect(),
                ),
            })
        })
    }
    fn execute(
        &self,
        kernel: &Kernel,
        inputs: &[RawTensor],
        output: &TensorSpec,
    ) -> Result<RawTensor> {
        self.scoped(|| self.execute_inner(kernel, inputs, output))
    }
    fn stats(&self) -> BackendStats {
        self.accounting.stats()
    }
    fn synchronize(&self) -> Result<()> {
        self.scoped(|| Ok(()))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_resident_shaders_validate_without_any_adapter() {
        for (name, source) in [
            ("resident", SHADER),
            ("integer bounds", VALIDATE_SHADER),
            ("linear CE finite checks", LINEAR_VALIDATE_SHADER),
        ] {
            let module = wgpu::naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
            wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
            if name == "resident" {
                let names: Vec<_> = module
                    .entry_points
                    .iter()
                    .map(|e| e.name.as_str())
                    .collect();
                assert_eq!(names, ENTRIES);
            }
        }
    }
    #[test]
    fn memory_reservations_are_bounded_and_release_on_error() {
        let accounting = Arc::new(Accounting::new(24));
        let a = accounting.reserve(16).unwrap();
        assert!(accounting.reserve(9).is_err());
        assert_eq!(accounting.stats().live_bytes, 16);
        let b = accounting.reserve(8).unwrap();
        assert_eq!(accounting.stats().peak_bytes, 24);
        drop(a);
        drop(b);
        assert_eq!(accounting.stats().live_bytes, 0);
        assert!(accounting.reserve(u64::MAX).is_err());
    }
    #[test]
    fn metadata_preserves_integer_words_and_checks_dispatch_limits() {
        let p = Parameters::new(
            &[],
            &TensorSpec {
                shape: vec![2, 3, 5],
                dtype: DType::I64,
            },
        )
        .unwrap();
        assert_eq!(&p.0[159..162], &[2, 3, 5]);
        assert_eq!(p.0[170], 1);
        assert_eq!(words_i64(i64::MIN), [0, 0x80000000]);
        assert_eq!(words_i64(-100), [0xffffff9c, 0xffffffff]);
        assert!(dispatch_shape(65, 8).is_err());
        assert_eq!(dispatch_shape(64, 8).unwrap(), [8, 8, 1]);
        assert_eq!(dispatch_shape(9, 8).unwrap(), [8, 2, 1]);
    }
    #[test]
    fn metadata_rejects_unrepresentable_dimensions_even_with_empty_axes() {
        assert!(
            Parameters::new(
                &[],
                &TensorSpec {
                    shape: vec![0, u32::MAX as usize + 1],
                    dtype: DType::F32
                }
            )
            .is_err()
        );
    }
    #[test]
    fn per_call_workspace_reservations_use_atomic_shared_accounting() {
        let accounting = Arc::new(Accounting::new(128));
        let persistent = accounting.reserve(16).unwrap();
        let output = accounting.reserve_limited(16, 40).unwrap();
        assert!(accounting.reserve_limited(9, 40).is_err());
        let staging = accounting.reserve_limited(8, 40).unwrap();
        assert_eq!(accounting.stats().live_bytes, 40);
        assert!(accounting.reserve_limited(1, 40).is_err());
        drop(staging);
        drop(output);
        // A separate larger operation scope can use the original session cap.
        let large = accounting.reserve_limited(64, 128).unwrap();
        assert_eq!(accounting.stats().live_bytes, 80);
        drop(large);
        drop(persistent);
        assert_eq!(accounting.stats().live_bytes, 0);
    }
}
