//! Explicit hybrid execution: hardware matrix products, CPU tensor storage.
//! A failed GPU command is returned to the caller, never retried on CPU.
use crate::backend::{AdapterDetails, BackendStats};
use candle_core::{CpuStorage, CustomOp2, Layout, Shape, Tensor};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};
use wgpu::util::DeviceExt;

const SHADER: &str = r#"
struct Dimensions { rows: u32, inner: u32, columns: u32, batches: u32 }
@group(0) @binding(0) var<storage, read> left: array<f32>;
@group(0) @binding(1) var<storage, read> right: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> dims: Dimensions;
var<workgroup> left_tile: array<f32, 256>;
var<workgroup> right_tile: array<f32, 256>;

@compute @workgroup_size(16,16,1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = gid.y;
    let column = gid.x;
    let batch = gid.z;
    let local_index = lid.y * 16u + lid.x;
    var sum = 0.0;
    let tiles = (dims.inner + 15u) / 16u;
    for (var tile = 0u; tile < tiles; tile = tile + 1u) {
        let lk = tile * 16u + lid.x;
        let rk = tile * 16u + lid.y;
        left_tile[local_index] = 0.0;
        right_tile[local_index] = 0.0;
        if (row < dims.rows && lk < dims.inner) {
            left_tile[local_index] = left[(batch * dims.rows + row) * dims.inner + lk];
        }
        if (rk < dims.inner && column < dims.columns) {
            right_tile[local_index] = right[(batch * dims.inner + rk) * dims.columns + column];
        }
        workgroupBarrier();
        for (var k = 0u; k < 16u; k = k + 1u) {
            sum = sum + left_tile[lid.y * 16u + k] * right_tile[k * 16u + lid.x];
        }
        workgroupBarrier();
    }
    if (row < dims.rows && column < dims.columns && batch < dims.batches) {
        output[(batch * dims.rows + row) * dims.columns + column] = sum;
    }
}
"#;

#[derive(Debug)]
pub(crate) struct WgpuMatmul {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    adapter: AdapterDetails,
    // Error scopes belong to the device. Serialize command construction/readback
    // so concurrent calls cannot consume another call's error scope or mapping.
    commands: Mutex<()>,
    dispatches: AtomicU64,
    uploaded: AtomicU64,
    downloaded: AtomicU64,
}

impl WgpuMatmul {
    pub(crate) fn new(ordinal: usize) -> Result<Self, String> {
        let backends = wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL;
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });
        let mut adapters: Vec<_> = instance
            .enumerate_adapters(backends)
            .into_iter()
            .filter(|adapter| {
                matches!(
                    adapter.get_info().device_type,
                    wgpu::DeviceType::DiscreteGpu
                        | wgpu::DeviceType::IntegratedGpu
                        | wgpu::DeviceType::VirtualGpu
                )
            })
            .collect();
        // The ordinal identifies an API/adapter pair, not necessarily a unique
        // physical card. API preference is stable; no environment overrides.
        adapters.sort_by_key(|adapter| {
            let info = adapter.get_info();
            let api = match info.backend {
                wgpu::Backend::Vulkan => 0,
                wgpu::Backend::Metal => 1,
                _ => 2,
            };
            (api, info.vendor, info.device, info.name)
        });
        if ordinal >= adapters.len() {
            return Err(format!(
                "adapter ordinal {ordinal} is unavailable; {} hardware API/adapter pairs found (software CPU adapters are excluded)",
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
        let limits = wgpu::Limits::default().using_resolution(adapter.limits());
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Neura WGPU hybrid"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|error| error.to_string())?;
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Neura tiled f32 matmul"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Neura hybrid matmul"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            return Err(error.to_string());
        }
        Ok(Self {
            device,
            queue,
            pipeline,
            adapter: details,
            commands: Mutex::new(()),
            dispatches: AtomicU64::new(0),
            uploaded: AtomicU64::new(0),
            downloaded: AtomicU64::new(0),
        })
    }

    pub(crate) fn adapter(&self) -> &AdapterDetails {
        &self.adapter
    }
    pub(crate) fn stats(&self) -> BackendStats {
        BackendStats {
            gpu_matmul_dispatches: self.dispatches.load(Ordering::Relaxed),
            host_upload_bytes: self.uploaded.load(Ordering::Relaxed),
            host_download_bytes: self.downloaded.load(Ordering::Relaxed),
        }
    }

    fn multiply(
        &self,
        left: &[f32],
        right: &[f32],
        batch: usize,
        m: usize,
        k: usize,
        n: usize,
    ) -> candle_core::Result<Vec<f32>> {
        let fail = |message: String| {
            candle_core::Error::Msg(format!("WGPU hybrid matmul: {message}; no CPU retry"))
        };
        let count = batch
            .checked_mul(m)
            .and_then(|v| v.checked_mul(n))
            .ok_or_else(|| fail("output size overflow".into()))?;
        if count == 0 {
            return Ok(vec![]);
        }
        if k == 0 {
            return Ok(vec![0.0; count]);
        }
        let limits = self.device.limits();
        let buffer_limit = limits
            .max_buffer_size
            .min(u64::from(limits.max_storage_buffer_binding_size));
        for length in [left.len(), right.len(), count] {
            if (length as u64)
                .checked_mul(4)
                .is_none_or(|bytes| bytes > buffer_limit)
            {
                return Err(fail(format!(
                    "tensor exceeds selected adapter buffer limit {buffer_limit} bytes"
                )));
            }
        }
        let dimensions = [m, k, n, batch]
            .map(|value| u32::try_from(value).map_err(|_| fail("dimension exceeds u32".into())));
        let [m32, k32, n32, batch32] = dimensions;
        let [m32, k32, n32, batch32] = [m32?, k32?, n32?, batch32?];
        let dispatch = [n32.div_ceil(16), m32.div_ceil(16), batch32];
        if dispatch
            .iter()
            .any(|size| *size > limits.max_compute_workgroups_per_dimension)
        {
            return Err(fail(
                "dispatch exceeds selected adapter workgroup limits".into(),
            ));
        }
        let _lock = self
            .commands
            .lock()
            .map_err(|_| fail("command lock poisoned".into()))?;
        // CPU staging is explicit and sized to the logical tensor, including
        // strided/narrow views. All byte arithmetic was validated above.
        let left_bytes: Vec<u8> = left.iter().flat_map(|value| value.to_le_bytes()).collect();
        let right_bytes: Vec<u8> = right.iter().flat_map(|value| value.to_le_bytes()).collect();
        let dimension_bytes: Vec<u8> = [m32, k32, n32, batch32]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let left_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Neura lhs"),
                contents: &left_bytes,
                usage: wgpu::BufferUsages::STORAGE,
            });
        let right_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Neura rhs"),
                contents: &right_bytes,
                usage: wgpu::BufferUsages::STORAGE,
            });
        let dimensions_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Neura dimensions"),
                contents: &dimension_bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let output_size = count as u64 * 4;
        let output = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Neura result"),
            size: output_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Neura result readback"),
            size: output_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let bindings = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Neura matmul buffers"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: left_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: right_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: dimensions_buffer.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Neura matmul commands"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Neura matmul"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bindings, &[]);
            pass.dispatch_workgroups(dispatch[0], dispatch[1], dispatch[2]);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, output_size);
        self.queue.submit([encoder.finish()]);
        let slice = readback.slice(..);
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let polling = self.device.poll(wgpu::PollType::Wait);
        let validation = pollster::block_on(self.device.pop_error_scope());
        let memory = pollster::block_on(self.device.pop_error_scope());
        polling.map_err(|error| fail(error.to_string()))?;
        if let Some(error) = validation.or(memory) {
            return Err(fail(error.to_string()));
        }
        receiver
            .recv_timeout(std::time::Duration::from_secs(30))
            .map_err(|error| fail(error.to_string()))?
            .map_err(|error| fail(error.to_string()))?;
        let bytes = slice.get_mapped_range();
        let result: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect();
        drop(bytes);
        readback.unmap();
        self.dispatches.fetch_add(1, Ordering::Relaxed);
        self.uploaded.fetch_add(
            (left_bytes.len() + right_bytes.len() + dimension_bytes.len()) as u64,
            Ordering::Relaxed,
        );
        self.downloaded.fetch_add(output_size, Ordering::Relaxed);
        Ok(result)
    }
}

#[derive(Clone)]
struct HybridMatmul(Arc<WgpuMatmul>);

fn logical_f32(storage: &CpuStorage, layout: &Layout) -> candle_core::Result<Vec<f32>> {
    let CpuStorage::F32(values) = storage else {
        candle_core::bail!("hybrid matmul storage requires f32")
    };
    let mut output = Vec::with_capacity(layout.shape().elem_count());
    for linear in 0..layout.shape().elem_count() {
        let mut remainder = linear;
        let mut offset = layout.start_offset();
        for (&dimension, &stride) in layout.dims().iter().zip(layout.stride()).rev() {
            offset += (remainder % dimension) * stride;
            remainder /= dimension;
        }
        output.push(values[offset]);
    }
    Ok(output)
}

impl CustomOp2 for HybridMatmul {
    fn name(&self) -> &'static str {
        "neura_wgpu_hybrid_matmul"
    }

    fn cpu_fwd(
        &self,
        left: &CpuStorage,
        left_layout: &Layout,
        right: &CpuStorage,
        right_layout: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        let rank = left_layout.dims().len();
        let left_dims = left_layout.dims();
        let right_dims = right_layout.dims();
        if rank < 2
            || right_dims.len() != rank
            || left_dims[..rank - 2] != right_dims[..rank - 2]
            || left_dims[rank - 1] != right_dims[rank - 2]
        {
            candle_core::bail!(
                "hybrid matmul expects equal batch axes and matching contraction dimensions"
            )
        }
        let batch = left_dims[..rank - 2].iter().product();
        let (m, k, n) = (
            left_dims[rank - 2],
            left_dims[rank - 1],
            right_dims[rank - 1],
        );
        let left = logical_f32(left, left_layout)?;
        let right = logical_f32(right, right_layout)?;
        let values = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.0.multiply(&left, &right, batch, m, k, n)
        }))
        .map_err(|_| {
            candle_core::Error::Msg("WGPU command panicked; no CPU retry was performed".into())
        })??;
        let mut shape = left_dims.to_vec();
        shape[rank - 1] = n;
        Ok((CpuStorage::F32(values), Shape::from(shape)))
    }

    fn bwd(
        &self,
        left: &Tensor,
        right: &Tensor,
        _result: &Tensor,
        gradient: &Tensor,
    ) -> candle_core::Result<(Option<Tensor>, Option<Tensor>)> {
        let rank = left.rank();
        let right_t = right.transpose(rank - 2, rank - 1)?;
        let left_t = left.transpose(rank - 2, rank - 1)?;
        Ok((
            Some(matmul(&self.0, gradient, &right_t)?),
            Some(matmul(&self.0, &left_t, gradient)?),
        ))
    }
}

pub(crate) fn matmul(
    executor: &Arc<WgpuMatmul>,
    left: &Tensor,
    right: &Tensor,
) -> candle_core::Result<Tensor> {
    if !left.device().is_cpu() || !right.device().is_cpu() {
        candle_core::bail!("hybrid matrix executor requires CPU-backed session tensors")
    }
    let rank_left = left.rank();
    let rank_right = right.rank();
    if rank_left < 2 || rank_right < 2 || left.dims()[rank_left - 1] != right.dims()[rank_right - 2]
    {
        candle_core::bail!("hybrid matmul requires [...,M,K] @ [...,K,N]")
    }
    let batch = crate::tensor::broadcast_shape(
        &left.dims()[..rank_left - 2],
        &right.dims()[..rank_right - 2],
    )
    .ok_or_else(|| {
        candle_core::Error::Msg("hybrid matmul batch dimensions do not broadcast".into())
    })?;
    let mut left_shape = batch.clone();
    left_shape.extend_from_slice(&left.dims()[rank_left - 2..]);
    let mut right_shape = batch;
    right_shape.extend_from_slice(&right.dims()[rank_right - 2..]);
    let left = left.broadcast_as(left_shape)?;
    let right = right.broadcast_as(right_shape)?;
    left.apply_op2(&right, HybridMatmul(executor.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portable_shader_parses_and_validates_without_a_gpu() {
        let module = wgpu::naga::front::wgsl::parse_str(SHADER).unwrap();
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
        assert_eq!(module.entry_points.len(), 1);
        assert_eq!(module.entry_points[0].workgroup_size, [16, 16, 1]);
    }

    #[test]
    fn logical_upload_materializes_only_strided_view_elements() {
        let tensor = Tensor::from_vec(
            (0..12).map(|x| x as f32).collect::<Vec<_>>(),
            (3, 4),
            &candle_core::Device::Cpu,
        )
        .unwrap();
        let view = tensor.narrow(0, 1, 2).unwrap().transpose(0, 1).unwrap();
        let (storage, layout) = view.storage_and_layout();
        let candle_core::Storage::Cpu(storage) = &*storage else {
            unreachable!()
        };
        assert_eq!(
            logical_f32(storage, layout).unwrap(),
            vec![4.0, 8.0, 5.0, 9.0, 6.0, 10.0, 7.0, 11.0]
        );
    }
}
