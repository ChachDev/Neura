//! Independent scalar f32 executor for portable graph tests. No GPU probing.
//! This is a reference implementation, not a performance backend.
use super::kernel::*;
use std::{
    any::Any,
    io::Read,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};
#[derive(Debug)]
struct Tracking {
    limit: u64,
    live: AtomicU64,
    peak: AtomicU64,
    allocations: AtomicU64,
    dispatches: AtomicU64,
    upload: AtomicU64,
    download: AtomicU64,
}
#[derive(Debug)]
struct Reservation {
    tracking: Arc<Tracking>,
    bytes: u64,
}
impl Drop for Reservation {
    fn drop(&mut self) {
        self.tracking.live.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}
#[derive(Debug)]
struct CpuStorage {
    data: HostData,
    _reservation: Reservation,
}
impl Storage for CpuStorage {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn byte_len(&self) -> usize {
        self.data.len() * self.data.dtype().bytes()
    }
}
#[derive(Clone, Debug)]
pub struct ReferenceBackend {
    id: u64,
    operation_limit: u64,
    tracking: Arc<Tracking>,
}
pub type CpuBackend = ReferenceBackend;
impl Default for ReferenceBackend {
    fn default() -> Self {
        Self::new(2 * 1024 * 1024 * 1024)
    }
}
impl ReferenceBackend {
    pub fn new(max_live_bytes: u64) -> Self {
        Self {
            id: next_backend_id(),
            operation_limit: max_live_bytes,
            tracking: Arc::new(Tracking {
                limit: max_live_bytes,
                live: AtomicU64::new(0),
                peak: AtomicU64::new(0),
                allocations: AtomicU64::new(0),
                dispatches: AtomicU64::new(0),
                upload: AtomicU64::new(0),
                download: AtomicU64::new(0),
            }),
        }
    }
    fn reserve(&self, spec: &TensorSpec) -> Result<Reservation> {
        self.reserve_bytes(spec.bytes()? as u64)
    }
    fn reserve_bytes(&self, bytes: u64) -> Result<Reservation> {
        let limit = self.tracking.limit.min(self.operation_limit);
        let previous = self
            .tracking
            .live
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                n.checked_add(bytes).filter(|&n| n <= limit)
            })
            .map_err(|_| "Portable CPU live allocation limit exceeded")?;
        self.tracking
            .peak
            .fetch_max(previous + bytes, Ordering::Relaxed);
        Ok(Reservation {
            tracking: self.tracking.clone(),
            bytes,
        })
    }
    fn finish(
        &self,
        data: HostData,
        spec: &TensorSpec,
        reservation: Reservation,
    ) -> Result<RawTensor> {
        if data.len() != spec.elements()? || data.dtype() != spec.dtype {
            return Err("Reference output shape mismatch".into());
        }
        self.tracking.allocations.fetch_add(1, Ordering::Relaxed);
        Ok(RawTensor {
            storage: Arc::new(CpuStorage {
                data,
                _reservation: reservation,
            }),
            spec: spec.clone(),
            backend_id: self.id,
        })
    }
    fn data<'a>(&self, t: &'a RawTensor) -> Result<&'a HostData> {
        if t.backend_id != self.id {
            return Err("Tensor belongs to another backend".into());
        }
        let data = &t
            .storage
            .as_any()
            .downcast_ref::<CpuStorage>()
            .ok_or("Wrong portable CPU storage type")?
            .data;
        if t.spec.elements()? != data.len() || t.spec.dtype != data.dtype() {
            return Err("Tensor storage/shape mismatch".into());
        }
        Ok(data)
    }
}
impl Backend for ReferenceBackend {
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
        "portable-reference-cpu"
    }
    fn upload_host(&self, data: &HostData, spec: &TensorSpec) -> Result<RawTensor> {
        if data.len() != spec.elements()? || data.dtype() != spec.dtype {
            return Err("Host data does not match tensor".into());
        }
        let reservation = self.reserve(spec)?;
        let out = self.finish(data.clone(), spec, reservation)?;
        self.tracking
            .upload
            .fetch_add(spec.bytes()? as u64, Ordering::Relaxed);
        Ok(out)
    }
    fn upload_reader(&self, spec: &TensorSpec, reader: &mut dyn Read) -> Result<RawTensor> {
        let reservation = self.reserve(spec)?;
        let count = spec.elements()?;
        let data = match spec.dtype {
            DType::F32 => {
                let mut v = Vec::with_capacity(count);
                let mut bytes = [0; 4];
                for _ in 0..count {
                    reader.read_exact(&mut bytes).map_err(|e| e.to_string())?;
                    v.push(f32::from_le_bytes(bytes));
                }
                HostData::F32(v)
            }
            DType::I64 => {
                let mut v = Vec::with_capacity(count);
                let mut bytes = [0; 8];
                for _ in 0..count {
                    reader.read_exact(&mut bytes).map_err(|e| e.to_string())?;
                    v.push(i64::from_le_bytes(bytes));
                }
                HostData::I64(v)
            }
        };
        let out = self.finish(data, spec, reservation)?;
        self.tracking
            .upload
            .fetch_add(spec.bytes()? as u64, Ordering::Relaxed);
        Ok(out)
    }
    fn read_range(&self, t: &RawTensor, start: usize, count: usize) -> Result<HostData> {
        let data = self.data(t)?;
        let end = start
            .checked_add(count)
            .filter(|&end| end <= data.len())
            .ok_or("Readback range out of bounds")?;
        let _readback = self.reserve_bytes((count * t.spec.dtype.bytes()) as u64)?;
        let out = match data {
            HostData::F32(v) => HostData::F32(v[start..end].to_vec()),
            HostData::I64(v) => HostData::I64(v[start..end].to_vec()),
        };
        self.tracking
            .download
            .fetch_add((count * t.spec.dtype.bytes()) as u64, Ordering::Relaxed);
        Ok(out)
    }
    fn stats(&self) -> BackendStats {
        let t = &self.tracking;
        BackendStats {
            live_bytes: t.live.load(Ordering::Relaxed),
            peak_bytes: t.peak.load(Ordering::Relaxed),
            allocations: t.allocations.load(Ordering::Relaxed),
            dispatches: t.dispatches.load(Ordering::Relaxed),
            host_upload_bytes: t.upload.load(Ordering::Relaxed),
            host_download_bytes: t.download.load(Ordering::Relaxed),
        }
    }
    fn execute(
        &self,
        kernel: &Kernel,
        inputs: &[RawTensor],
        output: &TensorSpec,
    ) -> Result<RawTensor> {
        validate_kernel(kernel, inputs, output)?;
        let data = inputs
            .iter()
            .map(|t| self.data(t))
            .collect::<Result<Vec<_>>>()?;
        let reservation = self.reserve(output)?;
        let scratch_bytes = match kernel {
            Kernel::Attention { .. }
            | Kernel::AttentionBackward { .. }
            | Kernel::GroupedAttention { .. }
            | Kernel::GroupedAttentionBackward { .. } => (inputs[1].spec.shape[2] as u64)
                .checked_mul(8)
                .ok_or("Attention workspace size overflow")?,
            Kernel::LinearCrossEntropy { chunk_size, .. }
            | Kernel::LinearCrossEntropyBackward { chunk_size, .. } => {
                let rows = inputs[3].spec.elements()?;
                linear_cross_entropy_scratch_bytes(rows, inputs[1].spec.shape[1], *chunk_size)?
            }
            _ => 0,
        };
        let _scratch = self.reserve_bytes(scratch_bytes)?;
        let values = execute(kernel, inputs, &data, output)?;
        let out = self.finish(values, output, reservation)?;
        self.tracking.dispatches.fetch_add(1, Ordering::Relaxed);
        Ok(out)
    }
}
fn floats<'a>(data: &'a [&HostData], i: usize) -> &'a [f32] {
    match data[i] {
        HostData::F32(v) => v,
        _ => unreachable!("validated f32 input"),
    }
}
fn integers<'a>(data: &'a [&HostData], i: usize) -> &'a [i64] {
    match data[i] {
        HostData::I64(v) => v,
        _ => unreachable!("validated integer input"),
    }
}
fn unary(op: UnaryOp, x: f32) -> f32 {
    match op {
        UnaryOp::Neg => -x,
        UnaryOp::Exp => x.exp(),
        UnaryOp::Log => x.ln(),
        UnaryOp::Sqrt => x.sqrt(),
        UnaryOp::Rsqrt => 1.0 / x.sqrt(),
        UnaryOp::Tanh => x.tanh(),
        UnaryOp::Relu => {
            if x.is_nan() {
                x
            } else {
                x.max(0.0)
            }
        }
        UnaryOp::Silu => x / (1.0 + (-x).exp()),
        UnaryOp::Abs => x.abs(),
        UnaryOp::Bf16Round => {
            let bits = x.to_bits();
            if !x.is_finite() {
                x
            } else {
                f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff0000)
            }
        }
    }
}
fn unary_grad(op: UnaryOp, x: f32, y: f32, g: f32) -> f32 {
    g * match op {
        UnaryOp::Neg => -1.0,
        UnaryOp::Exp => y,
        UnaryOp::Log => 1.0 / x,
        UnaryOp::Sqrt => 0.5 / y,
        UnaryOp::Rsqrt => -0.5 * y * y * y,
        UnaryOp::Tanh => 1.0 - y * y,
        UnaryOp::Relu => {
            if x > 0.0 {
                1.0
            } else {
                0.0
            }
        }
        UnaryOp::Silu => {
            let s = 1.0 / (1.0 + (-x).exp());
            s * (1.0 + x * (1.0 - s))
        }
        UnaryOp::Abs => {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        UnaryOp::Bf16Round => 1.0,
    }
}
fn execute(
    kernel: &Kernel,
    inputs: &[RawTensor],
    data: &[&HostData],
    out: &TensorSpec,
) -> Result<HostData> {
    let n = out.elements()?;
    let s = |i: usize| inputs[i].spec.shape.as_slice();
    let copy_indices = |indices: Vec<usize>| -> HostData {
        match data[0] {
            HostData::F32(v) => HostData::F32(indices.into_iter().map(|i| v[i]).collect()),
            HostData::I64(v) => HostData::I64(indices.into_iter().map(|i| v[i]).collect()),
        }
    };
    let result = match kernel {
        Kernel::Fill { value } => vec![*value; n],
        Kernel::Binary(op) => {
            let a = floats(data, 0);
            let b = floats(data, 1);
            (0..n)
                .map(|i| {
                    let x = a[broadcast_index(i, &out.shape, s(0))];
                    let y = b[broadcast_index(i, &out.shape, s(1))];
                    match op {
                        BinaryOp::Add => x + y,
                        BinaryOp::Sub => x - y,
                        BinaryOp::Mul => x * y,
                        BinaryOp::Div => x / y,
                    }
                })
                .collect()
        }
        Kernel::Unary(op) => floats(data, 0).iter().map(|&x| unary(*op, x)).collect(),
        Kernel::UnaryBackward(op) => floats(data, 0)
            .iter()
            .zip(floats(data, 1))
            .zip(floats(data, 2))
            .map(|((&x, &y), &g)| unary_grad(*op, x, y, g))
            .collect(),
        Kernel::Broadcast => {
            return Ok(copy_indices(
                (0..n)
                    .map(|i| broadcast_index(i, &out.shape, s(0)))
                    .collect(),
            ));
        }
        Kernel::SumTo => {
            let mut values = vec![0.0; n];
            for (i, &x) in floats(data, 0).iter().enumerate() {
                values[broadcast_index(i, s(0), &out.shape)] += x;
            }
            values
        }
        Kernel::Matmul => {
            let a = floats(data, 0);
            let b = floats(data, 1);
            let (m, k, cols) = (
                s(0)[s(0).len() - 2],
                s(0)[s(0).len() - 1],
                s(1)[s(1).len() - 1],
            );
            let batch_shape = &out.shape[..out.shape.len() - 2];
            let batches = elements(batch_shape)?;
            let mut values = vec![0.0; n];
            for batch in 0..batches {
                let ai = broadcast_index(batch, batch_shape, &s(0)[..s(0).len() - 2]) * m * k;
                let bi = broadcast_index(batch, batch_shape, &s(1)[..s(1).len() - 2]) * k * cols;
                for row in 0..m {
                    for col in 0..cols {
                        let mut total = 0.0;
                        for inner in 0..k {
                            total += a[ai + row * k + inner] * b[bi + inner * cols + col];
                        }
                        values[(batch * m + row) * cols + col] = total;
                    }
                }
            }
            values
        }
        Kernel::Transpose { axis1, axis2 } => {
            let from = strides(s(0));
            let to = strides(&out.shape);
            return Ok(copy_indices(
                (0..n)
                    .map(|i| {
                        let mut index = 0;
                        for (axis, &stride) in to.iter().enumerate() {
                            let coord = (i / stride) % out.shape[axis];
                            let src = if axis == *axis1 {
                                *axis2
                            } else if axis == *axis2 {
                                *axis1
                            } else {
                                axis
                            };
                            index += coord * from[src];
                        }
                        index
                    })
                    .collect(),
            ));
        }
        Kernel::Narrow { axis, start } => {
            let inner = elements(&s(0)[axis + 1..])?;
            let src_axis = s(0)[*axis];
            let dst_axis = out.shape[*axis];
            return Ok(copy_indices(
                (0..n)
                    .map(|i| {
                        let outer = i / (dst_axis * inner);
                        let rem = i % (dst_axis * inner);
                        outer * src_axis * inner + start * inner + rem
                    })
                    .collect(),
            ));
        }
        Kernel::NarrowBackward { axis, start } => {
            let inner = elements(&s(0)[axis + 1..])?;
            let src_axis = s(0)[*axis];
            let dst_axis = out.shape[*axis];
            let mut values = vec![0.0; n];
            for (i, &value) in floats(data, 0).iter().enumerate() {
                let outer = i / (src_axis * inner);
                let rem = i % (src_axis * inner);
                values[outer * dst_axis * inner + start * inner + rem] = value;
            }
            values
        }
        Kernel::Concat { axis } => {
            let inner = elements(&out.shape[axis + 1..])?;
            let outer = elements(&out.shape[..*axis])?;
            if out.dtype == DType::I64 {
                let mut values = vec![0; n];
                for o in 0..outer {
                    let mut dest = o * out.shape[*axis] * inner;
                    for (i, input) in inputs.iter().enumerate() {
                        let width = input.spec.shape[*axis] * inner;
                        values[dest..dest + width]
                            .copy_from_slice(&integers(data, i)[o * width..(o + 1) * width]);
                        dest += width;
                    }
                }
                return Ok(HostData::I64(values));
            }
            let mut values = vec![0.0; n];
            for o in 0..outer {
                let mut dest = o * out.shape[*axis] * inner;
                for (i, input) in inputs.iter().enumerate() {
                    let width = input.spec.shape[*axis] * inner;
                    values[dest..dest + width]
                        .copy_from_slice(&floats(data, i)[o * width..(o + 1) * width]);
                    dest += width;
                }
            }
            values
        }
        Kernel::Reduce {
            op,
            axis,
            keepdim: _,
        } => {
            let values = floats(data, 0);
            let mut result = vec![if *op == ReduceOp::AllFinite { 1.0 } else { 0.0 }; n];
            let axis_size = axis.map_or(values.len(), |a| s(0)[a]);
            let inner = if let Some(a) = axis {
                elements(&s(0)[a + 1..])?
            } else {
                1
            };
            for (i, &x) in values.iter().enumerate() {
                let dest = if axis.is_some() {
                    i / (axis_size * inner) * inner + i % inner
                } else {
                    0
                };
                match op {
                    ReduceOp::Sum | ReduceOp::Mean => result[dest] += x,
                    ReduceOp::MaxAbs => {
                        result[dest] = if x.is_nan() || result[dest].is_nan() {
                            f32::NAN
                        } else {
                            result[dest].max(x.abs())
                        }
                    }
                    ReduceOp::AllFinite => {
                        if !x.is_finite() {
                            result[dest] = 0.0;
                        }
                    }
                }
            }
            if *op == ReduceOp::Mean {
                for value in &mut result {
                    *value /= axis_size as f32;
                }
            }
            result
        }
        Kernel::CountValid { ignore_index } => {
            return Ok(HostData::I64(vec![
                integers(data, 0)
                    .iter()
                    .filter(|&&id| id != *ignore_index)
                    .count() as i64,
            ]));
        }
        Kernel::Embedding => {
            let table = floats(data, 0);
            let ids = integers(data, 1);
            let (rows, width) = (s(0)[0], s(0)[1]);
            let mut result = Vec::with_capacity(n);
            for &id in ids {
                let row = usize::try_from(id)
                    .ok()
                    .filter(|&v| v < rows)
                    .ok_or("Embedding ID out of range")?;
                result.extend_from_slice(&table[row * width..(row + 1) * width]);
            }
            result
        }
        Kernel::EmbeddingBackward => {
            let ids = integers(data, 0);
            let grads = floats(data, 1);
            let (rows, width) = (out.shape[0], out.shape[1]);
            let mut result = vec![0.0; n];
            for (i, &id) in ids.iter().enumerate() {
                let row = usize::try_from(id)
                    .ok()
                    .filter(|&v| v < rows)
                    .ok_or("Embedding ID out of range")?;
                for d in 0..width {
                    result[row * width + d] += grads[i * width + d];
                }
            }
            result
        }
        Kernel::Rope {
            offset,
            theta,
            inverse,
        } => {
            let x = floats(data, 0);
            let shape = s(0);
            let mut result = vec![0.0; n];
            let width = shape[3];
            let time = shape[2];
            for i in (0..n).step_by(2) {
                let pair = (i % width) / 2;
                let position = (i / width) % time + offset;
                let angle = (position as f32) * theta.powf(-((2 * pair) as f32) / width as f32);
                let (sin, cos) = angle.sin_cos();
                let sin = if *inverse { -sin } else { sin };
                result[i] = x[i] * cos - x[i + 1] * sin;
                result[i + 1] = x[i] * sin + x[i + 1] * cos;
            }
            result
        }
        Kernel::LayerNorm { eps }
        | Kernel::RmsNorm { eps }
        | Kernel::LayerNormBackward { eps }
        | Kernel::RmsNormBackward { eps } => {
            let x = floats(data, 0);
            let width = *s(0).last().unwrap();
            let rms = matches!(
                kernel,
                Kernel::RmsNorm { .. } | Kernel::RmsNormBackward { .. }
            );
            let backward = inputs.len() == 2;
            let mut result = vec![0.0; n];
            for row in 0..x.len() / width {
                let v = &x[row * width..(row + 1) * width];
                let scale = v.iter().map(|v| v.abs()).fold(eps.sqrt(), f32::max);
                let mean = if rms {
                    0.0
                } else {
                    v[0] / scale
                        + v.iter()
                            .map(|&x| (x / scale - v[0] / scale) / width as f32)
                            .sum::<f32>()
                };
                let var = v
                    .iter()
                    .map(|&x| {
                        let z = x / scale - mean;
                        z * z / width as f32
                    })
                    .sum::<f32>();
                // Constant large LayerNorm rows have zero centered variance.
                // Keep epsilon in its original scale instead of underflowing
                // eps / scale^2 and producing 0/0.
                let (denominator, inverse) = if !rms && var == 0.0 {
                    (1.0, 1.0 / eps.sqrt())
                } else {
                    let denominator = (var + (eps / scale) / scale).sqrt();
                    (denominator, (1.0 / scale) / denominator)
                };
                if backward {
                    let g = &floats(data, 1)[row * width..(row + 1) * width];
                    let mg = if rms {
                        0.0
                    } else {
                        g.iter().map(|&g| g / width as f32).sum::<f32>()
                    };
                    let dot = g
                        .iter()
                        .zip(v)
                        .map(|(&g, &x)| g * ((x / scale - mean) / denominator) / width as f32)
                        .sum::<f32>();
                    for d in 0..width {
                        result[row * width + d] =
                            inverse * (g[d] - mg - ((v[d] / scale - mean) / denominator) * dot);
                    }
                } else {
                    for d in 0..width {
                        result[row * width + d] = (v[d] / scale - mean) / denominator;
                    }
                }
            }
            result
        }
        Kernel::LogSoftmax { axis } => {
            let x = floats(data, 0);
            let width = s(0)[*axis];
            let inner = elements(&s(0)[axis + 1..])?;
            let outer = x.len() / (width * inner);
            let mut result = vec![0.0; n];
            for o in 0..outer {
                for j in 0..inner {
                    let at = |d| o * width * inner + d * inner + j;
                    let max = (0..width)
                        .map(|d| x[at(d)])
                        .fold(f32::NEG_INFINITY, f32::max);
                    let logsum = (0..width).map(|d| (x[at(d)] - max).exp()).sum::<f32>().ln();
                    for d in 0..width {
                        result[at(d)] = (x[at(d)] - max) - logsum;
                    }
                }
            }
            result
        }
        Kernel::CrossEntropy { ignore_index } | Kernel::CrossEntropyBackward { ignore_index } => {
            let logits = floats(data, 0);
            let labels = integers(data, 1);
            let width = *s(0).last().unwrap();
            let valid = labels.iter().filter(|&&v| v != *ignore_index).count();
            let backward = inputs.len() == 3;
            let mut result = vec![0.0; n];
            let upstream = if backward { floats(data, 2)[0] } else { 1.0 };
            let mut total = 0.0;
            for (row, &label) in labels.iter().enumerate() {
                if label == *ignore_index {
                    continue;
                }
                let target = usize::try_from(label)
                    .ok()
                    .filter(|&v| v < width)
                    .ok_or("Cross entropy label out of range")?;
                let values = &logits[row * width..(row + 1) * width];
                let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum = values.iter().map(|&v| (v - max).exp()).sum::<f32>();
                if backward {
                    for d in 0..width {
                        result[row * width + d] = ((values[d] - max).exp() / sum
                            - if d == target { 1.0 } else { 0.0 })
                            * (upstream / valid as f32);
                    }
                } else {
                    total += ((max - values[target]) + sum.ln()) / valid as f32;
                }
            }
            if !backward {
                result[0] = total;
            }
            result
        }
        Kernel::Attention { causal }
        | Kernel::AttentionBackward { causal, .. }
        | Kernel::GroupedAttention { causal }
        | Kernel::GroupedAttentionBackward { causal, .. } => {
            attention(kernel, *causal, inputs, data, out)?
        }
        Kernel::LinearCrossEntropy {
            chunk_size,
            ignore_index,
        }
        | Kernel::LinearCrossEntropyBackward {
            chunk_size,
            ignore_index,
            ..
        } => linear_cross_entropy(kernel, *chunk_size, *ignore_index, inputs, data, out)?,
    };
    Ok(HostData::F32(result))
}

/// A reusable [rows,chunk] projection buffer plus four f32 statistics per row.
/// Backward reprojects each chunk once after recomputing normalizers, then
/// contracts dlogits with H or W: no per-output-channel projection recompute.
fn linear_cross_entropy(
    kernel: &Kernel,
    chunk_size: usize,
    ignore_index: i64,
    inputs: &[RawTensor],
    data: &[&HostData],
    out: &TensorSpec,
) -> Result<Vec<f32>> {
    let h = floats(data, 0);
    let w = floats(data, 1);
    let b = floats(data, 2);
    let labels = integers(data, 3);
    let rows = labels.len();
    let width = inputs[1].spec.shape[0];
    let vocabulary = inputs[1].spec.shape[1];
    let chunk = chunk_size.min(vocabulary);
    let backward = match kernel {
        Kernel::LinearCrossEntropyBackward { input, .. } => Some(*input),
        _ => None,
    };
    let upstream = if backward.is_some() {
        floats(data, 4)[0]
    } else {
        1.0
    };
    if !upstream.is_finite() || h.iter().chain(w).chain(b).any(|x| !x.is_finite()) {
        return Err("Linear cross entropy requires finite inputs".into());
    }
    for &label in labels {
        if label != ignore_index && usize::try_from(label).ok().is_none_or(|v| v >= vocabulary) {
            return Err("Linear cross entropy label out of range".into());
        }
    }
    let valid = labels
        .iter()
        .filter(|&&label| label != ignore_index)
        .count();
    let mut result = vec![0.0; out.elements()?];
    let mut scores = vec![
        0.0;
        rows.checked_mul(chunk)
            .ok_or("Linear CE workspace overflow")?
    ];
    // max and sum stay separate: max+log(sum) loses the normalizer when the
    // common logit offset is very large (for example equal logits at 1e30).
    let mut stats = vec![[f32::NEG_INFINITY, 0.0, 0.0, 0.0]; rows];
    let project = |start: usize, count: usize, scores: &mut [f32]| -> Result<()> {
        for row in 0..rows {
            for slot in 0..count {
                let column = start + slot;
                let mut dot = 0.0;
                for d in 0..width {
                    dot += h[row * width + d] * w[d * vocabulary + column];
                }
                let score = dot + b[column];
                if !score.is_finite() {
                    return Err("Linear cross entropy projected logits must be finite".into());
                }
                scores[row * chunk + slot] = score;
            }
        }
        Ok(())
    };
    for start in (0..vocabulary).step_by(chunk) {
        let count = chunk.min(vocabulary - start);
        project(start, count, &mut scores)?;
        for row in 0..rows {
            for slot in 0..count {
                let score = scores[row * chunk + slot];
                let state = &mut stats[row];
                if score > state[0] {
                    state[1] = state[1] * (state[0] - score).exp() + 1.0;
                    state[0] = score;
                } else {
                    state[1] += (score - state[0]).exp();
                }
                if labels[row] != ignore_index && labels[row] as usize == start + slot {
                    state[2] = score;
                }
            }
        }
    }
    if valid == 0 {
        return Ok(result);
    }
    if let Some(input) = backward {
        for start in (0..vocabulary).step_by(chunk) {
            let count = chunk.min(vocabulary - start);
            project(start, count, &mut scores)?;
            for row in 0..rows {
                for slot in 0..count {
                    let column = start + slot;
                    let at = row * chunk + slot;
                    scores[at] = if labels[row] == ignore_index {
                        0.0
                    } else {
                        ((scores[at] - stats[row][0]).exp() / stats[row][1]
                            - if labels[row] as usize == column {
                                1.0
                            } else {
                                0.0
                            })
                            * (upstream / valid as f32)
                    };
                }
            }
            for row in 0..rows {
                for slot in 0..count {
                    let column = start + slot;
                    let gradient = scores[row * chunk + slot];
                    match input {
                        0 => {
                            for d in 0..width {
                                result[row * width + d] += gradient * w[d * vocabulary + column];
                            }
                        }
                        1 => {
                            for d in 0..width {
                                result[d * vocabulary + column] += h[row * width + d] * gradient;
                            }
                        }
                        2 => result[column] += gradient,
                        _ => unreachable!("validated gradient index"),
                    }
                }
            }
        }
    } else {
        for (row, &label) in labels.iter().enumerate() {
            if label != ignore_index {
                let delta = stats[row][0] - stats[row][2];
                // Subtract first to preserve cancellation at large common
                // offsets. Only an overflowing difference needs early scaling.
                let scaled_delta = if delta.is_finite() {
                    delta / valid as f32
                } else {
                    stats[row][0] / valid as f32 - stats[row][2] / valid as f32
                };
                result[0] += scaled_delta + stats[row][1].ln() / valid as f32;
            }
        }
    }
    if result.iter().any(|x| !x.is_finite()) {
        return Err("Linear cross entropy result must be finite".into());
    }
    Ok(result)
}
/// O(K) row scratch only: no [Q,K] probability or gradient matrix.
fn attention(
    kernel: &Kernel,
    causal: bool,
    inputs: &[RawTensor],
    data: &[&HostData],
    out: &TensorSpec,
) -> Result<Vec<f32>> {
    let q = floats(data, 0);
    let k = floats(data, 1);
    let v = floats(data, 2);
    let shape = &inputs[0].spec.shape;
    let groups = shape[0] * shape[1];
    let queries = shape[2];
    let width = shape[3];
    let keys = inputs[1].spec.shape[2];
    let values = inputs[2].spec.shape[3];
    let scale = 1.0 / (width as f32).sqrt();
    let mut result = vec![0.0; out.elements()?];
    let backward = match kernel {
        Kernel::AttentionBackward { input, .. }
        | Kernel::GroupedAttentionBackward { input, .. } => Some(*input),
        _ => None,
    };
    let mut scores = vec![0.0; keys];
    let mut dp = vec![0.0; keys];
    let query_heads = shape[1];
    let kv_heads = inputs[1].spec.shape[1];
    for group in 0..groups {
        let kv_group =
            (group / query_heads) * kv_heads + (group % query_heads) / (query_heads / kv_heads);
        for query in 0..queries {
            let count = if causal { keys.min(query + 1) } else { keys };
            let qi = (group * queries + query) * width;
            let oi = (group * queries + query) * values;
            for (key, score) in scores.iter_mut().enumerate().take(count) {
                let ki = (kv_group * keys + key) * width;
                *score = (0..width).map(|d| q[qi + d] * k[ki + d]).sum::<f32>() * scale;
            }
            let max = scores[..count]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut total = 0.0;
            for p in &mut scores[..count] {
                *p = (*p - max).exp();
                total += *p;
            }
            for p in &mut scores[..count] {
                *p /= total;
            }
            if let Some(which) = backward {
                let g = floats(data, 3);
                let mut delta = 0.0;
                for key in 0..count {
                    let vi = (kv_group * keys + key) * values;
                    dp[key] = (0..values).map(|d| g[oi + d] * v[vi + d]).sum::<f32>();
                    delta += scores[key] * dp[key];
                }
                for key in 0..count {
                    let ki = (kv_group * keys + key) * width;
                    let vi = (kv_group * keys + key) * values;
                    let ds = scores[key] * (dp[key] - delta) * scale;
                    match which {
                        0 => {
                            for d in 0..width {
                                result[qi + d] += ds * k[ki + d];
                            }
                        }
                        1 => {
                            for d in 0..width {
                                result[ki + d] += ds * q[qi + d];
                            }
                        }
                        2 => {
                            for d in 0..values {
                                result[vi + d] += scores[key] * g[oi + d];
                            }
                        }
                        _ => unreachable!(),
                    }
                }
            } else {
                for (key, &score) in scores.iter().enumerate().take(count) {
                    let vi = (kv_group * keys + key) * values;
                    for d in 0..values {
                        result[oi + d] += score * v[vi + d];
                    }
                }
            }
        }
    }
    Ok(result)
}
