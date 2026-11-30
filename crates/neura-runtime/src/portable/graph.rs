//! Immutable tensors and reverse-mode AD for portable-f32-v1.
//! AD creates device operations. It never exports an intermediate tensor.
use super::kernel::*;
use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub max_tensor_elements: usize,
    pub max_total_elements: u64,
    pub max_matmul_work: u64,
    pub max_live_bytes: u64,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            max_tensor_elements: 4_194_304,
            max_total_elements: 268_435_456,
            max_matmul_work: 4_000_000_000,
            max_live_bytes: 2 * 1024 * 1024 * 1024,
        }
    }
}
#[derive(Debug)]
struct ContextInner {
    backend: Arc<dyn Backend>,
    limits: Limits,
    elements: AtomicU64,
    work: AtomicU64,
}
#[derive(Clone, Debug)]
pub struct Context(Arc<ContextInner>);
impl Context {
    pub fn new(backend: Arc<dyn Backend>) -> Self {
        Self(Arc::new(ContextInner {
            backend: backend.with_memory_limit(Limits::default().max_live_bytes),
            limits: Limits::default(),
            elements: AtomicU64::new(0),
            work: AtomicU64::new(0),
        }))
    }
    /// A new per-call budget, sharing the device and its globally accounted allocations.
    pub fn with_limits(&self, limits: Limits) -> Self {
        Self(Arc::new(ContextInner {
            backend: self.0.backend.with_memory_limit(limits.max_live_bytes),
            limits,
            elements: AtomicU64::new(0),
            work: AtomicU64::new(0),
        }))
    }
    pub fn backend(&self) -> &Arc<dyn Backend> {
        &self.0.backend
    }
    pub fn limits(&self) -> Limits {
        self.0.limits
    }
    pub fn stats(&self) -> BackendStats {
        self.0.backend.stats()
    }
    pub fn usage(&self) -> (u64, u64) {
        (
            self.0.elements.load(Ordering::Relaxed),
            self.0.work.load(Ordering::Relaxed),
        )
    }
    /// Charge logical resident input elements without allocating or counting
    /// the same storage bytes twice. Per-call limits still apply to live storage.
    pub fn charge_boundary(&self, elements: u64) -> Result<()> {
        if self.stats().live_bytes > self.0.limits.max_live_bytes {
            return Err("Portable live tensor memory budget exceeded".into());
        }
        charge(
            &self.0.elements,
            elements,
            self.0.limits.max_total_elements,
            "element",
        )
    }
    fn reserve(&self, spec: &TensorSpec, work: u64) -> Result<()> {
        let n = spec.elements()?;
        if n > self.0.limits.max_tensor_elements {
            return Err("Portable per-tensor element budget exceeded".into());
        }
        let bytes = spec.bytes()? as u64;
        if self
            .stats()
            .live_bytes
            .checked_add(bytes)
            .is_none_or(|n| n > self.0.limits.max_live_bytes)
        {
            return Err("Portable live tensor memory budget exceeded".into());
        }
        charge(
            &self.0.elements,
            n as u64,
            self.0.limits.max_total_elements,
            "element",
        )?;
        charge(&self.0.work, work, self.0.limits.max_matmul_work, "compute")
    }
    pub fn from_raw(&self, raw: RawTensor) -> Result<Tensor> {
        if raw.backend_id != self.backend().id() {
            return Err("Tensor belongs to another device session".into());
        }
        if raw.spec.elements()? > self.0.limits.max_tensor_elements
            || raw.storage.byte_len() < raw.spec.bytes()?
        {
            return Err("Invalid portable tensor storage or element budget".into());
        }
        Ok(Tensor::wrap(self.clone(), raw, false, None))
    }
    pub fn from_f32(&self, shape: impl Into<Vec<usize>>, values: Vec<f32>) -> Result<Tensor> {
        self.host(shape.into(), HostData::F32(values))
    }
    pub fn from_i64(&self, shape: impl Into<Vec<usize>>, values: Vec<i64>) -> Result<Tensor> {
        self.host(shape.into(), HostData::I64(values))
    }
    fn host(&self, shape: Vec<usize>, values: HostData) -> Result<Tensor> {
        let spec = TensorSpec {
            shape,
            dtype: values.dtype(),
        };
        if spec.elements()? != values.len() {
            return Err("Host tensor shape does not match its values".into());
        }
        self.reserve(&spec, 0)?;
        self.from_raw(self.backend().upload_host(&values, &spec)?)
    }
    pub fn from_reader(&self, spec: TensorSpec, reader: &mut dyn std::io::Read) -> Result<Tensor> {
        self.reserve(&spec, 0)?;
        self.from_raw(self.backend().upload_reader(&spec, reader)?)
    }
    pub fn fill(&self, shape: impl Into<Vec<usize>>, value: f32) -> Result<Tensor> {
        self.emit(Kernel::Fill { value }, &[], shape.into(), DType::F32, false)
    }
    pub fn scalar(&self, value: f32) -> Result<Tensor> {
        self.fill(vec![], value)
    }
    fn emit(
        &self,
        kernel: Kernel,
        parents: &[Tensor],
        shape: Vec<usize>,
        dtype: DType,
        differentiable: bool,
    ) -> Result<Tensor> {
        for p in parents {
            if p.raw().backend_id != self.backend().id() {
                return Err("Mixed portable device sessions".into());
            }
        }
        let spec = TensorSpec { shape, dtype };
        let mut work = spec.elements()? as u64;
        match &kernel {
            Kernel::Matmul => {
                work = work
                    .checked_mul(parents[0].shape()[parents[0].shape().len() - 1] as u64)
                    .ok_or("Matmul work overflow")?
            }
            Kernel::Attention { .. }
            | Kernel::AttentionBackward { .. }
            | Kernel::GroupedAttention { .. }
            | Kernel::GroupedAttentionBackward { .. } => {
                let q = parents[0].shape();
                let k = parents[1].shape();
                let v = parents[2].shape();
                let channels = q[3]
                    .checked_add(v[3])
                    .ok_or("Attention channel work overflow")?;
                work = [q[0], q[1], q[2], k[2], channels, 8]
                    .into_iter()
                    .try_fold(1u64, |n, d| {
                        n.checked_mul(d as u64).ok_or("Attention work overflow")
                    })?;
            }
            Kernel::LinearCrossEntropy { chunk_size, .. }
            | Kernel::LinearCrossEntropyBackward { chunk_size, .. } => {
                let (rows, width, vocabulary) = linear_cross_entropy_shape(
                    parents[0].shape(),
                    parents[1].shape(),
                    parents[2].shape(),
                    parents[3].shape(),
                    *chunk_size,
                )?;
                // Scratch is reused across vocabulary chunks, but remains
                // subject to the same logical tensor and cumulative limits.
                for columns in [vocabulary.min(*chunk_size), 4] {
                    let count = rows
                        .checked_mul(columns)
                        .ok_or("Linear cross entropy workspace size overflow")?;
                    if count > self.0.limits.max_tensor_elements {
                        return Err("Linear cross entropy workspace exceeds per-tensor element budget; reduce chunk size".into());
                    }
                }
                charge(
                    &self.0.elements,
                    linear_cross_entropy_scratch_bytes(rows, vocabulary, *chunk_size)? / 4,
                    self.0.limits.max_total_elements,
                    "element",
                )?;
                work = linear_cross_entropy_work(
                    rows,
                    width,
                    vocabulary,
                    matches!(kernel, Kernel::LinearCrossEntropyBackward { .. }),
                )?;
            }
            _ => {}
        }
        self.reserve(&spec, work)?;
        let raw_inputs = parents.iter().map(|p| p.raw().clone()).collect::<Vec<_>>();
        let raw = self.backend().execute(&kernel, &raw_inputs, &spec)?;
        if raw.spec != spec || raw.backend_id != self.backend().id() {
            return Err("Backend returned an incompatible tensor".into());
        }
        let grad =
            differentiable && dtype == DType::F32 && parents.iter().any(Tensor::requires_grad);
        let node = if grad {
            Some(Node {
                kernel,
                parents: parents.to_vec(),
            })
        } else {
            None
        };
        Ok(Tensor::wrap(self.clone(), raw, grad, node))
    }
}
fn charge(counter: &AtomicU64, amount: u64, limit: u64, name: &str) -> Result<()> {
    counter
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
            n.checked_add(amount).filter(|&n| n <= limit)
        })
        .map(|_| ())
        .map_err(|_| format!("Portable cumulative {name} budget exceeded"))
}
static TENSOR_ID: AtomicU64 = AtomicU64::new(1);
#[derive(Debug)]
struct Node {
    kernel: Kernel,
    parents: Vec<Tensor>,
}
#[derive(Debug)]
struct TensorInner {
    id: u64,
    context: Context,
    raw: RawTensor,
    requires_grad: bool,
    node: Option<Node>,
}
#[derive(Clone, Debug)]
pub struct Tensor(Arc<TensorInner>);
impl Tensor {
    fn wrap(context: Context, raw: RawTensor, requires_grad: bool, node: Option<Node>) -> Self {
        Self(Arc::new(TensorInner {
            id: TENSOR_ID.fetch_add(1, Ordering::Relaxed),
            context,
            raw,
            requires_grad,
            node,
        }))
    }
    pub fn id(&self) -> u64 {
        self.0.id
    }
    pub fn shape(&self) -> &[usize] {
        &self.0.raw.spec.shape
    }
    pub fn dtype(&self) -> DType {
        self.0.raw.spec.dtype
    }
    pub fn raw(&self) -> &RawTensor {
        &self.0.raw
    }
    pub fn context(&self) -> &Context {
        &self.0.context
    }
    pub fn requires_grad(&self) -> bool {
        self.0.requires_grad
    }
    pub fn elements(&self) -> usize {
        self.raw().spec.elements().expect("validated tensor shape")
    }
    pub fn variable(&self) -> Result<Self> {
        self.f32()?;
        Ok(Self::wrap(
            self.context().clone(),
            self.raw().clone(),
            true,
            None,
        ))
    }
    pub fn detach(&self) -> Self {
        Self::wrap(self.context().clone(), self.raw().clone(), false, None)
    }
    /// New call boundary: share storage but discard the previous autodiff tape.
    pub fn rebind(&self, context: &Context) -> Result<Self> {
        let tensor = context.from_raw(self.raw().clone())?;
        context.charge_boundary(self.elements() as u64)?;
        Ok(tensor)
    }
    pub fn read(&self) -> Result<HostData> {
        self.context().backend().read(self.raw())
    }
    pub fn read_range(&self, start: usize, count: usize) -> Result<HostData> {
        self.context()
            .backend()
            .read_range(self.raw(), start, count)
    }
    fn f32(&self) -> Result<()> {
        if self.dtype() == DType::F32 {
            Ok(())
        } else {
            Err("Operation requires f32 tensor".into())
        }
    }
    fn emit(
        &self,
        kernel: Kernel,
        parents: &[Tensor],
        shape: Vec<usize>,
        differentiable: bool,
    ) -> Result<Self> {
        self.context()
            .emit(kernel, parents, shape, DType::F32, differentiable)
    }
    pub fn binary(&self, rhs: &Self, op: BinaryOp) -> Result<Self> {
        self.f32()?;
        rhs.f32()?;
        self.emit(
            Kernel::Binary(op),
            &[self.clone(), rhs.clone()],
            broadcast_shape(self.shape(), rhs.shape())?,
            true,
        )
    }
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        self.binary(rhs, BinaryOp::Add)
    }
    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        self.binary(rhs, BinaryOp::Sub)
    }
    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        self.binary(rhs, BinaryOp::Mul)
    }
    pub fn div(&self, rhs: &Self) -> Result<Self> {
        self.binary(rhs, BinaryOp::Div)
    }
    pub fn scale(&self, value: f32) -> Result<Self> {
        self.mul(&self.context().scalar(value)?)
    }
    pub fn add_scalar(&self, value: f32) -> Result<Self> {
        self.add(&self.context().scalar(value)?)
    }
    pub fn unary(&self, op: UnaryOp) -> Result<Self> {
        self.f32()?;
        self.emit(
            Kernel::Unary(op),
            std::slice::from_ref(self),
            self.shape().to_vec(),
            true,
        )
    }
    pub fn neg(&self) -> Result<Self> {
        self.unary(UnaryOp::Neg)
    }
    pub fn relu(&self) -> Result<Self> {
        self.unary(UnaryOp::Relu)
    }
    pub fn silu(&self) -> Result<Self> {
        self.unary(UnaryOp::Silu)
    }
    pub fn exp(&self) -> Result<Self> {
        self.unary(UnaryOp::Exp)
    }
    pub fn log(&self) -> Result<Self> {
        self.unary(UnaryOp::Log)
    }
    pub fn sqrt(&self) -> Result<Self> {
        self.unary(UnaryOp::Sqrt)
    }
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        self.f32()?;
        rhs.f32()?;
        self.emit(
            Kernel::Matmul,
            &[self.clone(), rhs.clone()],
            matmul_shape(self.shape(), rhs.shape())?,
            true,
        )
    }
    pub fn reshape(&self, shape: impl Into<Vec<usize>>) -> Result<Self> {
        let shape = shape.into();
        if elements(&shape)? != self.elements() {
            return Err("Reshape changes tensor element count".into());
        }
        let mut raw = self.raw().clone();
        raw.spec.shape = shape;
        // Broadcast is an identity with changed metadata for reverse mode.
        let node = if self.requires_grad() {
            Some(Node {
                kernel: Kernel::Broadcast,
                parents: vec![self.clone()],
            })
        } else {
            None
        };
        Ok(Self::wrap(
            self.context().clone(),
            raw,
            self.requires_grad(),
            node,
        ))
    }
    pub fn transpose(&self, axis1: usize, axis2: usize) -> Result<Self> {
        if axis1 >= self.shape().len() || axis2 >= self.shape().len() {
            return Err("Transpose axis out of range".into());
        }
        let mut shape = self.shape().to_vec();
        shape.swap(axis1, axis2);
        self.context().emit(
            Kernel::Transpose { axis1, axis2 },
            std::slice::from_ref(self),
            shape,
            self.dtype(),
            true,
        )
    }
    pub fn narrow(&self, axis: usize, start: usize, len: usize) -> Result<Self> {
        if axis >= self.shape().len()
            || start
                .checked_add(len)
                .is_none_or(|n| n > self.shape()[axis])
        {
            return Err("Narrow range out of bounds".into());
        }
        let mut shape = self.shape().to_vec();
        shape[axis] = len;
        self.context().emit(
            Kernel::Narrow { axis, start },
            std::slice::from_ref(self),
            shape,
            self.dtype(),
            true,
        )
    }
    pub fn cat(inputs: &[Self], axis: usize) -> Result<Self> {
        let first = inputs.first().ok_or("Concat requires input tensors")?;
        if axis >= first.shape().len() {
            return Err("Concat axis out of range".into());
        }
        let mut shape = first.shape().to_vec();
        shape[axis] = 0;
        for input in inputs {
            if input.dtype() != first.dtype()
                || input.shape().len() != shape.len()
                || input
                    .shape()
                    .iter()
                    .enumerate()
                    .any(|(i, &d)| i != axis && d != shape[i])
            {
                return Err("Concat tensor dimensions differ".into());
            }
            shape[axis] = shape[axis]
                .checked_add(input.shape()[axis])
                .ok_or("Concat dimension overflow")?;
        }
        first
            .context()
            .emit(Kernel::Concat { axis }, inputs, shape, first.dtype(), true)
    }
    pub fn broadcast_to(&self, shape: impl Into<Vec<usize>>) -> Result<Self> {
        let shape = shape.into();
        if broadcast_shape(self.shape(), &shape)? != shape {
            return Err("Invalid broadcast destination".into());
        }
        self.context().emit(
            Kernel::Broadcast,
            std::slice::from_ref(self),
            shape,
            self.dtype(),
            true,
        )
    }
    pub fn sum_to(&self, shape: &[usize]) -> Result<Self> {
        if broadcast_shape(shape, self.shape())? != self.shape() {
            return Err("Invalid broadcast reduction".into());
        }
        self.emit(
            Kernel::SumTo,
            std::slice::from_ref(self),
            shape.to_vec(),
            false,
        )
    }
    pub fn reduce(&self, op: ReduceOp, axis: Option<usize>, keepdim: bool) -> Result<Self> {
        self.f32()?;
        if axis.is_some_and(|a| a >= self.shape().len()) {
            return Err("Reduction axis out of range".into());
        }
        let count = axis.map_or(self.elements(), |a| self.shape()[a]);
        if count == 0 && op == ReduceOp::Mean {
            return Err("Mean of empty reduction".into());
        }
        let mut shape = self.shape().to_vec();
        if let Some(a) = axis {
            if keepdim {
                shape[a] = 1;
            } else {
                shape.remove(a);
            }
        } else if keepdim {
            shape.fill(1);
        } else {
            shape.clear();
        }
        self.emit(
            Kernel::Reduce { op, axis, keepdim },
            std::slice::from_ref(self),
            shape,
            matches!(op, ReduceOp::Sum | ReduceOp::Mean),
        )
    }
    pub fn sum(&self, axis: Option<usize>, keepdim: bool) -> Result<Self> {
        self.reduce(ReduceOp::Sum, axis, keepdim)
    }
    pub fn mean(&self, axis: Option<usize>, keepdim: bool) -> Result<Self> {
        self.reduce(ReduceOp::Mean, axis, keepdim)
    }
    pub fn max_abs(&self) -> Result<Self> {
        self.reduce(ReduceOp::MaxAbs, None, false)
    }
    pub fn all_finite(&self) -> Result<Self> {
        self.reduce(ReduceOp::AllFinite, None, false)
    }
    pub fn layer_norm(&self, eps: f32) -> Result<Self> {
        self.norm(eps, false)
    }
    pub fn rms_norm(&self, eps: f32) -> Result<Self> {
        self.norm(eps, true)
    }
    fn norm(&self, eps: f32, rms: bool) -> Result<Self> {
        self.f32()?;
        if self.shape().is_empty()
            || self.shape().last() == Some(&0)
            || !eps.is_finite()
            || eps <= 0.0
        {
            return Err("Normalization requires positive last dimension and epsilon".into());
        }
        self.emit(
            if rms {
                Kernel::RmsNorm { eps }
            } else {
                Kernel::LayerNorm { eps }
            },
            std::slice::from_ref(self),
            self.shape().to_vec(),
            true,
        )
    }
    pub fn rope(&self, offset: usize, theta: f32) -> Result<Self> {
        self.f32()?;
        let s = self.shape();
        if s.len() != 4
            || s[3] == 0
            || !s[3].is_multiple_of(2)
            || !theta.is_finite()
            || theta <= 1.0
            || offset.checked_add(s[2]).is_none_or(|n| n > 1_000_000)
        {
            return Err("Invalid RoPE shape, offset or base".into());
        }
        self.emit(
            Kernel::Rope {
                offset,
                theta,
                inverse: false,
            },
            std::slice::from_ref(self),
            s.to_vec(),
            true,
        )
    }
    pub fn log_softmax(&self, axis: usize) -> Result<Self> {
        self.f32()?;
        if axis >= self.shape().len() || self.shape()[axis] == 0 {
            return Err("Log-softmax requires a nonempty axis".into());
        }
        self.emit(
            Kernel::LogSoftmax { axis },
            std::slice::from_ref(self),
            self.shape().to_vec(),
            true,
        )
    }
    pub fn embedding(&self, ids: &Self) -> Result<Self> {
        self.f32()?;
        if self.shape().len() != 2 || ids.dtype() != DType::I64 {
            return Err("Embedding requires [V,D] f32 table and i64 IDs".into());
        }
        let mut shape = ids.shape().to_vec();
        shape.push(self.shape()[1]);
        self.emit(Kernel::Embedding, &[self.clone(), ids.clone()], shape, true)
    }
    pub fn attention(&self, key: &Self, value: &Self, causal: bool) -> Result<Self> {
        self.f32()?;
        key.f32()?;
        value.f32()?;
        self.emit(
            Kernel::Attention { causal },
            &[self.clone(), key.clone(), value.clone()],
            attention_shape(self.shape(), key.shape(), value.shape())?,
            true,
        )
    }

    pub fn grouped_attention(&self, key: &Self, value: &Self, causal: bool) -> Result<Self> {
        self.f32()?;
        key.f32()?;
        value.f32()?;
        self.emit(
            Kernel::GroupedAttention { causal },
            &[self.clone(), key.clone(), value.clone()],
            grouped_attention_shape(self.shape(), key.shape(), value.shape())?,
            true,
        )
    }

    pub fn count_valid(&self, ignore_index: i64) -> Result<Self> {
        if self.dtype() != DType::I64 {
            return Err("Valid label count requires i64 labels".into());
        }
        self.context().emit(
            Kernel::CountValid { ignore_index },
            std::slice::from_ref(self),
            vec![],
            DType::I64,
            false,
        )
    }
    pub fn cross_entropy(&self, labels: &Self, ignore_index: i64) -> Result<Self> {
        self.f32()?;
        if self.shape().is_empty()
            || self.shape().last() == Some(&0)
            || labels.dtype() != DType::I64
            || self.shape()[..self.shape().len() - 1] != *labels.shape()
        {
            return Err("Cross entropy requires logits [...,V] and matching i64 labels".into());
        }
        self.emit(
            Kernel::CrossEntropy { ignore_index },
            &[self.clone(), labels.clone()],
            vec![],
            true,
        )
    }
    /// Fused mean cross entropy of H @ W + B. Projections are recomputed in
    /// bounded vocabulary chunks during AD; no full logits tensor is retained.
    pub fn linear_cross_entropy(
        &self,
        weight: &Self,
        bias: &Self,
        labels: &Self,
        chunk_size: usize,
        ignore_index: i64,
    ) -> Result<Self> {
        self.f32()?;
        weight.f32()?;
        bias.f32()?;
        if labels.dtype() != DType::I64 {
            return Err("Linear cross entropy requires i64 labels".into());
        }
        linear_cross_entropy_shape(
            self.shape(),
            weight.shape(),
            bias.shape(),
            labels.shape(),
            chunk_size,
        )?;
        self.emit(
            Kernel::LinearCrossEntropy {
                chunk_size,
                ignore_index,
            },
            &[self.clone(), weight.clone(), bias.clone(), labels.clone()],
            vec![],
            true,
        )
    }
    pub fn backward(&self) -> Result<HashMap<u64, Self>> {
        self.f32()?;
        if self.elements() != 1 || !self.requires_grad() {
            return Err("Backward requires a scalar differentiable loss".into());
        }
        let mut visited = HashSet::new();
        let mut order = Vec::new();
        let mut stack = vec![(self.clone(), false)];
        while let Some((t, expanded)) = stack.pop() {
            if expanded {
                order.push(t);
                continue;
            }
            if !visited.insert(t.id()) {
                continue;
            }
            stack.push((t.clone(), true));
            if let Some(node) = &t.0.node {
                for p in node.parents.iter().rev() {
                    if p.requires_grad() {
                        stack.push((p.clone(), false));
                    }
                }
            }
        }
        let mut gradients = HashMap::new();
        let mut leaves = HashMap::new();
        gradients.insert(self.id(), self.context().fill(self.shape().to_vec(), 1.0)?);
        for t in order.into_iter().rev() {
            let Some(g) = gradients.remove(&t.id()) else {
                continue;
            };
            let Some(node) = &t.0.node else {
                leaves.insert(t.id(), g);
                continue;
            };
            let p = node.parents.iter().map(Self::detach).collect::<Vec<_>>();
            let needed = node
                .parents
                .iter()
                .map(Self::requires_grad)
                .collect::<Vec<_>>();
            let grads = t.derivatives(&node.kernel, &p, &g, &needed)?;
            for (parent, gradient) in node.parents.iter().zip(grads) {
                if !parent.requires_grad() {
                    continue;
                }
                let Some(gradient) = gradient else {
                    return Err("Missing portable derivative".into());
                };
                if gradient.shape() != parent.shape() {
                    return Err("Portable derivative shape mismatch".into());
                }
                if let Some(previous) = gradients.remove(&parent.id()) {
                    gradients.insert(parent.id(), previous.add(&gradient)?);
                } else {
                    gradients.insert(parent.id(), gradient);
                }
            }
        }
        Ok(leaves)
    }
    fn derivatives(
        &self,
        kernel: &Kernel,
        p: &[Self],
        g: &Self,
        needed: &[bool],
    ) -> Result<Vec<Option<Self>>> {
        let raw = |k: Kernel, inputs: &[Self], shape: &[usize]| {
            self.emit(k, inputs, shape.to_vec(), false)
        };
        let values = match kernel {
            Kernel::Binary(op) => (0..2)
                .map(|input| {
                    if !needed[input] {
                        return Ok(None);
                    }
                    let gradient = match (op, input) {
                        (BinaryOp::Add, _) | (BinaryOp::Sub, 0) => g.clone(),
                        (BinaryOp::Sub, _) => g.neg()?,
                        (BinaryOp::Mul, 0) => g.mul(&p[1])?,
                        (BinaryOp::Mul, _) => g.mul(&p[0])?,
                        (BinaryOp::Div, 0) => g.div(&p[1])?,
                        (BinaryOp::Div, _) => g.mul(&p[0])?.div(&p[1].mul(&p[1])?)?.neg()?,
                    };
                    gradient.sum_to(p[input].shape()).map(Some)
                })
                .collect::<Result<Vec<_>>>()?,
            Kernel::Unary(op) => vec![Some(raw(
                Kernel::UnaryBackward(*op),
                &[p[0].clone(), self.detach(), g.clone()],
                p[0].shape(),
            )?)],
            Kernel::Broadcast => {
                // A metadata-only reshape has equal element count, unlike expansion.
                let gradient = if p[0].elements() == self.elements() {
                    g.reshape(p[0].shape().to_vec())?
                } else {
                    g.sum_to(p[0].shape())?
                };
                vec![Some(gradient)]
            }
            Kernel::Matmul => {
                let ar = p[0].shape().len();
                let br = p[1].shape().len();
                vec![
                    if needed[0] {
                        Some(
                            g.matmul(&p[1].transpose(br - 2, br - 1)?)?
                                .sum_to(p[0].shape())?,
                        )
                    } else {
                        None
                    },
                    if needed[1] {
                        Some(
                            p[0].transpose(ar - 2, ar - 1)?
                                .matmul(g)?
                                .sum_to(p[1].shape())?,
                        )
                    } else {
                        None
                    },
                ]
            }
            Kernel::Transpose { axis1, axis2 } => vec![Some(g.transpose(*axis1, *axis2)?)],
            Kernel::Narrow { axis, start } => vec![Some(raw(
                Kernel::NarrowBackward {
                    axis: *axis,
                    start: *start,
                },
                std::slice::from_ref(g),
                p[0].shape(),
            )?)],
            Kernel::Concat { axis } => {
                let mut start = 0;
                let mut result = Vec::new();
                for (parent, &needed) in p.iter().zip(needed) {
                    let len = parent.shape()[*axis];
                    result.push(if needed {
                        Some(g.narrow(*axis, start, len)?)
                    } else {
                        None
                    });
                    start += len;
                }
                result
            }
            Kernel::Reduce { op, axis, keepdim } => {
                let mut reduced_shape = self.shape().to_vec();
                if !keepdim {
                    if let Some(a) = axis {
                        reduced_shape.insert(*a, 1);
                    } else {
                        reduced_shape = vec![1; p[0].shape().len()];
                    }
                }
                let expanded = g
                    .reshape(reduced_shape)?
                    .broadcast_to(p[0].shape().to_vec())?;
                vec![Some(if *op == ReduceOp::Mean {
                    expanded
                        .scale(1.0 / axis.map_or(p[0].elements(), |a| p[0].shape()[a]) as f32)?
                } else {
                    expanded
                })]
            }
            Kernel::Embedding => vec![
                Some(raw(
                    Kernel::EmbeddingBackward,
                    &[p[1].clone(), g.clone()],
                    p[0].shape(),
                )?),
                None,
            ],
            Kernel::Rope {
                offset,
                theta,
                inverse,
            } => vec![Some(raw(
                Kernel::Rope {
                    offset: *offset,
                    theta: *theta,
                    inverse: !*inverse,
                },
                std::slice::from_ref(g),
                p[0].shape(),
            )?)],
            Kernel::LayerNorm { eps } => vec![Some(raw(
                Kernel::LayerNormBackward { eps: *eps },
                &[p[0].clone(), g.clone()],
                p[0].shape(),
            )?)],
            Kernel::RmsNorm { eps } => vec![Some(raw(
                Kernel::RmsNormBackward { eps: *eps },
                &[p[0].clone(), g.clone()],
                p[0].shape(),
            )?)],
            Kernel::Attention { causal } | Kernel::GroupedAttention { causal } => {
                let inputs = vec![p[0].clone(), p[1].clone(), p[2].clone(), g.clone()];
                (0..3)
                    .map(|input| {
                        if !needed[input] {
                            return Ok(None);
                        }
                        raw(
                            if matches!(kernel, Kernel::GroupedAttention { .. }) {
                                Kernel::GroupedAttentionBackward {
                                    causal: *causal,
                                    input,
                                }
                            } else {
                                Kernel::AttentionBackward {
                                    causal: *causal,
                                    input,
                                }
                            },
                            &inputs,
                            p[input].shape(),
                        )
                        .map(Some)
                    })
                    .collect::<Result<Vec<_>>>()?
            }
            Kernel::LogSoftmax { axis } => vec![Some(
                g.sub(&self.detach().exp()?.mul(&g.sum(Some(*axis), true)?)?)?,
            )],
            Kernel::CrossEntropy { ignore_index } => vec![
                Some(raw(
                    Kernel::CrossEntropyBackward {
                        ignore_index: *ignore_index,
                    },
                    &[p[0].clone(), p[1].clone(), g.clone()],
                    p[0].shape(),
                )?),
                None,
            ],
            Kernel::LinearCrossEntropy {
                chunk_size,
                ignore_index,
            } => {
                let inputs = [
                    p[0].clone(),
                    p[1].clone(),
                    p[2].clone(),
                    p[3].clone(),
                    g.clone(),
                ];
                let mut derivatives = (0..3)
                    .map(|input| {
                        if !needed[input] {
                            return Ok(None);
                        }
                        raw(
                            Kernel::LinearCrossEntropyBackward {
                                chunk_size: *chunk_size,
                                ignore_index: *ignore_index,
                                input,
                            },
                            &inputs,
                            p[input].shape(),
                        )
                        .map(Some)
                    })
                    .collect::<Result<Vec<_>>>()?;
                derivatives.push(None);
                derivatives
            }
            _ => return Err("Unsupported portable derivative".into()),
        };
        Ok(values)
    }
}
