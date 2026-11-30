//! Device-independent operations for the explicit portable-f32-v1 contract.
//! Buffers are immutable and contiguous; only reshape aliases storage.
use std::{
    any::Any,
    fmt::Debug,
    io::Read,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};
pub type Result<T> = std::result::Result<T, String>;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32,
    I64,
}
impl DType {
    pub fn bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::I64 => 8,
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
pub enum HostData {
    F32(Vec<f32>),
    I64(Vec<i64>),
}
impl HostData {
    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::I64(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::I64(_) => DType::I64,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSpec {
    pub shape: Vec<usize>,
    pub dtype: DType,
}
impl TensorSpec {
    pub fn elements(&self) -> Result<usize> {
        elements(&self.shape)
    }
    pub fn bytes(&self) -> Result<usize> {
        self.elements()?
            .checked_mul(self.dtype.bytes())
            .ok_or_else(|| "Tensor byte size overflow".into())
    }
}
pub trait Storage: Debug + Send + Sync {
    fn as_any(&self) -> &dyn Any;
    fn byte_len(&self) -> usize;
}
#[derive(Clone, Debug)]
pub struct RawTensor {
    pub storage: Arc<dyn Storage>,
    pub spec: TensorSpec,
    pub backend_id: u64,
}
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct BackendStats {
    pub live_bytes: u64,
    pub peak_bytes: u64,
    pub allocations: u64,
    pub dispatches: u64,
    pub host_upload_bytes: u64,
    pub host_download_bytes: u64,
}
/// read/read_range are explicit host boundaries. execute must never implicitly
/// read tensors back to CPU in a GPU implementation.
pub trait Backend: Debug + Send + Sync {
    /// A handle sharing the same device, ID and atomic allocation accounting,
    /// with an immutable limit for all allocations made through this handle.
    /// A new limit is relative to the session cap, not a previous handle's cap.
    fn with_memory_limit(&self, max_live_bytes: u64) -> Arc<dyn Backend>;
    fn id(&self) -> u64;
    fn name(&self) -> &str;
    fn upload_host(&self, data: &HostData, spec: &TensorSpec) -> Result<RawTensor>;
    fn upload_reader(&self, spec: &TensorSpec, reader: &mut dyn Read) -> Result<RawTensor>;
    fn read(&self, tensor: &RawTensor) -> Result<HostData> {
        self.read_range(tensor, 0, tensor.spec.elements()?)
    }
    fn read_range(&self, tensor: &RawTensor, start: usize, count: usize) -> Result<HostData>;
    fn execute(
        &self,
        kernel: &Kernel,
        inputs: &[RawTensor],
        output: &TensorSpec,
    ) -> Result<RawTensor>;
    fn stats(&self) -> BackendStats;
    fn synchronize(&self) -> Result<()> {
        Ok(())
    }
}
static BACKEND_ID: AtomicU64 = AtomicU64::new(1);
pub fn next_backend_id() -> u64 {
    BACKEND_ID.fetch_add(1, Ordering::Relaxed)
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Exp,
    Log,
    Sqrt,
    Rsqrt,
    Tanh,
    Relu,
    Silu,
    Abs,
    Bf16Round,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Mean,
    MaxAbs,
    AllFinite,
}
#[derive(Clone, Debug)]
pub enum Kernel {
    Fill {
        value: f32,
    },
    Binary(BinaryOp),
    Unary(UnaryOp),
    /// Inputs x, forward output, upstream gradient.
    UnaryBackward(UnaryOp),
    Broadcast,
    SumTo,
    Matmul,
    Transpose {
        axis1: usize,
        axis2: usize,
    },
    Narrow {
        axis: usize,
        start: usize,
    },
    /// Scatter the input gradient into an otherwise zero output.
    NarrowBackward {
        axis: usize,
        start: usize,
    },
    Concat {
        axis: usize,
    },
    Reduce {
        op: ReduceOp,
        axis: Option<usize>,
        keepdim: bool,
    },
    /// Table [V,D], integer IDs [...] -> [...,D].
    Embedding,
    /// Inputs IDs and upstream gradient; output is table gradient.
    EmbeddingBackward,
    CountValid {
        ignore_index: i64,
    },
    Rope {
        offset: usize,
        theta: f32,
        inverse: bool,
    },
    LayerNorm {
        eps: f32,
    },
    LayerNormBackward {
        eps: f32,
    },
    RmsNorm {
        eps: f32,
    },
    RmsNormBackward {
        eps: f32,
    },
    /// Q [B,H,Q,D], K [B,H,K,D], V [B,H,K,Dv].
    /// Causal masks key positions greater than the query position.
    Attention {
        causal: bool,
    },
    /// Inputs Q,K,V,G. input selects the output gradient (0,1,2).
    AttentionBackward {
        causal: bool,
        input: usize,
    },
    /// Like Attention, but query heads share unexpanded key/value heads.
    GroupedAttention {
        causal: bool,
    },
    GroupedAttentionBackward {
        causal: bool,
        input: usize,
    },
    LogSoftmax {
        axis: usize,
    },
    /// Mean over nonignored labels; inputs logits [...,V], IDs [...].
    CrossEntropy {
        ignore_index: i64,
    },
    /// Inputs logits, IDs, scalar upstream gradient.
    CrossEntropyBackward {
        ignore_index: i64,
    },
    /// H [...,D], W [D,V], B [V], i64 labels [...]. Scalar mean loss.
    /// Chunked projection/online softmax; never materializes [...,V]. All
    /// inputs and projected logits, including ignored rows, must be finite.
    LinearCrossEntropy {
        chunk_size: usize,
        ignore_index: i64,
    },
    /// Inputs H,W,B,labels,scalar G. input selects H/W/B gradient (0..=2).
    /// Recompute statistics, then chunk logits and contract their derivatives.
    LinearCrossEntropyBackward {
        chunk_size: usize,
        ignore_index: i64,
        input: usize,
    },
}

/// Returns (rows, hidden width, vocabulary). Empty row prefixes are allowed;
/// a rank-one hidden tensor has one row and a scalar label.
pub fn linear_cross_entropy_shape(
    hidden: &[usize],
    weight: &[usize],
    bias: &[usize],
    labels: &[usize],
    chunk_size: usize,
) -> Result<(usize, usize, usize)> {
    if hidden.is_empty()
        || weight.len() != 2
        || bias.len() != 1
        || hidden[hidden.len() - 1] == 0
        || weight[1] == 0
        || hidden[hidden.len() - 1] != weight[0]
        || bias[0] != weight[1]
        || hidden[..hidden.len() - 1] != *labels
        || !(1..=65_536).contains(&chunk_size)
    {
        return Err("Linear cross entropy requires H [...,D], W [D,V], B [V], matching labels [...], positive D,V and chunk size 1..65536".into());
    }
    elements(hidden)?;
    elements(weight)?;
    elements(bias)?;
    Ok((elements(labels)?, weight[0], weight[1]))
}

/// Reusable logits [rows,min(chunk,V)] and row statistics [rows,4].
/// Does not include the output, GPU control flags or dispatch uniforms.
pub fn linear_cross_entropy_scratch_bytes(
    rows: usize,
    vocabulary: usize,
    chunk_size: usize,
) -> Result<u64> {
    if vocabulary == 0 || !(1..=65_536).contains(&chunk_size) {
        return Err("Invalid linear cross entropy workspace dimensions".into());
    }
    (rows as u64)
        .checked_mul(chunk_size.min(vocabulary) as u64 + 4)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "Linear cross entropy workspace size overflow".into())
}

/// Conservative scalar-work charge. Backward includes both projection passes
/// and one gradient contraction, even when the requested derivative is bias.
pub fn linear_cross_entropy_work(
    rows: usize,
    width: usize,
    vocabulary: usize,
    backward: bool,
) -> Result<u64> {
    let (r, d, v) = (rows as u64, width as u64, vocabulary as u64);
    let per_logit = d
        .checked_mul(if backward { 3 } else { 1 })
        .and_then(|n| n.checked_add(if backward { 16 } else { 8 }))
        .ok_or("Linear cross entropy work overflow")?;
    let scan = r
        .checked_mul(d)
        .and_then(|n| d.checked_mul(v).and_then(|w| n.checked_add(w)))
        .and_then(|n| n.checked_add(v))
        .and_then(|n| n.checked_add(r))
        .and_then(|n| n.checked_add(1))
        .ok_or("Linear cross entropy work overflow")?;
    r.checked_mul(v)
        .and_then(|n| n.checked_mul(per_logit))
        .and_then(|n| {
            scan.checked_mul(if backward { 2 } else { 1 })
                .and_then(|s| n.checked_add(s))
        })
        .ok_or_else(|| "Linear cross entropy work overflow".into())
}
pub fn elements(shape: &[usize]) -> Result<usize> {
    if shape.len() > 8 {
        return Err("Portable tensor rank exceeds 8".into());
    }
    shape
        .iter()
        .filter(|&&d| d != 0)
        .try_fold(1usize, |n, &d| {
            n.checked_mul(d).ok_or("Tensor stride overflow")
        })?;
    shape.iter().try_fold(1usize, |n, &d| {
        n.checked_mul(d)
            .ok_or_else(|| "Tensor element count overflow".into())
    })
}
pub fn strides(shape: &[usize]) -> Vec<usize> {
    let mut result = vec![1; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        result[i] = result[i + 1] * shape[i + 1];
    }
    result
}
pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut shape = vec![1; rank];
    for (i, out) in shape.iter_mut().enumerate() {
        let x = if i + a.len() >= rank {
            a[i + a.len() - rank]
        } else {
            1
        };
        let y = if i + b.len() >= rank {
            b[i + b.len() - rank]
        } else {
            1
        };
        *out = if x == y {
            x
        } else if x == 1 {
            y
        } else if y == 1 {
            x
        } else {
            return Err("Tensor dimensions do not broadcast".into());
        };
    }
    elements(&shape)?;
    Ok(shape)
}
pub fn broadcast_index(mut flat: usize, output_shape: &[usize], input_shape: &[usize]) -> usize {
    let mut index = 0;
    let mut stride = 1;
    for i in (0..output_shape.len()).rev() {
        let coordinate = if output_shape[i] == 0 {
            0
        } else {
            flat % output_shape[i]
        };
        flat = flat.checked_div(output_shape[i]).unwrap_or(flat);
        if i + input_shape.len() >= output_shape.len() {
            let d = input_shape[i + input_shape.len() - output_shape.len()];
            if d != 1 {
                index += coordinate * stride;
            }
            stride *= d;
        }
    }
    index
}
pub fn matmul_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    if !(2..=4).contains(&a.len())
        || !(2..=4).contains(&b.len())
        || a[a.len() - 1] != b[b.len() - 2]
    {
        return Err("Matmul requires broadcastable rank 2..4 [...,M,K] @ [...,K,N]".into());
    }
    let mut out = broadcast_shape(&a[..a.len() - 2], &b[..b.len() - 2])?;
    out.extend_from_slice(&[a[a.len() - 2], b[b.len() - 1]]);
    elements(&out)?;
    Ok(out)
}
pub fn attention_shape(q: &[usize], k: &[usize], v: &[usize]) -> Result<Vec<usize>> {
    if q.len() != 4
        || k.len() != 4
        || v.len() != 4
        || q[..2] != k[..2]
        || q[..2] != v[..2]
        || q[3] != k[3]
        || k[2] != v[2]
        || q[3] == 0
        || k[2] == 0
    {
        return Err("Attention requires [B,H,Q,D], [B,H,K,D], [B,H,K,Dv] with positive K,D".into());
    }
    let out = vec![q[0], q[1], q[2], v[3]];
    elements(&out)?;
    Ok(out)
}

/// Native grouped-query attention: K/V heads are addressed in place. Each
/// contiguous group of Hq/Hkv query heads shares one key/value head.
pub fn grouped_attention_shape(q: &[usize], k: &[usize], v: &[usize]) -> Result<Vec<usize>> {
    if q.len() != 4
        || k.len() != 4
        || v.len() != 4
        || q[0] != k[0]
        || q[0] != v[0]
        || k[1] != v[1]
        || q[1] == 0
        || k[1] == 0
        || !q[1].is_multiple_of(k[1])
        || q[3] != k[3]
        || k[2] != v[2]
        || q[3] == 0
        || k[2] == 0
    {
        return Err("Grouped attention requires [B,Hq,Q,D], [B,Hkv,K,D], [B,Hkv,K,Dv], positive Hq,Hkv,K,D and Hq divisible by Hkv".into());
    }
    elements(q)?;
    elements(k)?;
    elements(v)?;
    let out = vec![q[0], q[1], q[2], v[3]];
    elements(&out)?;
    Ok(out)
}

pub fn validate_kernel(kernel: &Kernel, inputs: &[RawTensor], output: &TensorSpec) -> Result<()> {
    output.elements()?;
    for input in inputs {
        input.spec.elements()?;
        if input.storage.byte_len() < input.spec.bytes()? {
            return Err("Tensor storage shorter than shape".into());
        }
    }
    let arity = match kernel {
        Kernel::Fill { .. } => 0,
        Kernel::Binary(_)
        | Kernel::Matmul
        | Kernel::Embedding
        | Kernel::EmbeddingBackward
        | Kernel::LayerNormBackward { .. }
        | Kernel::RmsNormBackward { .. }
        | Kernel::CrossEntropy { .. } => 2,
        Kernel::UnaryBackward(_)
        | Kernel::Attention { .. }
        | Kernel::GroupedAttention { .. }
        | Kernel::CrossEntropyBackward { .. } => 3,
        Kernel::AttentionBackward { .. }
        | Kernel::GroupedAttentionBackward { .. }
        | Kernel::LinearCrossEntropy { .. } => 4,
        Kernel::LinearCrossEntropyBackward { .. } => 5,
        Kernel::Concat { .. } => inputs.len(),
        _ => 1,
    };
    if inputs.len() != arity {
        return Err("Portable kernel input arity mismatch".into());
    }
    let s = |i: usize| inputs[i].spec.shape.as_slice();
    let f32_inputs = match kernel {
        Kernel::Embedding => vec![0],
        Kernel::EmbeddingBackward => vec![1],
        Kernel::CrossEntropy { .. } => vec![0],
        Kernel::CrossEntropyBackward { .. } => vec![0, 2],
        Kernel::LinearCrossEntropy { .. } => vec![0, 1, 2],
        Kernel::LinearCrossEntropyBackward { .. } => vec![0, 1, 2, 4],
        Kernel::CountValid { .. } => vec![],
        Kernel::Broadcast
        | Kernel::Transpose { .. }
        | Kernel::Narrow { .. }
        | Kernel::Concat { .. } => vec![],
        _ => (0..inputs.len()).collect(),
    };
    for i in f32_inputs {
        if inputs[i].spec.dtype != DType::F32 {
            return Err("Kernel requires f32 input".into());
        }
    }
    let mut expected_dtype = DType::F32;
    let expected_shape = match kernel {
        Kernel::Fill { .. } => output.shape.clone(),
        Kernel::Binary(_) => broadcast_shape(s(0), s(1))?,
        Kernel::Unary(_) => s(0).to_vec(),
        Kernel::UnaryBackward(_) => {
            if s(0) != s(1) || s(0) != s(2) {
                return Err("Unary gradient shapes differ".into());
            }
            s(0).to_vec()
        }
        Kernel::Broadcast => {
            expected_dtype = inputs[0].spec.dtype;
            if broadcast_shape(s(0), &output.shape)? != output.shape {
                return Err("Invalid broadcast shape".into());
            }
            output.shape.clone()
        }
        Kernel::SumTo => {
            if broadcast_shape(&output.shape, s(0))? != s(0) {
                return Err("Invalid sum-to shape".into());
            }
            output.shape.clone()
        }
        Kernel::Matmul => matmul_shape(s(0), s(1))?,
        Kernel::Transpose { axis1, axis2 } => {
            expected_dtype = inputs[0].spec.dtype;
            let mut shape = s(0).to_vec();
            if *axis1 >= shape.len() || *axis2 >= shape.len() {
                return Err("Transpose axis out of range".into());
            }
            shape.swap(*axis1, *axis2);
            shape
        }
        Kernel::Narrow { axis, start } => {
            expected_dtype = inputs[0].spec.dtype;
            if *axis >= s(0).len()
                || output.shape.len() != s(0).len()
                || start
                    .checked_add(output.shape[*axis])
                    .is_none_or(|end| end > s(0)[*axis])
            {
                return Err("Narrow bounds invalid".into());
            }
            let mut shape = s(0).to_vec();
            shape[*axis] = output.shape[*axis];
            shape
        }
        Kernel::NarrowBackward { axis, start } => {
            if *axis >= output.shape.len()
                || output.shape.len() != s(0).len()
                || start
                    .checked_add(s(0)[*axis])
                    .is_none_or(|end| end > output.shape[*axis])
            {
                return Err("Narrow gradient bounds invalid".into());
            }
            let mut shape = output.shape.clone();
            shape[*axis] = s(0)[*axis];
            if shape != s(0) {
                return Err("Narrow gradient dimensions invalid".into());
            }
            output.shape.clone()
        }
        Kernel::Concat { axis } => {
            if inputs.is_empty() || *axis >= s(0).len() {
                return Err("Invalid concat input".into());
            }
            expected_dtype = inputs[0].spec.dtype;
            let mut shape = s(0).to_vec();
            shape[*axis] = 0;
            for input in inputs {
                if input.spec.dtype != expected_dtype
                    || input.spec.shape.len() != shape.len()
                    || input
                        .spec
                        .shape
                        .iter()
                        .enumerate()
                        .any(|(i, &d)| i != *axis && d != shape[i])
                {
                    return Err("Concat dimensions differ".into());
                }
                shape[*axis] = shape[*axis]
                    .checked_add(input.spec.shape[*axis])
                    .ok_or("Concat shape overflow")?;
            }
            shape
        }
        Kernel::Reduce { op, axis, keepdim } => {
            let mut shape = s(0).to_vec();
            if let Some(a) = axis {
                if *a >= shape.len() {
                    return Err("Reduction axis invalid".into());
                }
                if *op == ReduceOp::Mean && shape[*a] == 0 {
                    return Err("Mean of empty axis".into());
                }
                if *keepdim {
                    shape[*a] = 1;
                } else {
                    shape.remove(*a);
                }
            } else {
                if *op == ReduceOp::Mean && inputs[0].spec.elements()? == 0 {
                    return Err("Mean of empty tensor".into());
                }
                if *keepdim {
                    shape.fill(1);
                } else {
                    shape.clear();
                }
            }
            shape
        }
        Kernel::Embedding => {
            if s(0).len() != 2 || inputs[1].spec.dtype != DType::I64 {
                return Err("Invalid embedding operands".into());
            }
            let mut shape = s(1).to_vec();
            shape.push(s(0)[1]);
            shape
        }
        Kernel::EmbeddingBackward => {
            if output.shape.len() != 2 || inputs[0].spec.dtype != DType::I64 {
                return Err("Invalid embedding derivative".into());
            }
            let mut shape = s(0).to_vec();
            shape.push(output.shape[1]);
            if shape != s(1) {
                return Err("Embedding derivative shapes differ".into());
            }
            output.shape.clone()
        }
        Kernel::CountValid { .. } => {
            if inputs[0].spec.dtype != DType::I64 {
                return Err("Valid count requires i64".into());
            }
            expected_dtype = DType::I64;
            vec![]
        }
        Kernel::Rope { offset, theta, .. } => {
            let shape = s(0);
            if shape.len() != 4
                || shape[3] == 0
                || !shape[3].is_multiple_of(2)
                || !theta.is_finite()
                || *theta <= 1.0
                || offset.checked_add(shape[2]).is_none_or(|n| n > 1_000_000)
            {
                return Err("Invalid RoPE".into());
            }
            shape.to_vec()
        }
        Kernel::LayerNorm { eps }
        | Kernel::RmsNorm { eps }
        | Kernel::LayerNormBackward { eps }
        | Kernel::RmsNormBackward { eps } => {
            if s(0).is_empty()
                || s(0).last() == Some(&0)
                || !eps.is_finite()
                || *eps <= 0.0
                || (inputs.len() == 2 && s(0) != s(1))
            {
                return Err("Invalid normalization operands".into());
            }
            s(0).to_vec()
        }
        Kernel::Attention { .. } => attention_shape(s(0), s(1), s(2))?,
        Kernel::AttentionBackward { input, .. } => {
            if *input > 2 || attention_shape(s(0), s(1), s(2))? != s(3) {
                return Err("Invalid attention derivative".into());
            }
            s(*input).to_vec()
        }
        Kernel::GroupedAttention { .. } => grouped_attention_shape(s(0), s(1), s(2))?,
        Kernel::GroupedAttentionBackward { input, .. } => {
            if *input > 2 || grouped_attention_shape(s(0), s(1), s(2))? != s(3) {
                return Err("Invalid grouped attention derivative".into());
            }
            s(*input).to_vec()
        }
        Kernel::LogSoftmax { axis } => {
            if *axis >= s(0).len() || s(0)[*axis] == 0 {
                return Err("Invalid log softmax axis".into());
            }
            s(0).to_vec()
        }
        Kernel::CrossEntropy { .. } | Kernel::CrossEntropyBackward { .. } => {
            if s(0).is_empty()
                || s(0).last() == Some(&0)
                || inputs[1].spec.dtype != DType::I64
                || s(0)[..s(0).len() - 1] != *s(1)
            {
                return Err("Invalid cross entropy operands".into());
            }
            if inputs.len() == 3 {
                if !s(2).is_empty() {
                    return Err("CE upstream must be scalar".into());
                }
                s(0).to_vec()
            } else {
                vec![]
            }
        }
        Kernel::LinearCrossEntropy { chunk_size, .. }
        | Kernel::LinearCrossEntropyBackward { chunk_size, .. } => {
            linear_cross_entropy_shape(s(0), s(1), s(2), s(3), *chunk_size)?;
            if inputs[3].spec.dtype != DType::I64 {
                return Err("Linear cross entropy requires i64 labels".into());
            }
            if let Kernel::LinearCrossEntropyBackward { input, .. } = kernel {
                if *input > 2 || !s(4).is_empty() {
                    return Err("Invalid linear cross entropy derivative".into());
                }
                s(*input).to_vec()
            } else {
                vec![]
            }
        }
    };
    if output.shape != expected_shape || output.dtype != expected_dtype {
        return Err("Portable kernel output contract mismatch".into());
    }
    Ok(())
}
