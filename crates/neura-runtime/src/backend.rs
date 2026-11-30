//! Execution capabilities and the independently selected matrix executor.
//!
//! The hybrid executor deliberately retains Candle CPU tensors and its f64
//! numerical contract. Only matrix products (including their derivatives) use
//! WGPU. This is an explicit placement policy, never an operation-error retry.
#[cfg(any(feature = "wgpu", test))]
use candle_core::DType;
use candle_core::Tensor;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendCapabilities {
    pub schema_version: u32,
    pub tensor_storage: String,
    pub matmul_execution: String,
    pub matmul_backward_execution: String,
    pub other_operations_execution: String,
    pub optimizer_execution: String,
    pub numerical_contract: String,
    pub bf16_matmul: String,
    pub full_gpu_execution: bool,
    pub error_fallback: bool,
    pub adapter: Option<AdapterDetails>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterDetails {
    pub ordinal: usize,
    pub name: String,
    pub graphics_api: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: String,
}

/// Cumulative successful WGPU commands and actual logical transfer sizes.
/// These counters are not peak RAM/VRAM measurements.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendStats {
    pub gpu_matmul_dispatches: u64,
    pub host_upload_bytes: u64,
    pub host_download_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct BackendAvailability {
    pub selector: &'static str,
    pub compiled: bool,
    pub execution: &'static str,
}

/// Build capabilities only. Availability on the machine is determined by
/// strict session initialization, not inferred from a compiled feature.
pub fn available_backends() -> [BackendAvailability; 5] {
    [
        BackendAvailability {
            selector: "cpu",
            compiled: true,
            execution: "all operations on CPU",
        },
        BackendAvailability {
            selector: "cuda:N",
            compiled: cfg!(feature = "cuda"),
            execution: "Candle CUDA tensors and operations",
        },
        BackendAvailability {
            selector: "wgpu-hybrid:N",
            compiled: cfg!(feature = "wgpu"),
            execution: "WGPU matrix products and derivatives; CPU tensors, other operations, and optimizer",
        },
        BackendAvailability {
            selector: "portable-cpu",
            compiled: true,
            execution: "CPU reference for the portable-f32 contract; no GPU probing",
        },
        BackendAvailability {
            selector: "wgpu-resident:N",
            compiled: cfg!(feature = "wgpu"),
            execution: "Resident WGPU tensors, forward/backward and optimizer; portable-f32 contract",
        },
    ]
}

#[derive(Clone, Debug, Default)]
pub(crate) enum MatmulExecutor {
    #[default]
    Candle,
    #[cfg(feature = "wgpu")]
    Wgpu(std::sync::Arc<crate::wgpu_backend::WgpuMatmul>),
}

impl MatmulExecutor {
    pub(crate) fn matmul(&self, left: &Tensor, right: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            Self::Candle => {
                #[cfg(feature = "cuda")]
                if left.device().is_cuda() {
                    // Preserve the original broadcast graph before normalizing
                    // strided cache views for CUDA GEMM. In particular, making
                    // lhs contiguous earlier changes BF16 batch reductions.
                    return broadcast_matmul_with(left, right, |a, b| {
                        a.contiguous()?.matmul(&b.contiguous()?)
                    });
                }
                left.broadcast_matmul(right)
            }
            #[cfg(feature = "wgpu")]
            Self::Wgpu(executor) => hybrid_broadcast_matmul(left, right, |left, right| {
                crate::wgpu_backend::matmul(executor, left, right)
            }),
        }
    }

    pub(crate) fn is_hybrid(&self) -> bool {
        match self {
            Self::Candle => false,
            #[cfg(feature = "wgpu")]
            Self::Wgpu(_) => true,
        }
    }

    pub(crate) fn stats(&self) -> BackendStats {
        match self {
            Self::Candle => BackendStats::default(),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(executor) => executor.stats(),
        }
    }

    pub(crate) fn capabilities(&self, cuda: bool, bf16_matmul: String) -> BackendCapabilities {
        let location = if cuda { "cuda" } else { "cpu" };
        let mut info = BackendCapabilities {
            schema_version: 1,
            tensor_storage: location.into(),
            matmul_execution: location.into(),
            matmul_backward_execution: location.into(),
            other_operations_execution: location.into(),
            optimizer_execution: location.into(),
            numerical_contract: "neura.f32-storage-f64-sensitive-operations.v1".into(),
            bf16_matmul,
            full_gpu_execution: cuda,
            error_fallback: false,
            adapter: None,
        };
        #[cfg(feature = "wgpu")]
        if let Self::Wgpu(executor) = self {
            info.matmul_execution = "wgpu".into();
            info.matmul_backward_execution = "wgpu".into();
            info.adapter = Some(executor.adapter().clone());
        }
        // Keep this construction identical in feature-disabled builds.
        let _ = &mut info;
        info
    }
}

/// Preserve Candle's broadcast/reshape graph *before* widening BF16 operands.
/// Moving widening across a broadcast changes the surrogate derivative: each
/// per-batch BF16 gradient must round before the broadcast reduction. Candle's
/// contiguous-lhs/rank-two-rhs optimization instead folds batches into rows and
/// rounds once after that single product, so it must be preserved as well.
#[cfg(any(feature = "wgpu", test))]
fn hybrid_broadcast_matmul(
    left: &Tensor,
    right: &Tensor,
    product_f32: impl Fn(&Tensor, &Tensor) -> candle_core::Result<Tensor>,
) -> candle_core::Result<Tensor> {
    let dtype = left.dtype();
    if dtype != right.dtype() || !matches!(dtype, DType::F32 | DType::BF16) {
        candle_core::bail!("WGPU hybrid matmul requires matching f32 or bf16 operands")
    }
    broadcast_matmul_with(left, right, |a, b| {
        product_f32(&a.to_dtype(DType::F32)?, &b.to_dtype(DType::F32)?)?.to_dtype(dtype)
    })
}

/// Mirror Candle's broadcast/reshape decisions on the original operands, then
/// let the selected executor prepare the final equal-batch matrix product.
#[cfg(any(feature = "cuda", feature = "wgpu", test))]
fn broadcast_matmul_with(
    left: &Tensor,
    right: &Tensor,
    product: impl Fn(&Tensor, &Tensor) -> candle_core::Result<Tensor>,
) -> candle_core::Result<Tensor> {
    let (left_rank, right_rank) = (left.rank(), right.rank());
    if left_rank < 2 || right_rank < 2 || left.dims()[left_rank - 1] != right.dims()[right_rank - 2]
    {
        candle_core::bail!("matmul requires [...,M,K] @ [...,K,N]")
    }
    let batch = crate::tensor::broadcast_shape(
        &left.dims()[..left_rank - 2],
        &right.dims()[..right_rank - 2],
    )
    .ok_or_else(|| candle_core::Error::Msg("matmul batch dimensions do not broadcast".into()))?;
    let mut left_shape = batch.clone();
    left_shape.extend_from_slice(&left.dims()[left_rank - 2..]);
    let mut right_shape = batch;
    right_shape.extend_from_slice(&right.dims()[right_rank - 2..]);
    match (
        left_shape.as_slice() != left.dims(),
        right_shape.as_slice() != right.dims(),
    ) {
        (true, true) => product(
            &left.broadcast_as(left_shape)?.contiguous()?,
            &right.broadcast_as(right_shape)?.contiguous()?,
        ),
        (false, true) if right_rank == 2 && left.is_contiguous() => {
            let (m, k, n) = (
                left.dims()[left_rank - 2],
                left.dims()[left_rank - 1],
                right.dims()[1],
            );
            let batch: usize = left.dims()[..left_rank - 2].iter().product();
            let mut output_shape = left.dims().to_vec();
            output_shape[left_rank - 1] = n;
            product(&left.reshape((batch * m, k))?, right)?.reshape(output_shape)
        }
        (false, true) => product(left, &right.broadcast_as(right_shape)?.contiguous()?),
        (true, false) => product(&left.broadcast_as(left_shape)?.contiguous()?, right),
        (false, false) => product(left, right),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Var};

    #[test]
    fn bf16_layout_normalization_preserves_original_broadcast_branch() -> candle_core::Result<()> {
        let left = Var::from_vec(
            vec![1.1f32, 1.1, 1.1, 1.1, 1.2, 1.2, 1.2, 1.2],
            (2, 2, 2),
            &Device::Cpu,
        )?;
        let right = Var::from_vec(vec![1.0f32; 2], (2, 1), &Device::Cpu)?;
        let a = left.to_dtype(DType::BF16)?.transpose(1, 2)?;
        let b = right.to_dtype(DType::BF16)?;
        assert!(!a.is_contiguous());

        let reference = a.broadcast_matmul(&b)?.to_dtype(DType::F32)?;
        // Model CUDA's layout preparation with a CPU product. The original
        // strided lhs must choose batched GEMM before it becomes contiguous.
        let normalized = broadcast_matmul_with(&a, &b, |a, b| {
            assert_eq!(a.dims(), &[2, 2, 2]);
            a.contiguous()?.matmul(&b.contiguous()?)
        })?
        .to_dtype(DType::F32)?;
        let premature = a.contiguous()?.broadcast_matmul(&b)?.to_dtype(DType::F32)?;
        let expected_values = vec![2.203125, 2.203125, 2.40625, 2.40625];
        for output in [&reference, &normalized, &premature] {
            assert_eq!(output.flatten_all()?.to_vec1::<f32>()?, expected_values);
        }
        let expected = reference.affine(1.2, 0.0)?.sum_all()?.backward()?;
        let actual = normalized.affine(1.2, 0.0)?.sum_all()?.backward()?;
        for variable in [&left, &right] {
            assert_eq!(
                actual
                    .get(variable)
                    .unwrap()
                    .flatten_all()?
                    .to_vec1::<f32>()?,
                expected
                    .get(variable)
                    .unwrap()
                    .flatten_all()?
                    .to_vec1::<f32>()?
            );
        }
        // Independent BF16 arithmetic: each batch rounds 2*a*BF16(1.2),
        // then their BF16 reduction rounds again before the f32 boundary.
        assert_eq!(
            actual
                .get(&right)
                .unwrap()
                .flatten_all()?
                .to_vec1::<f32>()?,
            vec![5.5625; 2]
        );
        // An early contiguous copy incorrectly enables Candle's rank-two-rhs
        // flatten optimization and rounds only after the combined product.
        let premature = premature.affine(1.2, 0.0)?.sum_all()?.backward()?;
        assert_eq!(
            premature
                .get(&right)
                .unwrap()
                .flatten_all()?
                .to_vec1::<f32>()?,
            vec![5.53125; 2]
        );
        Ok(())
    }

    #[test]
    fn hybrid_bf16_rounding_precedes_the_same_broadcast_reductions_as_candle()
    -> candle_core::Result<()> {
        for (left_shape, right_shape) in [
            (vec![1, 1], vec![2, 1, 1]),
            (vec![2, 1, 1], vec![1, 1]),
            (vec![1, 2, 1, 1], vec![3, 1, 1, 1]),
            (vec![2, 1, 1], vec![1, 1, 1]),
            (vec![2, 1, 1], vec![2, 1, 1]),
        ] {
            let left_count: usize = left_shape.iter().product();
            let right_count: usize = right_shape.iter().product();
            let left = Var::from_vec(
                (0..left_count)
                    .map(|n| 1.0 + 0.1 * n as f32)
                    .collect::<Vec<_>>(),
                left_shape.clone(),
                &Device::Cpu,
            )?;
            let right = Var::from_vec(
                (0..right_count)
                    .map(|n| 1.1 + 0.1 * n as f32)
                    .collect::<Vec<_>>(),
                right_shape.clone(),
                &Device::Cpu,
            )?;
            let a = left.to_dtype(DType::BF16)?;
            let b = right.to_dtype(DType::BF16)?;
            let reference = a.broadcast_matmul(&b)?.to_dtype(DType::F32)?;
            // Simulate precisely the hybrid cast/broadcast boundaries using
            // a CPU f32 product; this test requires neither WGPU nor a GPU.
            let hybrid =
                hybrid_broadcast_matmul(&a, &b, |a, b| a.matmul(b))?.to_dtype(DType::F32)?;
            assert_eq!(
                reference.flatten_all()?.to_vec1::<f32>()?,
                hybrid.flatten_all()?.to_vec1::<f32>()?
            );
            let expected = reference.affine(1.2, 0.0)?.sum_all()?.backward()?;
            let actual = hybrid.affine(1.2, 0.0)?.sum_all()?.backward()?;
            for variable in [&left, &right] {
                let expected = expected
                    .get(variable)
                    .unwrap()
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let actual = actual
                    .get(variable)
                    .unwrap()
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                assert_eq!(
                    actual, expected,
                    "left={left_shape:?} right={right_shape:?}"
                );
                if left_shape == [1, 1] && variable.id() == left.id() {
                    assert_eq!(actual, vec![2.78125]);
                }
            }
        }
        Ok(())
    }
}
