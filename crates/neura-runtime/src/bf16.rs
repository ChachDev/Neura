//! Session-scoped acceptance of the complete BF16 matmul graph.
//!
//! A CUDA context can execute f32 while its compiled Candle PTX lacks BF16
//! copy, reduction, or backward kernels. Do not infer support from a GPU name
//! or compute capability alone, and never retry an unsupported graph on CPU.
use candle_core::Device;
use std::sync::OnceLock;

#[derive(Debug, Default)]
pub(crate) struct Bf16Support {
    cuda: OnceLock<Result<(), String>>,
}

impl Bf16Support {
    pub(crate) fn require(&self, device: &Device) -> Result<(), String> {
        if !device.is_cuda() {
            return Ok(());
        }
        self.cached_cuda_check(|| {
            #[cfg(feature = "cuda")]
            {
                // Backend panics must propagate: a panic while a Candle module
                // lock is held can poison that context, so it cannot safely be
                // recategorized as an ordinary unsupported BF16 capability.
                probe_cuda(device)
            }
            #[cfg(not(feature = "cuda"))]
            {
                Err("CUDA support is not compiled into this Neura build".to_owned())
            }
        })
    }

    fn cached_cuda_check(&self, probe: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
        self.cuda.get_or_init(probe).clone()
    }

    pub(crate) fn capability(&self, device: &Device) -> String {
        if !device.is_cuda() {
            return "emulated-bf16-input-output-f32-accumulation".into();
        }
        match self.require(device) {
            Ok(()) => "candle-bf16-forward-backward-broadcast-verified".into(),
            Err(reason) => format!("unsupported-candle-bf16-forward-backward-broadcast: {reason}"),
        }
    }
}

pub(crate) fn unavailable_message(reason: &str) -> String {
    format!(
        "BF16 matmul, including gradients and broadcasting, is unavailable for this CUDA build/context: {reason}. Use f32 precision or a compatible CUDA build/device with the required BF16 kernels; no CPU fallback was performed"
    )
}

#[cfg(feature = "cuda")]
fn probe_cuda(device: &Device) -> Result<(), String> {
    use candle_core::{DType, Tensor, Var, cuda_backend::kernels};

    let cuda = device.as_cuda_device().map_err(|error| error.to_string())?;
    // These are actual compiled symbols. A newer GPU cannot restore kernels
    // omitted when the binary's PTX was built for an older architecture.
    let required = [
        ("cast_f32_bf16", &kernels::CAST),
        ("cast_bf16_f32", &kernels::CAST),
        ("badd_bf16", &kernels::BINARY),
        ("ucopy_bf16", &kernels::UNARY),
        ("copy2d_bf16", &kernels::FILL),
        ("const_set_bf16", &kernels::FILL),
        ("sum_bf16", &kernels::REDUCE),
        ("fast_sum_bf16", &kernels::REDUCE),
        ("fast_sum_small_bf16", &kernels::REDUCE),
    ];
    let mut missing = Vec::new();
    for (name, module) in required {
        if let Err(error) = cuda.get_or_load_func(name, module) {
            missing.push(format!("{name}: {error}"));
        }
    }
    if !missing.is_empty() {
        return Err(format!(
            "required compiled CUDA kernels are unavailable ({})",
            missing.join("; ")
        ));
    }

    // Check cuBLAS and the actual dtype/copy/reduction/backward graph as well
    // as symbol presence. The entire probe uses only a few dozen elements.
    let result = (|| -> candle_core::Result<()> {
        let parameter = Var::from_vec(vec![1.0f32], (1, 1), device)?;
        let right = Tensor::from_vec(vec![1.1f32, 1.2], (2, 1, 1), device)?;
        let left = parameter.to_dtype(DType::BF16)?;
        let right = right.to_dtype(DType::BF16)?;
        let product = crate::backend::MatmulExecutor::Candle
            .matmul(&left, &right)?
            .to_dtype(DType::F32)?;
        let values = product.flatten_all()?.to_vec1::<f32>()?;
        if values != [1.1015625, 1.203125] {
            candle_core::bail!("BF16 broadcast forward probe returned unexpected values {values:?}")
        }
        let gradients = product.affine(1.2, 0.0)?.sum_all()?.backward()?;
        let gradient = gradients
            .get(&parameter)
            .ok_or_else(|| {
                candle_core::Error::Msg("BF16 probe parameter gradient is missing".into())
            })?
            .flatten_all()?
            .to_vec1::<f32>()?;
        if gradient != [2.78125] {
            candle_core::bail!(
                "BF16 broadcast backward probe returned unexpected values {gradient:?}"
            )
        }
        device.synchronize()?;
        Ok(())
    })();
    result.map_err(|error| format!("native CUDA BF16 graph probe failed: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn cpu_emulation_requires_no_cuda_probe_and_retains_the_capability_contract() {
        let support = Bf16Support::default();
        support.require(&Device::Cpu).unwrap();
        assert_eq!(
            support.capability(&Device::Cpu),
            "emulated-bf16-input-output-f32-accumulation"
        );
        assert!(support.cuda.get().is_none());
    }

    #[test]
    fn cpu_session_public_bf16_preflight_preserves_its_selected_device() {
        let session = crate::ExecutionSession::new(crate::DeviceRequest::Cpu).unwrap();
        let before = session.info().clone();
        session.require_bf16_matmul().unwrap();
        session.require_bf16_matmul().unwrap();
        assert_eq!(session.info(), &before);
        assert_eq!(
            session.capabilities().bf16_matmul,
            "emulated-bf16-input-output-f32-accumulation"
        );
    }

    #[test]
    fn successful_cuda_acceptance_is_cached_once() {
        let support = Bf16Support::default();
        let calls = AtomicUsize::new(0);
        for _ in 0..3 {
            support
                .cached_cuda_check(|| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                })
                .unwrap();
        }
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn missing_kernels_remain_cached_without_retry_or_emulation() {
        let support = Bf16Support::default();
        let failure = support.cached_cuda_check(|| Err("missing badd_bf16".into()));
        assert_eq!(failure.as_ref().unwrap_err(), "missing badd_bf16");
        assert_eq!(
            support.cached_cuda_check(|| panic!("unsupported CUDA must not be retried")),
            failure
        );
        let message = unavailable_message(failure.as_ref().unwrap_err());
        assert!(message.contains("missing badd_bf16"));
        assert!(message.contains("Use f32 precision or a compatible CUDA build/device"));
        assert!(message.contains("no CPU fallback"));
    }
}
