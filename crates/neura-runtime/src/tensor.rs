use candle_core::{CpuStorage, CustomOp1, DType, Device, Layout, Shape, Tensor};

/// Neura's ReLU convention differs from Candle at zero, and explicitly propagates NaN.
pub(crate) struct Relu;

impl CustomOp1 for Relu {
    fn name(&self) -> &'static str {
        "neura_relu"
    }

    fn cpu_fwd(
        &self,
        storage: &CpuStorage,
        layout: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        let CpuStorage::F32(data) = storage else {
            candle_core::bail!("Neura ReLU requires f32")
        };
        let count = layout.shape().elem_count();
        let mut output = Vec::with_capacity(count);
        for linear in 0..count {
            let mut remainder = linear;
            let mut offset = layout.start_offset();
            for (&dim, &stride) in layout.dims().iter().zip(layout.stride()).rev() {
                offset += (remainder % dim) * stride;
                remainder /= dim;
            }
            let x = data[offset];
            output.push(if x.is_nan() || x > 0.0 { x } else { 0.0 });
        }
        Ok((CpuStorage::F32(output), layout.shape().clone()))
    }

    fn bwd(
        &self,
        arg: &Tensor,
        _res: &Tensor,
        grad: &Tensor,
    ) -> candle_core::Result<Option<Tensor>> {
        let zeros = arg.zeros_like()?;
        let positive = arg.gt(&zeros)?.to_dtype(DType::F32)?;
        // Comparison masks are constant for first-order AD. Select NaN explicitly rather than
        // multiplying by x: 0 * infinity must not turn a finite derivative into NaN.
        let mask = arg.eq(arg)?.where_cond(&positive, &arg.detach())?;
        Ok(Some(grad.mul(&mask)?))
    }
}

pub(crate) fn scalar(x: f32) -> candle_core::Result<Tensor> {
    Tensor::new(x, &Device::Cpu)
}

pub(crate) fn broadcast_shape(left: &[usize], right: &[usize]) -> Option<Vec<usize>> {
    let rank = left.len().max(right.len());
    let mut result = vec![1; rank];
    for (offset, out) in result.iter_mut().rev().enumerate() {
        let a = left.iter().rev().nth(offset).copied().unwrap_or(1);
        let b = right.iter().rev().nth(offset).copied().unwrap_or(1);
        *out = if a == b {
            a
        } else if a == 1 {
            b
        } else if b == 1 {
            a
        } else {
            return None;
        };
    }
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Var;

    #[test]
    fn relu_has_explicit_zero_and_nonfinite_conventions() -> candle_core::Result<()> {
        let input = Tensor::from_vec(
            vec![
                -1.0f32,
                -0.0,
                0.0,
                2.0,
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
            ],
            7,
            &Device::Cpu,
        )?;
        let var = Var::from_tensor(&input)?;
        let output = var.apply_op1(Relu)?;
        let forward = output.to_vec1::<f32>()?;
        assert_eq!(&forward[..4], &[0.0, 0.0, 0.0, 2.0]);
        assert!(forward[4].is_nan());
        assert_eq!(forward[5], f32::INFINITY);
        assert_eq!(forward[6], 0.0);
        let gradients = output.sum_all()?.backward()?;
        let gradient = gradients.get(&var).unwrap().to_vec1::<f32>()?;
        assert_eq!(&gradient[..4], &[0.0, 0.0, 0.0, 1.0]);
        assert!(gradient[4].is_nan());
        assert_eq!(&gradient[5..], &[1.0, 0.0]);
        Ok(())
    }

    #[test]
    fn zero_singleton_broadcast_keeps_empty_axis() {
        assert_eq!(broadcast_shape(&[0], &[1]), Some(vec![0]));
        assert_eq!(broadcast_shape(&[2, 1], &[1, 3]), Some(vec![2, 3]));
        assert_eq!(broadcast_shape(&[2], &[3]), None);
    }

    #[test]
    fn relu_respects_noncontiguous_layout() -> candle_core::Result<()> {
        let input = Tensor::from_vec(
            vec![-1.0f32, 2.0, 0.0, -2.0, 3.0, 4.0],
            (2, 3),
            &Device::Cpu,
        )?
        .t()?;
        assert_eq!(
            input.apply_op1(Relu)?.to_vec2::<f32>()?,
            vec![vec![0.0, 0.0], vec![2.0, 3.0], vec![0.0, 4.0]]
        );
        Ok(())
    }
}
