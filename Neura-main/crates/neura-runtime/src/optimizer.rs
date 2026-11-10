//! Detached AdamW arithmetic. f64 intermediates avoid avoidable f32 overflow;
//! every persisted moment and parameter is checked before conversion to f32.

#[derive(Clone, Copy)]
pub(crate) struct AdamW {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
}

pub(crate) struct Error {
    pub code: &'static str,
    pub message: &'static str,
    pub index: Option<usize>,
}

pub(crate) type Update = (Vec<f32>, Vec<f32>, Vec<f32>);
pub(crate) type ResidentUpdate = (
    candle_core::Tensor,
    candle_core::Tensor,
    candle_core::Tensor,
);

impl AdamW {
    pub(crate) fn validate(self) -> Result<(), Error> {
        if !self.lr.is_finite()
            || self.lr <= 0.0
            || !self.beta1.is_finite()
            || !(0.0..1.0).contains(&self.beta1)
            || !self.beta2.is_finite()
            || !(0.0..1.0).contains(&self.beta2)
            || !self.eps.is_finite()
            || self.eps <= 0.0
            || !self.weight_decay.is_finite()
            || self.weight_decay < 0.0
        {
            return Err(Error {
                code: "NR-OPTIM-103",
                message: "AdamW requires finite lr/eps > 0, betas in [0,1), and weight decay >= 0",
                index: None,
            });
        }
        Ok(())
    }

    pub(crate) fn update(
        self,
        params: &[f32],
        grads: &[f32],
        first: &[f32],
        second: &[f32],
        next_step: i64,
    ) -> Result<Update, Error> {
        self.validate()?;
        if next_step <= 0
            || [grads.len(), first.len(), second.len()]
                .iter()
                .any(|n| *n != params.len())
        {
            return Err(Error {
                code: "NR-OPTIM-102",
                message: "AdamW state shape or step is invalid",
                index: None,
            });
        }
        let b1 = f64::from(self.beta1);
        let b2 = f64::from(self.beta2);
        let correction1 = 1.0 - b1.powf(next_step as f64);
        let correction2 = 1.0 - b2.powf(next_step as f64);
        let mut updated = Vec::with_capacity(params.len());
        let mut moments = Vec::with_capacity(params.len());
        let mut variances = Vec::with_capacity(params.len());
        for index in 0..params.len() {
            let p = f64::from(params[index]);
            let g = f64::from(grads[index]);
            let m = f64::from(first[index]);
            let v = f64::from(second[index]);
            if ![p, g, m, v].iter().all(|value| value.is_finite()) {
                return Err(Error {
                    code: "NR-OPTIM-104",
                    message: "AdamW parameters, gradients and moments must be finite",
                    index: Some(index),
                });
            }
            if v < 0.0 {
                return Err(Error {
                    code: "NR-OPTIM-102",
                    message: "AdamW second moments must be nonnegative",
                    index: Some(index),
                });
            }
            let next_m = b1 * m + (1.0 - b1) * g;
            let next_v = b2 * v + (1.0 - b2) * g * g;
            let next_p = p * (1.0 - f64::from(self.lr) * f64::from(self.weight_decay))
                - f64::from(self.lr) * (next_m / correction1)
                    / ((next_v / correction2).sqrt() + f64::from(self.eps));
            let next = [next_p as f32, next_m as f32, next_v as f32];
            if !next.iter().all(|value| value.is_finite()) {
                return Err(Error {
                    code: "NR-OPTIM-104",
                    message: "AdamW update cannot be represented as finite f32 parameters and moments",
                    index: Some(index),
                });
            }
            updated.push(next[0]);
            moments.push(next[1]);
            variances.push(next[2]);
        }
        Ok((updated, moments, variances))
    }

    /// Device-resident counterpart of the CPU scalar reference. Moments remain
    /// f64 until the parameter update is complete; only the final three outputs
    /// round to f32. Different backend kernels may differ within f32 tolerances.
    pub(crate) fn update_resident(
        self,
        params: &candle_core::Tensor,
        grads: &candle_core::Tensor,
        first: &candle_core::Tensor,
        second: &candle_core::Tensor,
        next_step: i64,
    ) -> candle_core::Result<ResidentUpdate> {
        use candle_core::DType;
        if params.elem_count() == 0 {
            // There are no arithmetic results to compute; avoid zero-block
            // backend launches while preserving the empty parameter structure.
            return Ok((params.detach(), first.detach(), second.detach()));
        }
        let p = params.detach().to_dtype(DType::F64)?;
        let g = grads.detach().to_dtype(DType::F64)?;
        let m = first.detach().to_dtype(DType::F64)?;
        let v = second.detach().to_dtype(DType::F64)?;
        let b1 = f64::from(self.beta1);
        let b2 = f64::from(self.beta2);
        let correction1 = 1.0 - b1.powf(next_step as f64);
        let correction2 = 1.0 - b2.powf(next_step as f64);
        let next_m = m.affine(b1, 0.0)?.add(&g.affine(1.0 - b1, 0.0)?)?;
        let next_v = v.affine(b2, 0.0)?.add(&g.sqr()?.affine(1.0 - b2, 0.0)?)?;
        let numerator = next_m.affine(f64::from(self.lr) / correction1, 0.0)?;
        let denominator = next_v
            .affine(1.0 / correction2, 0.0)?
            .sqrt()?
            .affine(1.0, f64::from(self.eps))?;
        let next_p = p
            .affine(1.0 - f64::from(self.lr) * f64::from(self.weight_decay), 0.0)?
            .sub(&numerator.div(&denominator)?)?;
        Ok((
            next_p.to_dtype(DType::F32)?.detach(),
            next_m.to_dtype(DType::F32)?.detach(),
            next_v.to_dtype(DType::F32)?.detach(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Tensor};

    #[test]
    fn resident_composition_matches_scalar_reference_across_saved_moment_rounding()
    -> candle_core::Result<()> {
        let config = AdamW {
            lr: 0.03,
            beta1: 0.75,
            beta2: 0.95,
            eps: 0.0001,
            weight_decay: 0.2,
        };
        let mut p = vec![1.0_f32, -0.5, 0.0, 0.000001];
        let mut m = vec![0.0; 4];
        let mut v = vec![0.0; 4];
        let mut resident_p = Tensor::from_vec(p.clone(), 4, &Device::Cpu)?;
        let mut resident_m = Tensor::from_vec(m.clone(), 4, &Device::Cpu)?;
        let mut resident_v = Tensor::from_vec(v.clone(), 4, &Device::Cpu)?;
        for step in 1..=4 {
            let g = vec![0.5_f32 * step as f32, -0.25, 0.00001, -0.75];
            let expected = config
                .update(&p, &g, &m, &v, step)
                .unwrap_or_else(|_| panic!("valid reference update"));
            let gradient = Tensor::from_vec(g, 4, &Device::Cpu)?;
            let actual =
                config.update_resident(&resident_p, &gradient, &resident_m, &resident_v, step)?;
            for (tensor, expected) in [
                (&actual.0, &expected.0),
                (&actual.1, &expected.1),
                (&actual.2, &expected.2),
            ] {
                for (actual, expected) in tensor.to_vec1::<f32>()?.into_iter().zip(expected) {
                    assert!(
                        (actual - expected).abs() <= 2e-7 * expected.abs().max(1.0),
                        "{actual} != {expected}"
                    );
                }
                assert!(!tensor.is_variable());
            }
            (p, m, v) = expected;
            (resident_p, resident_m, resident_v) = actual;
        }
        Ok(())
    }
}
