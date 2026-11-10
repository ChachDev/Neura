//! Deterministic initialization and explicit, immutable optimizer state.
use candle_core::{DType, Device, Tensor};

/// Version 1: SplitMix64 and Box–Muller, with no global random state.
/// Transcendental rounding is guaranteed reproducible within the same build/platform.
pub(crate) fn normal(seed: i64, dims: &[usize]) -> candle_core::Result<Tensor> {
    let count = dims
        .iter()
        .try_fold(1usize, |n, d| n.checked_mul(*d))
        .ok_or_else(|| candle_core::Error::Msg("random tensor size overflow".into()))?;
    let mut state = seed as u64;
    let mut values = Vec::with_capacity(count);
    while values.len() < count {
        let u = uniform(&mut state);
        let v = uniform(&mut state);
        let radius = (-2.0 * u.ln()).sqrt();
        let angle = std::f64::consts::TAU * v;
        values.push((radius * angle.cos()) as f32);
        if values.len() < count {
            values.push((radius * angle.sin()) as f32);
        }
    }
    Tensor::from_vec(values, dims, &Device::Cpu)
}

pub(crate) fn next_random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut value = *state;
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
    value ^ (value >> 31)
}

fn uniform(state: &mut u64) -> f64 {
    // Midpoints avoid both log(0) and an endpoint of 1.
    ((next_random(state) >> 12) as f64 + 0.5) / 4_503_599_627_370_496.0
}

pub(crate) fn finite(tensor: &Tensor) -> candle_core::Result<bool> {
    if tensor.dtype() != DType::F32 {
        return Ok(true);
    }
    Ok(tensor
        .flatten_all()?
        .to_vec1::<f32>()?
        .iter()
        .all(|x| x.is_finite()))
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AdamW {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub epsilon: f32,
    pub decay: f32,
}

impl AdamW {
    pub(crate) fn validate(self) -> candle_core::Result<()> {
        if !self.lr.is_finite()
            || self.lr < 0.0
            || !(0.0..1.0).contains(&self.beta1)
            || !(0.0..1.0).contains(&self.beta2)
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.0
            || !self.decay.is_finite()
            || self.decay < 0.0
        {
            candle_core::bail!(
                "AdamW requires finite lr/decay >= 0, 0 <= betas < 1 and epsilon > 0"
            )
        }
        Ok(())
    }

    /// `step` is the number of updates already applied. Returns detached values.
    pub(crate) fn update(
        self,
        p: &Tensor,
        g: &Tensor,
        m: &Tensor,
        v: &Tensor,
        step: i64,
    ) -> candle_core::Result<(Tensor, Tensor, Tensor)> {
        self.validate()?;
        if step < 0 || step == i64::MAX {
            candle_core::bail!("AdamW step must be in 0..i64::MAX")
        }
        for item in [p, g, m, v] {
            if item.dtype() != DType::F32 || item.dims() != p.dims() || !finite(item)? {
                candle_core::bail!(
                    "AdamW parameters, gradients and moments require identical f32 shapes and finite values"
                )
            }
        }
        if v.flatten_all()?.to_vec1::<f32>()?.iter().any(|x| *x < 0.0) {
            candle_core::bail!("AdamW second moment cannot be negative")
        }
        let b1 = f64::from(self.beta1);
        let b2 = f64::from(self.beta2);
        let m = m
            .detach()
            .affine(b1, 0.0)?
            .add(&g.detach().affine(1.0 - b1, 0.0)?)?;
        let v = v
            .detach()
            .affine(b2, 0.0)?
            .add(&g.detach().sqr()?.affine(1.0 - b2, 0.0)?)?;
        let t = (step + 1) as f64;
        let m_hat = m.affine(1.0 / (1.0 - b1.powf(t)), 0.0)?;
        let denominator = v
            .affine(1.0 / (1.0 - b2.powf(t)), 0.0)?
            .sqrt()?
            .affine(1.0, f64::from(self.epsilon))?;
        let update = m_hat.div(&denominator)?.affine(f64::from(self.lr), 0.0)?;
        let p = p
            .detach()
            .affine(1.0 - f64::from(self.lr) * f64::from(self.decay), 0.0)?
            .sub(&update)?;
        if !finite(&p)? || !finite(&m)? || !finite(&v)? {
            candle_core::bail!("AdamW produced non-finite values; previous state is unchanged")
        }
        Ok((p.detach(), m.detach(), v.detach()))
    }
}

/// A single scale for the complete parameter tree, accumulated in f64.
pub(crate) fn clip_scale(gradients: &[Tensor], maximum: f32) -> candle_core::Result<f64> {
    if !maximum.is_finite() || maximum <= 0.0 {
        candle_core::bail!("clip_grad_norm requires a finite positive maximum")
    }
    let mut squares = 0.0f64;
    for gradient in gradients {
        for value in gradient.flatten_all()?.to_vec1::<f32>()? {
            if !value.is_finite() {
                candle_core::bail!("clip_grad_norm received a non-finite gradient")
            }
            squares += f64::from(value).powi(2);
        }
    }
    let norm = squares.sqrt();
    Ok(if norm > f64::from(maximum) {
        f64::from(maximum) / norm
    } else {
        1.0
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn splitmix_vectors_and_normal_reproducibility() -> candle_core::Result<()> {
        let mut state = 0;
        assert_eq!(next_random(&mut state), 0xe220a8397b1dcdaf);
        assert_eq!(next_random(&mut state), 0x6e789e6aa1b965f4);
        let a = normal(42, &[2, 3])?.flatten_all()?.to_vec1::<f32>()?;
        // Independently calculated binary64 Box–Muller values for SplitMix seed 42.
        let expected = [
            0.41471975043153014,
            0.6526812221519431,
            -0.8918862136277574,
            1.3268335628141057,
            1.7295930879374015,
            -1.883416788902816,
        ];
        for (value, reference) in a.iter().zip(expected) {
            assert!((f64::from(*value) - reference).abs() < 1e-7);
        }
        assert_eq!(a, normal(42, &[6])?.to_vec1::<f32>()?);
        assert_ne!(a, normal(43, &[6])?.to_vec1::<f32>()?);
        assert!(a.iter().all(|x| x.is_finite()));
        assert_eq!(normal(42, &[0, 2])?.elem_count(), 0);
        Ok(())
    }
    #[test]
    fn adamw_matches_scalar_reference_and_keeps_input() -> candle_core::Result<()> {
        let options = AdamW {
            lr: 0.01,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            decay: 0.1,
        };
        let mut p = Tensor::new(&[1.0f32, -2.0], &Device::Cpu)?;
        let original = p.clone();
        let mut m = p.zeros_like()?;
        let mut v = p.zeros_like()?;
        let mut expected = [1.0f64, -2.0];
        let mut em = [0.0f64; 2];
        let mut ev = [0.0f64; 2];
        for step in 0..10 {
            let values = [0.2f32 + step as f32 * 0.01, -0.3];
            let g = Tensor::new(&values, &Device::Cpu)?;
            (p, m, v) = options.update(&p, &g, &m, &v, step)?;
            for i in 0..2 {
                let b1 = f64::from(options.beta1);
                let b2 = f64::from(options.beta2);
                em[i] = b1 * em[i] + (1.0 - b1) * f64::from(values[i]);
                ev[i] = b2 * ev[i] + (1.0 - b2) * f64::from(values[i]).powi(2);
                let update = (em[i] / (1.0 - b1.powi(step as i32 + 1)))
                    / ((ev[i] / (1.0 - b2.powi(step as i32 + 1))).sqrt()
                        + f64::from(options.epsilon));
                expected[i] = expected[i]
                    * (1.0 - f64::from(options.lr) * f64::from(options.decay))
                    - f64::from(options.lr) * update;
            }
        }
        for (a, e) in p.to_vec1::<f32>()?.iter().zip(expected) {
            assert!((f64::from(*a) - e).abs() < 2e-6);
        }
        assert_eq!(original.to_vec1::<f32>()?, vec![1.0, -2.0]);
        assert!(options.update(&p, &p, &m, &v, -1).is_err());
        let bad = Tensor::new(&[f32::INFINITY, 0.0], &Device::Cpu)?;
        assert!(options.update(&p, &bad, &m, &v, 10).is_err());
        assert!(
            (clip_scale(&[Tensor::new(&[3.0f32, 4.0], &Device::Cpu)?], 1.0)? - 0.2).abs() < 1e-12
        );
        Ok(())
    }
}
