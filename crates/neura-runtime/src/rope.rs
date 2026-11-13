//! Adjacent-pair rotary positions. Constants do not enter the derivative graph.
use candle_core::{DType, Tensor};

pub(crate) const MAX_POSITION: usize = 1_000_000;

pub(crate) fn apply(input: &Tensor, offset: usize, theta: f32) -> candle_core::Result<Tensor> {
    let (batch, heads, time, width) = input.dims4()?;
    if width == 0
        || width % 2 != 0
        || !theta.is_finite()
        || theta <= 1.0
        || offset
            .checked_add(time)
            .is_none_or(|end| end > MAX_POSITION)
    {
        candle_core::bail!(
            "rope requires an even positive head width, finite theta > 1, and positions in 0..1000000"
        )
    }
    if input.elem_count() == 0 {
        return Ok(input.clone());
    }
    let pairs = width / 2;
    let mut cosines = Vec::with_capacity(time * pairs);
    let mut sines = Vec::with_capacity(time * pairs);
    for position in offset..offset + time {
        for pair in 0..pairs {
            let angle = position as f64 * f64::from(theta).powf(-2.0 * pair as f64 / width as f64);
            cosines.push(angle.cos() as f32);
            sines.push(angle.sin() as f32);
        }
    }
    let cosines = Tensor::from_vec(cosines, (1, 1, time, pairs), input.device())?;
    let sines = Tensor::from_vec(sines, (1, 1, time, pairs), input.device())?;
    let input = input.reshape((batch, heads, time, pairs, 2))?;
    let even = input.narrow(4, 0, 1)?.squeeze(4)?;
    let odd = input.narrow(4, 1, 1)?.squeeze(4)?;
    let rotated_even = even
        .broadcast_mul(&cosines)?
        .sub(&odd.broadcast_mul(&sines)?)?;
    let rotated_odd = even
        .broadcast_mul(&sines)?
        .add(&odd.broadcast_mul(&cosines)?)?;
    Tensor::stack(&[&rotated_even, &rotated_odd], 4)?
        .reshape((batch, heads, time, width))?
        .to_dtype(DType::F32)
}
