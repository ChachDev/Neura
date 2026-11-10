//! Device-aware text-model primitives. Integer labels never enter the derivative graph.
use crate::tensor::normalized_exp;
use candle_core::{DType, Tensor};

pub(crate) fn embedding(weights: &Tensor, ids: &Tensor) -> candle_core::Result<Tensor> {
    let (vocabulary, width) = weights.dims2()?;
    let indices = ids.flatten_all()?.to_vec1::<i64>()?;
    if indices
        .iter()
        .any(|i| *i < 0 || *i as u64 >= vocabulary as u64)
    {
        candle_core::bail!("embedding token ID is outside the vocabulary")
    }
    let mut shape = ids.dims().to_vec();
    shape.push(width);
    let indices = Tensor::from_vec(
        indices.into_iter().map(|i| i as u32).collect::<Vec<_>>(),
        ids.elem_count(),
        weights.device(),
    )?;
    weights.index_select(&indices, 0)?.reshape(shape)
}

pub(crate) fn cross_entropy(
    logits: &Tensor,
    labels: &Tensor,
    ignore: Option<i64>,
) -> candle_core::Result<Tensor> {
    let Some(&classes) = logits.dims().last() else {
        candle_core::bail!("cross_entropy logits need a class axis")
    };
    if classes == 0 || labels.dims() != &logits.dims()[..logits.rank() - 1] {
        candle_core::bail!(
            "cross_entropy label shape must match all logits axes except the class axis"
        )
    }
    let ids = labels.flatten_all()?.to_vec1::<i64>()?;
    let mut active = 0usize;
    let mut indices = Vec::with_capacity(ids.len());
    let mut mask = Vec::with_capacity(ids.len());
    for id in ids {
        if ignore == Some(id) {
            indices.push(0u32);
            mask.push(0.0f32);
        } else if id < 0 || id as u64 >= classes as u64 {
            candle_core::bail!("cross_entropy class ID is out of bounds")
        } else {
            indices.push(id as u32);
            mask.push(1.0f32);
            active += 1;
        }
    }
    if active == 0 {
        candle_core::bail!("cross_entropy needs at least one non-ignored label")
    }
    let rows = labels.elem_count();
    let mask = Tensor::from_vec(mask, rows, logits.device())?;
    let condition = mask.to_dtype(DType::U8)?;
    let logits = logits.to_dtype(DType::F64)?.reshape((rows, classes))?;
    // Remove ignored rows before normalization as well as after selection. This
    // prevents ignored NaN/Inf logits from producing 0*NaN in backward.
    let valid_rows = condition
        .reshape((rows, 1))?
        .broadcast_as((rows, classes))?;
    let logits = valid_rows.where_cond(&logits, &logits.zeros_like()?)?;
    if !crate::tensor::all_finite(&[&logits])? {
        candle_core::bail!("cross_entropy active logits must be finite")
    }
    let log_probabilities = normalized_exp(&logits, 1, true)?;
    let indices = Tensor::from_vec(indices, (rows, 1), logits.device())?;
    let selected = log_probabilities.gather(&indices, 1)?.reshape(rows)?;
    // where selects ignored rows, avoiding 0 * infinity in the forward pass.
    condition
        .where_cond(&selected, &selected.zeros_like()?)?
        .sum_all()?
        .affine(-1.0 / active as f64, 0.0)?
        .to_dtype(DType::F32)
}

pub(crate) fn layer_norm(input: &Tensor, epsilon: f32) -> candle_core::Result<Tensor> {
    if !epsilon.is_finite() || epsilon <= 0.0 {
        candle_core::bail!("layer_norm epsilon must be finite and positive")
    }
    let Some(&width) = input.dims().last() else {
        candle_core::bail!("layer_norm needs at least one axis")
    };
    if width == 0 {
        candle_core::bail!("layer_norm last axis must be nonempty")
    }
    let axis = input.rank() - 1;
    let mean = input.mean_keepdim(axis)?;
    let centered = input.broadcast_sub(&mean)?;
    let denominator = centered
        .sqr()?
        .mean_keepdim(axis)?
        .affine(1.0, f64::from(epsilon))?
        .sqrt()?;
    centered.broadcast_div(&denominator)
}

pub(crate) fn causal_attention(q: &Tensor, k: &Tensor, v: &Tensor) -> candle_core::Result<Tensor> {
    let rank = q.rank();
    if rank < 2 || k.rank() != rank || v.rank() != rank {
        candle_core::bail!("causal_attention requires matching ranks >= 2")
    }
    let time = q.dims()[rank - 2];
    let width = q.dims()[rank - 1];
    if time == 0
        || width == 0
        || k.dims() != q.dims()
        || v.dims()[..rank - 1] != q.dims()[..rank - 1]
    {
        candle_core::bail!(
            "causal_attention requires equal batch/time axes and equal nonempty Q/K widths"
        )
    }
    let scores = q
        .contiguous()?
        .matmul(&k.transpose(rank - 2, rank - 1)?.contiguous()?)?
        .affine(1.0 / (width as f64).sqrt(), 0.0)?;
    let mask = (0..time)
        .flat_map(|row| (0..time).map(move |col| if col > row { f32::NEG_INFINITY } else { 0.0 }))
        .collect::<Vec<_>>();
    let mask = Tensor::from_vec(mask, (time, time), q.device())?;
    let scores = scores.broadcast_add(&mask)?;
    normalized_exp(&scores, rank - 1, false)?.matmul(&v.contiguous()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Var};
    #[test]
    fn repeated_embedding_ids_accumulate_gradients() -> candle_core::Result<()> {
        let weights = Var::from_tensor(&Tensor::new(
            &[[1.0f32, 2.0], [3.0, 4.0], [5.0, 6.0]],
            &Device::Cpu,
        )?)?;
        let ids = Tensor::new(&[2i64, 0, 2], &Device::Cpu)?;
        let output = embedding(&weights, &ids)?;
        assert_eq!(
            output.to_vec2::<f32>()?,
            vec![vec![5.0, 6.0], vec![1.0, 2.0], vec![5.0, 6.0]]
        );
        let g = output.sum_all()?.backward()?;
        assert_eq!(
            g.get(&weights).unwrap().to_vec2::<f32>()?,
            vec![vec![1.0, 1.0], vec![0.0, 0.0], vec![2.0, 2.0]]
        );
        assert!(embedding(&weights, &Tensor::new(&[-1i64], &Device::Cpu)?).is_err());
        Ok(())
    }
    #[test]
    fn class_loss_matches_reference_and_mask_gradient() -> candle_core::Result<()> {
        let logits = Var::from_tensor(&Tensor::new(
            &[[1.0f32, 2.0, 3.0], [2.0, 1.0, 0.0]],
            &Device::Cpu,
        )?)?;
        let ids = Tensor::new(&[2i64, -1], &Device::Cpu)?;
        let loss = cross_entropy(&logits, &ids, Some(-1))?;
        let expected = (1.0f64 + (-1.0f64).exp() + (-2.0f64).exp()).ln();
        assert!((f64::from(loss.to_scalar::<f32>()?) - expected).abs() < 2e-7);
        let g = loss.backward()?;
        let values = g.get(&logits).unwrap().to_vec2::<f32>()?;
        let denominator = 1.0 + (-1.0f64).exp() + (-2.0f64).exp();
        for (a, e) in values[0].iter().zip([
            (-2.0f64).exp() / denominator,
            (-1.0f64).exp() / denominator,
            1.0 / denominator - 1.0,
        ]) {
            assert!((f64::from(*a) - e).abs() < 2e-7);
        }
        assert_eq!(values[1], vec![0.0; 3]);
        assert!(
            cross_entropy(&logits, &Tensor::new(&[-1i64, -1], &Device::Cpu)?, Some(-1)).is_err()
        );
        Ok(())
    }
    #[test]
    fn causal_attention_cannot_see_future() -> candle_core::Result<()> {
        let q = Tensor::new(&[[0.5f32, 1.0], [1.0, 0.0], [0.0, 1.0]], &Device::Cpu)?;
        let v = Tensor::new(&[[1.0f32, 2.0], [3.0, 4.0], [5.0, 6.0]], &Device::Cpu)?;
        let future = Tensor::new(
            &[[1.0f32, 2.0], [3.0, 4.0], [1000.0, -1000.0]],
            &Device::Cpu,
        )?;
        let a = causal_attention(&q, &q, &v)?.to_vec2::<f32>()?;
        let b = causal_attention(&q, &q, &future)?.to_vec2::<f32>()?;
        assert_eq!(&a[..2], &b[..2]);
        assert_ne!(a[2], b[2]);
        assert_eq!(a[0], vec![1.0, 2.0]);
        let v = Var::from_tensor(&v)?;
        let first = causal_attention(&q, &q, &v)?.narrow(0, 0, 1)?.sum_all()?;
        let g = first.backward()?;
        assert_eq!(
            g.get(&v).unwrap().to_vec2::<f32>()?,
            vec![vec![1.0, 1.0], vec![0.0, 0.0], vec![0.0, 0.0]]
        );
        Ok(())
    }
    #[test]
    fn normalization_has_zero_mean_and_differentiates() -> candle_core::Result<()> {
        let input = Var::from_tensor(&Tensor::new(
            &[[1.0f32, 2.0, 3.0], [4.0, 4.0, 4.0]],
            &Device::Cpu,
        )?)?;
        let normalized = layer_norm(&input, 1e-5)?;
        for row in normalized.to_vec2::<f32>()? {
            assert!(row.iter().sum::<f32>().abs() < 1e-6);
        }
        let weighted = normalized
            .mul(&Tensor::new(
                &[[1.0f32, 2.0, 0.0], [0.0, 0.0, 0.0]],
                &Device::Cpu,
            )?)?
            .sum_all()?;
        assert!(
            weighted
                .backward()?
                .get(&input)
                .unwrap()
                .flatten_all()?
                .to_vec1::<f32>()?
                .iter()
                .all(|v| v.is_finite())
        );
        Ok(())
    }
}
