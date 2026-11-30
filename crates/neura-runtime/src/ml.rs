//! Device-aware text-model primitives. Integer labels never enter the derivative graph.
use crate::tensor::normalized_exp;
use candle_core::{DType, Tensor};

pub(crate) fn embedding(weights: &Tensor, ids: &Tensor) -> candle_core::Result<Tensor> {
    let (vocabulary, width) = weights.dims2()?;
    let indices = crate::tensor::host_values::<i64>(ids)?;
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
    let ids = crate::tensor::host_values::<i64>(labels)?;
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

/// Dense compatibility path for the fused portable loss. The interpreter
/// reserves the full logits and derivative workspace before entering this path.
pub(crate) fn linear_cross_entropy_with_executor(
    hidden: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    labels: &Tensor,
    ignore: i64,
    executor: &crate::backend::MatmulExecutor,
) -> candle_core::Result<Tensor> {
    for input in [hidden, weight, bias] {
        if !crate::tensor::all_finite(&[input])? {
            candle_core::bail!("linear_cross_entropy inputs must be finite")
        }
    }
    let ids = crate::tensor::host_values::<i64>(labels)?;
    let classes = weight.dims()[1];
    if ids
        .iter()
        .any(|&id| id != ignore && (id < 0 || id as u64 >= classes as u64))
    {
        candle_core::bail!("linear_cross_entropy class ID is out of bounds")
    }
    if ids.is_empty() {
        // Keep every differentiable operand connected without an empty GEMM.
        return &(&hidden.affine(0.0, 0.0)?.sum_all()? + &weight.affine(0.0, 0.0)?.sum_all()?)?
            + &bias.affine(0.0, 0.0)?.sum_all()?;
    }
    let logits = executor
        .matmul(
            &hidden
                .reshape((ids.len(), weight.dims()[0]))?
                .contiguous()?,
            &weight.contiguous()?,
        )?
        .broadcast_add(bias)?;
    if !crate::tensor::all_finite(&[&logits])? {
        candle_core::bail!("linear_cross_entropy projected logits must be finite")
    }
    if ids.iter().all(|&id| id == ignore) {
        return logits.affine(0.0, 0.0)?.sum_all();
    }
    cross_entropy(&logits, &labels.reshape(ids.len())?, Some(ignore))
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
    // The input contract is f32, but both its mean and centered square can
    // overflow in f32 even when every input is finite. Keep the complete
    // normalization (including its derivative graph) in f64 and round only
    // the result. Every finite f32 square fits in f64.
    let input = input.to_dtype(DType::F64)?;
    let axis = input.rank() - 1;
    let mean = input.mean_keepdim(axis)?;
    let centered = input.broadcast_sub(&mean)?;
    let denominator = centered
        .sqr()?
        .mean_keepdim(axis)?
        .affine(1.0, f64::from(epsilon))?
        .sqrt()?;
    centered.broadcast_div(&denominator)?.to_dtype(DType::F32)
}

#[cfg(test)]
pub(crate) fn causal_attention(q: &Tensor, k: &Tensor, v: &Tensor) -> candle_core::Result<Tensor> {
    causal_attention_with_executor(q, k, v, &crate::backend::MatmulExecutor::Candle)
}

pub(crate) fn causal_attention_with_executor(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    executor: &crate::backend::MatmulExecutor,
) -> candle_core::Result<Tensor> {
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
    let scores = executor
        .matmul(
            &q.contiguous()?,
            &k.transpose(rank - 2, rank - 1)?.contiguous()?,
        )?
        .affine(1.0 / (width as f64).sqrt(), 0.0)?;
    let mask = (0..time)
        .flat_map(|row| (0..time).map(move |col| if col > row { f32::NEG_INFINITY } else { 0.0 }))
        .collect::<Vec<_>>();
    let mask = Tensor::from_vec(mask, (time, time), q.device())?;
    let scores = scores.broadcast_add(&mask)?;
    executor.matmul(&normalized_exp(&scores, rank - 1, false)?, &v.contiguous()?)
}

/// Candle compatibility implementation. Expansion is differentiable, but this
/// path is not the native grouped GPU kernel. The interpreter must charge both
/// expanded K/V and the quadratic score workspace before calling it.
pub(crate) fn grouped_attention_with_executor(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    causal: bool,
    executor: &crate::backend::MatmulExecutor,
) -> candle_core::Result<Tensor> {
    let shape = crate::portable::kernel::grouped_attention_shape(q.dims(), k.dims(), v.dims())
        .map_err(candle_core::Error::Msg)?;
    if shape.contains(&0) {
        return Tensor::zeros(shape, candle_core::DType::F32, q.device());
    }
    let (b, hq, tq, d) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
    let (hkv, tk, dv) = (k.dims()[1], k.dims()[2], v.dims()[3]);
    let groups = hq / hkv;
    let expanded_k = k
        .reshape((b, hkv, 1, tk, d))?
        .broadcast_as((b, hkv, groups, tk, d))?
        .contiguous()?
        .reshape((b, hq, tk, d))?;
    let expanded_v = v
        .reshape((b, hkv, 1, tk, dv))?
        .broadcast_as((b, hkv, groups, tk, dv))?
        .contiguous()?
        .reshape((b, hq, tk, dv))?;
    let mut scores = executor
        .matmul(&q.contiguous()?, &expanded_k.transpose(2, 3)?.contiguous()?)?
        .affine(1.0 / (d as f64).sqrt(), 0.0)?;
    if causal {
        let mask = (0..tq)
            .flat_map(|row| (0..tk).map(move |col| if col > row { f32::NEG_INFINITY } else { 0.0 }))
            .collect::<Vec<_>>();
        scores = scores.broadcast_add(&Tensor::from_vec(mask, (tq, tk), q.device())?)?;
    }
    executor.matmul(&normalized_exp(&scores, 3, false)?, &expanded_v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Var};

    // Scalar f64 references deliberately use no tensor/backend operations.
    fn reference_layer_norm(input: &[f64], epsilon: f64) -> Vec<f64> {
        let mean = input.iter().sum::<f64>() / input.len() as f64;
        let variance = input.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / input.len() as f64;
        input
            .iter()
            .map(|x| (x - mean) / (variance + epsilon).sqrt())
            .collect()
    }

    #[test]
    fn layer_norm_extreme_finite_inputs_match_scalar_forward_and_analytic_gradient()
    -> candle_core::Result<()> {
        let epsilon = 1e-5_f32;
        let coefficients = [0.2_f32, -0.7, 1.3, 0.6];
        for values in [
            [f32::MAX; 4],
            [1e20_f32, -1e20, 1e20, -1e20],
            [f32::MAX, -f32::MAX, f32::MAX / 4.0, -f32::MAX / 4.0],
            [1.0_f32, 1.000001, 0.999999, 1.000002],
        ] {
            let input = Var::from_tensor(&Tensor::new(&values, &Device::Cpu)?)?;
            let output = layer_norm(&input, epsilon)?;
            let x = values.map(f64::from);
            let expected = reference_layer_norm(&x, f64::from(epsilon));
            for (actual, expected) in output.to_vec1::<f32>()?.iter().zip(expected) {
                assert!(actual.is_finite());
                assert!((f64::from(*actual) - expected).abs() < 2e-6);
            }
            let gradients = output
                .mul(&Tensor::new(&coefficients, &Device::Cpu)?)?
                .sum_all()?
                .backward()?;
            let gradient = gradients.get(&input).unwrap().to_vec1::<f32>()?;
            let mean = x.iter().sum::<f64>() / 4.0;
            let variance = x.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 4.0;
            let sigma = (variance + f64::from(epsilon)).sqrt();
            let weights = coefficients.map(f64::from);
            let mean_weight = weights.iter().sum::<f64>() / 4.0;
            let mean_weight_center = x
                .iter()
                .zip(weights)
                .map(|(x, w)| (x - mean) * w)
                .sum::<f64>()
                / 4.0;
            for index in 0..4 {
                let expected = (weights[index] - mean_weight) / sigma
                    - (x[index] - mean) * mean_weight_center / sigma.powi(3);
                let actual = f64::from(gradient[index]);
                assert!(actual.is_finite());
                assert!(
                    (actual - expected).abs() <= 1e-43 + expected.abs() * 3e-5,
                    "input {values:?}, gradient {index}: {actual} vs {expected}"
                );
            }
        }
        Ok(())
    }

    fn reference_attention_block(input: &[f64], coefficients: &[f64]) -> (Vec<f64>, f64) {
        let width = 3;
        let normalized = input
            .chunks_exact(width)
            .flat_map(|row| reference_layer_norm(row, 0.01_f32.into()))
            .collect::<Vec<_>>();
        let mut output = Vec::new();
        for row in 0..3 {
            let query = &normalized[row * width..(row + 1) * width];
            let scores = (0..=row)
                .map(|column| {
                    query
                        .iter()
                        .zip(&normalized[column * width..(column + 1) * width])
                        .map(|(q, k)| q * k)
                        .sum::<f64>()
                        / (width as f64).sqrt()
                })
                .collect::<Vec<_>>();
            let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let denominator = scores.iter().map(|s| (s - maximum).exp()).sum::<f64>();
            let residual = (0..width)
                .map(|index| {
                    input[row * width + index]
                        + scores
                            .iter()
                            .enumerate()
                            .map(|(column, score)| {
                                (score - maximum).exp() / denominator
                                    * normalized[column * width + index]
                            })
                            .sum::<f64>()
                })
                .collect::<Vec<_>>();
            output.extend(reference_layer_norm(&residual, 0.01_f32.into()));
        }
        let loss = output.iter().zip(coefficients).map(|(x, w)| x * w).sum();
        (output, loss)
    }

    #[test]
    fn normalized_causal_residual_block_matches_independent_forward_and_all_gradients()
    -> candle_core::Result<()> {
        let input = [0.2_f32, -0.7, 1.3, 1.2, 0.5, -0.2, -0.9, 0.4, 0.8];
        let weights = [1.0_f32, -0.5, 0.3, -0.2, 0.7, 1.4, 0.9, -0.3, 0.6];
        let parameter = Var::from_tensor(&Tensor::from_vec(input.to_vec(), (3, 3), &Device::Cpu)?)?;
        let normalized = layer_norm(&parameter, 0.01)?;
        let attended = causal_attention(&normalized, &normalized, &normalized)?;
        let output = layer_norm(&parameter.add(&attended)?, 0.01)?;
        let scalar_input = input.map(f64::from);
        let scalar_weights = weights.map(f64::from);
        let (expected, expected_loss) = reference_attention_block(&scalar_input, &scalar_weights);
        for (actual, expected) in output.flatten_all()?.to_vec1::<f32>()?.iter().zip(expected) {
            assert!((f64::from(*actual) - expected).abs() < 2e-6);
        }
        let loss = output
            .mul(&Tensor::from_vec(weights.to_vec(), (3, 3), &Device::Cpu)?)?
            .sum_all()?;
        assert!((f64::from(loss.to_scalar::<f32>()?) - expected_loss).abs() < 2e-6);
        let gradients = loss.backward()?;
        let actual = gradients
            .get(&parameter)
            .unwrap()
            .flatten_all()?
            .to_vec1::<f32>()?;
        for index in 0..input.len() {
            let mut plus = scalar_input;
            let mut minus = scalar_input;
            plus[index] += 1e-5;
            minus[index] -= 1e-5;
            let expected = (reference_attention_block(&plus, &scalar_weights).1
                - reference_attention_block(&minus, &scalar_weights).1)
                / 2e-5;
            assert!(
                (f64::from(actual[index]) - expected).abs() < 3e-6 + expected.abs() * 3e-5,
                "gradient {index}: {} vs {expected}",
                actual[index]
            );
        }
        Ok(())
    }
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

#[cfg(test)]
mod grouped_tests {
    use super::*;
    use candle_core::{Device, Var};
    #[test]
    fn grouped_candle_compatibility_sums_shared_kv_gradients() -> candle_core::Result<()> {
        let q = Var::from_tensor(&Tensor::zeros(
            (1, 4, 2, 2),
            candle_core::DType::F32,
            &Device::Cpu,
        )?)?;
        let k = Var::from_tensor(&Tensor::zeros(
            (1, 2, 3, 2),
            candle_core::DType::F32,
            &Device::Cpu,
        )?)?;
        let v = Var::from_tensor(&Tensor::from_vec(
            vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0],
            (1, 2, 3, 1),
            &Device::Cpu,
        )?)?;
        for causal in [false, true] {
            let out = grouped_attention_with_executor(
                &q,
                &k,
                &v,
                causal,
                &crate::backend::MatmulExecutor::Candle,
            )?;
            let expected = if causal {
                vec![1.0, 1.5, 1.0, 1.5, 4.0, 4.5, 4.0, 4.5]
            } else {
                vec![2.0, 2.0, 2.0, 2.0, 5.0, 5.0, 5.0, 5.0]
            };
            let actual = out.flatten_all()?.to_vec1::<f32>()?;
            for (a, b) in actual.iter().zip(expected) {
                assert!((*a - b).abs() < 1e-6);
            }
            let gradients = out.sum_all()?.backward()?;
            let actual = gradients.get(&v).unwrap().flatten_all()?.to_vec1::<f32>()?;
            let expected = if causal {
                vec![3.0, 1.0, 0.0, 3.0, 1.0, 0.0]
            } else {
                vec![4.0 / 3.0; 6]
            };
            for (a, b) in actual.iter().zip(expected) {
                assert!((*a - b).abs() < 1e-5);
            }
            assert_eq!(gradients.get(&k).unwrap().dims(), &[1, 2, 3, 2]);
        }
        Ok(())
    }
}
