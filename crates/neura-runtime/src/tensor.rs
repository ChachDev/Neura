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

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        storage: &candle_core::CudaStorage,
        layout: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::backend::{BackendDevice, BackendStorage};
        use candle_core::op::CmpOp;
        if storage.dtype() != DType::F32 {
            candle_core::bail!("Neura ReLU requires f32")
        }
        let shape = layout.shape().clone();
        let contiguous = Layout::contiguous(shape.clone());
        let zeros = storage.device().zeros_impl(&shape, DType::F32)?;
        if shape.elem_count() == 0 {
            return Ok((zeros, shape));
        }
        // All masks and selections stay on the selected CUDA device. In
        // particular, NaN is selected from the original input rather than lost
        // through a backend max convention. The result is contiguous.
        let positive = storage.cmp(CmpOp::Gt, &zeros, layout, &contiguous)?;
        let ordinary = positive.where_cond(&contiguous, storage, layout, &zeros, &contiguous)?;
        let not_nan = storage.cmp(CmpOp::Eq, storage, layout, layout)?;
        let output = not_nan.where_cond(&contiguous, &ordinary, &contiguous, storage, layout)?;
        Ok((output, shape))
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

pub(crate) fn scalar(x: f32, device: &Device) -> candle_core::Result<Tensor> {
    Tensor::new(x, device)
}

/// Candle downloads the entire backing storage for CUDA host reads. Even an
/// already contiguous narrow view therefore needs a new logical-sized buffer.
/// Callers reserve this copy before invoking the helper. CPU reads use layout
/// offsets directly and need no such device copy.
pub(crate) fn host_read_source(value: &Tensor) -> candle_core::Result<Tensor> {
    let value = value.detach();
    if value.device().is_cpu() {
        Ok(value)
    } else {
        value.force_contiguous()
    }
}

pub(crate) fn host_values<T: candle_core::WithDType>(
    value: &Tensor,
) -> candle_core::Result<Vec<T>> {
    host_read_source(value)?.flatten_all()?.to_vec1::<T>()
}

pub(crate) fn host_scalar<T: candle_core::WithDType>(value: &Tensor) -> candle_core::Result<T> {
    host_read_source(value)?.to_scalar::<T>()
}

pub(crate) fn host_value_copies(value: &Tensor) -> usize {
    if value.device().is_cpu() {
        1 + usize::from(!value.is_contiguous())
    } else {
        3
    }
}

fn finite_mask(value: &Tensor) -> candle_core::Result<Tensor> {
    value.detach().abs()?.le(f64::from(f32::MAX))
}

/// Reduce validation masks on the execution device; only one bounded scalar is
/// copied to the host. Element counts are bounded below u32::MAX by the runtime.
fn all_mask(mask: &Tensor) -> candle_core::Result<bool> {
    if mask.elem_count() == 0 {
        return Ok(true);
    }
    Ok(mask.to_dtype(DType::U32)?.sum_all()?.to_scalar::<u32>()? as usize == mask.elem_count())
}

pub(crate) fn all_finite(values: &[&Tensor]) -> candle_core::Result<bool> {
    let Some(first) = values.first() else {
        return Ok(true);
    };
    if first.elem_count() == 0 {
        return Ok(true);
    }
    let mut mask = finite_mask(first)?;
    for value in &values[1..] {
        mask = mask.mul(&finite_mask(value)?)?;
    }
    all_mask(&mask)
}

pub(crate) fn all_nonnegative(value: &Tensor) -> candle_core::Result<bool> {
    if value.elem_count() == 0 {
        return Ok(true);
    }
    all_mask(&value.detach().ge(0.0)?)
}

pub(crate) fn probability_row_error(value: &Tensor) -> candle_core::Result<f64> {
    value
        .detach()
        .to_dtype(DType::F64)?
        .sum_keepdim(1)?
        .affine(1.0, -1.0)?
        .abs()?
        .flatten_all()?
        .max(0)?
        .to_scalar::<f64>()
}

pub(crate) fn nonfinite_index(value: &Tensor) -> candle_core::Result<Option<usize>> {
    if value.elem_count() == 0 {
        return Ok(None);
    }
    let mask = finite_mask(value)?;
    if all_mask(&mask)? {
        return Ok(None);
    }
    Ok(Some(
        mask.flatten_all()?.argmin(0)?.to_scalar::<u32>()? as usize
    ))
}

/// Stable mean cross entropy, differentiable in logits and soft targets.
/// The detached row maximum is only a numerical shift. All arithmetic before
/// the final scalar cast uses f64 so opposite finite f32 logits can be subtracted.
pub(crate) fn cross_entropy(logits: &Tensor, targets: &Tensor) -> candle_core::Result<Tensor> {
    let logits = logits.to_dtype(DType::F64)?;
    let targets = targets.to_dtype(DType::F64)?;
    let maximum = logits.detach().max_keepdim(1)?;
    let shifted = logits.broadcast_sub(&maximum)?;
    let normalizer = shifted.exp()?.sum_keepdim(1)?.log()?;
    let log_probabilities = shifted.broadcast_sub(&normalizer)?;
    targets
        .mul(&log_probabilities)?
        .sum_all()?
        .affine(-1.0 / logits.dims()[0] as f64, 0.0)?
        .to_dtype(DType::F32)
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

/// Subtract a constant maximum before exponentiation. Detaching that shift keeps
/// the first-order derivative independent of max/tie conventions in the backend.
/// Callers validate the axis and handle tensors with empty outer dimensions.
pub(crate) fn normalized_exp(
    input: &Tensor,
    axis: usize,
    logarithmic: bool,
) -> candle_core::Result<Tensor> {
    let maximum = input.detach().max_keepdim(axis)?;
    let shifted = input.broadcast_sub(&maximum)?;
    let exponential = shifted.exp()?;
    let denominator = exponential.sum_keepdim(axis)?;
    if logarithmic {
        shifted.broadcast_sub(&denominator.log()?)
    } else {
        exponential.broadcast_div(&denominator)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Var;

    #[test]
    fn host_reads_preserve_offset_strided_empty_and_scalar_views() -> candle_core::Result<()> {
        let base = Tensor::from_slice(&[1i64, 2, 3, 4, 5, 6], (2, 3), &Device::Cpu)?;
        let strided = base.t()?.narrow(0, 1, 2)?;
        assert_eq!(host_values::<i64>(&strided)?, [2, 5, 3, 6]);
        assert_eq!(host_value_copies(&strided), 2);
        let offset = base.flatten_all()?.narrow(0, 3, 2)?;
        assert_eq!(host_values::<i64>(&offset)?, [4, 5]);
        assert_eq!(host_value_copies(&offset), 1);
        assert_eq!(
            host_scalar::<i64>(&offset.narrow(0, 1, 1)?.reshape(())?)?,
            5
        );
        assert!(host_values::<i64>(&base.narrow(0, 2, 0)?)?.is_empty());
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires an explicitly available real CUDA device"]
    fn cuda_host_read_materializes_only_the_logical_view_storage() -> candle_core::Result<()> {
        let ordinal = std::env::var("NEURA_TEST_CUDA_ORDINAL")
            .map(|x| x.parse::<usize>().unwrap())
            .unwrap_or(0);
        let device = Device::new_cuda(ordinal)?;
        let base = Tensor::from_vec((0i64..4096).collect::<Vec<_>>(), 4096, &device)?;
        for start in [0, 2048] {
            let view = base.narrow(0, start, 2)?;
            assert!(view.is_contiguous());
            let source = host_read_source(&view)?;
            let (storage, layout) = source.storage_and_layout();
            let candle_core::Storage::Cuda(storage) = &*storage else {
                panic!("expected CUDA")
            };
            assert_eq!(storage.as_cuda_slice::<i64>()?.len(), 2);
            assert_eq!(layout.start_offset(), 0);
            assert_eq!(source.to_vec1::<i64>()?, [start as i64, start as i64 + 1]);
        }
        Ok(())
    }

    #[test]
    fn resident_validation_reductions_cover_nonfinite_negative_and_empty_values()
    -> candle_core::Result<()> {
        let finite = Tensor::from_vec(vec![f32::MAX, -f32::MAX, -0.0, 1.0], 4, &Device::Cpu)?;
        assert!(all_finite(&[&finite])?);
        assert!(!all_nonnegative(&finite)?);
        assert_eq!(nonfinite_index(&finite)?, None);
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let bad = Tensor::from_vec(vec![1.0, value, 2.0, value], 4, &Device::Cpu)?;
            assert!(!all_finite(&[&finite, &bad])?);
            assert_eq!(nonfinite_index(&bad)?, Some(1));
        }
        let empty = Tensor::zeros((0, 2), DType::F32, &Device::Cpu)?;
        assert!(all_finite(&[&empty])?);
        assert!(all_nonnegative(&empty)?);
        assert_eq!(nonfinite_index(&empty)?, None);
        let probabilities = Tensor::from_vec(vec![0.25_f32, 0.75, 0.1, 0.2], (2, 2), &Device::Cpu)?;
        assert!((probability_row_error(&probabilities)? - 0.7).abs() < 1e-7);
        Ok(())
    }

    #[test]
    fn cross_entropy_matches_f64_reference_for_logits_and_soft_target_gradients()
    -> candle_core::Result<()> {
        let xs = [1.0_f32, -2.0, 3.0, 0.2, 0.5, -1.0];
        let ys = [0.2_f32, 0.3, 0.5, 0.6, 0.1, 0.3];
        let logits = Var::from_tensor(&Tensor::from_vec(xs.to_vec(), (2, 3), &Device::Cpu)?)?;
        let targets = Var::from_tensor(&Tensor::from_vec(ys.to_vec(), (2, 3), &Device::Cpu)?)?;
        let loss = cross_entropy(&logits, &targets)?;
        let gradients = loss.backward()?;
        let dx = gradients
            .get(&logits)
            .unwrap()
            .flatten_all()?
            .to_vec1::<f32>()?;
        let dy = gradients
            .get(&targets)
            .unwrap()
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut expected_loss = 0.0;
        for row in 0..2 {
            let x = &xs[row * 3..row * 3 + 3];
            let y = &ys[row * 3..row * 3 + 3];
            let maximum = x
                .iter()
                .map(|&v| f64::from(v))
                .fold(f64::NEG_INFINITY, f64::max);
            let normalizer = x
                .iter()
                .map(|&v| (f64::from(v) - maximum).exp())
                .sum::<f64>();
            let mass = y.iter().map(|&v| f64::from(v)).sum::<f64>();
            for column in 0..3 {
                let at = row * 3 + column;
                let log_p = f64::from(x[column]) - maximum - normalizer.ln();
                expected_loss -= f64::from(y[column]) * log_p / 2.0;
                let expected_dx = (log_p.exp() * mass - f64::from(y[column])) / 2.0;
                let expected_dy = -log_p / 2.0;
                assert!((f64::from(dx[at]) - expected_dx).abs() < 1e-6);
                assert!((f64::from(dy[at]) - expected_dy).abs() < 1e-6);
            }
        }
        assert!((f64::from(loss.to_scalar::<f32>()?) - expected_loss).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn cross_entropy_stays_stable_at_extreme_logits_and_equal_maxima() -> candle_core::Result<()> {
        let logits = Var::from_tensor(&Tensor::from_vec(
            vec![f32::MAX, f32::MAX, f32::MAX, -f32::MAX],
            (2, 2),
            &Device::Cpu,
        )?)?;
        let targets = Tensor::from_vec(vec![1.0_f32, 0.0, 1.0, 0.0], (2, 2), &Device::Cpu)?;
        let loss = cross_entropy(&logits, &targets)?;
        assert!((loss.to_scalar::<f32>()? - std::f32::consts::LN_2 / 2.0).abs() < 1e-6);
        let grad = loss.backward()?;
        assert_eq!(
            grad.get(&logits).unwrap().flatten_all()?.to_vec1::<f32>()?,
            vec![-0.25, 0.25, 0.0, 0.0]
        );
        Ok(())
    }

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

    fn reference_normalized(
        input: &[f64],
        rows: usize,
        columns: usize,
        axis: usize,
        logarithmic: bool,
    ) -> Vec<f64> {
        let mut result = vec![0.0; input.len()];
        let (groups, width) = if axis == 0 {
            (columns, rows)
        } else {
            (rows, columns)
        };
        for group in 0..groups {
            let index = |position| {
                if axis == 0 {
                    position * columns + group
                } else {
                    group * columns + position
                }
            };
            let maximum = (0..width)
                .map(|position| input[index(position)])
                .fold(f64::NEG_INFINITY, f64::max);
            let denominator: f64 = (0..width)
                .map(|position| (input[index(position)] - maximum).exp())
                .sum();
            for position in 0..width {
                let shifted = input[index(position)] - maximum;
                result[index(position)] = if logarithmic {
                    shifted - denominator.ln()
                } else {
                    shifted.exp() / denominator
                };
            }
        }
        result
    }

    #[test]
    fn normalization_matches_independent_forward_and_gradient_references() -> candle_core::Result<()>
    {
        let base = Tensor::from_vec(vec![0.4f32, -0.6, 1.2, 1.0, 1.0, 1.0], (2, 3), &Device::Cpu)?;
        for input in [base.clone(), base.t()?] {
            let (rows, columns) = input.dims2()?;
            let input_values: Vec<f64> = input
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(f64::from)
                .collect();
            let weights = vec![0.2f32, -0.3, 0.8, -0.7, 0.1, 0.5];
            let weight_tensor = Tensor::from_vec(weights.clone(), (rows, columns), &Device::Cpu)?;
            for axis in [0, 1] {
                let probabilities = reference_normalized(&input_values, rows, columns, axis, false);
                for logarithmic in [false, true] {
                    let parameter = Var::from_tensor(&input)?;
                    let output = normalized_exp(&parameter, axis, logarithmic)?;
                    let expected =
                        reference_normalized(&input_values, rows, columns, axis, logarithmic);
                    let actual = output.flatten_all()?.to_vec1::<f32>()?;
                    let direct = normalized_exp(&input, axis, logarithmic)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    for values in [actual, direct] {
                        for (actual, expected) in values.iter().zip(&expected) {
                            assert!((f64::from(*actual) - expected).abs() < 3e-6);
                        }
                    }
                    let gradients = output.mul(&weight_tensor)?.sum_all()?.backward()?;
                    let gradient = gradients
                        .get(&parameter)
                        .unwrap()
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    for (index, actual) in gradient.iter().enumerate() {
                        let related = |other: usize| {
                            if axis == 0 {
                                other % columns == index % columns
                            } else {
                                other / columns == index / columns
                            }
                        };
                        let group_weight: f64 = weights
                            .iter()
                            .enumerate()
                            .filter(|(other, _)| related(*other))
                            .map(|(other, weight)| {
                                f64::from(*weight)
                                    * if logarithmic {
                                        1.0
                                    } else {
                                        probabilities[other]
                                    }
                            })
                            .sum();
                        let analytic = if logarithmic {
                            f64::from(weights[index]) - probabilities[index] * group_weight
                        } else {
                            probabilities[index] * (f64::from(weights[index]) - group_weight)
                        };
                        let objective = |perturbation| {
                            let mut changed = input_values.clone();
                            changed[index] += perturbation;
                            reference_normalized(&changed, rows, columns, axis, logarithmic)
                                .iter()
                                .zip(&weights)
                                .map(|(value, weight)| value * f64::from(*weight))
                                .sum::<f64>()
                        };
                        let numerical = (objective(1e-4) - objective(-1e-4)) / 2e-4;
                        assert!((analytic - numerical).abs() < 1e-8);
                        assert!(
                            (f64::from(*actual) - analytic).abs() < 3e-6,
                            "axis={axis}, log={logarithmic}, gradient[{index}]={actual}, expected={analytic}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn normalized_exp_is_stable_for_large_logits_and_singleton_axes() -> candle_core::Result<()> {
        let input = Tensor::from_vec(
            vec![10_000.0f32, 10_001.0, -10_000.0, -10_001.0],
            (2, 2),
            &Device::Cpu,
        )?;
        for logarithmic in [false, true] {
            let actual = normalized_exp(&input, 1, logarithmic)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let expected = reference_normalized(
                &[10_000.0, 10_001.0, -10_000.0, -10_001.0],
                2,
                2,
                1,
                logarithmic,
            );
            for (actual, expected) in actual.iter().zip(expected) {
                assert!(actual.is_finite());
                assert!((f64::from(*actual) - expected).abs() < 3e-6);
            }
        }
        let singleton = Var::from_tensor(&Tensor::from_vec(
            vec![1000.0f32, -1000.0],
            (2, 1),
            &Device::Cpu,
        )?)?;
        for logarithmic in [false, true] {
            let output = normalized_exp(&singleton, 1, logarithmic)?;
            assert_eq!(
                output.flatten_all()?.to_vec1::<f32>()?,
                vec![if logarithmic { 0.0 } else { 1.0 }; 2]
            );
            let gradient = output.sum_all()?.backward()?;
            assert_eq!(
                gradient
                    .get(&singleton)
                    .unwrap()
                    .flatten_all()?
                    .to_vec1::<f32>()?,
                vec![0.0; 2]
            );
        }
        let nonfinite = Tensor::from_vec(vec![f32::INFINITY, 1.0], (1, 2), &Device::Cpu)?;
        for logarithmic in [false, true] {
            assert!(
                normalized_exp(&nonfinite, 1, logarithmic)?
                    .flatten_all()?
                    .to_vec1::<f32>()?
                    .iter()
                    .all(|value| value.is_nan())
            );
        }
        Ok(())
    }
}
