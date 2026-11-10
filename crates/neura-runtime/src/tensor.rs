use candle_core::backend::BackendStorage;
use candle_core::{CpuStorage, CudaStorage, CustomOp1, DType, Device, Layout, Shape, Tensor};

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

    fn cuda_fwd(
        &self,
        storage: &CudaStorage,
        layout: &Layout,
    ) -> candle_core::Result<(CudaStorage, Shape)> {
        if storage.dtype() != DType::F32 {
            candle_core::bail!("Neura ReLU requires f32")
        }
        // Backend ReLU uses max(x, 0), which can discard NaN. Restore those lanes
        // with device-side comparison/selection, without copying values to the host.
        let positive = storage.unary_impl::<candle_core::op::Relu>(layout)?;
        let ordinary = storage.cmp(candle_core::op::CmpOp::Eq, storage, layout, layout)?;
        let packed = Layout::contiguous(layout.shape().clone());
        let output = ordinary.where_cond(&packed, &positive, &packed, storage, layout)?;
        Ok((output, layout.shape().clone()))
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
        check_relu_conventions(&Device::Cpu)
    }

    fn check_relu_conventions(device: &Device) -> candle_core::Result<()> {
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
            device,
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
        check_relu_noncontiguous(&Device::Cpu)
    }

    fn check_relu_noncontiguous(device: &Device) -> candle_core::Result<()> {
        let input =
            Tensor::from_vec(vec![-1.0f32, 2.0, 0.0, -2.0, 3.0, 4.0], (2, 3), device)?.t()?;
        assert_eq!(
            input.apply_op1(Relu)?.to_vec2::<f32>()?,
            vec![vec![0.0, 0.0], vec![2.0, 3.0], vec![0.0, 4.0]]
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires an NVIDIA GPU, CUDA toolkit and driver; run explicitly with --ignored"]
    fn cuda_relu_matches_zero_nan_and_layout_contracts() -> candle_core::Result<()> {
        let ordinal = std::env::var("NEURA_CUDA_DEVICE")
            .unwrap_or_else(|_| "0".to_owned())
            .parse::<usize>()
            .expect("NEURA_CUDA_DEVICE must be a nonnegative device ordinal");
        let device = Device::new_cuda(ordinal)?;
        check_relu_conventions(&device)?;
        check_relu_noncontiguous(&device)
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
