//! Interpreter operations for finite checked losses, optimizers and state trees.
use super::{Interpreter, Value};
use crate::{optimizer, state, tensor};
use candle_core::{DType, Tensor};
use neura_core::{Diagnostic, Span};
use serde_json::json;

impl Interpreter<'_, '_> {
    pub(super) fn state_error(&self, span: Span, error: state::StateError) -> Diagnostic {
        let mut diagnostic = self.error(span, error.code, error.message);
        diagnostic.actual = Some(error.actual);
        diagnostic
    }

    fn optimizer_error(&self, span: Span, error: optimizer::Error) -> Diagnostic {
        let mut diagnostic = self.error(span, error.code, error.message);
        diagnostic.actual = Some(json!({"index": error.index}));
        diagnostic
    }

    pub(super) fn f32_values(&self, tensor: &Tensor, span: Span) -> Result<Vec<f32>, Diagnostic> {
        self.backend(
            span,
            tensor
                .flatten_all()
                .and_then(|value| value.to_vec1::<f32>()),
        )
    }

    pub(super) fn outside_grad(&self, name: &str, span: Span) -> Result<(), Diagnostic> {
        if self.in_grad {
            Err(self.error(
                span,
                "NR-GRAD-109",
                format!("{name} must run outside value_and_grad"),
            ))
        } else {
            Ok(())
        }
    }

    fn parameter_leaves(&self, value: &Value, span: Span) -> Result<Vec<Tensor>, Diagnostic> {
        self.parameter_tree_entries(value, span)
            .map(|entries| entries.into_iter().map(|(_, tensor)| tensor).collect())
            .map_err(|error| self.error(span, "NR-OPTIM-101", error.message.clone()))
    }

    fn matching_leaves(
        &self,
        reference: &Value,
        value: &Value,
        span: Span,
    ) -> Result<Vec<Tensor>, Diagnostic> {
        let expected = self.parameter_tree_entries(reference, span)?;
        self.matching_parameter_leaves(&expected, value, "AdamW", span)
            .map_err(|error| self.error(span, "NR-OPTIM-102", error.message.clone()))
    }

    fn parameter_structure(reference: &Value, tensors: Vec<Tensor>) -> Value {
        fn rebuild(reference: &Value, tensors: &mut std::vec::IntoIter<Tensor>) -> Value {
            match reference {
                Value::Tensor(_) => {
                    Value::Tensor(tensors.next().expect("validated parameter count"))
                }
                Value::Str(name) => Value::Str(name.clone()),
                Value::Tuple(items) => {
                    Value::Tuple(items.iter().map(|item| rebuild(item, tensors)).collect())
                }
                _ => unreachable!("validated parameter tree"),
            }
        }
        rebuild(reference, &mut tensors.into_iter())
    }

    fn accumulation_leaves(&self, value: &Value, span: Span) -> Result<Vec<Tensor>, Diagnostic> {
        let invalid = || {
            self.error(
                span,
                "NR-ACCUM-101",
                "Gradient accumulation requires a Tensor or nonempty flat Tensor tuple",
            )
        };
        let leaves = match value {
            Value::Tensor(tensor) => vec![tensor.clone()],
            Value::Tuple(items) if !items.is_empty() => items
                .iter()
                .map(|value| match value {
                    Value::Tensor(tensor) => Ok(tensor.clone()),
                    _ => Err(invalid()),
                })
                .collect::<Result<Vec<_>, _>>()?,
            _ => return Err(invalid()),
        };
        for leaf in &leaves {
            self.resident(leaf, span)?;
            if leaf.dtype() != DType::F32 {
                return Err(invalid());
            }
        }
        Ok(leaves)
    }

    fn accumulation_state<'a>(
        &self,
        state: &'a Value,
        span: Span,
    ) -> Result<(&'a Value, Vec<Tensor>, i64), Diagnostic> {
        let invalid = || {
            self.error(
                span,
                "NR-ACCUM-101",
                "Gradient accumulation state must be (mean gradients, nonnegative i64 item count)",
            )
        };
        let Value::Tuple(items) = state else {
            return Err(invalid());
        };
        if items.len() != 2 {
            return Err(invalid());
        }
        let Value::Int(count) = items[1] else {
            return Err(invalid());
        };
        if count < 0 {
            return Err(self.error(
                span,
                "NR-ACCUM-102",
                "Gradient accumulation item count must be nonnegative",
            ));
        }
        Ok((&items[0], self.accumulation_leaves(&items[0], span)?, count))
    }

    /// Reserve before any device validation or arithmetic. Each full-size unit
    /// conservatively counts an allocation in f32-equivalent elements, including
    /// masks and both units of f64 intermediates. This is cumulative work/storage
    /// accounting, not live RAM/VRAM. Empty leaves do not launch reductions.
    fn reserve_accumulation(
        &mut self,
        leaves: &[Tensor],
        copies: usize,
        scalars: usize,
        span: Span,
    ) -> Result<(), Diagnostic> {
        for leaf in leaves {
            for _ in 0..copies {
                self.allocation(leaf.dims(), span)?;
            }
            if leaf.elem_count() != 0 {
                for _ in 0..scalars {
                    self.allocation(&[], span)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn grad_accum_init(
        &mut self,
        params: &Value,
        span: Span,
    ) -> Result<Value, Diagnostic> {
        let leaves = self.accumulation_leaves(params, span)?;
        // Only shapes are read: there is one real zero accumulator per leaf,
        // no host read of prototype values and no additional prototype buffer.
        self.reserve_accumulation(&leaves, 1, 0, span)?;
        let zeros = leaves
            .iter()
            .map(|leaf| self.backend(span, Tensor::zeros(leaf.shape(), DType::F32, &self.device)))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Value::Tuple(
            vec![Self::parameter_structure(params, zeros), Value::Int(0)].into(),
        ))
    }

    pub(super) fn grad_accum_add(
        &mut self,
        state: &Value,
        gradients: &Value,
        items: &Value,
        span: Span,
    ) -> Result<Value, Diagnostic> {
        let (structure, previous, count) = self.accumulation_state(state, span)?;
        let current = self.accumulation_leaves(gradients, span)?;
        if matches!(structure, Value::Tensor(_)) != matches!(gradients, Value::Tensor(_))
            || previous.len() != current.len()
            || previous
                .iter()
                .zip(&current)
                .any(|(a, b)| a.dims() != b.dims())
        {
            return Err(self.error(span, "NR-ACCUM-101", "Gradient accumulation state and gradients must have exactly matching structures and shapes"));
        }
        let Value::Int(items) = items else {
            return Err(self.error(
                span,
                "NR-ACCUM-102",
                "Gradient accumulation requires a positive i64 item count",
            ));
        };
        let total = count
            .checked_add(*items)
            .filter(|_| *items > 0)
            .ok_or_else(|| {
                self.error(
                    span,
                    "NR-ACCUM-102",
                    "Gradient accumulation item count must be positive and its total must fit i64",
                )
            })?;
        // Validation of two input leaves needs at most 6n + one scalar. A
        // nonempty blend additionally uses 11n for f64 arithmetic/f32 output
        // and 3n + one scalar for output validation. Reserve conservative room
        // for all of this before executing any backend operation, on CPU too.
        self.reserve_accumulation(
            &previous,
            if count == 0 { 8 } else { 24 },
            if count == 0 { 2 } else { 4 },
            span,
        )?;
        let mut output = Vec::with_capacity(previous.len());
        for (previous, current) in previous.iter().zip(&current) {
            if !self.backend(span, tensor::all_finite(&[previous, current]))? {
                return Err(self.error(
                    span,
                    "NR-ACCUM-103",
                    "Gradient accumulation means and gradients must be finite",
                ));
            }
            if count == 0 || current.elem_count() == 0 {
                // Immutable detached sharing avoids a needless copy, and never
                // retains a differentiation graph from the supplied gradient.
                output.push(current.detach());
                continue;
            }
            // The state stores a running weighted mean, not a weighted f32
            // sum. Finite f32 endpoints are blended in f64 on the execution
            // device, then rounded once to f32 after this add. Counts remain
            // exact i64 even when their ratios require f64 rounding.
            let mean = self.backend(
                span,
                (|| {
                    previous
                        .detach()
                        .to_dtype(DType::F64)?
                        .affine(count as f64 / total as f64, 0.0)?
                        .add(
                            &current
                                .detach()
                                .to_dtype(DType::F64)?
                                .affine(*items as f64 / total as f64, 0.0)?,
                        )?
                        .to_dtype(DType::F32)
                })(),
            )?;
            if !self.backend(span, tensor::all_finite(&[&mean]))? {
                return Err(self.error(
                    span,
                    "NR-ACCUM-103",
                    "Gradient accumulation mean cannot be represented as finite f32",
                ));
            }
            output.push(mean.detach());
        }
        Ok(Value::Tuple(
            vec![
                Self::parameter_structure(structure, output),
                Value::Int(total),
            ]
            .into(),
        ))
    }

    pub(super) fn grad_accum_mean(
        &mut self,
        state: &Value,
        span: Span,
    ) -> Result<Value, Diagnostic> {
        let (structure, leaves, count) = self.accumulation_state(state, span)?;
        if count == 0 {
            return Err(self.error(
                span,
                "NR-ACCUM-102",
                "Cannot obtain mean gradients from an empty accumulation state",
            ));
        }
        self.reserve_accumulation(&leaves, 4, 2, span)?;
        for leaf in &leaves {
            if !self.backend(span, tensor::all_finite(&[leaf]))? {
                return Err(self.error(
                    span,
                    "NR-ACCUM-103",
                    "Gradient accumulation means must be finite",
                ));
            }
        }
        Ok(Self::parameter_structure(
            structure,
            leaves.into_iter().map(|leaf| leaf.detach()).collect(),
        ))
    }

    pub(super) fn adamw_init(&mut self, params: &Value, span: Span) -> Result<Value, Diagnostic> {
        let leaves = self.parameter_leaves(params, span)?;
        for leaf in &leaves {
            for _ in 0..if self.device.is_cpu() { 3 } else { 6 } {
                self.allocation(leaf.dims(), span)?;
            }
        }
        let mut first = Vec::with_capacity(leaves.len());
        let mut second = Vec::with_capacity(leaves.len());
        for leaf in leaves {
            let finite = if self.device.is_cpu() {
                self.f32_values(&leaf, span)?
                    .iter()
                    .all(|value| value.is_finite())
            } else {
                self.backend(span, tensor::all_finite(&[&leaf]))?
            };
            if !finite {
                return Err(self.error(span, "NR-OPTIM-104", "AdamW parameters must be finite"));
            }
            first.push(self.backend(span, Tensor::zeros(leaf.shape(), DType::F32, &self.device))?);
            second.push(self.backend(span, Tensor::zeros(leaf.shape(), DType::F32, &self.device))?);
        }
        Ok(Value::Tuple(
            vec![
                Self::parameter_structure(params, first),
                Self::parameter_structure(params, second),
                Value::Int(0),
            ]
            .into(),
        ))
    }

    pub(super) fn adamw(&mut self, args: &[Value], span: Span) -> Result<Value, Diagnostic> {
        let mut hyperparameters = [0.0, 0.9, 0.999, 1e-8, 0.01];
        for (index, value) in args[3..].iter().enumerate() {
            let Value::Float(value) = value else {
                return Err(self.type_error(span, "f32 AdamW hyperparameter", value));
            };
            hyperparameters[index] = *value;
        }
        let config = optimizer::AdamW {
            lr: hyperparameters[0],
            beta1: hyperparameters[1],
            beta2: hyperparameters[2],
            eps: hyperparameters[3],
            weight_decay: hyperparameters[4],
        };
        config
            .validate()
            .map_err(|error| self.optimizer_error(span, error))?;
        let params = self.parameter_leaves(&args[0], span)?;
        let grads = self.matching_leaves(&args[0], &args[1], span)?;
        let Value::Tuple(state) = &args[2] else {
            return Err(self.error(
                span,
                "NR-OPTIM-102",
                "AdamW state must be (first moments, second moments, step)",
            ));
        };
        if state.len() != 3 {
            return Err(self.error(
                span,
                "NR-OPTIM-102",
                "AdamW state must have exactly three items",
            ));
        }
        let first = self.matching_leaves(&args[0], &state[0], span)?;
        let second = self.matching_leaves(&args[0], &state[1], span)?;
        let Value::Int(step) = state[2] else {
            return Err(self.type_error(span, "nonnegative i64 AdamW step", &state[2]));
        };
        let next_step = step.checked_add(1).filter(|_| step >= 0).ok_or_else(|| {
            self.error(
                span,
                "NR-OPTIM-102",
                "AdamW step must be nonnegative and incrementable as i64",
            )
        })?;
        for param in &params {
            // CUDA reserves f64 intermediates (two f32-equivalent units each),
            // finite/nonnegative masks, reductions and all three outputs. This
            // deliberately includes room for scalar validation temporaries;
            // it remains a cumulative logical estimate, never a live-RAM cap.
            for _ in 0..if self.device.is_cpu() { 7 } else { 96 } {
                self.allocation(param.dims(), span)?;
            }
        }
        let mut updated = Vec::with_capacity(params.len());
        let mut moments = Vec::with_capacity(params.len());
        let mut variances = Vec::with_capacity(params.len());
        for index in 0..params.len() {
            if !self.device.is_cpu() {
                if !self.backend(
                    span,
                    tensor::all_finite(&[
                        &params[index],
                        &grads[index],
                        &first[index],
                        &second[index],
                    ]),
                )? {
                    return Err(self.error(
                        span,
                        "NR-OPTIM-104",
                        "AdamW parameters, gradients and moments must be finite",
                    ));
                }
                if !self.backend(span, tensor::all_nonnegative(&second[index]))? {
                    return Err(self.error(
                        span,
                        "NR-OPTIM-102",
                        "AdamW second moments must be nonnegative",
                    ));
                }
                let (p, m, v) = self.backend(
                    span,
                    config.update_resident(
                        &params[index],
                        &grads[index],
                        &first[index],
                        &second[index],
                        next_step,
                    ),
                )?;
                if !self.backend(span, tensor::all_finite(&[&p, &m, &v]))? {
                    return Err(self.error(
                        span,
                        "NR-OPTIM-104",
                        "AdamW update cannot be represented as finite f32 parameters and moments",
                    ));
                }
                updated.push(p);
                moments.push(m);
                variances.push(v);
                continue;
            }
            let p = self.f32_values(&params[index], span)?;
            let g = self.f32_values(&grads[index], span)?;
            let m = self.f32_values(&first[index], span)?;
            let v = self.f32_values(&second[index], span)?;
            let (p, m, v) = config
                .update(&p, &g, &m, &v, next_step)
                .map_err(|error| self.optimizer_error(span, error))?;
            updated.push(self.backend(
                span,
                Tensor::from_vec(p, params[index].shape(), &self.device),
            )?);
            moments.push(self.backend(
                span,
                Tensor::from_vec(m, params[index].shape(), &self.device),
            )?);
            variances.push(self.backend(
                span,
                Tensor::from_vec(v, params[index].shape(), &self.device),
            )?);
        }
        Ok(Value::Tuple(
            vec![
                Self::parameter_structure(&args[0], updated),
                Value::Tuple(
                    vec![
                        Self::parameter_structure(&args[0], moments),
                        Self::parameter_structure(&args[0], variances),
                        Value::Int(next_step),
                    ]
                    .into(),
                ),
            ]
            .into(),
        ))
    }

    pub(super) fn cross_entropy(
        &mut self,
        logits: &Tensor,
        targets: &Tensor,
        span: Span,
    ) -> Result<Value, Diagnostic> {
        if logits.rank() != 2 || targets.dims() != logits.dims() || logits.dims().contains(&0) {
            return Err(self
                .error(
                    span,
                    "NR-LOSS-101",
                    "cross_entropy requires identical nonempty rank-two [B,C] tensors",
                )
                .with_values(
                    json!({"rank":2, "nonempty":true}),
                    json!({"logits":logits.dims(), "targets":targets.dims()}),
                ));
        }
        // Validation copies and f64 intermediates are charged in conservative
        // f32-equivalent logical units, plus the existing AD multiplier.
        for _ in 0..if self.device.is_cpu() { 14 } else { 24 } {
            self.allocation(logits.dims(), span)?;
        }
        for _ in 0..if self.device.is_cpu() { 6 } else { 12 } {
            self.allocation(&[logits.dims()[0], 1], span)?;
        }
        for _ in 0..if self.device.is_cpu() { 5 } else { 9 } {
            self.allocation(&[], span)?;
        }
        if self.device.is_cpu() {
            let input = self.f32_values(logits, span)?;
            let target = self.f32_values(targets, span)?;
            if input.iter().any(|value| !value.is_finite())
                || target.iter().any(|value| !value.is_finite())
            {
                return Err(self.error(
                    span,
                    "NR-LOSS-102",
                    "cross_entropy logits and targets must be finite",
                ));
            }
            for (row, values) in target.chunks_exact(logits.dims()[1]).enumerate() {
                let total = values.iter().map(|&value| f64::from(value)).sum::<f64>();
                if values.iter().any(|value| *value < 0.0) || (total - 1.0).abs() > 1e-5 {
                    return Err(self.error(span, "NR-LOSS-103", "cross_entropy target rows must be nonnegative and sum to one within 1e-5; no renormalization is applied")
                        .with_values(json!({"sum":1.0,"absolute_tolerance":1e-5}), json!({"row":row,"sum":total})));
                }
            }
        } else {
            if !self.backend(span, tensor::all_finite(&[logits, targets]))? {
                return Err(self.error(
                    span,
                    "NR-LOSS-102",
                    "cross_entropy logits and targets must be finite",
                ));
            }
            let nonnegative = self.backend(span, tensor::all_nonnegative(targets))?;
            let row_error = self.backend(span, tensor::probability_row_error(targets))?;
            if !nonnegative || row_error > 1e-5 {
                return Err(self.error(span, "NR-LOSS-103", "cross_entropy target rows must be nonnegative and sum to one within 1e-5; no renormalization is applied")
                    .with_values(json!({"sum":1.0,"absolute_tolerance":1e-5}), json!({"nonnegative":nonnegative,"maximum_row_sum_error":row_error})));
            }
        }
        let loss = self.backend(span, tensor::cross_entropy(logits, targets))?;
        if !self.backend(span, loss.to_scalar::<f32>())?.is_finite() {
            return Err(self.error(
                span,
                "NR-LOSS-104",
                "cross_entropy loss cannot be represented as finite f32",
            ));
        }
        if self.in_grad {
            self.checked_loss_gradient = true;
        }
        Ok(Value::Tensor(loss))
    }

    pub(super) fn preflight_state(
        &self,
        value: &Value,
        depth: usize,
        leaves: &mut usize,
        elements: &mut usize,
        span: Span,
    ) -> Result<(), Diagnostic> {
        let limit = || {
            self.error(
                span,
                "NR-STATE-004",
                "State tree exceeds depth, leaf, rank or total element bounds",
            )
        };
        if depth > state::MAX_STATE_DEPTH {
            return Err(limit());
        }
        match value {
            Value::Int(_) => *leaves += 1,
            Value::Tensor(tensor) => {
                self.resident(tensor, span)?;
                if tensor.dtype() != DType::F32 {
                    return Err(self.error(span, "NR-STATE-002", "State tensors require f32"));
                }
                if tensor.rank() > state::MAX_STATE_RANK
                    || tensor.elem_count() > state::MAX_STATE_TENSOR_ELEMENTS
                {
                    return Err(limit());
                }
                *leaves += 1;
                *elements = elements
                    .checked_add(tensor.elem_count())
                    .filter(|count| *count <= state::MAX_STATE_ELEMENTS)
                    .ok_or_else(limit)?;
            }
            Value::Tuple(items) if !items.is_empty() => {
                for item in items.iter() {
                    self.preflight_state(item, depth + 1, leaves, elements, span)?;
                }
            }
            _ => {
                return Err(self.error(
                    span,
                    "NR-STATE-002",
                    "State requires Tensor, i64, or nonempty tuples of these values",
                ));
            }
        }
        if *leaves > state::MAX_STATE_LEAVES {
            return Err(limit());
        }
        Ok(())
    }

    pub(super) fn encode_state(
        &mut self,
        value: &Value,
        span: Span,
    ) -> Result<state::StateValue, Diagnostic> {
        match value {
            Value::Int(value) => Ok(state::StateValue::Int(*value)),
            Value::Tensor(tensor) => {
                self.allocation(tensor.dims(), span)?;
                if !self.device.is_cpu() {
                    // D2H CPU storage and the returned owned Vec are separate;
                    // a strided flatten may additionally copy on the device.
                    self.allocation(tensor.dims(), span)?;
                    if !tensor.is_contiguous() {
                        self.allocation(tensor.dims(), span)?;
                    }
                }
                Ok(state::StateValue::Tensor {
                    shape: tensor.dims().to_vec(),
                    values: self.f32_values(tensor, span)?,
                })
            }
            Value::Tuple(items) => Ok(state::StateValue::Tuple(
                items
                    .iter()
                    .map(|item| self.encode_state(item, span))
                    .collect::<Result<_, _>>()?,
            )),
            _ => unreachable!("state tree was prevalidated"),
        }
    }

    pub(super) fn reserve_state_output(
        &mut self,
        prototype: &state::StateValue,
        span: Span,
    ) -> Result<(), Diagnostic> {
        match prototype {
            state::StateValue::Tensor { shape, .. } => {
                self.allocation(shape, span)?;
                if !self.device.is_cpu() {
                    // The host state decoder and the subsequent device upload
                    // are separate owned allocations, reserved before file I/O.
                    self.allocation(shape, span)?;
                }
            }
            state::StateValue::Int(_) => {}
            state::StateValue::Tuple(items) => {
                for item in items {
                    self.reserve_state_output(item, span)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn decode_state(
        &mut self,
        value: state::StateValue,
        span: Span,
    ) -> Result<Value, Diagnostic> {
        match value {
            state::StateValue::Int(value) => Ok(Value::Int(value)),
            state::StateValue::Tensor { shape, values } => {
                // The complete prototype output was reserved before file I/O.
                Ok(Value::Tensor(self.backend(
                    span,
                    Tensor::from_vec(values, shape, &self.device),
                )?))
            }
            state::StateValue::Tuple(items) => Ok(Value::Tuple(
                items
                    .into_iter()
                    .map(|item| self.decode_state(item, span))
                    .collect::<Result<_, _>>()?,
            )),
        }
    }
}

#[cfg(test)]
mod accumulation_tests {
    use super::*;
    use candle_core::{Device, Var};
    use neura_core::{Source, parse};

    #[test]
    fn initial_first_blended_and_final_states_do_not_retain_any_gradient_tape() {
        let source = Source::new("accumulation-tape.nr", "");
        let program = parse(&source).unwrap();
        let mut runtime = Interpreter::new(&source, &program, crate::ExecutionLimits::default());
        let input = Tensor::from_vec(vec![2.0_f32, -3.0], 2, &Device::Cpu).unwrap();
        let variable = Var::from_tensor(&input).unwrap();
        let params = Value::Tensor(variable.as_tensor().clone());
        let gradient = Value::Tensor(variable.sqr().unwrap());
        let initial = runtime.grad_accum_init(&params, Span::default()).unwrap();
        let first = runtime
            .grad_accum_add(&initial, &gradient, &Value::Int(3), Span::default())
            .unwrap();
        let blended = runtime
            .grad_accum_add(&first, &params, &Value::Int(2), Span::default())
            .unwrap();
        let final_mean = runtime.grad_accum_mean(&blended, Span::default()).unwrap();
        for state in [&initial, &first, &blended] {
            let Value::Tuple(items) = state else {
                unreachable!()
            };
            let Value::Tensor(mean) = &items[0] else {
                unreachable!()
            };
            let derivatives = mean.sum_all().unwrap().backward().unwrap();
            assert!(derivatives.get(&variable).is_none());
        }
        let Value::Tensor(mean) = final_mean else {
            unreachable!()
        };
        assert!(
            mean.sum_all()
                .unwrap()
                .backward()
                .unwrap()
                .get(&variable)
                .is_none()
        );
        assert_eq!(variable.to_vec1::<f32>().unwrap(), vec![2.0, -3.0]);
    }
}
