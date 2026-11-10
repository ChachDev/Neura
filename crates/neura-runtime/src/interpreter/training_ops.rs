use super::*;
use crate::training;

pub(super) fn named_node(value: &Value) -> Option<(&str, &Value)> {
    if let Value::Tuple(items) = value
        && let [Value::Str(name), subtree] = items.as_slice()
    {
        Some((name, subtree))
    } else {
        None
    }
}

fn name_key(name: &str) -> String {
    // Byte encoding makes separators and Unicode names unambiguous in safetensors keys.
    name.as_bytes()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

impl Interpreter<'_, '_> {
    pub(super) fn parameter_tree_entries(
        &self,
        value: &Value,
        span: Span,
    ) -> Result<Vec<(String, Tensor)>, Diagnostic> {
        let mut entries = Vec::new();
        self.collect_parameter_tree(value, "", &mut entries, 0, span)?;
        Ok(entries)
    }

    fn collect_parameter_tree(
        &self,
        value: &Value,
        path: &str,
        entries: &mut Vec<(String, Tensor)>,
        depth: usize,
        span: Span,
    ) -> Result<(), Diagnostic> {
        let invalid = |message| self.error(span, "NR-PARAMS-005", message);
        if depth > MAX_AGGREGATE_DEPTH {
            return Err(invalid("Parameter tree exceeds depth 64"));
        }
        if let Some((name, subtree)) = named_node(value) {
            if name.trim().is_empty() || name.len() > 256 {
                return Err(invalid(
                    "Parameter names must be nonempty and at most 256 UTF-8 bytes",
                ));
            }
            let segment = format!("named.{}", name_key(name));
            let path = if path.is_empty() {
                segment
            } else {
                format!("{path}.{segment}")
            };
            return self.collect_parameter_tree(subtree, &path, entries, depth + 1, span);
        }
        match value {
            Value::Tensor(tensor) => {
                if tensor.dtype() != DType::F32 || !tensor.device().same_device(&self.device) {
                    return Err(invalid(
                        "Parameter trees require f32 tensors on the execution device",
                    ));
                }
                if entries.len() >= params::MAX_TENSORS {
                    return Err(invalid("Parameter trees allow at most 1024 tensors"));
                }
                entries.push((
                    if path.is_empty() {
                        "tensor".into()
                    } else {
                        path.to_owned()
                    },
                    tensor.clone(),
                ));
                Ok(())
            }
            Value::Tuple(items) if !items.is_empty() => {
                let group_path = if path.is_empty() {
                    "tuple".into()
                } else {
                    format!("{path}.tuple")
                };
                let mut names = HashSet::new();
                for (index, item) in items.iter().enumerate() {
                    let child_path = if let Some((name, _)) = named_node(item) {
                        if !names.insert(name) {
                            return Err(self.error(
                                span,
                                "NR-PARAMS-005",
                                format!("Duplicate parameter name {name:?} at {group_path}"),
                            ));
                        }
                        group_path.clone()
                    } else {
                        format!("{group_path}.{index}")
                    };
                    self.collect_parameter_tree(item, &child_path, entries, depth + 1, span)?;
                }
                Ok(())
            }
            _ => Err(invalid(
                "Parameters require a Tensor, a nonempty tuple tree or a named (str, subtree) node",
            )),
        }
    }

    pub(super) fn rebuild_parameter_tree(
        &self,
        prototype: &Value,
        leaves: Vec<Tensor>,
        span: Span,
    ) -> Result<Value, Diagnostic> {
        fn rebuild(prototype: &Value, leaves: &mut std::vec::IntoIter<Tensor>) -> Option<Value> {
            if let Some((name, subtree)) = named_node(prototype) {
                return Some(Value::Tuple(vec![
                    Value::Str(name.to_owned()),
                    rebuild(subtree, leaves)?,
                ]));
            }
            match prototype {
                Value::Tensor(_) => leaves.next().map(Value::Tensor),
                Value::Tuple(items) => Some(Value::Tuple(
                    items
                        .iter()
                        .map(|item| rebuild(item, leaves))
                        .collect::<Option<_>>()?,
                )),
                _ => None,
            }
        }
        let mut leaves = leaves.into_iter();
        let output = rebuild(prototype, &mut leaves);
        match output {
            Some(value) if leaves.next().is_none() => Ok(value),
            _ => Err(self.error(
                span,
                "NR-PARAMS-005",
                "Parameter tree leaf count does not match its prototype",
            )),
        }
    }

    fn matching_parameter_leaves(
        &self,
        prototype: &[(String, Tensor)],
        value: &Value,
        subject: &str,
        span: Span,
    ) -> Result<Vec<Tensor>, Diagnostic> {
        let entries = self.parameter_tree_entries(value, span)?;
        let mut by_name: HashMap<_, _> = entries.into_iter().collect();
        if by_name.len() != prototype.len() {
            return Err(self.error(
                span,
                "NR-SHAPE-112",
                format!("{subject} parameter tree structure and names must match"),
            ));
        }
        prototype
            .iter()
            .map(|(name, tensor)| {
                let other = by_name.remove(name).ok_or_else(|| {
                    self.error(
                        span,
                        "NR-SHAPE-112",
                        format!("{subject} is missing parameter {name}"),
                    )
                })?;
                if other.dims() != tensor.dims() {
                    return Err(self
                        .error(
                            span,
                            "NR-SHAPE-112",
                            format!("{subject} shape does not match parameter {name}"),
                        )
                        .with_values(
                            json!({"shape":tensor.dims()}),
                            json!({"shape":other.dims()}),
                        ));
                }
                Ok(other)
            })
            .collect()
    }

    pub(super) fn tree_sgd(
        &mut self,
        params: &Value,
        grads: &Value,
        lr: f32,
        span: Span,
    ) -> Result<Value, Diagnostic> {
        if !lr.is_finite() || lr < 0.0 {
            return Err(self.error(
                span,
                "NR-NUMERIC-001",
                "SGD learning rate must be finite and nonnegative",
            ));
        }
        let parameters = self.parameter_tree_entries(params, span)?;
        let gradients = self.matching_parameter_leaves(&parameters, grads, "SGD gradient", span)?;
        self.assert_finite(params, "params", span)?;
        self.assert_finite(grads, "gradients", span)?;
        let mut updated = Vec::with_capacity(parameters.len());
        for ((_, parameter), gradient) in parameters.iter().zip(gradients) {
            self.allocation(parameter.dims(), span)?;
            self.allocation(parameter.dims(), span)?;
            let scaled = self.backend(span, gradient.detach().affine(f64::from(lr), 0.0))?;
            let next = self.backend(span, parameter.detach().sub(&scaled))?;
            updated.push(next.detach());
        }
        let next = self.rebuild_parameter_tree(params, updated, span)?;
        self.assert_finite(&next, "updated_params", span)?;
        Ok(next)
    }

    pub(super) fn training_builtin(
        &mut self,
        name: &str,
        args: Vec<Value>,
        span: Span,
    ) -> Result<Value, Diagnostic> {
        if self.in_grad {
            return Err(self.error(
                span,
                "NR-GRAD-109",
                format!("{name} must run outside value_and_grad"),
            ));
        }
        match name {
            "randn" => {
                let Some(Value::Int(seed)) = args.first() else {
                    return Err(self.error(
                        span,
                        "NR-RUNTIME-004",
                        "randn requires an i64 seed followed by i64 dimensions",
                    ));
                };
                let dims = self.dims_args(&args[1..], span)?;
                self.allocation(&dims, span)?;
                let initialized = self.backend(span, training::normal(*seed, &dims))?;
                Ok(Value::Tensor(
                    self.backend(span, initialized.to_device(&self.device))?,
                ))
            }
            "adamw_init" => {
                self.arity(name, &args, 1, span)?;
                let parameters = self.parameter_tree_entries(&args[0], span)?;
                self.assert_finite(&args[0], "params", span)?;
                let mut first = Vec::new();
                let mut second = Vec::new();
                for (_, parameter) in &parameters {
                    self.allocation(parameter.dims(), span)?;
                    self.allocation(parameter.dims(), span)?;
                    first.push(self.backend(span, parameter.zeros_like())?);
                    second.push(self.backend(span, parameter.zeros_like())?);
                }
                Ok(Value::Tuple(vec![
                    self.rebuild_parameter_tree(&args[0], first, span)?,
                    self.rebuild_parameter_tree(&args[0], second, span)?,
                    Value::Int(0),
                ]))
            }
            "adamw" => {
                self.arity(name, &args, 8, span)?;
                let numbers: Vec<f32> = args[3..]
                    .iter()
                    .map(|value| match value {
                        Value::Float(value) => Ok(*value),
                        value => Err(self.type_error(span, "f32 AdamW option", value)),
                    })
                    .collect::<Result<_, _>>()?;
                let options = training::AdamW {
                    lr: numbers[0],
                    beta1: numbers[1],
                    beta2: numbers[2],
                    epsilon: numbers[3],
                    decay: numbers[4],
                };
                self.backend(span, options.validate())?;
                let Value::Tuple(state) = &args[2] else {
                    return Err(self.error(
                        span,
                        "NR-RUNTIME-004",
                        "AdamW state requires (first_moment, second_moment, step)",
                    ));
                };
                let [first, second, Value::Int(step)] = state.as_slice() else {
                    return Err(self.error(
                        span,
                        "NR-RUNTIME-004",
                        "AdamW state requires (first_moment, second_moment, i64 step)",
                    ));
                };
                if *step < 0 || *step == i64::MAX {
                    return Err(self.error(
                        span,
                        "NR-RUNTIME-004",
                        "AdamW step must be nonnegative and allow one further update",
                    ));
                }
                let parameters = self.parameter_tree_entries(&args[0], span)?;
                let gradients =
                    self.matching_parameter_leaves(&parameters, &args[1], "AdamW gradient", span)?;
                let first =
                    self.matching_parameter_leaves(&parameters, first, "AdamW first moment", span)?;
                let second = self.matching_parameter_leaves(
                    &parameters,
                    second,
                    "AdamW second moment",
                    span,
                )?;
                let mut new_parameters = Vec::new();
                let mut new_first = Vec::new();
                let mut new_second = Vec::new();
                for (index, (_, parameter)) in parameters.iter().enumerate() {
                    // Includes numerical intermediates and finite-value validation copies.
                    for _ in 0..24 {
                        self.allocation(parameter.dims(), span)?;
                    }
                    let (parameter, first, second) = self.backend(
                        span,
                        options.update(
                            parameter,
                            &gradients[index],
                            &first[index],
                            &second[index],
                            *step,
                        ),
                    )?;
                    new_parameters.push(parameter);
                    new_first.push(first);
                    new_second.push(second);
                }
                Ok(Value::Tuple(vec![
                    self.rebuild_parameter_tree(&args[0], new_parameters, span)?,
                    Value::Tuple(vec![
                        self.rebuild_parameter_tree(&args[0], new_first, span)?,
                        self.rebuild_parameter_tree(&args[0], new_second, span)?,
                        Value::Int(*step + 1),
                    ]),
                ]))
            }
            "clip_grad_norm" => {
                self.arity(name, &args, 2, span)?;
                let Value::Float(maximum) = args[1] else {
                    return Err(self.type_error(span, "f32 maximum gradient norm", &args[1]));
                };
                let gradients = self.parameter_tree_entries(&args[0], span)?;
                let tensors: Vec<Tensor> =
                    gradients.into_iter().map(|(_, tensor)| tensor).collect();
                for tensor in &tensors {
                    self.allocation(tensor.dims(), span)?;
                    self.allocation(tensor.dims(), span)?;
                }
                let scale = self.backend(span, training::clip_scale(&tensors, maximum))?;
                let clipped = tensors
                    .iter()
                    .map(|tensor| self.backend(span, tensor.detach().affine(scale, 0.0)))
                    .collect::<Result<_, _>>()?;
                self.rebuild_parameter_tree(&args[0], clipped, span)
            }
            _ => Err(self.error(
                span,
                "NR-RUNTIME-006",
                format!("Unknown training operation {name}"),
            )),
        }
    }
}
