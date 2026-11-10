use super::*;

pub(super) fn named_node(value: &Value) -> Option<(&str, &Value)> {
    if let Value::Tuple(items) = value
        && let [Value::Str(name), subtree] = items.as_ref()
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
        if depth > MAX_VALUE_DEPTH {
            return Err(invalid("Parameter tree exceeds depth 32"));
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
                return Some(Value::Tuple(
                    vec![Value::Str(name.into()), rebuild(subtree, leaves)?].into(),
                ));
            }
            match prototype {
                Value::Tensor(_) => leaves.next().map(Value::Tensor),
                Value::Tuple(items) => Some(Value::Tuple(
                    items
                        .iter()
                        .map(|item| rebuild(item, leaves))
                        .collect::<Option<Vec<_>>>()?
                        .into(),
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

    pub(super) fn matching_parameter_leaves(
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
        let entries = self.parameter_tree_entries(params, span)?;
        let gradients = self.matching_parameter_leaves(&entries, grads, "SGD gradients", span)?;
        let mut updated = Vec::with_capacity(entries.len());
        for ((_, parameter), gradient) in entries.iter().zip(gradients) {
            // Preserve legacy SGD IEEE behavior, including nonfinite values.
            self.allocation(parameter.dims(), span)?;
            self.allocation(parameter.dims(), span)?;
            let scaled = self.backend(span, gradient.detach().affine(f64::from(lr), 0.0))?;
            let next = self.backend(span, parameter.detach().sub(&scaled))?;
            updated.push(next.detach());
        }
        self.rebuild_parameter_tree(params, updated, span)
    }

    pub(super) fn clip_grad_norm(
        &mut self,
        args: &[Value],
        span: Span,
    ) -> Result<Value, Diagnostic> {
        self.outside_grad("clip_grad_norm", span)?;
        self.arity("clip_grad_norm", args, 2, span)?;
        let Value::Float(maximum) = args[1] else {
            return Err(self.type_error(span, "f32 maximum gradient norm", &args[1]));
        };
        if !maximum.is_finite() || maximum <= 0.0 {
            return Err(self.error(
                span,
                "NR-NUMERIC-001",
                "Maximum gradient norm must be finite and positive",
            ));
        }
        let entries = self.parameter_tree_entries(&args[0], span)?;
        let mut squared = 0.0f64;
        for (_, value) in &entries {
            // Norm arithmetic remains resident; f64 avoids overflow for finite f32 inputs.
            for _ in 0..9 {
                self.allocation(value.dims(), span)?;
            }
            for _ in 0..3 {
                self.allocation(&[], span)?;
            }
            if !self.backend(span, tensor::all_finite(&[value]))? {
                return Err(self.error(
                    span,
                    "NR-NUMERIC-001",
                    "Gradient clipping requires finite gradients",
                ));
            }
            if value.elem_count() != 0 {
                squared += self.backend(
                    span,
                    value
                        .detach()
                        .to_dtype(DType::F64)
                        .and_then(|t| t.sqr())
                        .and_then(|t| t.sum_all())
                        .and_then(|t| t.to_scalar::<f64>()),
                )?;
            }
        }
        let norm = squared.sqrt();
        let scale = if norm > f64::from(maximum) {
            f64::from(maximum) / norm
        } else {
            1.0
        };
        let output = entries
            .iter()
            .map(|(_, value)| self.backend(span, value.detach().affine(scale, 0.0)))
            .collect::<Result<Vec<_>, _>>()?;
        self.rebuild_parameter_tree(&args[0], output, span)
    }
}
