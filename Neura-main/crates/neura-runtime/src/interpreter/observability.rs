use super::*;

impl Interpreter<'_, '_> {
    pub(super) fn emit_output(
        &mut self,
        event: RuntimeEvent,
        bytes: usize,
        span: Span,
    ) -> Result<(), Diagnostic> {
        let next = self.output_bytes.checked_add(bytes).filter(|n| *n <= MAX_OUTPUT_BYTES)
            .ok_or_else(|| self.error(span, "NR-RUNTIME-003", format!("Captured output budget exhausted: used {}, requested {bytes}, limit {MAX_OUTPUT_BYTES} bytes", self.output_bytes)))?;
        if let Some(observer) = &mut self.observer {
            observer(&event).map_err(|message| {
                self.error(
                    span,
                    "NR-RUNTIME-018",
                    format!("Output observer failed: {message}"),
                )
            })?;
        }
        self.output_bytes = next;
        Ok(())
    }

    pub(super) fn observation_builtin(
        &mut self,
        name: &str,
        args: &[Value],
        span: Span,
    ) -> Result<Value, Diagnostic> {
        self.outside_grad(name, span)?;
        if name == "assert_finite" {
            self.arity(name, args, 1, span)?;
            self.assert_finite(&args[0], "value", span)?;
        } else {
            self.arity(name, args, 3, span)?;
            let Value::Str(name) = &args[0] else {
                return Err(self.type_error(span, "str metric name", &args[0]));
            };
            let Value::Float(value) = args[1] else {
                return Err(self.type_error(span, "f32 metric value", &args[1]));
            };
            let Value::Int(step) = args[2] else {
                return Err(self.type_error(span, "i64 metric step", &args[2]));
            };
            if name.trim().is_empty() || name.len() > 1024 || step < 0 {
                return Err(self.error(span, "NR-RUNTIME-017", "emit_metric requires a nonempty name of at most 1024 UTF-8 bytes and a nonnegative step"));
            }
            self.assert_finite(&args[1], "metric.value", span)?;
            let bytes = format!("metric {name:?} step={step} value={value}\n").len();
            self.emit_output(
                RuntimeEvent::Metric {
                    name: name.to_string(),
                    value,
                    step,
                },
                bytes,
                span,
            )?;
        }
        Ok(Value::Unit)
    }

    pub(super) fn assert_finite(
        &mut self,
        value: &Value,
        path: &str,
        span: Span,
    ) -> Result<(), Diagnostic> {
        let mut pending = vec![(value, path.to_owned(), 0usize)];
        let mut count = 0;
        while let Some((value, path, depth)) = pending.pop() {
            count += 1;
            if count > MAX_VALUE_NODES || depth > MAX_VALUE_DEPTH {
                return Err(self.error(
                    span,
                    "NR-RUNTIME-003",
                    "Finite-check value exceeds the node/depth budget",
                ));
            }
            self.tick(span)?;
            match value {
                Value::Int(_) => {}
                Value::Float(value) if value.is_finite() => {}
                Value::Float(value) => {
                    return Err(self
                        .error(
                            span,
                            "NR-NUMERIC-001",
                            format!("Non-finite value at {path}: {value}"),
                        )
                        .with_values(
                            json!({"finite":true}),
                            json!({"path":path,"value":value.to_string()}),
                        ));
                }
                Value::Tensor(value) => {
                    self.resident(value, span)?;
                    if value.dtype() == DType::I64 {
                        continue;
                    }
                    if value.dtype() != DType::F32 {
                        return Err(self.type_error(
                            span,
                            "Tensor[f32] or Tensor[i64]",
                            &Value::Tensor(value.clone()),
                        ));
                    }
                    for _ in 0..4 {
                        self.allocation(value.dims(), span)?;
                    }
                    for _ in 0..2 {
                        self.allocation(&[], span)?;
                    }
                    if let Some(index) = self.backend(span, tensor::nonfinite_index(value))? {
                        return Err(self
                            .error(
                                span,
                                "NR-NUMERIC-001",
                                format!("Non-finite tensor value at {path}[flat_index={index}]"),
                            )
                            .with_values(
                                json!({"finite":true}),
                                json!({"path":path,"flat_index":index,"shape":value.dims()}),
                            ));
                    }
                }
                Value::Tuple(_) if parameter_tree::named_node(value).is_some() => {
                    let (name, subtree) =
                        parameter_tree::named_node(value).expect("named node checked");
                    pending.push((subtree, format!("{path}[{name:?}]"), depth + 1));
                }
                Value::Tuple(items) | Value::List(items) => {
                    for (index, item) in items.iter().enumerate().rev() {
                        pending.push((item, format!("{path}[{index}]"), depth + 1));
                    }
                }
                other => {
                    return Err(self.type_error(
                        span,
                        "numeric scalar, Tensor or numeric tuple/list",
                        other,
                    ));
                }
            }
        }
        Ok(())
    }
}
