use super::*;

impl Interpreter<'_, '_> {
    pub(super) fn ml_builtin(
        &mut self,
        name: &str,
        args: &[Value],
        span: Span,
    ) -> Result<Value, Diagnostic> {
        match name {
            "tensor_i64" => {
                self.arity(name, args, 1, span)?;
                let mut values = Vec::new();
                let dims = self.integer_literal(&args[0], &mut values, span)?;
                self.allocation(&dims, span)?;
                Ok(Value::Tensor(self.backend(
                    span,
                    Tensor::from_vec(values, dims, &self.device),
                )?))
            }
            "embedding" => {
                self.arity(name, args, 2, span)?;
                let weights = self.tensor_arg(&args[0], span)?;
                let ids = self.integer_tensor(&args[1], span)?;
                if weights.rank() != 2 {
                    return Err(self.error(
                        span,
                        "NR-SHAPE-120",
                        "embedding weights require [vocabulary, width]",
                    ));
                }
                let mut shape = ids.dims().to_vec();
                shape.push(weights.dims()[1]);
                self.allocation(&shape, span)?;
                self.allocation(ids.dims(), span)?;
                Ok(Value::Tensor(
                    self.backend(span, crate::ml::embedding(&weights, &ids))?,
                ))
            }
            "cross_entropy" => {
                if !(2..=3).contains(&args.len()) {
                    return Err(self.error(
                        span,
                        "NR-RUNTIME-007",
                        "cross_entropy expects logits, labels and optional ignore_index",
                    ));
                }
                let logits = self.tensor_arg(&args[0], span)?;
                let labels = self.integer_tensor(&args[1], span)?;
                let ignore = match args.get(2) {
                    None => None,
                    Some(Value::Int(i)) => Some(*i),
                    Some(v) => return Err(self.type_error(span, "i64 ignore_index", v)),
                };
                for _ in 0..6 {
                    self.allocation(logits.dims(), span)?;
                }
                for _ in 0..5 {
                    self.allocation(labels.dims(), span)?;
                }
                self.allocation(&[], span)?;
                Ok(Value::Tensor(self.backend(
                    span,
                    crate::ml::cross_entropy(&logits, &labels, ignore),
                )?))
            }
            "layer_norm" => {
                if !(1..=2).contains(&args.len()) {
                    return Err(self.error(
                        span,
                        "NR-RUNTIME-007",
                        "layer_norm expects a tensor and optional epsilon",
                    ));
                }
                let input = self.tensor_arg(&args[0], span)?;
                let epsilon = match args.get(1) {
                    None => 1e-5,
                    Some(Value::Float(v)) => *v,
                    Some(v) => return Err(self.type_error(span, "f32 epsilon", v)),
                };
                for _ in 0..7 {
                    self.allocation(input.dims(), span)?;
                }
                Ok(Value::Tensor(
                    self.backend(span, crate::ml::layer_norm(&input, epsilon))?,
                ))
            }
            "causal_attention" => {
                self.arity(name, args, 3, span)?;
                let q = self.tensor_arg(&args[0], span)?;
                let k = self.tensor_arg(&args[1], span)?;
                let v = self.tensor_arg(&args[2], span)?;
                let rank = q.rank();
                if rank < 2
                    || k.dims() != q.dims()
                    || v.rank() != rank
                    || v.dims()[..rank - 1] != q.dims()[..rank - 1]
                {
                    return Err(self.error(
                        span,
                        "NR-SHAPE-120",
                        "causal_attention needs equal batch/time axes and equal Q/K widths",
                    ));
                }
                let time = q.dims()[rank - 2];
                let width = q.dims()[rank - 1];
                let batch = q.dims()[..rank - 2]
                    .iter()
                    .try_fold(1u64, |n, d| n.checked_mul(*d as u64))
                    .ok_or_else(|| {
                        self.error(span, "NR-RUNTIME-003", "attention batch size overflow")
                    })?;
                let work = batch
                    .checked_mul(time as u64)
                    .and_then(|n| n.checked_mul(time as u64))
                    .and_then(|n| n.checked_mul(width as u64 + v.dims()[rank - 1] as u64));
                self.charge_matmul(work, span)?;
                let mut scores = q.dims().to_vec();
                scores[rank - 1] = time;
                for _ in 0..7 {
                    self.allocation(&scores, span)?;
                }
                for shape in [q.dims(), k.dims(), v.dims()] {
                    self.allocation(shape, span)?;
                }
                let mut output = q.dims().to_vec();
                output[rank - 1] = v.dims()[rank - 1];
                self.allocation(&output, span)?;
                Ok(Value::Tensor(
                    self.backend(span, crate::ml::causal_attention(&q, &k, &v))?,
                ))
            }
            _ => unreachable!("ML builtin dispatch"),
        }
    }

    fn integer_tensor(&self, value: &Value, span: Span) -> Result<Tensor, Diagnostic> {
        match value {
            Value::Tensor(t) if t.dtype() == DType::I64 && t.device().same_device(&self.device) => {
                Ok(t.clone())
            }
            _ => Err(self.type_error(span, "Tensor[i64]", value)),
        }
    }

    fn integer_literal(
        &self,
        value: &Value,
        data: &mut Vec<i64>,
        span: Span,
    ) -> Result<Vec<usize>, Diagnostic> {
        if data.len() >= self.limits.max_tensor_elements
            && !matches!(value, Value::List(items) if items.is_empty())
        {
            return Err(self.error(
                span,
                "NR-RUNTIME-003",
                "Integer tensor literal exceeds --max-tensor-elements",
            ));
        }
        match value {
            Value::Int(i) => {
                data.push(*i);
                Ok(vec![])
            }
            Value::List(items) => {
                let mut child = None;
                for item in items {
                    let dims = self.integer_literal(item, data, span)?;
                    if child.as_ref().is_some_and(|previous| previous != &dims) {
                        return Err(self.error(
                            span,
                            "NR-SHAPE-111",
                            "Integer tensor literals must be rectangular",
                        ));
                    }
                    child = Some(dims);
                }
                let mut shape = vec![items.len()];
                shape.extend(child.unwrap_or_default());
                Ok(shape)
            }
            _ => Err(self.type_error(span, "integer tensor literal", value)),
        }
    }

    pub(super) fn charge_matmul(
        &mut self,
        work: Option<u64>,
        span: Span,
    ) -> Result<(), Diagnostic> {
        let work = work
            .and_then(|n| n.checked_mul(if self.in_grad { 3 } else { 1 }))
            .ok_or_else(|| self.error(span, "NR-RUNTIME-003", "Matmul work estimate overflow"))?;
        let total=self.matmul_work.checked_add(work).filter(|n|*n<=self.limits.max_matmul_work).ok_or_else(||self.error(span,"NR-RUNTIME-003",format!("Matmul work budget exhausted: used {}, requested {work}, limit {}; raise --max-matmul-work",self.matmul_work,self.limits.max_matmul_work)))?;
        self.matmul_work = total;
        Ok(())
    }

    pub(super) fn batched_matmul(
        &mut self,
        a: &Tensor,
        b: &Tensor,
        span: Span,
    ) -> Result<Value, Diagnostic> {
        let ar = a.rank();
        let br = b.rank();
        if ar < 2 || br < 2 || a.dims()[ar - 1] != b.dims()[br - 2] {
            return Err(self.error(
                span,
                "NR-SHAPE-103",
                "Matmul requires [...,M,K] @ [...,K,N]",
            ));
        }
        let mut dims = tensor::broadcast_shape(&a.dims()[..ar - 2], &b.dims()[..br - 2])
            .ok_or_else(|| {
                self.error(span, "NR-SHAPE-103", "Matmul batch axes cannot broadcast")
            })?;
        let batch = dims.iter().try_fold(1u64, |n, d| n.checked_mul(*d as u64));
        let m = a.dims()[ar - 2];
        let k = a.dims()[ar - 1];
        let n = b.dims()[br - 1];
        dims.extend([m, n]);
        let count = self.allocation(&dims, span)?;
        self.charge_matmul(
            batch
                .and_then(|x| x.checked_mul(m as u64))
                .and_then(|x| x.checked_mul(k as u64))
                .and_then(|x| x.checked_mul(n as u64)),
            span,
        )?;
        if count == 0 || k == 0 {
            return Ok(Value::Tensor(
                self.backend(span, Tensor::zeros(dims, DType::F32, &self.device))?,
            ));
        }
        let mut left = dims.clone();
        *left.last_mut().unwrap() = k;
        let mut right = dims;
        let len = right.len();
        right[len - 2] = k;
        self.allocation(&left, span)?;
        self.allocation(&right, span)?;
        Ok(Value::Tensor(self.backend(span, a.broadcast_matmul(b))?))
    }
}
