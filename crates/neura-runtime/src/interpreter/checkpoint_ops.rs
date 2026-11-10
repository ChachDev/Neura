use super::*;
use serde_json::Value as Json;

fn hex_bits(values: impl Iterator<Item = u64>, count: usize, digits: usize) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(count * digits);
    for value in values {
        for position in (0..digits).rev() {
            output.push(HEX[((value >> (position * 4)) & 15) as usize] as char);
        }
    }
    output
}

impl Interpreter<'_, '_> {
    pub(super) fn checkpoint_builtin(
        &mut self,
        name: &str,
        args: &[Value],
        span: Span,
    ) -> Result<Value, Diagnostic> {
        self.arity(name, args, if name == "fingerprint" { 1 } else { 2 }, span)?;
        if self.in_grad {
            return Err(self.error(
                span,
                "NR-GRAD-109",
                "Checkpoint and fingerprint I/O cannot run inside value_and_grad",
            ));
        }
        let Value::Str(path) = &args[0] else {
            return Err(self.type_error(span, "str path", &args[0]));
        };
        let path = self.resolve_path(path, span);
        if name == "fingerprint" {
            return crate::checkpoint::fingerprint(&path)
                .map(|text| Value::Str(text.into()))
                .map_err(|e| self.checkpoint_error(span, e));
        }
        if path
            .extension()
            .is_some_and(|extension| extension == "nckpt")
        {
            return self.binary_checkpoint(&path, &args[1], name == "save_checkpoint", span);
        }
        if name == "save_checkpoint" {
            self.checkpoint_size(&args[1], span)?;
            let payload = self.encode_checkpoint(&args[1], span, 0, &mut 0)?;
            crate::checkpoint::save(&path, payload).map_err(|e| self.checkpoint_error(span, e))?;
            Ok(Value::Unit)
        } else {
            self.checkpoint_size(&args[1], span)?;
            self.reserve_checkpoint_tree(&args[1], span)?;
            let payload =
                crate::checkpoint::load(&path).map_err(|e| self.checkpoint_error(span, e))?;
            self.decode_checkpoint(&payload, &args[1], span, 0, &mut 0)
        }
    }
    pub(super) fn reserve_checkpoint_tree(
        &mut self,
        prototype: &Value,
        span: Span,
    ) -> Result<(), Diagnostic> {
        let mut pending = vec![prototype];
        while let Some(value) = pending.pop() {
            match value {
                Value::Tensor(tensor) => {
                    self.resident(tensor, span)?;
                    self.reserve_checkpoint_tensor(tensor, span)?;
                }
                Value::Tuple(items) | Value::List(items) => pending.extend(items.iter()),
                Value::Unit | Value::Bool(_) | Value::Int(_) | Value::Float(_) | Value::Str(_) => {}
                _ => {
                    return Err(
                        self.checkpoint_error(span, "Unsupported checkpoint prototype value")
                    );
                }
            }
        }
        Ok(())
    }
    fn reserve_checkpoint_tensor(&mut self, t: &Tensor, span: Span) -> Result<(), Diagnostic> {
        // The host payload and device storage are separate at the I/O boundary.
        let copies = if self.device.is_cpu() {
            1
        } else {
            2 + usize::from(!t.is_contiguous())
        };
        for _ in 0..copies {
            if t.dtype() == DType::I64 {
                self.integer_allocation(t.dims(), span)?;
            } else {
                self.allocation(t.dims(), span)?;
            }
        }
        Ok(())
    }

    pub(super) fn checkpoint_error(&self, span: Span, message: impl Into<String>) -> Diagnostic {
        self.error(span, "NR-CHECKPOINT-001", message)
    }
    fn checkpoint_size(&self, value: &Value, span: Span) -> Result<(), Diagnostic> {
        let mut pending = vec![(value, 0)];
        let mut nodes = 0;
        let mut bytes = 1024usize;
        while let Some((value, depth)) = pending.pop() {
            self.checkpoint_budget(depth, &mut nodes, span)?;
            let payload = match value {
                Value::Tensor(t) => {
                    t.elem_count()
                        .checked_mul(if t.dtype() == DType::F32 { 8 } else { 16 })
                }
                Value::Str(s) => s.len().checked_mul(6),
                Value::Tuple(items) | Value::List(items) => {
                    pending.extend(items.iter().map(|v| (v, depth + 1)));
                    Some(0)
                }
                _ => Some(0),
            };
            bytes = payload
                .and_then(|n| n.checked_add(256))
                .and_then(|n| bytes.checked_add(n))
                .filter(|n| *n <= crate::checkpoint::MAX_BYTES)
                .ok_or_else(|| {
                    self.checkpoint_error(
                        span,
                        "Checkpoint encoded-size estimate exceeds 64 MiB; no state was written",
                    )
                })?;
        }
        Ok(())
    }
    fn checkpoint_budget(
        &self,
        depth: usize,
        nodes: &mut usize,
        span: Span,
    ) -> Result<(), Diagnostic> {
        *nodes += 1;
        if depth > MAX_VALUE_DEPTH || *nodes > MAX_VALUE_NODES {
            return Err(
                self.checkpoint_error(span, "Checkpoint state exceeds the nesting/node budget")
            );
        }
        Ok(())
    }
    fn encode_checkpoint(
        &mut self,
        value: &Value,
        span: Span,
        depth: usize,
        nodes: &mut usize,
    ) -> Result<Json, Diagnostic> {
        self.checkpoint_budget(depth, nodes, span)?;
        Ok(match value {
            Value::Unit=>json!(["unit"]),
            Value::Bool(v)=>json!(["bool",v]),
            Value::Int(v)=>json!(["i64",v]),
            Value::Float(v) if v.is_finite()=>json!(["f32",v.to_bits()]),
            Value::Str(v)=>json!(["str",v.as_ref()]),
            Value::Tuple(items)|Value::List(items)=>{
                let children=items.iter().map(|v|self.encode_checkpoint(v,span,depth+1,nodes)).collect::<Result<Vec<_>,_>>()?;
                json!([if matches!(value,Value::Tuple(_)){"tuple"}else{"list"},children])
            }
            Value::Tensor(t)=>{
                self.resident(t, span)?;
                self.reserve_checkpoint_tensor(t, span)?;
                if t.dtype()==DType::F32 {
                    let values=self.backend(span,t.flatten_all().and_then(|t|t.to_vec1::<f32>()))?;
                    if values.iter().any(|v|!v.is_finite()) {return Err(self.checkpoint_error(span,"Cannot checkpoint non-finite tensor values"))}
                    json!(["tensor_f32",t.dims(),hex_bits(values.iter().map(|v|u64::from(v.to_bits())),values.len(),8)])
                } else if t.dtype()==DType::I64 {
                    let values=self.backend(span,t.flatten_all().and_then(|t|t.to_vec1::<i64>()))?;
                    json!(["tensor_i64",t.dims(),hex_bits(values.iter().map(|v|*v as u64),values.len(),16)])
                } else {return Err(self.checkpoint_error(span,"Unsupported checkpoint tensor dtype"))}
            }
            _=>return Err(self.checkpoint_error(span,"Checkpoint state supports finite scalars, strings, tensors, tuples and lists; readers must be represented by explicit cursor/seed/fingerprint")),
        })
    }
    fn decode_checkpoint(
        &mut self,
        input: &Json,
        prototype: &Value,
        span: Span,
        depth: usize,
        nodes: &mut usize,
    ) -> Result<Value, Diagnostic> {
        self.checkpoint_budget(depth, nodes, span)?;
        let mismatch = || {
            self.checkpoint_error(span,"Checkpoint structure, tensor shape/dtype or string identity does not match the template")
        };
        let array = input.as_array().ok_or_else(mismatch)?;
        let tag = array.first().and_then(Json::as_str).ok_or_else(mismatch)?;
        let expected_len = if tag.starts_with("tensor_") {
            3
        } else if tag == "unit" {
            1
        } else {
            2
        };
        if array.len() != expected_len {
            return Err(mismatch());
        }
        match (prototype, tag) {
            (Value::Unit, "unit") => Ok(Value::Unit),
            (Value::Bool(_), "bool") => array[1].as_bool().map(Value::Bool).ok_or_else(mismatch),
            (Value::Int(_), "i64") => array[1].as_i64().map(Value::Int).ok_or_else(mismatch),
            (Value::Float(_), "f32") => {
                let bits = array[1]
                    .as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(mismatch)?;
                let value = f32::from_bits(bits);
                if !value.is_finite() {
                    return Err(
                        self.checkpoint_error(span, "Checkpoint contains a non-finite scalar")
                    );
                }
                Ok(Value::Float(value))
            }
            (Value::Str(expected), "str") if array[1].as_str() == Some(expected.as_ref()) => {
                Ok(Value::Str(expected.clone()))
            }
            (Value::Tuple(items), "tuple") | (Value::List(items), "list") => {
                let values = array[1]
                    .as_array()
                    .filter(|v| v.len() == items.len())
                    .ok_or_else(mismatch)?;
                let result = values
                    .iter()
                    .zip(items.iter())
                    .map(|(value, prototype)| {
                        self.decode_checkpoint(value, prototype, span, depth + 1, nodes)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(if tag == "tuple" {
                    Value::Tuple(result.into())
                } else {
                    Value::List(result.into())
                })
            }
            (Value::Tensor(t), "tensor_f32" | "tensor_i64") => {
                let shape = array[1]
                    .as_array()
                    .filter(|shape| shape.len() == t.rank())
                    .ok_or_else(mismatch)?
                    .iter()
                    .map(|size| {
                        size.as_u64()
                            .and_then(|n| usize::try_from(n).ok())
                            .ok_or_else(mismatch)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let dtype = if tag == "tensor_f32" {
                    DType::F32
                } else {
                    DType::I64
                };
                let values = array[2].as_str().ok_or_else(mismatch)?;
                let digits = if dtype == DType::F32 { 8 } else { 16 };
                if t.dtype() != dtype
                    || shape != t.dims()
                    || t.elem_count().checked_mul(digits) != Some(values.len())
                    || !values.is_ascii()
                {
                    return Err(mismatch());
                }
                let tensor = if dtype == DType::F32 {
                    let mut data = Vec::with_capacity(t.elem_count());
                    for offset in (0..values.len()).step_by(8) {
                        let bits =
                            u32::from_str_radix(&values[offset..offset + 8], 16).map_err(|_| {
                                self.checkpoint_error(span, "Invalid f32 checkpoint bits")
                            })?;
                        let value = f32::from_bits(bits);
                        if !value.is_finite() {
                            return Err(self.checkpoint_error(
                                span,
                                "Checkpoint contains non-finite tensor data",
                            ));
                        }
                        data.push(value);
                    }
                    self.backend(span, Tensor::from_vec(data, shape, &self.device))?
                } else {
                    let data = (0..values.len())
                        .step_by(16)
                        .map(|offset| {
                            u64::from_str_radix(&values[offset..offset + 16], 16)
                                .map(|v| v as i64)
                                .map_err(|_| {
                                    self.checkpoint_error(span, "Invalid i64 checkpoint data")
                                })
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    self.backend(span, Tensor::from_vec(data, shape, &self.device))?
                };
                Ok(Value::Tensor(tensor))
            }
            _ => Err(mismatch()),
        }
    }
}
