use super::*;
use crate::portable::kernel::{TensorSpec, UnaryOp as TensorUnary};

pub(super) fn supported(name: &str) -> bool {
    matches!(
        name,
        "tensor"
            | "tensor_i64"
            | "zeros"
            | "randn"
            | "reshape"
            | "transpose"
            | "narrow"
            | "concat"
            | "sum"
            | "mean"
            | "softmax"
            | "log_softmax"
            | "tanh"
            | "relu"
            | "silu"
            | "mse"
            | "stop_gradient"
            | "f32"
            | "embedding"
            | "cross_entropy"
            | "linear_cross_entropy"
            | "layer_norm"
            | "rms_norm"
            | "causal_attention"
            | "grouped_attention"
            | "grouped_causal_attention"
            | "rope"
            | "dim"
            | "count_valid"
            | "grad_accum_init"
            | "grad_accum_add"
            | "grad_accum_mean"
            | "adamw_init"
            | "adamw"
            | "sgd"
            | "clip_grad_norm"
            | "print"
            | "assert"
            | "assert_finite"
            | "emit_metric"
            | "range"
            | "item"
            | "value_and_grad"
            | "save_checkpoint"
            | "load_checkpoint"
            | "fingerprint"
    )
}
fn arity(args: &[Value], n: usize) -> std::result::Result<(), String> {
    if args.len() == n {
        Ok(())
    } else {
        Err(format!("Expected {n} arguments, got {}", args.len()))
    }
}
fn natural(v: &Value) -> std::result::Result<usize, String> {
    usize::try_from(v.int()?).map_err(|_| "Expected a nonnegative dimension/index".into())
}
fn axis(v: &Value, rank: usize) -> std::result::Result<usize, String> {
    let a = v.int()?;
    let a = if a < 0 { a + rank as i64 } else { a };
    let a = usize::try_from(a).map_err(|_| "Axis out of bounds")?;
    if a >= rank {
        Err("Axis out of bounds".into())
    } else {
        Ok(a)
    }
}
fn dims(args: &[Value]) -> std::result::Result<Vec<usize>, String> {
    let shape = args
        .iter()
        .map(natural)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    crate::portable::kernel::elements(&shape)?;
    Ok(shape)
}
fn flatten(
    v: &Value,
    integer: bool,
    depth: usize,
    cap: usize,
    floats: &mut Vec<f32>,
    ints: &mut Vec<i64>,
) -> std::result::Result<Vec<usize>, String> {
    if depth > 8 {
        return Err("Tensor literal rank exceeds 8".into());
    }
    match v {
        Value::Float(x) if !integer => {
            if floats.len() >= cap {
                return Err("Tensor literal limit exceeded".into());
            }
            floats.push(*x);
            Ok(vec![])
        }
        Value::Int(x) if integer => {
            if ints.len() >= cap {
                return Err("Tensor literal limit exceeded".into());
            }
            ints.push(*x);
            Ok(vec![])
        }
        Value::List(xs) => {
            let mut child = None;
            for x in xs.iter() {
                let shape = flatten(x, integer, depth + 1, cap, floats, ints)?;
                if child.as_ref().is_some_and(|c| c != &shape) {
                    return Err("Tensor literal must be rectangular".into());
                }
                child = Some(shape);
            }
            let mut shape = vec![xs.len()];
            shape.extend(child.unwrap_or_default());
            Ok(shape)
        }
        _ => Err("Tensor literal has the wrong element type".into()),
    }
}
fn printable(v: &Value, depth: usize) -> std::result::Result<String, String> {
    if depth > MAX_DEPTH {
        return Err("Print depth exceeded".into());
    }
    Ok(match v {
        Value::Unit => "unit".into(),
        Value::Bool(v) => v.to_string(),
        Value::Int(v) => v.to_string(),
        Value::Float(v) => v.to_string(),
        Value::Str(v) => v.to_string(),
        Value::Tensor(t) => format!("Tensor[{:?}, {:?}]", t.dtype(), t.shape()),
        Value::Tuple(v) | Value::List(v) => {
            let mut s = String::new();
            s.push('(');
            for (i, x) in v.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                s.push_str(&printable(x, depth + 1)?);
                if s.len() > MAX_OUTPUT {
                    return Err("Print budget exceeded".into());
                }
            }
            s.push(')');
            s
        }
        Value::Range(_) => "range".into(),
    })
}
impl Vm<'_, '_, '_> {
    pub(super) fn builtin(&mut self, name: &str, args: Vec<Value>, span: Span) -> Result<Value> {
        if self.in_grad && !neura_core::builtins::allowed_in_grad(name) {
            return Err(self.error(span, format!("{name} cannot execute inside value_and_grad")));
        }
        let result = self.builtin_inner(name, &args, span);
        self.at(span, result)
    }
    fn builtin_inner(
        &mut self,
        name: &str,
        args: &[Value],
        span: Span,
    ) -> std::result::Result<Value, String> {
        let result = match name {
            "tensor" | "tensor_i64" => {
                arity(args, 1)?;
                let mut f = Vec::new();
                let mut i = Vec::new();
                let shape = flatten(
                    &args[0],
                    name == "tensor_i64",
                    0,
                    self.options.max_tensor_elements,
                    &mut f,
                    &mut i,
                )?;
                if name == "tensor" {
                    self.context.from_f32(shape, f)?
                } else {
                    self.context.from_i64(shape, i)?
                }
            }
            "zeros" => self.context.fill(dims(args)?, 0.0)?,
            "randn" => {
                if args.is_empty() {
                    return Err("randn needs a seed".into());
                }
                let seed =
                    u64::try_from(args[0].int()?).map_err(|_| "randn seed must be nonnegative")?;
                let shape = dims(&args[1..])?;
                let count = crate::portable::kernel::elements(&shape)?;
                let mut reader = crate::rng::NormalReader::new(seed, count);
                self.context.from_reader(
                    TensorSpec {
                        shape,
                        dtype: DType::F32,
                    },
                    &mut reader,
                )?
            }
            "reshape" => {
                let first = args.first().ok_or("reshape needs a tensor")?;
                first.tensor()?.reshape(dims(&args[1..])?)?
            }
            "transpose" => {
                if args.len() != 1 && args.len() != 3 {
                    return Err("transpose expects a tensor and optionally two axes".into());
                }
                let t = args[0].tensor()?;
                let rank = t.shape().len();
                let (a, b) = if args.len() == 1 {
                    if rank != 2 {
                        return Err("transpose(t) requires rank two".into());
                    }
                    (0, 1)
                } else {
                    (axis(&args[1], rank)?, axis(&args[2], rank)?)
                };
                t.transpose(a, b)?
            }
            "narrow" => {
                arity(args, 4)?;
                let t = args[0].tensor()?;
                t.narrow(
                    axis(&args[1], t.shape().len())?,
                    natural(&args[2])?,
                    natural(&args[3])?,
                )?
            }
            "concat" => {
                arity(args, 3)?;
                let a = args[0].tensor()?;
                Tensor::cat(
                    &[a.clone(), args[1].tensor()?.clone()],
                    axis(&args[2], a.shape().len())?,
                )?
            }
            "sum" | "mean" => {
                if !(1..=2).contains(&args.len()) {
                    return Err("Reduction needs a tensor and optional axis".into());
                }
                let t = args[0].tensor()?;
                let a = args.get(1).map(|a| axis(a, t.shape().len())).transpose()?;
                if name == "sum" {
                    t.sum(a, false)?
                } else {
                    t.mean(a, false)?
                }
            }
            "softmax" | "log_softmax" => {
                if !(1..=2).contains(&args.len()) {
                    return Err("Softmax needs a tensor and optional axis".into());
                }
                let t = args[0].tensor()?;
                let a = match args.get(1) {
                    Some(a) => axis(a, t.shape().len())?,
                    None => t
                        .shape()
                        .len()
                        .checked_sub(1)
                        .ok_or("Softmax requires an axis")?,
                };
                let log = t.log_softmax(a)?;
                if name == "softmax" { log.exp()? } else { log }
            }
            "tanh" | "relu" | "silu" => {
                arity(args, 1)?;
                args[0].tensor()?.unary(match name {
                    "relu" => TensorUnary::Relu,
                    "silu" => TensorUnary::Silu,
                    _ => TensorUnary::Tanh,
                })?
            }
            "mse" => {
                arity(args, 2)?;
                let a = args[0].tensor()?;
                let b = args[1].tensor()?;
                if a.shape() != b.shape() {
                    return Err("mse requires identical shapes".into());
                }
                let d = a.sub(b)?;
                d.mul(&d)?.mean(None, false)?
            }
            "stop_gradient" => {
                arity(args, 1)?;
                return Ok(args[0].detach());
            }
            "f32" => {
                arity(args, 1)?;
                return Ok(Value::Float(args[0].int()? as f32));
            }
            "embedding" => {
                arity(args, 2)?;
                args[0].tensor()?.embedding(args[1].tensor()?)?
            }
            "linear_cross_entropy" => {
                arity(args, 6)?;
                let hidden = args[0].tensor()?;
                let loss = hidden.linear_cross_entropy(
                    args[1].tensor()?,
                    args[2].tensor()?,
                    args[3].tensor()?,
                    natural(&args[4])?,
                    args[5].int()?,
                )?;
                ensure_finite(&loss)?;
                loss
            }
            "cross_entropy" => {
                if !(2..=3).contains(&args.len()) {
                    return Err(
                        "Cross entropy expects logits, targets and optional ignore_index".into(),
                    );
                }
                let logits = args[0].tensor()?;
                let targets = args[1].tensor()?;
                ensure_finite(logits)?;
                let loss = if targets.dtype() == DType::I64 {
                    // No ignore argument: no valid i64 may be silently treated as padding.
                    let ignore = args.get(2).map(Value::int).transpose()?.unwrap_or(i64::MIN);
                    if args.len() == 2 {
                        let count = targets.count_valid(i64::MIN)?;
                        match count.read()? {
                            HostData::I64(v) if v[0] as usize == targets.elements() => {}
                            _ => return Err("Class ID outside vocabulary".into()),
                        }
                    }
                    logits.cross_entropy(targets, ignore)?
                } else {
                    arity(args, 2)?;
                    if logits.shape() != targets.shape()
                        || logits.shape().len() != 2
                        || logits.shape().contains(&0)
                    {
                        return Err(
                            "Soft target cross entropy requires nonempty matching rank-two tensors"
                                .into(),
                        );
                    }
                    ensure_finite(targets)?;
                    if scalar(&targets.unary(TensorUnary::Abs)?.sub(targets)?.max_abs()?)? != 0.0 {
                        return Err("Targets must be nonnegative".into());
                    }
                    if scalar(&targets.sum(Some(1), false)?.add_scalar(-1.0)?.max_abs()?)? > 1e-5 {
                        return Err("Target rows must sum to one".into());
                    }
                    logits
                        .log_softmax(1)?
                        .mul(targets)?
                        .sum(Some(1), false)?
                        .mean(None, false)?
                        .scale(-1.0)?
                };
                ensure_finite(&loss)?;
                loss
            }
            "layer_norm" | "rms_norm" => {
                if !(1..=2).contains(&args.len()) {
                    return Err("Normalization expects tensor and optional epsilon".into());
                }
                let eps = args
                    .get(1)
                    .map(Value::float)
                    .transpose()?
                    .unwrap_or(if name == "rms_norm" { 1e-6 } else { 1e-5 });
                if name == "rms_norm" {
                    args[0].tensor()?.rms_norm(eps)?
                } else {
                    args[0].tensor()?.layer_norm(eps)?
                }
            }
            "rope" => {
                arity(args, 3)?;
                args[0]
                    .tensor()?
                    .rope(natural(&args[1])?, args[2].float()?)?
            }
            "grouped_attention" | "grouped_causal_attention" => {
                arity(args, 3)?;
                args[0].tensor()?.grouped_attention(
                    args[1].tensor()?,
                    args[2].tensor()?,
                    name == "grouped_causal_attention",
                )?
            }
            "causal_attention" => {
                arity(args, 3)?;
                let q = args[0].tensor()?;
                let k = args[1].tensor()?;
                let v = args[2].tensor()?;
                let rank = q.shape().len();
                if !(2..=4).contains(&rank)
                    || q.shape() != k.shape()
                    || v.shape().len() != rank
                    || q.shape()[..rank - 1] != v.shape()[..rank - 1]
                {
                    return Err(
                        "Causal attention requires matching batch/time and Q/K width".into(),
                    );
                }
                let mut qs = vec![1; 4 - rank];
                qs.extend(q.shape());
                let mut vs = vec![1; 4 - rank];
                vs.extend(v.shape());
                let result =
                    q.reshape(qs.clone())?
                        .attention(&k.reshape(qs)?, &v.reshape(vs)?, true)?;
                let mut output = q.shape().to_vec();
                output[rank - 1] = v.shape()[rank - 1];
                result.reshape(output)?
            }
            "dim" => {
                arity(args, 2)?;
                let t = args[0].tensor()?;
                let a = natural(&args[1])?;
                return Ok(Value::Int(
                    *t.shape().get(a).ok_or("dim axis outside tensor rank")? as i64,
                ));
            }
            "count_valid" => {
                arity(args, 2)?;
                let count = args[0].tensor()?.count_valid(args[1].int()?)?;
                return match count.read()? {
                    HostData::I64(v) => Ok(Value::Int(v[0])),
                    _ => Err("Invalid count result".into()),
                };
            }
            "range" => {
                arity(args, 1)?;
                let n = args[0].int()?;
                if n < 0 {
                    return Err("range count must be nonnegative".into());
                }
                return Ok(Value::Range(n));
            }
            "item" => {
                arity(args, 1)?;
                return Ok(Value::Float(scalar(args[0].tensor()?)?));
            }
            "assert" => {
                arity(args, 1)?;
                if !args[0].boolean()? {
                    return Err("Assertion failed".into());
                }
                return Ok(Value::Unit);
            }
            "assert_finite" => {
                arity(args, 1)?;
                self.validate_boundary(&args[0], true, span)
                    .map_err(|e| e.message.clone())?;
                return Ok(Value::Unit);
            }
            "print" => {
                arity(args, 1)?;
                let text = printable(&args[0], 0)? + "\n";
                if self.stdout.len().saturating_add(text.len()) > MAX_OUTPUT {
                    return Err("Captured output budget exceeded".into());
                }
                self.emit(RuntimeEvent::Print { text: text.clone() }, span)
                    .map_err(|e| e.message.clone())?;
                self.stdout.push_str(&text);
                return Ok(Value::Unit);
            }
            "emit_metric" => {
                arity(args, 3)?;
                let name = args[0].string()?.to_owned();
                let value = args[1].float()?;
                let step = args[2].int()?;
                if name.is_empty() || name.len() > 256 || !value.is_finite() || step < 0 {
                    return Err("Invalid metric name, value or step".into());
                }
                self.emit(RuntimeEvent::Metric { name, value, step }, span)
                    .map_err(|e| e.message.clone())?;
                return Ok(Value::Unit);
            }
            "fingerprint" | "save_checkpoint" | "load_checkpoint" => {
                arity(args, if name == "fingerprint" { 1 } else { 2 })?;
                let p = std::path::Path::new(args[0].string()?);
                let origin = self.source.source_span(span).path;
                let p = if p.is_absolute() {
                    p.to_path_buf()
                } else {
                    std::path::Path::new(&origin)
                        .parent()
                        .unwrap_or(std::path::Path::new("."))
                        .join(p)
                };
                let p = p.to_str().ok_or("Checkpoint path must be UTF-8")?;
                if name == "fingerprint" {
                    return Ok(Value::Str(
                        crate::checkpoint::fingerprint(std::path::Path::new(p))?.into(),
                    ));
                }
                if std::path::Path::new(p)
                    .extension()
                    .is_none_or(|v| v != "nckpt")
                {
                    return Err("Portable checkpoints require the streaming .nckpt format".into());
                }
                self.validate_boundary(&args[1], false, span)
                    .map_err(|e| e.message.clone())?;
                if name == "save_checkpoint" {
                    super::super::checkpoint::save_with_context(p, &args[1], &self.context)?;
                    return Ok(Value::Unit);
                }
                return super::super::checkpoint::load(p, &args[1], &self.context);
            }
            "grad_accum_init" | "grad_accum_add" | "grad_accum_mean" | "adamw_init" | "adamw"
            | "sgd" | "clip_grad_norm" => return self.training_builtin(name, args),
            _ => return Err(format!("Unsupported portable operation {name}")),
        };
        Ok(Value::Tensor(result))
    }
}
