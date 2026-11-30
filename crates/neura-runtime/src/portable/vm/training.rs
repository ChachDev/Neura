use super::*;
use std::collections::{HashMap, HashSet};
type SResult<T> = std::result::Result<T, String>;
fn tuple(items: Vec<Value>) -> Value {
    Value::Tuple(items.into())
}
fn named(value: &Value) -> Option<(&str, &Value)> {
    if let Value::Tuple(xs) = value
        && let [Value::Str(name), subtree] = xs.as_ref()
    {
        Some((name, subtree))
    } else {
        None
    }
}
fn entries(value: &Value) -> SResult<Vec<(String, Tensor)>> {
    fn walk(
        value: &Value,
        path: &str,
        depth: usize,
        out: &mut Vec<(String, Tensor)>,
    ) -> SResult<()> {
        if depth > MAX_DEPTH {
            return Err("Parameter tree depth exceeds 32".into());
        }
        if let Some((name, subtree)) = named(value) {
            if name.trim().is_empty() || name.len() > 256 {
                return Err("Parameter name must have 1..256 bytes".into());
            }
            let key = name
                .as_bytes()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>();
            return walk(subtree, &format!("{path}.named.{key}"), depth + 1, out);
        }
        match value {
            Value::Tensor(t) => {
                if t.dtype() != DType::F32 {
                    return Err("Parameter leaves must be f32 tensors".into());
                }
                if out.len() >= 4096 {
                    return Err("Parameter tree exceeds 4096 tensors".into());
                }
                out.push((path.to_owned(), t.clone()));
                Ok(())
            }
            Value::Tuple(xs) if !xs.is_empty() => {
                let mut names = HashSet::new();
                for (i, x) in xs.iter().enumerate() {
                    let next = if let Some((name, _)) = named(x) {
                        if !names.insert(name) {
                            return Err(format!("Duplicate parameter name {name}"));
                        }
                        format!("{path}.tuple")
                    } else {
                        format!("{path}.tuple.{i}")
                    };
                    walk(x, &next, depth + 1, out)?;
                }
                Ok(())
            }
            _ => Err("Expected a tensor parameter tree with optional named tuple nodes".into()),
        }
    }
    let mut out = Vec::new();
    walk(value, "tensor", 0, &mut out)?;
    Ok(out)
}
fn rebuild(prototype: &Value, leaves: Vec<Tensor>) -> SResult<Value> {
    fn walk(v: &Value, leaves: &mut std::vec::IntoIter<Tensor>) -> SResult<Value> {
        if let Some((name, subtree)) = named(v) {
            return Ok(tuple(vec![Value::Str(name.into()), walk(subtree, leaves)?]));
        }
        match v {
            Value::Tensor(_) => leaves
                .next()
                .map(Value::Tensor)
                .ok_or_else(|| "Missing parameter leaf".into()),
            Value::Tuple(xs) => Ok(tuple(
                xs.iter().map(|x| walk(x, leaves)).collect::<SResult<_>>()?,
            )),
            _ => Err("Invalid parameter structure".into()),
        }
    }
    let mut leaves = leaves.into_iter();
    let value = walk(prototype, &mut leaves)?;
    if leaves.next().is_some() {
        Err("Extra parameter leaves".into())
    } else {
        Ok(value)
    }
}
fn matching(prototype: &[(String, Tensor)], other: &Value) -> SResult<Vec<Tensor>> {
    let mut map = entries(other)?.into_iter().collect::<HashMap<_, _>>();
    if map.len() != prototype.len() {
        return Err("Parameter tree structure does not match".into());
    }
    prototype
        .iter()
        .map(|(name, t)| {
            let other = map
                .remove(name)
                .ok_or_else(|| format!("Missing parameter {name}"))?;
            if t.shape() != other.shape() {
                return Err(format!("Shape mismatch for {name}"));
            }
            Ok(other)
        })
        .collect()
}
fn items(value: &Value, count: usize) -> SResult<&[Value]> {
    match value {
        Value::Tuple(xs) if xs.len() == count => Ok(xs),
        _ => Err(format!("Expected {count}-item state tuple")),
    }
}
fn arity(args: &[Value], count: usize) -> SResult<()> {
    if args.len() == count {
        Ok(())
    } else {
        Err(format!("Expected {count} arguments"))
    }
}
fn checked(leaves: &[Tensor]) -> SResult<()> {
    for t in leaves {
        ensure_finite(t)?;
    }
    Ok(())
}
impl Vm<'_, '_, '_> {
    pub(super) fn value_and_grad(
        &mut self,
        args: &[Expr],
        env: &mut Environment,
        span: Span,
    ) -> Result<Value> {
        if self.in_grad {
            return Err(self.error(span, "Nested value_and_grad is not supported"));
        }
        if args.len() < 2 {
            return Err(self.error(span, "value_and_grad needs a named function and parameters"));
        }
        let ExprKind::Name(name) = &args[0].kind else {
            return Err(self.error(span, "value_and_grad requires a named function"));
        };
        if env.get(name).is_some() {
            return Err(self.error(span, "A local value is not a function"));
        }
        let mut values = args[1..]
            .iter()
            .map(|a| self.expression(a, env))
            .collect::<Result<Vec<_>>>()?;
        let prototype = values[0].clone();
        let input = self.at(span, entries(&prototype))?;
        for (i, (_, t)) in input.iter().enumerate() {
            if input[..i]
                .iter()
                .any(|(_, other)| Arc::ptr_eq(&t.raw().storage, &other.raw().storage))
            {
                return Err(self.error(
                    span,
                    "Aliased parameter leaves are ambiguous; store tied weights once",
                ));
            }
        }
        let variables = self.at(
            span,
            input
                .iter()
                .map(|(_, t)| t.variable())
                .collect::<SResult<Vec<_>>>(),
        )?;
        values[0] = self.at(span, rebuild(&prototype, variables.clone()))?;
        for v in &mut values[1..] {
            *v = v.detach();
        }
        self.in_grad = true;
        let result = self.call(name, values, span);
        self.in_grad = false;
        let value = result?;
        let loss = self.at(span, value.tensor())?;
        if !loss.shape().is_empty() {
            return Err(self.error(span, "Differentiated loss must be rank-zero f32 Tensor"));
        }
        self.at(span, ensure_finite(loss))?;
        let gradients = if loss.requires_grad() {
            self.at(span, loss.backward())?
        } else {
            HashMap::new()
        };
        let grads = variables
            .iter()
            .map(|t| match gradients.get(&t.id()) {
                Some(g) => Ok(g.detach()),
                None => self.context.fill(t.shape().to_vec(), 0.0),
            })
            .collect::<SResult<Vec<_>>>();
        let grads = self.at(span, grads)?;
        self.at(span, checked(&grads))?;
        Ok(tuple(vec![
            value.detach(),
            self.at(span, rebuild(&prototype, grads))?,
        ]))
    }
    pub(super) fn training_builtin(&self, name: &str, args: &[Value]) -> SResult<Value> {
        match name {
            "grad_accum_init" | "adamw_init" => {
                arity(args, 1)?;
                let leaves = entries(&args[0])?;
                if name == "adamw_init" {
                    for (_, t) in &leaves {
                        ensure_finite(t)?;
                    }
                }
                let zeros = || {
                    leaves
                        .iter()
                        .map(|(_, t)| self.context.fill(t.shape().to_vec(), 0.0))
                        .collect::<SResult<Vec<_>>>()
                };
                let first = rebuild(&args[0], zeros()?)?;
                if name == "grad_accum_init" {
                    Ok(tuple(vec![first, Value::Int(0)]))
                } else {
                    Ok(tuple(vec![
                        first,
                        rebuild(&args[0], zeros()?)?,
                        Value::Int(0),
                    ]))
                }
            }
            "grad_accum_add" | "grad_accum_mean" => {
                arity(args, if name == "grad_accum_add" { 3 } else { 1 })?;
                let state = items(&args[0], 2)?;
                let count = state[1].int()?;
                if count < 0 {
                    return Err("Accumulation count must be nonnegative".into());
                }
                let previous = entries(&state[0])?;
                if name == "grad_accum_mean" {
                    if count == 0 {
                        return Err("Cannot take the mean of empty accumulation".into());
                    }
                    let leaves = previous
                        .into_iter()
                        .map(|(_, t)| t.detach())
                        .collect::<Vec<_>>();
                    checked(&leaves)?;
                    return rebuild(&state[0], leaves);
                }
                let current = matching(&previous, &args[1])?;
                let n = args[2].int()?;
                let total = count
                    .checked_add(n)
                    .filter(|_| n > 0)
                    .ok_or("Positive accumulation count overflow")?;
                let a = (count as f64 / total as f64) as f32;
                let b = (n as f64 / total as f64) as f32;
                let mut next = Vec::with_capacity(current.len());
                for ((_, old), new) in previous.iter().zip(current) {
                    ensure_finite(old)?;
                    ensure_finite(&new)?;
                    let mean = if count == 0 {
                        new.detach()
                    } else {
                        old.detach().scale(a)?.add(&new.detach().scale(b)?)?
                    };
                    ensure_finite(&mean)?;
                    next.push(mean);
                }
                Ok(tuple(vec![rebuild(&state[0], next)?, Value::Int(total)]))
            }
            "clip_grad_norm" => {
                arity(args, 2)?;
                let maximum = args[1].float()?;
                if !maximum.is_finite() || maximum <= 0.0 {
                    return Err("Gradient norm limit must be finite and positive".into());
                }
                let leaves = entries(&args[0])?;
                let mut largest = 0.0f32;
                for (_, t) in &leaves {
                    ensure_finite(t)?;
                    largest = largest.max(scalar(&t.max_abs()?)?);
                }
                let mut squared = 0.0f64;
                if largest > 0.0 {
                    let denominator = self.context.scalar(largest)?;
                    for (_, t) in &leaves {
                        let normalized = t.detach().div(&denominator)?;
                        squared +=
                            f64::from(scalar(&normalized.mul(&normalized)?.sum(None, false)?)?);
                    }
                }
                let norm = f64::from(largest) * squared.sqrt();
                let coefficient = if norm > f64::from(maximum) {
                    (f64::from(maximum) / norm) as f32
                } else {
                    1.0
                };
                let clipped = leaves
                    .iter()
                    .map(|(_, t)| t.detach().scale(coefficient))
                    .collect::<SResult<Vec<_>>>()?;
                checked(&clipped)?;
                rebuild(&args[0], clipped)
            }
            "sgd" => {
                arity(args, 3)?;
                let lr = args[2].float()?;
                if !lr.is_finite() || lr < 0.0 {
                    return Err("SGD learning rate must be finite and nonnegative".into());
                }
                let p = entries(&args[0])?;
                let g = matching(&p, &args[1])?;
                let out = p
                    .iter()
                    .zip(g)
                    .map(|((_, p), g)| p.detach().sub(&g.detach().scale(lr)?))
                    .collect::<SResult<Vec<_>>>()?;
                checked(&out)?;
                rebuild(&args[0], out)
            }
            "adamw" => {
                if args.len() != 4 && args.len() != 8 {
                    return Err(
                        "AdamW needs p,g,state,lr and optionally beta1,beta2,eps,decay".into(),
                    );
                }
                let mut hyper: [f32; 5] = [0.0, 0.9, 0.999, 1e-8, 0.01];
                for (i, v) in args[3..].iter().enumerate() {
                    hyper[i] = v.float()?;
                }
                let [lr, b1, b2, eps, decay] = hyper;
                if hyper.iter().any(|x| !x.is_finite())
                    || lr < 0.0
                    || !(0.0..1.0).contains(&b1)
                    || !(0.0..1.0).contains(&b2)
                    || eps <= 0.0
                    || decay < 0.0
                {
                    return Err("Invalid AdamW hyperparameters".into());
                }
                let p = entries(&args[0])?;
                let g = matching(&p, &args[1])?;
                let state = items(&args[2], 3)?;
                let m = matching(&p, &state[0])?;
                let v = matching(&p, &state[1])?;
                let old = state[2].int()?;
                let step = old
                    .checked_add(1)
                    .filter(|_| old >= 0)
                    .ok_or("AdamW step must be nonnegative and incrementable")?;
                let bias1 = (1.0 - f64::from(b1).powf(step as f64)) as f32;
                let bias2 = (1.0 - f64::from(b2).powf(step as f64)) as f32;
                let mut params = Vec::new();
                let mut moments = Vec::new();
                let mut variances = Vec::new();
                for ((((_, p), g), m), v) in p.iter().zip(g).zip(m).zip(v) {
                    for t in [p, &g, &m, &v] {
                        ensure_finite(t)?;
                    }
                    // abs(v)-v is zero iff every second moment is nonnegative.
                    if scalar(
                        &v.unary(crate::portable::kernel::UnaryOp::Abs)?
                            .sub(&v)?
                            .max_abs()?,
                    )? != 0.0
                    {
                        return Err("AdamW second moments must be nonnegative".into());
                    }
                    let g = g.detach();
                    let next_m = m.detach().scale(b1)?.add(&g.scale(1.0 - b1)?)?;
                    let next_v = v.detach().scale(b2)?.add(&g.mul(&g)?.scale(1.0 - b2)?)?;
                    let denominator = next_v.scale(1.0 / bias2)?.sqrt()?.add_scalar(eps)?;
                    let update = next_m.scale(1.0 / bias1)?.div(&denominator)?.scale(lr)?;
                    let next_p = p.detach().scale(1.0 - lr * decay)?.sub(&update)?;
                    for t in [&next_m, &next_v, &next_p] {
                        ensure_finite(t)?;
                    }
                    params.push(next_p);
                    moments.push(next_m);
                    variances.push(next_v);
                }
                Ok(tuple(vec![
                    rebuild(&args[0], params)?,
                    tuple(vec![
                        rebuild(&args[0], moments)?,
                        rebuild(&args[0], variances)?,
                        Value::Int(step),
                    ]),
                ]))
            }
            _ => Err("Unknown training operation".into()),
        }
    }
}
