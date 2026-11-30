use super::*;

impl Interpreter<'_, '_> {
    pub(super) fn portable_builtin(
        &mut self,
        name: &str,
        args: &[Value],
        span: Span,
    ) -> Result<Value, Diagnostic> {
        if name == "matmul_bf16" {
            self.arity(name, args, 2, span)?;
            let left = self.float_tensor_arg(&args[0], span)?;
            let right = self.float_tensor_arg(&args[1], span)?;
            let (shape, contraction) = self.matmul_shape(&left, &right, span)?;
            // BF16 inputs, their widening in the CPU reference kernel, and
            // output conversion are conservatively charged in f32 units.
            for _ in 0..3 {
                self.allocation(left.dims(), span)?;
                self.allocation(right.dims(), span)?;
            }
            // Empty products are exactly zero in the public f32 contract.
            // Handle them before any BF16 cast or capability probe: CUDA casts
            // cannot launch a zero-element grid, and no BF16 kernel is needed.
            if contraction == 0 || shape.contains(&0) {
                let result = self.batched_matmul(&left, &right, span)?;
                self.allocation(&shape, span)?;
                self.allocation(&shape, span)?;
                return Ok(result);
            }
            self.require_bf16_matmul(span)?;
            let left = self.backend(span, left.to_dtype(DType::BF16))?;
            let right = self.backend(span, right.to_dtype(DType::BF16))?;
            let Value::Tensor(product) = self.batched_matmul(&left, &right, span)? else {
                unreachable!()
            };
            self.allocation(product.dims(), span)?;
            self.allocation(product.dims(), span)?;
            return Ok(Value::Tensor(
                self.backend(span, product.to_dtype(DType::F32))?,
            ));
        }
        self.arity(name, args, 3, span)?;
        let input = self.float_tensor_arg(&args[0], span)?;
        let (Value::Int(offset), Value::Float(theta)) = (&args[1], &args[2]) else {
            return Err(self.error(
                span,
                "NR-ROPE-101",
                "rope expects tensor, i64 offset, and f32 theta",
            ));
        };
        let offset = usize::try_from(*offset).ok();
        if input.rank() != 4
            || input.dims()[3] == 0
            || input.dims()[3] % 2 != 0
            || !theta.is_finite()
            || *theta <= 1.0
            || offset
                .and_then(|start| start.checked_add(input.dims()[2]))
                .is_none_or(|end| end > crate::rope::MAX_POSITION)
        {
            return Err(self.error(span, "NR-ROPE-101", "rope requires [B,H,T,D] with positive even D, finite theta > 1, and 0 <= offset <= offset+T <= 1000000"));
        }
        // Reserve rotations, strided copies, trig tables, stacking, and AD
        // scatter intermediates before computing any position constants.
        for _ in 0..12 {
            self.allocation(input.dims(), span)?;
        }
        let positions = [input.dims()[2], input.dims()[3] / 2];
        for _ in 0..4 {
            self.allocation(&positions, span)?;
        }
        Ok(Value::Tensor(self.backend(
            span,
            crate::rope::apply(&input, offset.unwrap(), *theta),
        )?))
    }

    pub(super) fn ml_builtin(
        &mut self,
        name: &str,
        args: &[Value],
        span: Span,
    ) -> Result<Value, Diagnostic> {
        match name {
            "count_valid" => {
                self.outside_grad(name, span)?;
                self.arity(name, args, 2, span)?;
                let labels = self.integer_tensor(&args[0], span)?;
                let Value::Int(ignore) = args[1] else {
                    return Err(self.type_error(span, "i64 ignore_index", &args[1]));
                };
                // Integer flatten/copy and host read use two logical f32 units
                // each. Charge before reading any labels, including on CUDA.
                for _ in 0..if self.device.is_cpu() { 2 } else { 3 } {
                    self.integer_allocation(labels.dims(), span)?;
                }
                self.integer_allocation(&[], span)?;
                let labels = self.backend(span, tensor::host_values::<i64>(&labels))?;
                let count = labels.iter().filter(|&&label| label != ignore).count();
                let count = i64::try_from(count).map_err(|_| {
                    self.error(span, "NR-RUNTIME-003", "Valid token count exceeds i64")
                })?;
                Ok(Value::Int(count))
            }
            "tensor_i64" => {
                self.arity(name, args, 1, span)?;
                let dims = self.integer_literal(&args[0], None, span)?;
                let count = self.integer_allocation(&dims, span)?;
                if !self.device.is_cpu() {
                    self.integer_allocation(&dims, span)?;
                }
                let mut values = Vec::with_capacity(count);
                self.integer_literal(&args[0], Some(&mut values), span)?;
                Ok(Value::Tensor(self.backend(
                    span,
                    Tensor::from_vec(values, dims, &self.device),
                )?))
            }
            "embedding" => {
                self.arity(name, args, 2, span)?;
                let weights = self.float_tensor_arg(&args[0], span)?;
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
                self.reserve_host_values(&ids, span)?;
                // Converted U32 indices are owned on the host and uploaded on CUDA.
                for _ in 0..if self.device.is_cpu() { 1 } else { 2 } {
                    self.allocation(ids.dims(), span)?;
                }
                Ok(Value::Tensor(
                    self.backend(span, crate::ml::embedding(&weights, &ids))?,
                ))
            }
            "linear_cross_entropy" => {
                self.arity(name, args, 6, span)?;
                let hidden = self.float_tensor_arg(&args[0], span)?;
                let weight = self.float_tensor_arg(&args[1], span)?;
                let bias = self.float_tensor_arg(&args[2], span)?;
                let labels = self.integer_tensor(&args[3], span)?;
                let Value::Int(chunk) = args[4] else {
                    return Err(self.type_error(span, "i64 chunk_size", &args[4]));
                };
                let Value::Int(ignore) = args[5] else {
                    return Err(self.type_error(span, "i64 ignore_index", &args[5]));
                };
                let chunk = usize::try_from(chunk).map_err(|_| {
                    self.error(
                        span,
                        "NR-LOSS-101",
                        "linear_cross_entropy chunk size must be in 1..65536",
                    )
                })?;
                let (rows, width, classes) = crate::portable::kernel::linear_cross_entropy_shape(
                    hidden.dims(),
                    weight.dims(),
                    bias.dims(),
                    labels.dims(),
                    chunk,
                )
                .map_err(|message| self.error(span, "NR-SHAPE-120", message))?;
                // Candle keeps its established arithmetic contract and uses a
                // dense implementation. Reserve it before any allocation/read;
                // selecting this builtin must not bypass the tensor limits.
                let logits = [rows, classes];
                for _ in 0..28 {
                    self.allocation(&logits, span)?;
                }
                for input in [&hidden, &weight, &bias] {
                    for _ in 0..8 {
                        self.allocation(input.dims(), span)?;
                    }
                }
                for _ in 0..5 {
                    self.allocation(labels.dims(), span)?;
                }
                // Both the compatibility guard and the CE implementation read IDs.
                self.reserve_host_values(&labels, span)?;
                self.reserve_host_values(&labels, span)?;
                for _ in 0..10 {
                    self.allocation(&[], span)?;
                }
                self.charge_matmul(
                    (rows as u64)
                        .checked_mul(width as u64)
                        .and_then(|n| n.checked_mul(classes as u64)),
                    span,
                )?;
                self.reserve_matmul_transfers(&[rows, width], weight.dims(), &logits, span)?;
                let loss = self.backend(
                    span,
                    crate::ml::linear_cross_entropy_with_executor(
                        &hidden,
                        &weight,
                        &bias,
                        &labels,
                        ignore,
                        &self.matmul,
                    ),
                )?;
                if !self.backend(span, loss.to_scalar::<f32>())?.is_finite() {
                    return Err(self.error(
                        span,
                        "NR-LOSS-104",
                        "linear_cross_entropy must be representable as finite f32",
                    ));
                }
                if self.in_grad {
                    self.checked_loss_gradient = true;
                }
                Ok(Value::Tensor(loss))
            }
            "cross_entropy" => {
                if !(2..=3).contains(&args.len()) {
                    return Err(self.error(
                        span,
                        "NR-RUNTIME-007",
                        "cross_entropy expects logits, labels and optional ignore_index",
                    ));
                }
                let logits = self.float_tensor_arg(&args[0], span)?;
                let labels = self.integer_tensor(&args[1], span)?;
                let ignore = match args.get(2) {
                    None => None,
                    Some(Value::Int(i)) => Some(*i),
                    Some(v) => return Err(self.type_error(span, "i64 ignore_index", v)),
                };
                for _ in 0..18 {
                    self.allocation(logits.dims(), span)?;
                }
                for _ in 0..5 {
                    self.allocation(labels.dims(), span)?;
                }
                self.reserve_host_values(&labels, span)?;
                self.allocation(&[], span)?;
                let loss =
                    self.backend(span, crate::ml::cross_entropy(&logits, &labels, ignore))?;
                if !self.backend(span, loss.to_scalar::<f32>())?.is_finite() {
                    return Err(self.error(
                        span,
                        "NR-LOSS-104",
                        "Class cross entropy must be representable as finite f32",
                    ));
                }
                if self.in_grad {
                    self.checked_loss_gradient = true;
                }
                Ok(Value::Tensor(loss))
            }
            "silu" => {
                self.arity(name, args, 1, span)?;
                let input = self.float_tensor_arg(&args[0], span)?;
                for _ in 0..24 {
                    self.allocation(input.dims(), span)?;
                }
                Ok(Value::Tensor(self.backend(span, modern_silu(&input))?))
            }
            "layer_norm" | "rms_norm" => {
                if !(1..=2).contains(&args.len()) {
                    return Err(self.error(
                        span,
                        "NR-RUNTIME-007",
                        "layer_norm expects a tensor and optional epsilon",
                    ));
                }
                let input = self.float_tensor_arg(&args[0], span)?;
                let epsilon = match args.get(1) {
                    None => {
                        if name == "rms_norm" {
                            1e-6
                        } else {
                            1e-5
                        }
                    }
                    Some(Value::Float(v)) => *v,
                    Some(v) => return Err(self.type_error(span, "f32 epsilon", v)),
                };
                // f64 input, centering/square/division and reductions plus the
                // final f32 output: reserve before executing the backend. A
                // reduction is bounded by the input shape; f64 uses two units.
                for _ in 0..17 {
                    self.allocation(input.dims(), span)?;
                }
                Ok(Value::Tensor(self.backend(
                    span,
                    if name == "rms_norm" {
                        modern_rms_norm(&input, epsilon)
                    } else {
                        crate::ml::layer_norm(&input, epsilon)
                    },
                )?))
            }
            "grouped_attention" | "grouped_causal_attention" => {
                self.arity(name, args, 3, span)?;
                let q = self.float_tensor_arg(&args[0], span)?;
                let k = self.float_tensor_arg(&args[1], span)?;
                let v = self.float_tensor_arg(&args[2], span)?;
                let output =
                    crate::portable::kernel::grouped_attention_shape(q.dims(), k.dims(), v.dims())
                        .map_err(|message| self.error(span, "NR-SHAPE-120", message))?;
                if self.allocation(&output, span)? == 0 {
                    return Ok(Value::Tensor(
                        self.backend(span, Tensor::zeros(output, DType::F32, &self.device))?,
                    ));
                }
                let (b, hq, tq, d) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
                let (tk, dv) = (k.dims()[2], v.dims()[3]);
                let expanded_k = [b, hq, tk, d];
                let expanded_v = [b, hq, tk, dv];
                let scores = [b, hq, tq, tk];
                // Bound every expanded tensor and score allocation before doing
                // compatibility expansion. Native resident execution skips this.
                self.allocation(q.dims(), span)?;
                self.allocation(k.dims(), span)?;
                self.allocation(v.dims(), span)?;
                self.allocation(&expanded_k, span)?;
                self.allocation(&expanded_k, span)?;
                self.allocation(&expanded_v, span)?;
                for _ in 0..10 {
                    self.allocation(&scores, span)?;
                }
                if name == "grouped_causal_attention" {
                    self.allocation(&[tq, tk], span)?;
                    if !self.device.is_cpu() {
                        self.allocation(&[tq, tk], span)?;
                    }
                }
                let work = [b, hq, tq, tk]
                    .into_iter()
                    .try_fold(1u64, |n, x| n.checked_mul(x as u64))
                    .and_then(|n| n.checked_mul((d as u64).checked_add(dv as u64)?));
                self.charge_matmul(work, span)?;
                self.reserve_matmul_transfers(q.dims(), &expanded_k, &scores, span)?;
                self.reserve_matmul_transfers(&scores, &expanded_v, &output, span)?;
                Ok(Value::Tensor(self.backend(
                    span,
                    crate::ml::grouped_attention_with_executor(
                        &q,
                        &k,
                        &v,
                        name == "grouped_causal_attention",
                        &self.matmul,
                    ),
                )?))
            }
            "causal_attention" => {
                self.arity(name, args, 3, span)?;
                let q = self.float_tensor_arg(&args[0], span)?;
                let k = self.float_tensor_arg(&args[1], span)?;
                let v = self.float_tensor_arg(&args[2], span)?;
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
                if time == 0 || width == 0 {
                    return Err(self.error(
                        span,
                        "NR-SHAPE-120",
                        "causal_attention requires nonempty time and Q/K width axes",
                    ));
                }
                let mut output = q.dims().to_vec();
                output[rank - 1] = v.dims()[rank - 1];
                if self.allocation(&output, span)? == 0 {
                    // An empty outer batch (or value width) has no attention
                    // rows. Do not materialize the otherwise nonempty T*T mask.
                    return Ok(Value::Tensor(
                        self.backend(span, Tensor::zeros(output, DType::F32, &self.device))?,
                    ));
                }
                self.allocation(&[time, time], span)?;
                if !self.device.is_cpu() {
                    // The host mask Vec and its uploaded device copy coexist.
                    self.allocation(&[time, time], span)?;
                }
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
                self.reserve_matmul_transfers(q.dims(), k.dims(), &scores, span)?;
                self.reserve_matmul_transfers(&scores, v.dims(), &output, span)?;
                Ok(Value::Tensor(self.backend(
                    span,
                    crate::ml::causal_attention_with_executor(&q, &k, &v, &self.matmul),
                )?))
            }
            _ => unreachable!("ML builtin dispatch"),
        }
    }

    pub(super) fn integer_tensor(&self, value: &Value, span: Span) -> Result<Tensor, Diagnostic> {
        match value {
            Value::Tensor(t) if t.dtype() == DType::I64 && t.device().same_device(&self.device) => {
                Ok(t.clone())
            }
            _ => Err(self.type_error(span, "Tensor[i64]", value)),
        }
    }

    pub(super) fn integer_allocation(
        &mut self,
        dims: &[usize],
        span: Span,
    ) -> Result<usize, Diagnostic> {
        let count = self.allocation(dims, span)?;
        self.allocation(dims, span)?;
        Ok(count)
    }

    fn integer_literal(
        &self,
        value: &Value,
        mut data: Option<&mut Vec<i64>>,
        span: Span,
    ) -> Result<Vec<usize>, Diagnostic> {
        if data
            .as_ref()
            .is_some_and(|data| data.len() >= self.max_tensor_elements)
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
                if let Some(data) = data {
                    data.push(*i);
                }
                Ok(vec![])
            }
            Value::List(items) => {
                let mut child = None;
                for item in items.iter() {
                    let dims = self.integer_literal(item, data.as_deref_mut(), span)?;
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

    fn matmul_shape(
        &self,
        a: &Tensor,
        b: &Tensor,
        span: Span,
    ) -> Result<(Vec<usize>, usize), Diagnostic> {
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
        let m = a.dims()[ar - 2];
        let k = a.dims()[ar - 1];
        let n = b.dims()[br - 1];
        dims.extend([m, n]);
        Ok((dims, k))
    }

    pub(super) fn batched_matmul(
        &mut self,
        a: &Tensor,
        b: &Tensor,
        span: Span,
    ) -> Result<Value, Diagnostic> {
        let (dims, k) = self.matmul_shape(a, b, span)?;
        let rank = dims.len();
        let (m, n) = (dims[rank - 2], dims[rank - 1]);
        let batch = dims[..rank - 2]
            .iter()
            .try_fold(1u64, |n, d| n.checked_mul(*d as u64));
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
        let mut right = dims.clone();
        let len = right.len();
        right[len - 2] = k;
        self.allocation(&left, span)?;
        self.allocation(&right, span)?;
        self.reserve_matmul_transfers(&left, &right, &dims, span)?;
        Ok(Value::Tensor(self.backend(span, self.matmul.matmul(a, b))?))
    }

    pub(super) fn reserve_matmul_transfers(
        &mut self,
        left: &[usize],
        right: &[usize],
        output: &[usize],
        span: Span,
    ) -> Result<(), Diagnostic> {
        if self.matmul.is_hybrid() {
            // Contiguous host copies, serialized upload buffers, GPU operands,
            // GPU result/readback buffers and decoded host result. The normal
            // AD multiplier additionally covers both derivative products.
            for _ in 0..4 {
                self.allocation(left, span)?;
                self.allocation(right, span)?;
                self.allocation(output, span)?;
            }
        }
        Ok(())
    }
}

// Sensitive reference arithmetic widens f32 operands; public storage stays f32.
fn modern_rms_norm(input: &Tensor, epsilon: f32) -> candle_core::Result<Tensor> {
    if !epsilon.is_finite() || epsilon <= 0.0 {
        candle_core::bail!("rms_norm epsilon must be finite and positive")
    }
    let Some(&width) = input.dims().last() else {
        candle_core::bail!("rms_norm needs at least one axis")
    };
    if width == 0 {
        candle_core::bail!("rms_norm last axis must be nonempty")
    }
    let input = input.to_dtype(DType::F64)?;
    let denominator = input
        .sqr()?
        .mean_keepdim(input.rank() - 1)?
        .affine(1.0, f64::from(epsilon))?
        .sqrt()?;
    input.broadcast_div(&denominator)?.to_dtype(DType::F32)
}

fn modern_silu(input: &Tensor) -> candle_core::Result<Tensor> {
    let input = input.to_dtype(DType::F64)?;
    // exp(-abs(x)) avoids overflow on large negative finite x. The two
    // branches are equal at zero and produce the same first derivative there.
    let z = input.abs()?.neg()?.exp()?;
    let denominator = z.affine(1.0, 1.0)?;
    let positive = denominator.recip()?;
    let negative = z.div(&denominator)?;
    let sigmoid = input.ge(0.0)?.where_cond(&positive, &negative)?;
    input.mul(&sigmoid)?.to_dtype(DType::F32)
}
