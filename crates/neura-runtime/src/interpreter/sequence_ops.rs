use super::*;

impl Interpreter<'_, '_> {
    pub(super) fn sequence_builtin(
        &mut self,
        name: &str,
        args: &[Value],
        span: Span,
    ) -> Result<Value, Diagnostic> {
        self.arity(name, args, if name == "narrow" { 4 } else { 3 }, span)?;
        let input = self.tensor_arg(&args[0], span)?;
        let axis = self.reduction_axis(
            &args[if name == "narrow" { 1 } else { 2 }],
            input.rank(),
            span,
        )?;
        let mut shape = input.dims().to_vec();
        if name == "narrow" {
            let values = self.dims_args(&args[2..], span)?;
            let (start, length) = (values[0], values[1]);
            if start
                .checked_add(length)
                .is_none_or(|end| end > shape[axis])
            {
                return Err(self.error(
                    span,
                    "NR-SHAPE-121",
                    "narrow range exceeds the selected axis",
                ));
            }
            shape[axis] = length;
            if input.dtype() == DType::I64 {
                self.integer_allocation(&shape, span)?;
            } else {
                self.allocation(&shape, span)?;
                if self.in_grad {
                    // Backprop scatters this view into an input-sized gradient;
                    // repeated tiny views must not bypass the AD work budget.
                    self.allocation(input.dims(), span)?;
                }
            }
            // Views preserve autodiff and do not download device storage.
            Ok(Value::Tensor(
                self.backend(span, input.narrow(axis, start, length))?,
            ))
        } else {
            let other = self.tensor_arg(&args[1], span)?;
            if input.dtype() != other.dtype()
                || input.rank() != other.rank()
                || shape
                    .iter()
                    .zip(other.dims())
                    .enumerate()
                    .any(|(i, (a, b))| i != axis && a != b)
            {
                return Err(self.error(
                    span,
                    "NR-SHAPE-121",
                    "concat requires matching dtypes, ranks and non-concatenated axes",
                ));
            }
            shape[axis] = shape[axis]
                .checked_add(other.dims()[axis])
                .ok_or_else(|| self.error(span, "NR-SHAPE-121", "concat axis size overflows"))?;
            // Reserve the output and worst-case contiguous inputs before cat.
            // For empty concatenations Candle may share the nonempty input.
            for _ in 0..2 {
                if input.dtype() == DType::I64 {
                    self.integer_allocation(&shape, span)?;
                } else {
                    self.allocation(&shape, span)?;
                }
            }
            Ok(Value::Tensor(
                self.backend(span, Tensor::cat(&[&input, &other], axis))?,
            ))
        }
    }
}
