//! Reserve logical-sized copies before bounded host reads of tensor views.
use super::*;

impl Interpreter<'_, '_> {
    pub(super) fn reserve_host_copies(
        &mut self,
        value: &Tensor,
        copies: usize,
        span: Span,
    ) -> Result<(), Diagnostic> {
        self.resident(value, span)?;
        for _ in 0..copies {
            if value.dtype() == DType::I64 {
                self.integer_allocation(value.dims(), span)?;
            } else {
                self.allocation(value.dims(), span)?;
            }
        }
        Ok(())
    }

    pub(super) fn reserve_host_values(
        &mut self,
        value: &Tensor,
        span: Span,
    ) -> Result<(), Diagnostic> {
        self.reserve_host_copies(value, tensor::host_value_copies(value), span)
    }

    pub(super) fn reserve_host_scalar(
        &mut self,
        value: &Tensor,
        span: Span,
    ) -> Result<(), Diagnostic> {
        // CPU to_scalar reads directly. CUDA needs a logical-sized device copy
        // and CPU storage, but no separate Vec returned to the caller.
        self.reserve_host_copies(value, if self.device.is_cpu() { 0 } else { 2 }, span)
    }
}
