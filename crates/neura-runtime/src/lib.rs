//! CPU interpreter for Neura's initial executable subset.
//!
//! Resource budgets are conservative execution limits, not a process sandbox. All tensor
//! values exposed to the language are immutable; differentiable calls use fresh leaves.
mod interpreter;
mod params;
mod tensor;

use neura_core::{Diagnostic, Source, ast::Program};

/// Execute `fn main() -> unit`, capturing the program's `print` output.
pub fn run(source: &Source, program: &Program) -> Result<String, Diagnostic> {
    run_with_limit(source, program, 1_000_000)
}

/// As `run`, with a bound on evaluated expressions, statements and loop iterations.
/// Tensor allocation/work/output and call-depth limits are enforced independently.
pub fn run_with_limit(
    source: &Source,
    program: &Program,
    max_steps: u64,
) -> Result<String, Diagnostic> {
    if let Some(import) = program.imports.first() {
        return Err(Diagnostic::error(
            source,
            import.span,
            "NR-RUNTIME-015",
            "runtime",
            "Unresolved imports require the module loader; use modules::load before run",
        ));
    }
    interpreter::Interpreter::new(source, program, max_steps).run()
}
