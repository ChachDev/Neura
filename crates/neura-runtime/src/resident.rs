//! Typed, immutable session state. Tensor buffers stay on the selected device;
//! only explicit exports and finite-check reduction scalars cross to the host.
use super::{Interpreter, MAX_OUTPUT_BYTES, MAX_VALUE_DEPTH, Value};
use crate::{
    ExecutionOptions, ExecutionSession, RuntimeObserver, TensorData, reject_imports, tensor,
};
use candle_core::{DType, Tensor};
use neura_core::{CheckStatus, Diagnostic, Source, Span, ast::Program};
use std::{fmt, sync::Arc};

const MAX_BOUNDARY_NODES: usize = 16_384;

/// Owned row-major CPU integer input/output. Empty shape denotes one scalar.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntTensorData {
    pub shape: Vec<usize>,
    pub values: Vec<i64>,
}

/// A resolved source and AST checked once, bound to the preparing session.
/// Function contracts and execution budgets are still checked on every call.
#[derive(Clone, Debug)]
pub struct PreparedProgram {
    source: Source,
    program: Program,
    session: Arc<()>,
}

/// Immutable, detached state belonging to exactly one execution session.
/// Cloning or selecting a tuple item shares tensor buffers without host copies.
#[derive(Clone)]
pub struct ResidentValue {
    value: Value,
    session: Arc<()>,
}

impl fmt::Debug for ResidentValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Candle's tensor formatter can read device data. Keep this metadata-only.
        f.debug_struct("ResidentValue")
            .field("kind", &self.kind())
            .field("shape", &self.tensor_shape())
            .field("dtype", &self.tensor_dtype())
            .finish()
    }
}

impl ResidentValue {
    pub fn kind(&self) -> &'static str {
        self.value.kind()
    }
    pub fn as_i64(&self) -> Option<i64> {
        if let Value::Int(x) = self.value {
            Some(x)
        } else {
            None
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        if let Value::Float(x) = self.value {
            Some(x)
        } else {
            None
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        if let Value::Bool(x) = self.value {
            Some(x)
        } else {
            None
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Value::Str(x) = &self.value {
            Some(x)
        } else {
            None
        }
    }
    pub fn len(&self) -> Option<usize> {
        if let Value::Tuple(items) = &self.value {
            Some(items.len())
        } else {
            None
        }
    }
    pub fn is_empty(&self) -> Option<bool> {
        self.len().map(|len| len == 0)
    }
    pub fn get(&self, index: usize) -> Option<Self> {
        let Value::Tuple(items) = &self.value else {
            return None;
        };
        Some(Self {
            value: items.get(index)?.clone(),
            session: self.session.clone(),
        })
    }
    pub fn tensor_shape(&self) -> Option<&[usize]> {
        if let Value::Tensor(t) = &self.value {
            Some(t.dims())
        } else {
            None
        }
    }
    pub fn tensor_dtype(&self) -> Option<&'static str> {
        match &self.value {
            Value::Tensor(t) if t.dtype() == DType::F32 => Some("f32"),
            Value::Tensor(t) if t.dtype() == DType::I64 => Some("i64"),
            _ => None,
        }
    }
}

/// Inputs borrow resident handles or owned host buffers. Host tensors are copied
/// into the selected device; borrowing a resident value never downloads it.
pub enum ResidentInput<'a> {
    Value(&'a ResidentValue),
    F32Tensor(&'a TensorData),
    I64Tensor(&'a IntTensorData),
    Int(i64),
    Float(f32),
    Bool(bool),
    Str(&'a str),
    Unit,
    Tuple(Vec<ResidentInput<'a>>),
}

impl ExecutionSession {
    pub fn prepare(
        &self,
        source: &Source,
        program: &Program,
    ) -> Result<PreparedProgram, Diagnostic> {
        reject_imports(source, program)?;
        let checked = neura_core::check(source, program);
        if !matches!(checked.status, CheckStatus::Verified | CheckStatus::Guarded) {
            return Err(checked.diagnostics.into_iter().next().unwrap_or_else(|| {
                Diagnostic::external(
                    "NR-RESIDENT-001",
                    "check",
                    "Program cannot be prepared for execution",
                )
            }));
        }
        Ok(PreparedProgram {
            source: source.clone(),
            program: program.clone(),
            session: self.resident_identity.clone(),
        })
    }

    /// Execute without parsing, checking the program again, or serializing state.
    /// Each invocation gets fresh budgets, including conservative logical charges
    /// for resident boundary tensors and device-side finite validation. Program I/O
    /// is still permitted. Failure leaves all previous handles usable and unchanged.
    pub fn call_prepared(
        &self,
        prepared: &PreparedProgram,
        name: &str,
        args: &[ResidentInput<'_>],
        options: ExecutionOptions,
        observer: Option<&mut RuntimeObserver<'_>>,
    ) -> Result<ResidentValue, Diagnostic> {
        self.require_session(&prepared.session)?;
        let mut runtime = Interpreter::with_device(
            &prepared.source,
            &prepared.program,
            options.limits,
            &self.device,
        )
        .with_matmul_executor(self.matmul.clone())
        .with_bf16_support(self.bf16_support.clone())
        .with_tensor_limit(options.max_tensor_elements);
        if let Some(observer) = observer {
            runtime = runtime.with_observer(observer);
        }
        let span = runtime
            .functions
            .get(name)
            .ok_or_else(|| {
                runtime.error(
                    Span::default(),
                    "NR-RUNTIME-006",
                    format!("Unknown function {name}"),
                )
            })?
            .span;
        if args.len() > MAX_BOUNDARY_NODES {
            return Err(runtime.error(span, "NR-RESIDENT-003", "Too many resident arguments"));
        }
        let mut budget = BoundaryBudget::default();
        let values = args
            .iter()
            .map(|arg| runtime.resident_input(arg, &self.resident_identity, 0, &mut budget, span))
            .collect::<Result<Vec<_>, _>>()?;
        let value = runtime.call_function(name, values, span)?;
        runtime.validate_resident(&value, 0, &mut BoundaryBudget::default(), true, span)?;
        // Validation bounds recursion before detach; detach removes every AD edge,
        // while sharing immutable storage with the just-completed execution.
        let value = value.detach();
        self.synchronize()?;
        Ok(ResidentValue {
            value,
            session: self.resident_identity.clone(),
        })
    }

    /// Explicit bounded device-to-host copy. Metadata inspection needs no export.
    pub fn export_f32(
        &self,
        value: &ResidentValue,
        options: ExecutionOptions,
    ) -> Result<TensorData, Diagnostic> {
        let (shape, values) = self.export_tensor::<f32>(value, options, DType::F32)?;
        Ok(TensorData { shape, values })
    }

    pub fn export_i64(
        &self,
        value: &ResidentValue,
        options: ExecutionOptions,
    ) -> Result<IntTensorData, Diagnostic> {
        let (shape, values) = self.export_tensor::<i64>(value, options, DType::I64)?;
        Ok(IntTensorData { shape, values })
    }

    fn require_session(&self, identity: &Arc<()>) -> Result<(), Diagnostic> {
        if !Arc::ptr_eq(identity, &self.resident_identity) {
            return Err(Diagnostic::external(
                "NR-RESIDENT-002",
                "runtime",
                "Prepared program or resident value belongs to a different execution session",
            ));
        }
        Ok(())
    }

    fn export_tensor<T: candle_core::WithDType>(
        &self,
        value: &ResidentValue,
        options: ExecutionOptions,
        dtype: DType,
    ) -> Result<(Vec<usize>, Vec<T>), Diagnostic> {
        self.require_session(&value.session)?;
        let source = Source::new("<resident-export>", "");
        let program = Program {
            imports: vec![],
            type_aliases: vec![],
            functions: vec![],
        };
        let mut runtime = Interpreter::with_device(&source, &program, options.limits, &self.device)
            .with_matmul_executor(self.matmul.clone())
            .with_bf16_support(self.bf16_support.clone())
            .with_tensor_limit(options.max_tensor_elements);
        let span = Span::default();
        runtime.tick(span)?;
        let Value::Tensor(tensor) = &value.value else {
            return Err(runtime.type_error(span, "Tensor", &value.value));
        };
        runtime.resident(tensor, span)?;
        if tensor.dtype() != dtype {
            return Err(runtime.error(
                span,
                "NR-RUNTIME-004",
                format!("Tensor export requires {dtype:?}"),
            ));
        }
        runtime.boundary_allocation(tensor.dims(), dtype, span)?;
        let tensor = if !self.device.is_cpu() {
            // force_contiguous bounds the backing allocation, even for contiguous
            // narrow views. Candle to_vec1 otherwise copies the entire storage.
            runtime.boundary_allocation(tensor.dims(), dtype, span)?;
            runtime.boundary_allocation(tensor.dims(), dtype, span)?;
            runtime.backend(span, tensor.force_contiguous())?
        } else {
            if !tensor.is_contiguous() {
                runtime.boundary_allocation(tensor.dims(), dtype, span)?;
            }
            tensor.clone()
        };
        let values = runtime.backend(span, tensor.flatten_all().and_then(|t| t.to_vec1::<T>()))?;
        self.synchronize()?;
        Ok((tensor.dims().to_vec(), values))
    }
}

#[derive(Default)]
struct BoundaryBudget {
    nodes: usize,
    string_bytes: usize,
}

impl Interpreter<'_, '_> {
    fn boundary_node(
        &mut self,
        depth: usize,
        budget: &mut BoundaryBudget,
        span: Span,
    ) -> Result<(), Diagnostic> {
        self.tick(span)?;
        budget.nodes += 1;
        if depth > MAX_VALUE_DEPTH || budget.nodes > MAX_BOUNDARY_NODES {
            return Err(self.error(
                span,
                "NR-RESIDENT-003",
                "Resident value exceeds depth or node limit",
            ));
        }
        Ok(())
    }

    fn boundary_string(
        &self,
        text: &str,
        budget: &mut BoundaryBudget,
        span: Span,
    ) -> Result<(), Diagnostic> {
        budget.string_bytes = budget
            .string_bytes
            .checked_add(text.len())
            .filter(|&n| n <= MAX_OUTPUT_BYTES)
            .ok_or_else(|| {
                self.error(
                    span,
                    "NR-RESIDENT-003",
                    "Resident strings exceed the boundary byte limit",
                )
            })?;
        Ok(())
    }

    fn resident_input(
        &mut self,
        input: &ResidentInput<'_>,
        session: &Arc<()>,
        depth: usize,
        budget: &mut BoundaryBudget,
        span: Span,
    ) -> Result<Value, Diagnostic> {
        // Handles were finite-validated when produced and cannot be mutated. Only
        // device, structural and per-call resource validation must be repeated.
        if let ResidentInput::Value(value) = input {
            if !Arc::ptr_eq(session, &value.session) {
                return Err(self.error(
                    span,
                    "NR-RESIDENT-002",
                    "Resident argument belongs to a different execution session",
                ));
            }
            self.validate_resident(&value.value, depth, budget, false, span)?;
            return Ok(value.value.clone());
        }
        self.boundary_node(depth, budget, span)?;
        Ok(match input {
            ResidentInput::Value(_) => unreachable!(),
            ResidentInput::Int(x) => Value::Int(*x),
            ResidentInput::Bool(x) => Value::Bool(*x),
            ResidentInput::Unit => Value::Unit,
            ResidentInput::Float(x) if x.is_finite() => Value::Float(*x),
            ResidentInput::Float(_) => {
                return Err(self.error(
                    span,
                    "NR-RUNTIME-016",
                    "Resident scalar input must be finite",
                ));
            }
            ResidentInput::Str(text) => {
                self.boundary_string(text, budget, span)?;
                Value::Str(Arc::from(*text))
            }
            ResidentInput::Tuple(items) => {
                if items.len() > MAX_BOUNDARY_NODES.saturating_sub(budget.nodes) {
                    return Err(self.error(
                        span,
                        "NR-RESIDENT-003",
                        "Resident tuple exceeds the boundary node limit",
                    ));
                }
                Value::Tuple(
                    items
                        .iter()
                        .map(|x| self.resident_input(x, session, depth + 1, budget, span))
                        .collect::<Result<Vec<_>, _>>()?
                        .into(),
                )
            }
            ResidentInput::F32Tensor(data) => {
                self.input_shape(&data.shape, data.values.len(), DType::F32, span)?;
                self.finite_boundary(&data.values, "input", span)?;
                Value::Tensor(self.backend(
                    span,
                    Tensor::from_vec(data.values.clone(), data.shape.clone(), &self.device),
                )?)
            }
            ResidentInput::I64Tensor(data) => {
                self.input_shape(&data.shape, data.values.len(), DType::I64, span)?;
                Value::Tensor(self.backend(
                    span,
                    Tensor::from_vec(data.values.clone(), data.shape.clone(), &self.device),
                )?)
            }
        })
    }

    fn boundary_allocation(
        &mut self,
        shape: &[usize],
        dtype: DType,
        span: Span,
    ) -> Result<usize, Diagnostic> {
        if dtype == DType::I64 {
            self.integer_allocation(shape, span)
        } else {
            self.allocation(shape, span)
        }
    }

    fn input_shape(
        &mut self,
        shape: &[usize],
        length: usize,
        dtype: DType,
        span: Span,
    ) -> Result<(), Diagnostic> {
        let count = self.boundary_allocation(shape, dtype, span)?;
        if count != length {
            return Err(self.error(
                span,
                "NR-SHAPE-113",
                "Tensor input values must match its shape",
            ));
        }
        if !self.device.is_cpu() {
            self.boundary_allocation(shape, dtype, span)?;
        }
        Ok(())
    }

    fn validate_resident(
        &mut self,
        value: &Value,
        depth: usize,
        budget: &mut BoundaryBudget,
        finite: bool,
        span: Span,
    ) -> Result<(), Diagnostic> {
        self.boundary_node(depth, budget, span)?;
        match value {
            Value::Unit | Value::Bool(_) | Value::Int(_) => {}
            Value::Float(x) if x.is_finite() => {}
            Value::Float(_) => {
                return Err(self.error(
                    span,
                    "NR-RUNTIME-016",
                    "Resident scalar output must be finite",
                ));
            }
            Value::Str(text) => self.boundary_string(text, budget, span)?,
            Value::Tensor(t) => {
                self.resident(t, span)?;
                let count = self.boundary_allocation(t.dims(), t.dtype(), span)?;
                if !matches!(t.dtype(), DType::F32 | DType::I64) {
                    return Err(self.error(
                        span,
                        "NR-RUNTIME-004",
                        "Resident tensors require f32 or i64",
                    ));
                }
                if finite && t.dtype() == DType::F32 && count != 0 {
                    // abs, comparison, U32 mask and reduction. Only its scalar is
                    // read on the host, never parameter/cache tensor contents.
                    if count > u32::MAX as usize {
                        return Err(self.error(
                            span,
                            "NR-RESIDENT-003",
                            "Resident finite validation exceeds the U32 reduction limit",
                        ));
                    }
                    for _ in 0..3 {
                        self.allocation(t.dims(), span)?;
                    }
                    self.allocation(&[], span)?;
                    if !self.backend(span, tensor::all_finite(&[t]))? {
                        return Err(self.error(
                            span,
                            "NR-RUNTIME-016",
                            "Resident tensor output must be finite",
                        ));
                    }
                }
            }
            Value::Tuple(items) => {
                if items.len() > MAX_BOUNDARY_NODES.saturating_sub(budget.nodes) {
                    return Err(self.error(
                        span,
                        "NR-RESIDENT-003",
                        "Resident tuple exceeds the boundary node limit",
                    ));
                }
                for item in items.iter() {
                    self.validate_resident(item, depth + 1, budget, finite, span)?;
                }
            }
            _ => {
                return Err(self.error(
                    span,
                    "NR-RUNTIME-004",
                    "Resident state supports only tensors, tuples and primitive scalars",
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DeviceRequest;

    #[test]
    fn returned_nested_tensors_detach_tape_and_identity_shares_storage() {
        let session = ExecutionSession::new(DeviceRequest::Cpu).unwrap();
        let source = Source::new(
            "detach.nr",
            "fn identity(x: (Tensor[f32, 2],)) -> (Tensor[f32, 2],):\n    return x\n",
        );
        let program = session
            .prepare(&source, &neura_core::parse(&source).unwrap())
            .unwrap();
        let variable = candle_core::Var::from_slice(&[1f32, 2.], 2, &session.device).unwrap();
        let tracked = variable.as_tensor().sqr().unwrap();
        assert!(tracked.track_op());
        let input = ResidentValue {
            value: Value::Tuple(vec![Value::Tensor(tracked.clone())].into()),
            session: session.resident_identity.clone(),
        };
        let output = session
            .call_prepared(
                &program,
                "identity",
                &[ResidentInput::Value(&input)],
                ExecutionOptions::default(),
                None,
            )
            .unwrap();
        let Value::Tensor(detached) = &output.get(0).unwrap().value else {
            panic!()
        };
        assert!(!detached.track_op());
        assert!(!detached.is_variable());
        let input_storage = tracked.storage_and_layout().0;
        let output_storage = detached.storage_and_layout().0;
        assert!(
            std::ptr::eq(&*input_storage, &*output_storage),
            "detach must share immutable storage"
        );
        assert!(tracked.track_op(), "input tape must remain unchanged");
    }
}
