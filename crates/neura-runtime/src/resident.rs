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
    portable: Option<crate::portable::Value>,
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
        self.portable
            .as_ref()
            .map_or_else(|| self.value.kind(), |v| v.kind())
    }
    pub fn as_i64(&self) -> Option<i64> {
        if let Some(value) = &self.portable {
            return if let crate::portable::Value::Int(x) = value {
                Some(*x)
            } else {
                None
            };
        }
        if let Value::Int(x) = self.value {
            Some(x)
        } else {
            None
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        if let Some(value) = &self.portable {
            return if let crate::portable::Value::Float(x) = value {
                Some(*x)
            } else {
                None
            };
        }
        if let Value::Float(x) = self.value {
            Some(x)
        } else {
            None
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        if let Some(value) = &self.portable {
            return if let crate::portable::Value::Bool(x) = value {
                Some(*x)
            } else {
                None
            };
        }
        if let Value::Bool(x) = self.value {
            Some(x)
        } else {
            None
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Some(value) = &self.portable {
            return if let crate::portable::Value::Str(x) = value {
                Some(x)
            } else {
                None
            };
        }
        if let Value::Str(x) = &self.value {
            Some(x)
        } else {
            None
        }
    }
    pub fn len(&self) -> Option<usize> {
        if let Some(value) = &self.portable {
            return value.len();
        }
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
        if let Some(value) = &self.portable {
            return Some(Self {
                value: Value::Unit,
                portable: Some(value.get(index)?),
                session: self.session.clone(),
            });
        }
        let Value::Tuple(items) = &self.value else {
            return None;
        };
        Some(Self {
            value: items.get(index)?.clone(),
            portable: None,
            session: self.session.clone(),
        })
    }
    pub fn tensor_shape(&self) -> Option<&[usize]> {
        if let Some(value) = &self.portable {
            return value.shape();
        }
        if let Value::Tensor(t) = &self.value {
            Some(t.dims())
        } else {
            None
        }
    }
    pub fn tensor_dtype(&self) -> Option<&'static str> {
        if let Some(value) = &self.portable {
            return value.dtype();
        }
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
        if self.portable.is_some() {
            crate::portable::vm::validate_program(source, program)?;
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
        if self.portable.is_some() {
            return self.call_portable(prepared, name, args, options, observer);
        }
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
            portable: None,
            session: self.resident_identity.clone(),
        })
    }

    /// Explicit bounded device-to-host copy. Metadata inspection needs no export.
    pub fn export_f32(
        &self,
        value: &ResidentValue,
        options: ExecutionOptions,
    ) -> Result<TensorData, Diagnostic> {
        if let Some(portable) = &value.portable {
            let tensor = self.portable_export(value, portable, options)?;
            if tensor.dtype() != crate::portable::kernel::DType::F32 {
                return Err(portable_error("Tensor export requires f32"));
            }
            return match tensor.read().map_err(portable_error)? {
                crate::portable::kernel::HostData::F32(values) => Ok(TensorData {
                    shape: tensor.shape().to_vec(),
                    values,
                }),
                _ => Err(portable_error("Tensor export requires f32")),
            };
        }
        let (shape, values) = self.export_tensor::<f32>(value, options, DType::F32)?;
        Ok(TensorData { shape, values })
    }

    pub fn export_i64(
        &self,
        value: &ResidentValue,
        options: ExecutionOptions,
    ) -> Result<IntTensorData, Diagnostic> {
        if let Some(portable) = &value.portable {
            let tensor = self.portable_export(value, portable, options)?;
            if tensor.dtype() != crate::portable::kernel::DType::I64 {
                return Err(portable_error("Tensor export requires i64"));
            }
            return match tensor.read().map_err(portable_error)? {
                crate::portable::kernel::HostData::I64(values) => Ok(IntTensorData {
                    shape: tensor.shape().to_vec(),
                    values,
                }),
                _ => Err(portable_error("Tensor export requires i64")),
            };
        }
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

fn portable_error(message: impl Into<String>) -> Diagnostic {
    Diagnostic::external("NR-PORTABLE-001", "runtime", message)
}
impl ExecutionSession {
    fn portable_export(
        &self,
        handle: &ResidentValue,
        value: &crate::portable::Value,
        options: ExecutionOptions,
    ) -> Result<crate::portable::graph::Tensor, Diagnostic> {
        self.require_session(&handle.session)?;
        let tensor = value.tensor().map_err(portable_error)?;
        if options.limits.max_steps == 0
            || tensor.elements() > options.max_tensor_elements
            || tensor.elements() as u64 > options.limits.max_total_elements
        {
            return Err(portable_error("Tensor export exceeds execution budget"));
        }
        self.synchronize()?;
        tensor
            .rebind(&self.portable_context(options))
            .map_err(portable_error)
    }
    fn call_portable(
        &self,
        prepared: &PreparedProgram,
        name: &str,
        args: &[ResidentInput<'_>],
        options: ExecutionOptions,
        observer: Option<&mut RuntimeObserver<'_>>,
    ) -> Result<ResidentValue, Diagnostic> {
        let mut preflight = PortableInputBudget::default();
        for input in args {
            preflight.input(self, input, 0, options)?;
        }
        let context = self.portable_context(options);
        let mut runtime = crate::portable::vm::Vm::new(
            &prepared.source,
            &prepared.program,
            context.clone(),
            options,
            observer,
        );
        runtime.charge_boundary_nodes(preflight.nodes)?;
        let mut nodes = 0usize;
        let mut bytes = 0usize;
        let values = args
            .iter()
            .map(|v| self.portable_input(v, &context, 0, &mut nodes, &mut bytes, options))
            .collect::<Result<Vec<_>, _>>()?;
        for value in &values {
            runtime.validate_boundary(value, false, Span::default())?;
        }
        let value = runtime.call(name, values, Span::default())?;
        runtime.validate_boundary(&value, true, Span::default())?;
        let value = value.detach();
        self.synchronize()?;
        Ok(ResidentValue {
            value: Value::Unit,
            portable: Some(value),
            session: self.resident_identity.clone(),
        })
    }
    fn portable_input(
        &self,
        input: &ResidentInput<'_>,
        context: &crate::portable::graph::Context,
        depth: usize,
        nodes: &mut usize,
        bytes: &mut usize,
        options: ExecutionOptions,
    ) -> Result<crate::portable::Value, Diagnostic> {
        use crate::portable::Value as P;
        *nodes = nodes.saturating_add(1);
        if depth > MAX_VALUE_DEPTH
            || *nodes > MAX_BOUNDARY_NODES
            || *nodes as u64 > options.limits.max_steps
        {
            return Err(portable_error(
                "Resident input depth/node/step budget exceeded",
            ));
        }
        Ok(match input {
            ResidentInput::Value(value) => {
                self.require_session(&value.session)?;
                let value = value.portable.as_ref().ok_or_else(|| {
                    portable_error("Resident input has another execution contract")
                })?;
                value.rebind(context).map_err(portable_error)?
            }
            ResidentInput::Unit => P::Unit,
            ResidentInput::Int(x) => P::Int(*x),
            ResidentInput::Bool(x) => P::Bool(*x),
            ResidentInput::Float(x) if x.is_finite() => P::Float(*x),
            ResidentInput::Float(_) => {
                return Err(portable_error("Resident input scalar must be finite"));
            }
            ResidentInput::Str(s) => {
                *bytes = bytes.saturating_add(s.len());
                if *bytes > MAX_OUTPUT_BYTES {
                    return Err(portable_error("Resident input string budget exceeded"));
                }
                P::Str((*s).into())
            }
            ResidentInput::Tuple(xs) => P::Tuple(
                xs.iter()
                    .map(|v| self.portable_input(v, context, depth + 1, nodes, bytes, options))
                    .collect::<Result<Vec<_>, _>>()?
                    .into(),
            ),
            ResidentInput::F32Tensor(data) => {
                if data.values.iter().any(|v| !v.is_finite()) {
                    return Err(portable_error("Resident input tensor must be finite"));
                }
                P::Tensor(
                    context
                        .from_f32(data.shape.clone(), data.values.clone())
                        .map_err(portable_error)?,
                )
            }
            ResidentInput::I64Tensor(data) => P::Tensor(
                context
                    .from_i64(data.shape.clone(), data.values.clone())
                    .map_err(portable_error)?,
            ),
        })
    }
}

impl ExecutionSession {
    /// Stream a portable checkpoint directly to the selected backend, then pass
    /// it through a prepared one-argument validator. The validator's Neura type
    /// checks the entire state before its body runs; identity/cursor checks belong
    /// in that body. No second initialized prototype model is allocated.
    pub fn load_checkpoint_prepared(
        &self,
        prepared: &PreparedProgram,
        validator: &str,
        path: &str,
        options: ExecutionOptions,
    ) -> Result<ResidentValue, Diagnostic> {
        self.require_session(&prepared.session)?;
        if options.limits.max_steps == 0 {
            return Err(portable_error(
                "Checkpoint loading requires a positive step budget",
            ));
        }
        if self.portable.is_none() {
            return Err(portable_error(
                "Direct resident checkpoint loading requires a portable session",
            ));
        }
        if prepared
            .program
            .functions
            .iter()
            .find(|f| f.name == validator)
            .is_none_or(|f| f.params.len() != 1)
        {
            return Err(portable_error(
                "Checkpoint validator must be a prepared function with one parameter",
            ));
        }
        let context = self.portable_context(options);
        let value =
            crate::portable::checkpoint::load_untyped(path, &context).map_err(portable_error)?;
        let mut preflight = PortableInputBudget::default();
        preflight.value(&value, 0, options)?;
        let mut runtime = crate::portable::vm::Vm::new(
            &prepared.source,
            &prepared.program,
            context,
            options,
            None,
        );
        runtime.charge_boundary_nodes(preflight.nodes)?;
        let value = runtime.call(validator, vec![value], Span::default())?;
        runtime.validate_boundary(&value, true, Span::default())?;
        self.synchronize()?;
        Ok(ResidentValue {
            value: Value::Unit,
            portable: Some(value.detach()),
            session: self.resident_identity.clone(),
        })
    }
}

#[derive(Default)]
struct PortableInputBudget {
    nodes: usize,
    strings: usize,
    elements: u64,
}
impl PortableInputBudget {
    fn node(&mut self, depth: usize, options: ExecutionOptions) -> Result<(), Diagnostic> {
        self.nodes = self.nodes.saturating_add(1);
        if depth > MAX_VALUE_DEPTH
            || self.nodes > MAX_BOUNDARY_NODES
            || self.nodes as u64 > options.limits.max_steps
        {
            return Err(portable_error(
                "Combined resident inputs exceed depth/node/step budget",
            ));
        }
        Ok(())
    }
    fn string(&mut self, text: &str) -> Result<(), Diagnostic> {
        self.strings = self.strings.saturating_add(text.len());
        if self.strings > MAX_OUTPUT_BYTES {
            return Err(portable_error(
                "Combined resident inputs exceed string budget",
            ));
        }
        Ok(())
    }
    fn tensor(
        &mut self,
        shape: &[usize],
        count: usize,
        options: ExecutionOptions,
    ) -> Result<(), Diagnostic> {
        let actual = crate::portable::kernel::elements(shape).map_err(portable_error)?;
        if actual != count || actual > options.max_tensor_elements {
            return Err(portable_error(
                "Resident input tensor shape/count exceeds limit",
            ));
        }
        self.elements = self
            .elements
            .checked_add(actual as u64)
            .ok_or_else(|| portable_error("Resident input element count overflow"))?;
        if self.elements > options.limits.max_total_elements {
            return Err(portable_error(
                "Combined resident inputs exceed element budget",
            ));
        }
        Ok(())
    }
    fn value(
        &mut self,
        value: &crate::portable::Value,
        depth: usize,
        options: ExecutionOptions,
    ) -> Result<(), Diagnostic> {
        use crate::portable::Value as P;
        self.node(depth, options)?;
        match value {
            P::Tensor(t) => self.tensor(t.shape(), t.elements(), options)?,
            P::Str(s) => self.string(s)?,
            P::Tuple(xs) | P::List(xs) => {
                for x in xs.iter() {
                    self.value(x, depth + 1, options)?;
                }
            }
            P::Float(v) if !v.is_finite() => {
                return Err(portable_error("Resident scalar must be finite"));
            }
            P::Range(_) => return Err(portable_error("Resident range is unsupported")),
            _ => {}
        }
        Ok(())
    }
    fn input(
        &mut self,
        session: &ExecutionSession,
        value: &ResidentInput<'_>,
        depth: usize,
        options: ExecutionOptions,
    ) -> Result<(), Diagnostic> {
        if let ResidentInput::Value(handle) = value {
            session.require_session(&handle.session)?;
            let value = handle
                .portable
                .as_ref()
                .ok_or_else(|| portable_error("Resident value uses another contract"))?;
            return self.value(value, depth, options);
        }
        self.node(depth, options)?;
        match value {
            ResidentInput::F32Tensor(t) => {
                self.tensor(&t.shape, t.values.len(), options)?;
                if t.values.iter().any(|v| !v.is_finite()) {
                    return Err(portable_error("Resident tensor input must be finite"));
                }
            }
            ResidentInput::I64Tensor(t) => self.tensor(&t.shape, t.values.len(), options)?,
            ResidentInput::Str(s) => self.string(s)?,
            ResidentInput::Tuple(xs) => {
                for x in xs {
                    self.input(session, x, depth + 1, options)?;
                }
            }
            ResidentInput::Float(v) if !v.is_finite() => {
                return Err(portable_error("Resident scalar input must be finite"));
            }
            _ => {}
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
            portable: None,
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
