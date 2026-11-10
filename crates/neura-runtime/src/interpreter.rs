use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use candle_core::{DType, Device, Tensor, TensorId, Var};
use neura_core::{Diagnostic, Source, Span, ast::*};
use neura_data::{DataConfig, DataError, DataReader, SourceFormat};
use serde_json::json;

mod training_ops;

mod checkpoint_ops;
mod ml_ops;
mod text_ops;

use crate::{
    RuntimeEvent, RuntimeLimits, RuntimeObserver, params,
    tensor::{self, Relu},
};

// The debug interpreter has relatively large native frames on Windows. Keep these
// bounds conservative on the default main/test thread stacks as well as release builds.
const MAX_CALL_DEPTH: usize = 16;
const MAX_OUTPUT_BYTES: usize = 1_048_576;
const MAX_AGGREGATE_NODES: usize = 4096;
const MAX_AGGREGATE_DEPTH: usize = 64;
const MAX_AGGREGATE_STRING_BYTES: usize = 8 * 1024 * 1024;

fn display_name(name: &str) -> &str {
    name.rsplit("::").next().unwrap_or(name)
}

#[derive(Clone, Debug)]
enum Value {
    Unit,
    Bool(bool),
    Int(i64),
    Float(f32),
    Str(String),
    Tensor(Tensor),
    Tuple(Vec<Value>),
    List(Vec<Value>),
    Range(i64),
    Dataset(Arc<DatasetValue>),
}

#[derive(Clone, Debug)]
struct DatasetValue {
    config: DataConfig,
    origin: Span,
}

impl Value {
    fn kind(&self) -> &'static str {
        match self {
            Self::Unit => "unit",
            Self::Bool(_) => "bool",
            Self::Int(_) => "i64",
            Self::Float(_) => "f32",
            Self::Str(_) => "str",
            Self::Tensor(_) => "Tensor",
            Self::Tuple(_) => "tuple",
            Self::List(_) => "list",
            Self::Range(_) => "range",
            Self::Dataset(_) => "Dataset",
        }
    }

    fn detach(&self) -> Self {
        match self {
            Self::Tensor(tensor) => Self::Tensor(tensor.detach()),
            Self::Tuple(items) => Self::Tuple(items.iter().map(Self::detach).collect()),
            Self::List(items) => Self::List(items.iter().map(Self::detach).collect()),
            other => other.clone(),
        }
    }
}

#[derive(Clone)]
struct Binding {
    value: Value,
    mutable: bool,
    ty: Option<TypeAst>,
}

struct Environment {
    scopes: Vec<HashMap<String, Binding>>,
    symbols: HashMap<String, usize>,
}

impl Environment {
    fn new() -> Self {
        Self {
            scopes: vec![HashMap::new()],
            symbols: HashMap::new(),
        }
    }
    fn get(&self, name: &str) -> Option<&Binding> {
        self.scopes.iter().rev().find_map(|scope| scope.get(name))
    }
}

pub(crate) struct Interpreter<'a, 'o> {
    source: &'a Source,
    functions: HashMap<String, &'a Function>,
    remaining_steps: u64,
    limits: RuntimeLimits,
    device: Device,
    total_elements: u64,
    matmul_work: u64,
    call_depth: usize,
    expression_depth: usize,
    in_grad: bool,
    stdout: String,
    observer: Option<&'o mut RuntimeObserver<'o>>,
}

impl<'a, 'o> Interpreter<'a, 'o> {
    pub(crate) fn new(source: &'a Source, program: &'a Program, limits: RuntimeLimits) -> Self {
        Self {
            source,
            functions: program
                .functions
                .iter()
                .map(|function| (function.name.clone(), function))
                .collect(),
            remaining_steps: limits.max_steps,
            limits,
            device: Device::Cpu,
            total_elements: 0,
            matmul_work: 0,
            call_depth: 0,
            expression_depth: 0,
            in_grad: false,
            stdout: String::new(),
            observer: None,
        }
    }

    pub(crate) fn with_observer(mut self, observer: &'o mut RuntimeObserver<'o>) -> Self {
        self.observer = Some(observer);
        self
    }

    pub(crate) fn with_device(mut self, device: Device) -> Self {
        self.device = device;
        self
    }

    pub(crate) fn run(mut self) -> Result<String, Diagnostic> {
        let Some(main) = self.functions.get("main").copied() else {
            return Err(self.error(
                Span::default(),
                "NR-RUNTIME-001",
                "Expected fn main() -> unit",
            ));
        };
        if !main.params.is_empty()
            || !main.shape_params.is_empty()
            || !matches!(&main.return_type.kind, TypeKind::Named(name) if name == "unit")
        {
            return Err(self.error(
                main.span,
                "NR-RUNTIME-001",
                "Entry point must be fn main() -> unit without arguments or shape parameters",
            ));
        }
        self.call_function("main", Vec::new(), main.span)?;
        Ok(self.stdout)
    }

    fn error(&self, span: Span, code: &str, message: impl Into<String>) -> Diagnostic {
        Diagnostic::error(self.source, span, code, "runtime", message)
    }

    fn backend<T>(&self, span: Span, result: candle_core::Result<T>) -> Result<T, Diagnostic> {
        result.map_err(|error| {
            self.error(
                span,
                "NR-RUNTIME-002",
                format!("{:?} operation failed: {error}", self.device.location()),
            )
        })
    }

    fn data_error(&self, span: Span, error: DataError) -> Diagnostic {
        let mut diagnostic = self.error(span, &error.code, error.message.clone());
        diagnostic.actual = Some(
            serde_json::to_value(error).unwrap_or_else(|_| json!({"operation":"dataset_read"})),
        );
        diagnostic
    }

    fn parameter_error(&self, span: Span, error: params::FileError) -> Diagnostic {
        let mut diagnostic = self.error(span, error.code, error.message);
        diagnostic.actual = Some(error.actual);
        diagnostic
    }

    fn resolve_path(&self, text: &str, span: Span) -> PathBuf {
        let requested = Path::new(text);
        if requested.is_absolute() {
            return requested.to_owned();
        }
        let source_file = self.source.source_span(span).path;
        Path::new(&source_file)
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(requested)
    }

    fn parameter_entries(
        &self,
        value: &Value,
        span: Span,
    ) -> Result<Vec<(String, Tensor)>, Diagnostic> {
        self.parameter_tree_entries(value, span)
    }

    fn tick(&mut self, span: Span) -> Result<(), Diagnostic> {
        self.charge_steps(1, span)
    }

    fn charge_steps(&mut self, count: u64, span: Span) -> Result<(), Diagnostic> {
        self.remaining_steps = self.remaining_steps.checked_sub(count).ok_or_else(|| {
            self.error(
                span,
                "NR-RUNTIME-003",
                format!(
                    "Execution step budget exhausted: used {}, requested {count}, limit {}; raise --max-steps",
                    self.limits.max_steps - self.remaining_steps,
                    self.limits.max_steps,
                ),
            )
        })?;
        Ok(())
    }

    fn allocation(&mut self, dims: &[usize], span: Span) -> Result<usize, Diagnostic> {
        // Validate the stride products too, including shapes with zero total numel.
        let mut product = 1usize;
        for &dim in dims.iter().rev() {
            product = product.checked_mul(dim).ok_or_else(|| {
                self.error(
                    span,
                    "NR-RUNTIME-005",
                    "Tensor dimension product overflows usize",
                )
            })?;
        }
        product
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| {
                self.error(span, "NR-RUNTIME-005", "Tensor byte size overflows usize")
            })?;
        if dims.len() > 16
            || product > self.limits.max_tensor_elements
            || dims
                .iter()
                .any(|&dim| dim > self.limits.max_tensor_elements)
        {
            return Err(self.error(
                span,
                "NR-RUNTIME-003",
                format!(
                    "Tensor allocation requests {product} elements with shape {dims:?}; limit {} elements per tensor and axis (--max-tensor-elements), rank at most 16",
                    self.limits.max_tensor_elements,
                ),
            ));
        }
        // Reserve extra room/work for backend backward intermediates. This is cumulative,
        // deliberately conservative accounting; it does not claim to measure live memory.
        let charge = (product as u64).saturating_mul(if self.in_grad { 8 } else { 1 });
        self.total_elements = self
            .total_elements
            .checked_add(charge)
            .filter(|total| *total <= self.limits.max_total_tensor_elements)
            .ok_or_else(|| {
                self.error(
                    span,
                    "NR-RUNTIME-003",
                    format!(
                        "Cumulative tensor allocation budget exhausted: used {}, requested {charge}, limit {}; raise --max-total-tensor-elements (this is cumulative work, not live memory)",
                        self.total_elements, self.limits.max_total_tensor_elements,
                    ),
                )
            })?;
        Ok(product)
    }

    fn type_error(&self, span: Span, expected: &str, actual: &Value) -> Diagnostic {
        self.error(
            span,
            "NR-RUNTIME-004",
            format!("Expected {expected}, got {}", actual.kind()),
        )
    }

    fn call_function(
        &mut self,
        name: &str,
        args: Vec<Value>,
        span: Span,
    ) -> Result<Value, Diagnostic> {
        self.tick(span)?;
        if self.call_depth >= MAX_CALL_DEPTH {
            return Err(self.error(span, "NR-RUNTIME-003", "Function call depth limit exceeded"));
        }
        let function = self.functions.get(name).copied().ok_or_else(|| {
            self.error(
                span,
                "NR-RUNTIME-006",
                format!("Unknown function {}", display_name(name)),
            )
        })?;
        if function.params.len() != args.len() {
            return Err(self.error(
                span,
                "NR-RUNTIME-007",
                format!(
                    "{} expects {} arguments, got {}",
                    display_name(name),
                    function.params.len(),
                    args.len()
                ),
            ));
        }
        let mut env = Environment::new();
        for (param, value) in function.params.iter().zip(args) {
            self.match_type(&param.ty, &value, &mut env.symbols, true, span)?;
            env.scopes[0].insert(
                param.name.clone(),
                Binding {
                    value,
                    mutable: false,
                    ty: Some(param.ty.clone()),
                },
            );
        }
        self.call_depth += 1;
        let result = self.block(&function.body, &mut env, false);
        self.call_depth -= 1;
        let value = result?.unwrap_or(Value::Unit);
        self.match_type(
            &function.return_type,
            &value,
            &mut env.symbols,
            false,
            function.return_type.span,
        )?;
        Ok(value)
    }

    fn match_type(
        &self,
        ty: &TypeAst,
        value: &Value,
        symbols: &mut HashMap<String, usize>,
        bind: bool,
        span: Span,
    ) -> Result<(), Diagnostic> {
        match (&ty.kind, value) {
            (TypeKind::Named(name), value)
                if matches!(
                    name.as_str(),
                    "unit" | "bool" | "i64" | "f32" | "str" | "Dataset"
                ) && name == value.kind() =>
            {
                Ok(())
            }
            (TypeKind::Tuple(types), Value::Tuple(values)) if types.len() == values.len() => {
                for (ty, value) in types.iter().zip(values) {
                    self.match_type(ty, value, symbols, bind, span)?;
                }
                Ok(())
            }
            (TypeKind::Tensor { dtype, dims }, Value::Tensor(tensor)) => {
                if !matches!(
                    (dtype.as_str(), tensor.dtype()),
                    ("f32", DType::F32) | ("i64", DType::I64)
                ) || tensor.dims().len() != dims.len()
                {
                    return Err(self.error(span, "NR-SHAPE-101", "Tensor dtype or rank violates its declared contract")
                        .with_values(json!({"dtype": dtype, "rank": dims.len()}), json!({"dtype": format!("{:?}", tensor.dtype()), "shape": tensor.dims()})));
                }
                for (axis, (expected, &actual)) in dims.iter().zip(tensor.dims()).enumerate() {
                    let required = match expected {
                        DimAst::Known(size) => Some(*size),
                        DimAst::Dynamic => None,
                        DimAst::Symbol(name) => match symbols.get(name) {
                            Some(size) => Some(*size),
                            None if bind => {
                                symbols.insert(name.clone(), actual);
                                None
                            }
                            None => {
                                return Err(self.error(
                                    span,
                                    "NR-SHAPE-102",
                                    format!("Shape parameter {name} has no runtime binding"),
                                ));
                            }
                        },
                    };
                    if let Some(required) = required
                        && required != actual
                    {
                        return Err(self.error(span, "NR-SHAPE-101", format!("Tensor axis {axis} violates its declared size: expected {required}, got {actual}"))
                            .with_values(json!({"axis": axis, "size": required}), json!({"axis": axis, "size": actual})));
                    }
                }
                Ok(())
            }
            _ => Err(self.error(
                span,
                "NR-RUNTIME-004",
                format!("Value of type {} violates its declared type", value.kind()),
            )),
        }
    }

    fn block(
        &mut self,
        body: &[Stmt],
        env: &mut Environment,
        scoped: bool,
    ) -> Result<Option<Value>, Diagnostic> {
        if scoped {
            env.scopes.push(HashMap::new());
        }
        let result = (|| {
            for stmt in body {
                if let Some(value) = self.statement(stmt, env)? {
                    return Ok(Some(value));
                }
            }
            Ok(None)
        })();
        if scoped {
            env.scopes.pop();
        }
        result
    }

    fn bind_pattern(
        &self,
        pattern: &Pattern,
        value: Value,
        mutable: bool,
        ty: Option<&TypeAst>,
        env: &mut Environment,
        span: Span,
    ) -> Result<(), Diagnostic> {
        match (pattern, value) {
            (Pattern::Name(name), value) => {
                let scope = env.scopes.last_mut().expect("function scope");
                if scope.contains_key(name) {
                    return Err(self.error(
                        span,
                        "NR-RUNTIME-006",
                        format!("{name} is already defined in this scope"),
                    ));
                }
                scope.insert(
                    name.clone(),
                    Binding {
                        value,
                        mutable,
                        ty: ty.cloned(),
                    },
                );
                Ok(())
            }
            (Pattern::Tuple(patterns), Value::Tuple(values)) if patterns.len() == values.len() => {
                let types = ty.and_then(|ty| {
                    if let TypeKind::Tuple(items) = &ty.kind {
                        Some(items.as_slice())
                    } else {
                        None
                    }
                });
                for (index, (pattern, value)) in patterns.iter().zip(values).enumerate() {
                    self.bind_pattern(
                        pattern,
                        value,
                        mutable,
                        types.map(|types| &types[index]),
                        env,
                        span,
                    )?;
                }
                Ok(())
            }
            _ => Err(self.error(
                span,
                "NR-RUNTIME-008",
                "Tuple destructuring shape does not match the value",
            )),
        }
    }

    fn statement(
        &mut self,
        stmt: &Stmt,
        env: &mut Environment,
    ) -> Result<Option<Value>, Diagnostic> {
        self.tick(stmt.span)?;
        match &stmt.kind {
            StmtKind::Let {
                pattern,
                ty,
                value,
                mutable,
            } => {
                let value = self.expression(value, env)?;
                if let Some(ty) = ty {
                    self.match_type(ty, &value, &mut env.symbols, true, stmt.span)?;
                }
                self.bind_pattern(pattern, value, *mutable, ty.as_ref(), env, stmt.span)?;
            }
            StmtKind::Assign { name, value } => {
                let value = self.expression(value, env)?;
                let old = env.get(name).cloned().ok_or_else(|| {
                    self.error(
                        stmt.span,
                        "NR-RUNTIME-006",
                        format!("Unknown binding {name}"),
                    )
                })?;
                if !old.mutable {
                    return Err(self.error(
                        stmt.span,
                        "NR-RUNTIME-009",
                        format!("Cannot reassign immutable binding {name}"),
                    ));
                }
                if let Some(ty) = &old.ty {
                    self.match_type(ty, &value, &mut env.symbols, false, stmt.span)?;
                } else if !same_type(&old.value, &value) {
                    return Err(self.error(
                        stmt.span,
                        "NR-RUNTIME-004",
                        "Assignment must preserve the inferred type and shape",
                    ));
                }
                let binding = env
                    .scopes
                    .iter_mut()
                    .rev()
                    .find_map(|scope| scope.get_mut(name))
                    .expect("binding checked");
                binding.value = value;
            }
            StmtKind::Expr(expr) => {
                self.expression(expr, env)?;
            }
            StmtKind::Return(value) => {
                return Ok(Some(match value {
                    Some(value) => self.expression(value, env)?,
                    None => Value::Unit,
                }));
            }
            StmtKind::If {
                condition,
                then_body,
                else_body,
            } => {
                let condition = self.expression(condition, env)?;
                let Value::Bool(condition) = condition else {
                    return Err(self.type_error(stmt.span, "bool condition", &condition));
                };
                return self.block(if condition { then_body } else { else_body }, env, true);
            }
            StmtKind::For { name, iter, body } => {
                let iter = self.expression(iter, env)?;
                match iter {
                    Value::Range(end) => {
                        for index in 0..end.max(0) {
                            self.tick(stmt.span)?;
                            if let Some(value) =
                                self.for_iteration(name, Value::Int(index), body, env)?
                            {
                                return Ok(Some(value));
                            }
                        }
                    }
                    Value::Dataset(dataset) => {
                        if self.in_grad {
                            return Err(self.error(
                                stmt.span,
                                "NR-GRAD-109",
                                "Dataset iteration must run outside value_and_grad",
                            ));
                        }
                        let mut reader = dataset
                            .config
                            .open_reader()
                            .map_err(|error| self.data_error(dataset.origin, error))?;
                        loop {
                            self.tick(stmt.span)?;
                            let Some(batch) = reader
                                .next_batch()
                                .map_err(|error| self.data_error(dataset.origin, error))?
                            else {
                                break;
                            };
                            self.charge_steps(
                                (batch.features.len() + batch.targets.len()) as u64,
                                stmt.span,
                            )?;
                            self.allocation(&[batch.rows, batch.feature_count], stmt.span)?;
                            self.allocation(&[batch.rows, batch.target_count], stmt.span)?;
                            let features = self.backend(
                                stmt.span,
                                Tensor::from_vec(
                                    batch.features,
                                    (batch.rows, batch.feature_count),
                                    &self.device,
                                ),
                            )?;
                            let targets = self.backend(
                                stmt.span,
                                Tensor::from_vec(
                                    batch.targets,
                                    (batch.rows, batch.target_count),
                                    &self.device,
                                ),
                            )?;
                            let value =
                                Value::Tuple(vec![Value::Tensor(features), Value::Tensor(targets)]);
                            if let Some(value) = self.for_iteration(name, value, body, env)? {
                                return Ok(Some(value));
                            }
                        }
                    }
                    other => return Err(self.type_error(stmt.span, "range or Dataset", &other)),
                }
            }
        }
        Ok(None)
    }

    fn for_iteration(
        &mut self,
        name: &str,
        value: Value,
        body: &[Stmt],
        env: &mut Environment,
    ) -> Result<Option<Value>, Diagnostic> {
        env.scopes.push(HashMap::from([(
            name.to_owned(),
            Binding {
                value,
                mutable: false,
                ty: None,
            },
        )]));
        let result = self.block(body, env, false);
        env.scopes.pop();
        result
    }

    fn expression(&mut self, expr: &Expr, env: &mut Environment) -> Result<Value, Diagnostic> {
        self.tick(expr.span)?;
        if self.expression_depth >= 32 {
            return Err(self.error(
                expr.span,
                "NR-RUNTIME-003",
                "Expression evaluation depth limit exceeded",
            ));
        }
        self.expression_depth += 1;
        let result = self.expression_inner(expr, env);
        self.expression_depth -= 1;
        result
    }

    fn aggregate(
        &mut self,
        items: &[Expr],
        env: &mut Environment,
        span: Span,
        tuple: bool,
    ) -> Result<Value, Diagnostic> {
        let mut nodes = 1;
        let mut string_bytes = 0usize;
        let mut values = Vec::new();
        for item in items {
            let value = self.expression(item, env)?;
            let mut pending = vec![(&value, 2)];
            while let Some((item, depth)) = pending.pop() {
                nodes += 1;
                if let Value::Str(text) = item {
                    string_bytes = string_bytes.saturating_add(text.len());
                }
                if nodes > MAX_AGGREGATE_NODES
                    || depth > MAX_AGGREGATE_DEPTH
                    || string_bytes > MAX_AGGREGATE_STRING_BYTES
                {
                    return Err(self.error(
                        span,
                        "NR-RUNTIME-003",
                        "Tuple/list exceeds its value size or nesting budget",
                    ));
                }
                if let Value::Tuple(children) | Value::List(children) = item {
                    pending.extend(children.iter().map(|child| (child, depth + 1)));
                }
            }
            values.push(value);
        }
        Ok(if tuple {
            Value::Tuple(values)
        } else {
            Value::List(values)
        })
    }

    fn expression_inner(
        &mut self,
        expr: &Expr,
        env: &mut Environment,
    ) -> Result<Value, Diagnostic> {
        match &expr.kind {
            ExprKind::Int(value) => Ok(Value::Int(*value)),
            ExprKind::Float(value) => Ok(Value::Float(*value)),
            ExprKind::Bool(value) => Ok(Value::Bool(*value)),
            ExprKind::Str(value) => Ok(Value::Str(value.clone())),
            ExprKind::Name(name) => env
                .get(name)
                .map(|binding| binding.value.clone())
                .ok_or_else(|| {
                    self.error(
                        expr.span,
                        "NR-RUNTIME-006",
                        format!("Unknown value {}", display_name(name)),
                    )
                }),
            ExprKind::Tuple(items) => self.aggregate(items, env, expr.span, true),
            ExprKind::List(items) => self.aggregate(items, env, expr.span, false),
            ExprKind::Unary { op, operand } => {
                let value = self.expression(operand, env)?;
                match (op, value) {
                    (UnaryOp::Neg, Value::Int(value)) => {
                        value.checked_neg().map(Value::Int).ok_or_else(|| {
                            self.error(expr.span, "NR-RUNTIME-010", "i64 negation overflow")
                        })
                    }
                    (UnaryOp::Neg, Value::Float(value)) => Ok(Value::Float(-value)),
                    (UnaryOp::Neg, Value::Tensor(value)) => {
                        self.allocation(value.dims(), expr.span)?;
                        Ok(Value::Tensor(self.backend(expr.span, value.neg())?))
                    }
                    (UnaryOp::Not, Value::Bool(value)) => Ok(Value::Bool(!value)),
                    _ => Err(self.error(expr.span, "NR-RUNTIME-004", "Invalid unary operand")),
                }
            }
            ExprKind::Binary { op, left, right } => {
                let left = self.expression(left, env)?;
                if *op == BinaryOp::And && matches!(left, Value::Bool(false)) {
                    return Ok(Value::Bool(false));
                }
                if *op == BinaryOp::Or && matches!(left, Value::Bool(true)) {
                    return Ok(Value::Bool(true));
                }
                let right = self.expression(right, env)?;
                self.binary(*op, left, right, expr.span)
            }
            ExprKind::Call { callee, args } => {
                let ExprKind::Name(name) = &callee.kind else {
                    return Err(self.error(
                        expr.span,
                        "NR-RUNTIME-011",
                        "Only named functions can be called",
                    ));
                };
                if env.get(name).is_some() {
                    return Err(self.error(
                        callee.span,
                        "NR-RUNTIME-011",
                        format!("Local value {name} is not callable"),
                    ));
                }
                if name == "value_and_grad" {
                    return self.value_and_grad(args, env, expr.span);
                }
                let args = args
                    .iter()
                    .map(|arg| self.expression(arg, env))
                    .collect::<Result<Vec<_>, _>>()?;
                if self.functions.contains_key(name) {
                    self.call_function(name, args, expr.span)
                } else {
                    self.builtin(name, args, expr.span)
                }
            }
            ExprKind::Index { value, index } => {
                let value = self.expression(value, env)?;
                let index = self.expression(index, env)?;
                let Value::Int(index) = index else {
                    return Err(self.type_error(expr.span, "i64 index", &index));
                };
                let items = match value {
                    Value::Tuple(items) | Value::List(items) => items,
                    other => return Err(self.type_error(expr.span, "tuple or list", &other)),
                };
                let index = usize::try_from(index).ok();
                index
                    .and_then(|index| items.get(index))
                    .cloned()
                    .ok_or_else(|| {
                        self.error(expr.span, "NR-RUNTIME-012", "Tuple index is out of bounds")
                    })
            }
        }
    }

    fn binary(
        &mut self,
        op: BinaryOp,
        left: Value,
        right: Value,
        span: Span,
    ) -> Result<Value, Diagnostic> {
        use BinaryOp::*;
        match (&left, &right) {
            (Value::Int(a), Value::Int(b)) => {
                let checked = match op {
                    Add => Some(a.checked_add(*b)),
                    Sub => Some(a.checked_sub(*b)),
                    Mul => Some(a.checked_mul(*b)),
                    Div => Some(a.checked_div(*b)),
                    _ => None,
                };
                if let Some(value) = checked {
                    return value.map(Value::Int).ok_or_else(|| {
                        self.error(
                            span,
                            "NR-RUNTIME-013",
                            "i64 arithmetic overflow or division by zero",
                        )
                    });
                }
                let value = match op {
                    Eq => a == b,
                    Ne => a != b,
                    Lt => a < b,
                    Le => a <= b,
                    Gt => a > b,
                    Ge => a >= b,
                    _ => return Err(self.error(span, "NR-RUNTIME-004", "Invalid i64 operator")),
                };
                return Ok(Value::Bool(value));
            }
            (Value::Float(a), Value::Float(b)) => {
                let value = match op {
                    Add => Some(a + b),
                    Sub => Some(a - b),
                    Mul => Some(a * b),
                    Div => Some(a / b),
                    _ => None,
                };
                if let Some(value) = value {
                    return Ok(Value::Float(value));
                }
                let value = match op {
                    Eq => a == b,
                    Ne => a != b,
                    Lt => a < b,
                    Le => a <= b,
                    Gt => a > b,
                    Ge => a >= b,
                    _ => return Err(self.error(span, "NR-RUNTIME-004", "Invalid f32 operator")),
                };
                return Ok(Value::Bool(value));
            }
            (Value::Bool(a), Value::Bool(b)) => {
                return Ok(Value::Bool(match op {
                    Eq => a == b,
                    Ne => a != b,
                    And => *a && *b,
                    Or => *a || *b,
                    _ => return Err(self.error(span, "NR-RUNTIME-004", "Invalid bool operator")),
                }));
            }
            (Value::Str(a), Value::Str(b)) => {
                return Ok(Value::Bool(match op {
                    Eq => a == b,
                    Ne => a != b,
                    _ => {
                        return Err(self.error(
                            span,
                            "NR-RUNTIME-004",
                            "Only equality is supported for strings",
                        ));
                    }
                }));
            }
            _ => {}
        }
        let (a, b) =
            match (left, right) {
                (Value::Tensor(a), Value::Tensor(b)) => (a, b),
                (Value::Tensor(a), Value::Float(b)) => {
                    (a, self.backend(span, tensor::scalar(b, &self.device))?)
                }
                (Value::Float(a), Value::Tensor(b)) => {
                    (self.backend(span, tensor::scalar(a, &self.device))?, b)
                }
                _ => return Err(self.error(
                    span,
                    "NR-RUNTIME-004",
                    "Binary operands must have matching scalar types, or be Tensor/f32 operands",
                )),
            };
        if a.dtype() != DType::F32 || b.dtype() != DType::F32 {
            return Err(self.error(
                span,
                "NR-RUNTIME-004",
                "Tensor arithmetic requires f32 tensors",
            ));
        }
        if op == MatMul {
            return self.batched_matmul(&a, &b, span);
        }
        if !matches!(op, Add | Sub | Mul | Div) {
            return Err(self.error(
                span,
                "NR-RUNTIME-004",
                "Tensor comparisons and logical operations are not supported",
            ));
        }
        let dims = tensor::broadcast_shape(a.dims(), b.dims()).ok_or_else(|| {
            self.error(span, "NR-SHAPE-104", "Tensor shapes cannot broadcast")
                .with_values(json!({"shape": a.dims()}), json!({"shape": b.dims()}))
        })?;
        let count = self.allocation(&dims, span)?;
        if count == 0 {
            return Ok(Value::Tensor(
                self.backend(span, Tensor::zeros(dims, DType::F32, &self.device))?,
            ));
        }
        let result = match op {
            Add => a.broadcast_add(&b),
            Sub => a.broadcast_sub(&b),
            Mul => a.broadcast_mul(&b),
            Div => a.broadcast_div(&b),
            _ => unreachable!(),
        };
        Ok(Value::Tensor(self.backend(span, result)?))
    }

    fn tensor_arg(&self, value: &Value, span: Span) -> Result<Tensor, Diagnostic> {
        match value {
            Value::Tensor(tensor) if tensor.dtype() == DType::F32 => {
                if !tensor.device().same_device(&self.device) {
                    return Err(self.error(
                        span,
                        "NR-DEVICE-003",
                        format!(
                            "Tensor is on {:?}, but this execution uses {:?}",
                            tensor.device().location(),
                            self.device.location()
                        ),
                    ));
                }
                Ok(tensor.clone())
            }
            _ => Err(self.type_error(span, "Tensor[f32]", value)),
        }
    }

    fn dims_args(&self, values: &[Value], span: Span) -> Result<Vec<usize>, Diagnostic> {
        values
            .iter()
            .map(|value| match value {
                Value::Int(size) => usize::try_from(*size).map_err(|_| {
                    self.error(
                        span,
                        "NR-SHAPE-105",
                        "Tensor dimensions must be nonnegative i64 values",
                    )
                }),
                _ => Err(self.type_error(span, "i64 dimension", value)),
            })
            .collect()
    }

    fn reduction_axis(&self, value: &Value, rank: usize, span: Span) -> Result<usize, Diagnostic> {
        let Value::Int(axis) = value else {
            return Err(self.type_error(span, "i64 axis", value));
        };
        let normalized = if *axis < 0 {
            axis.checked_add(rank as i64)
        } else {
            Some(*axis)
        };
        normalized
            .and_then(|axis| usize::try_from(axis).ok())
            .filter(|axis| *axis < rank)
            .ok_or_else(|| {
                self.error(
                    span,
                    "NR-SHAPE-113",
                    format!("Axis {axis} is outside a tensor of rank {rank}"),
                )
            })
    }

    fn arity(
        &self,
        name: &str,
        args: &[Value],
        count: usize,
        span: Span,
    ) -> Result<(), Diagnostic> {
        if args.len() != count {
            Err(self.error(
                span,
                "NR-RUNTIME-007",
                format!(
                    "{} expects {count} arguments, got {}",
                    display_name(name),
                    args.len()
                ),
            ))
        } else {
            Ok(())
        }
    }

    fn builtin(&mut self, name: &str, args: Vec<Value>, span: Span) -> Result<Value, Diagnostic> {
        match name {
            "randn" | "adamw_init" | "adamw" | "clip_grad_norm" => {
                self.training_builtin(name, args, span)
            }
            "tensor_i64" | "embedding" | "cross_entropy" | "layer_norm" | "causal_attention" => {
                self.ml_builtin(name, &args, span)
            }
            "fingerprint" | "save_checkpoint" | "load_checkpoint" => {
                self.checkpoint_builtin(name, &args, span)
            }
            "tokenize" | "decode_tokens" | "token_count" | "token_batch" => {
                self.text_builtin(name, &args, span)
            }
            "save_tensors" | "load_tensors" => {
                self.arity(name, &args, 2, span)?;
                if self.in_grad {
                    return Err(self.error(
                        span,
                        "NR-GRAD-109",
                        format!("{name} must run outside value_and_grad"),
                    ));
                }
                let Value::Str(path) = &args[0] else {
                    return Err(self.type_error(span, "str weight file path", &args[0]));
                };
                let entries = self.parameter_entries(&args[1], span)?;
                // Account for the backend copy/serialization payload before performing I/O.
                for (_, tensor) in &entries {
                    self.allocation(tensor.dims(), span)?;
                }
                let resolved = self.resolve_path(path, span);
                if name == "save_tensors" {
                    self.assert_finite(&args[1], "weights", span)?;
                    params::save(&resolved, &entries)
                        .map_err(|error| self.parameter_error(span, error))?;
                    Ok(Value::Unit)
                } else {
                    let loaded = params::load(&resolved, &entries)
                        .map_err(|error| self.parameter_error(span, error))?;
                    let loaded = loaded
                        .into_iter()
                        .map(|tensor| self.backend(span, tensor.to_device(&self.device)))
                        .collect::<Result<Vec<_>, _>>()?;
                    let loaded = self.rebuild_parameter_tree(&args[1], loaded, span)?;
                    self.assert_finite(&loaded, "weights", span)?;
                    Ok(loaded)
                }
            }
            "csv_batches" | "data_batches" => {
                self.arity(name, &args, 4, span)?;
                if self.in_grad {
                    return Err(self.error(
                        span,
                        "NR-GRAD-109",
                        format!("{name} must run outside value_and_grad"),
                    ));
                }
                let Value::Str(path) = &args[0] else {
                    return Err(self.type_error(span, "str dataset path", &args[0]));
                };
                let Value::Str(features) = &args[1] else {
                    return Err(self.type_error(span, "str feature headers", &args[1]));
                };
                let Value::Str(targets) = &args[2] else {
                    return Err(self.type_error(span, "str target headers", &args[2]));
                };
                let Value::Int(batch_size) = args[3] else {
                    return Err(self.type_error(span, "i64 batch size", &args[3]));
                };
                let batch_size = usize::try_from(batch_size)
                    .ok()
                    .filter(|size| *size > 0)
                    .ok_or_else(|| {
                        self.error(span, "NR-DATA-101", "Dataset batch_size must be positive")
                    })?;
                let features: Vec<String> = features
                    .split(',')
                    .map(|name| name.trim().to_owned())
                    .collect();
                let targets: Vec<String> = targets
                    .split(',')
                    .map(|name| name.trim().to_owned())
                    .collect();
                let resolved = self.resolve_path(path, span);
                // Preserve the comma-only csv_batches contract even for non-CSV filenames.
                // data_batches alone detects the source format. Retain immutable configuration;
                // every for-loop opens a fresh bounded reader rather than sharing a cursor.
                let format = if name == "csv_batches" {
                    SourceFormat::Csv
                } else {
                    SourceFormat::Auto
                };
                let reader = DataReader::open(&resolved, &features, &targets, batch_size, format)
                    .map_err(|error| self.data_error(span, error))?;
                Ok(Value::Dataset(Arc::new(DatasetValue {
                    config: reader.config(),
                    origin: span,
                })))
            }
            "tensor" => {
                self.arity(name, &args, 1, span)?;
                let mut data = Vec::new();
                let dims = self.flatten_literal(&args[0], &mut data, span)?;
                let count = self.allocation(&dims, span)?;
                if data.len() != count {
                    return Err(self.error(
                        span,
                        "NR-SHAPE-111",
                        "Tensor literal does not match its full shape",
                    ));
                }
                Ok(Value::Tensor(self.backend(
                    span,
                    Tensor::from_vec(data, dims, &self.device),
                )?))
            }
            "zeros" => {
                let dims = self.dims_args(&args, span)?;
                self.allocation(&dims, span)?;
                Ok(Value::Tensor(self.backend(
                    span,
                    Tensor::zeros(dims, DType::F32, &self.device),
                )?))
            }
            "reshape" => {
                let Some(value) = args.first() else {
                    return Err(self.error(
                        span,
                        "NR-RUNTIME-007",
                        "reshape expects a tensor and optional dimensions",
                    ));
                };
                let Value::Tensor(tensor) = value else {
                    return Err(self.type_error(span, "Tensor", value));
                };
                let dims = self.dims_args(&args[1..], span)?;
                let count = self.allocation(&dims, span)?;
                if count != tensor.elem_count() {
                    return Err(self
                        .error(
                            span,
                            "NR-SHAPE-106",
                            "reshape must preserve the number of elements",
                        )
                        .with_values(
                            json!({"numel": tensor.elem_count(), "shape": tensor.dims()}),
                            json!({"numel": count, "shape": dims}),
                        ));
                }
                Ok(Value::Tensor(self.backend(span, tensor.reshape(dims))?))
            }
            "sum" | "mean" => {
                if !(1..=3).contains(&args.len()) {
                    return Err(self.error(
                        span,
                        "NR-RUNTIME-007",
                        format!(
                            "{name} expects a tensor, optional axis and optional keepdims bool"
                        ),
                    ));
                }
                let input = self.tensor_arg(&args[0], span)?;
                let axis = args
                    .get(1)
                    .map(|axis| self.reduction_axis(axis, input.rank(), span))
                    .transpose()?;
                let keepdims = match args.get(2) {
                    Some(Value::Bool(value)) => *value,
                    Some(value) => return Err(self.type_error(span, "bool keepdims", value)),
                    None => false,
                };
                let mut output_dims = input.dims().to_vec();
                let reduction_count = if let Some(axis) = axis {
                    let count = output_dims[axis];
                    if keepdims {
                        output_dims[axis] = 1;
                    } else {
                        output_dims.remove(axis);
                    }
                    count
                } else {
                    output_dims.clear();
                    input.elem_count()
                };
                if name == "mean" && reduction_count == 0 {
                    return Err(self.error(
                        span,
                        "NR-SHAPE-109",
                        "mean requires a positive reduction count",
                    ));
                }
                self.allocation(&output_dims, span)?;
                // Candle reductions over empty layouts are backend-dependent. An
                // empty sum is constant zero, including [M, 0] -> [M].
                let result = if input.elem_count() == 0 {
                    Tensor::zeros(output_dims, DType::F32, &self.device)
                } else {
                    match (name, axis, keepdims) {
                        ("sum", Some(axis), true) => input.sum_keepdim(axis),
                        ("mean", Some(axis), true) => input.mean_keepdim(axis),
                        ("sum", Some(axis), false) => input.sum(axis),
                        ("mean", Some(axis), false) => input.mean(axis),
                        ("sum", None, _) => input.sum_all(),
                        ("mean", None, _) => input.mean_all(),
                        _ => unreachable!(),
                    }
                };
                Ok(Value::Tensor(self.backend(span, result)?))
            }
            "softmax" | "log_softmax" => {
                self.arity(name, &args, 2, span)?;
                let input = self.tensor_arg(&args[0], span)?;
                let axis = self.reduction_axis(&args[1], input.rank(), span)?;
                if input.dims()[axis] == 0 {
                    return Err(self.error(
                        span,
                        "NR-SHAPE-109",
                        format!("{name} requires a positive normalization dimension"),
                    ));
                }
                if input.elem_count() == 0 {
                    self.allocation(input.dims(), span)?;
                    return Ok(Value::Tensor(self.backend(
                        span,
                        Tensor::zeros(input.shape(), DType::F32, &self.device),
                    )?));
                }
                let mut reduced_dims = input.dims().to_vec();
                reduced_dims[axis] = 1;
                // Reserve every forward result before starting the operation:
                // max, shifted input, exp, denominator, optional log, output.
                for _ in 0..3 {
                    self.allocation(input.dims(), span)?;
                }
                for _ in 0..if name == "log_softmax" { 3 } else { 2 } {
                    self.allocation(&reduced_dims, span)?;
                }
                Ok(Value::Tensor(self.backend(
                    span,
                    tensor::normalized_exp(&input, axis, name == "log_softmax"),
                )?))
            }
            "transpose" => {
                if args.len() != 1 && args.len() != 3 {
                    return Err(self.error(
                        span,
                        "NR-RUNTIME-007",
                        "transpose expects a tensor and optionally two axes",
                    ));
                }
                let Value::Tensor(input) = &args[0] else {
                    return Err(self.type_error(span, "Tensor", &args[0]));
                };
                let (a, b) = if args.len() == 1 {
                    if input.rank() != 2 {
                        return Err(self.error(
                            span,
                            "NR-SHAPE-108",
                            "transpose without axes requires a matrix",
                        ));
                    }
                    (0, 1)
                } else {
                    (
                        self.reduction_axis(&args[1], input.rank(), span)?,
                        self.reduction_axis(&args[2], input.rank(), span)?,
                    )
                };
                self.allocation(input.dims(), span)?;
                Ok(Value::Tensor(self.backend(span, input.transpose(a, b))?))
            }
            "tanh" | "relu" | "stop_gradient" | "item" => {
                self.arity(name, &args, 1, span)?;
                let tensor = if matches!(name, "stop_gradient" | "item") {
                    let Value::Tensor(tensor) = &args[0] else {
                        return Err(self.type_error(span, "Tensor", &args[0]));
                    };
                    tensor.clone()
                } else {
                    self.tensor_arg(&args[0], span)?
                };
                if name == "item" {
                    if self.in_grad {
                        return Err(self.error(
                            span,
                            "NR-GRAD-109",
                            "item is not permitted in a differentiable function",
                        ));
                    }
                    if tensor.rank() != 0 {
                        return Err(self.error(
                            span,
                            "NR-SHAPE-107",
                            "item requires a rank-zero Tensor",
                        ));
                    }
                    return if tensor.dtype() == DType::I64 {
                        Ok(Value::Int(self.backend(span, tensor.to_scalar::<i64>())?))
                    } else {
                        Ok(Value::Float(self.backend(span, tensor.to_scalar::<f32>())?))
                    };
                }
                if name == "stop_gradient" {
                    return Ok(Value::Tensor(tensor.detach()));
                }
                self.allocation(tensor.dims(), span)?;
                if name == "relu" && self.device.is_cuda() {
                    // The CUDA custom op preserves Neura's NaN behavior with a
                    // mask and selection in addition to the backend ReLU.
                    self.allocation(tensor.dims(), span)?;
                    self.allocation(tensor.dims(), span)?;
                }
                let result = match name {
                    "tanh" => tensor.tanh(),
                    "relu" => tensor.apply_op1(Relu),
                    _ => unreachable!(),
                };
                Ok(Value::Tensor(self.backend(span, result)?))
            }
            "mse" => {
                self.arity(name, &args, 2, span)?;
                let a = self.tensor_arg(&args[0], span)?;
                let b = self.tensor_arg(&args[1], span)?;
                if a.dims() != b.dims() {
                    return Err(self
                        .error(
                            span,
                            "NR-SHAPE-110",
                            "MSE requires identical input shapes; targets do not broadcast",
                        )
                        .with_values(json!({"shape": a.dims()}), json!({"shape": b.dims()})));
                }
                if a.elem_count() == 0 {
                    return Err(self.error(span, "NR-SHAPE-109", "MSE requires nonempty inputs"));
                }
                self.allocation(a.dims(), span)?;
                self.allocation(a.dims(), span)?;
                self.allocation(&[], span)?;
                let result = a
                    .sub(&b)
                    .and_then(|difference| difference.sqr())
                    .and_then(|squared| squared.mean_all());
                Ok(Value::Tensor(self.backend(span, result)?))
            }
            "sgd" => {
                self.arity(name, &args, 3, span)?;
                if self.in_grad {
                    return Err(self.error(
                        span,
                        "NR-GRAD-109",
                        "SGD must run outside value_and_grad",
                    ));
                }
                let Value::Float(lr) = args[2] else {
                    return Err(self.type_error(span, "f32 learning rate", &args[2]));
                };
                self.sgd(&args[0], &args[1], lr, span)
            }
            "f32" => {
                self.arity(name, &args, 1, span)?;
                match args[0] {
                    Value::Int(value) => Ok(Value::Float(value as f32)),
                    Value::Float(value) => Ok(Value::Float(value)),
                    _ => Err(self.type_error(span, "i64 or f32", &args[0])),
                }
            }
            "range" => {
                self.arity(name, &args, 1, span)?;
                let Value::Int(value) = args[0] else {
                    return Err(self.type_error(span, "i64", &args[0]));
                };
                Ok(Value::Range(value))
            }
            "assert" => {
                if args.is_empty() || args.len() > 2 {
                    return Err(self.error(
                        span,
                        "NR-RUNTIME-007",
                        "assert expects bool and an optional string message",
                    ));
                }
                let Value::Bool(condition) = args[0] else {
                    return Err(self.type_error(span, "bool", &args[0]));
                };
                let message = match args.get(1) {
                    None => "Assertion failed".to_owned(),
                    Some(Value::Str(message)) => message.clone(),
                    Some(value) => {
                        return Err(self.type_error(span, "str assertion message", value));
                    }
                };
                if condition {
                    Ok(Value::Unit)
                } else {
                    Err(self.error(span, "NR-RUNTIME-014", message))
                }
            }
            "assert_finite" => {
                self.arity(name, &args, 1, span)?;
                if self.in_grad {
                    return Err(self.error(
                        span,
                        "NR-GRAD-109",
                        "assert_finite must run outside value_and_grad",
                    ));
                }
                self.assert_finite(&args[0], "value", span)?;
                Ok(Value::Unit)
            }
            "metric" => {
                self.arity(name, &args, 3, span)?;
                if self.in_grad {
                    return Err(self.error(
                        span,
                        "NR-GRAD-109",
                        "metric must run outside value_and_grad",
                    ));
                }
                let Value::Str(name) = &args[0] else {
                    return Err(self.type_error(span, "str metric name", &args[0]));
                };
                let Value::Float(value) = args[1] else {
                    return Err(self.type_error(span, "f32 metric value", &args[1]));
                };
                let Value::Int(step) = args[2] else {
                    return Err(self.type_error(span, "i64 metric step", &args[2]));
                };
                if name.trim().is_empty() || step < 0 {
                    return Err(self.error(
                        span,
                        "NR-RUNTIME-017",
                        "metric requires a nonempty name and a nonnegative step",
                    ));
                }
                self.assert_finite(&args[1], "metric.value", span)?;
                let rendered = format!("metric {name:?} step={step} value={value}\n");
                self.emit_output(
                    RuntimeEvent::Metric {
                        name: name.clone(),
                        value,
                        step,
                    },
                    rendered,
                    span,
                )?;
                Ok(Value::Unit)
            }
            "print" => {
                let mut rendered = args
                    .iter()
                    .map(|value| self.format_value(value, span))
                    .collect::<Result<Vec<_>, _>>()?
                    .join(" ");
                rendered.push('\n');
                self.emit_output(
                    RuntimeEvent::Print {
                        text: rendered.clone(),
                    },
                    rendered,
                    span,
                )?;
                Ok(Value::Unit)
            }
            _ => Err(self.error(
                span,
                "NR-RUNTIME-006",
                format!("Unknown builtin or function {}", display_name(name)),
            )),
        }
    }

    fn emit_output(
        &mut self,
        event: RuntimeEvent,
        rendered: String,
        span: Span,
    ) -> Result<(), Diagnostic> {
        if self.stdout.len().saturating_add(rendered.len()) > MAX_OUTPUT_BYTES {
            return Err(self.error(
                span,
                "NR-RUNTIME-003",
                format!("Captured output budget exhausted: used {}, requested {}, limit {MAX_OUTPUT_BYTES} bytes", self.stdout.len(), rendered.len()),
            ));
        }
        if let Some(observer) = &mut self.observer {
            observer(&event).map_err(|message| {
                self.error(
                    span,
                    "NR-RUNTIME-016",
                    format!("Output observer failed: {message}"),
                )
            })?;
        }
        self.stdout.push_str(&rendered);
        Ok(())
    }

    fn assert_finite(&mut self, value: &Value, path: &str, span: Span) -> Result<(), Diagnostic> {
        match value {
            Value::Int(_) => Ok(()),
            Value::Float(value) if value.is_finite() => Ok(()),
            Value::Float(value) => Err(self
                .error(
                    span,
                    "NR-NUMERIC-001",
                    format!("Non-finite value at {path}: {value}"),
                )
                .with_values(
                    json!({"finite":true}),
                    json!({"path":path,"value":value.to_string()}),
                )),
            Value::Tensor(tensor) if tensor.dtype() == DType::I64 => Ok(()),
            Value::Tensor(tensor) => {
                self.allocation(tensor.dims(), span)?;
                let values = self.backend(
                    span,
                    tensor.flatten_all().and_then(|flat| flat.to_vec1::<f32>()),
                )?;
                if let Some((index, value)) = values
                    .iter()
                    .enumerate()
                    .find(|(_, value)| !value.is_finite())
                {
                    return Err(self.error(span, "NR-NUMERIC-001", format!("Non-finite value at {path}[flat_index={index}] with shape {:?}: {value}", tensor.dims()))
                        .with_values(json!({"finite":true}), json!({"path":path,"flat_index":index,"shape":tensor.dims(),"value":value.to_string()})));
                }
                Ok(())
            }
            Value::Tuple(_) if training_ops::named_node(value).is_some() => {
                let (name, subtree) = training_ops::named_node(value).expect("named node checked");
                self.assert_finite(subtree, &format!("{path}[{name:?}]"), span)
            }
            Value::Tuple(items) | Value::List(items) => {
                for (index, item) in items.iter().enumerate() {
                    self.assert_finite(item, &format!("{path}[{index}]"), span)?;
                }
                Ok(())
            }
            value => Err(self.type_error(
                span,
                "numeric scalar, Tensor or tuple/list of numeric values",
                value,
            )),
        }
    }

    fn flatten_literal(
        &self,
        value: &Value,
        data: &mut Vec<f32>,
        span: Span,
    ) -> Result<Vec<usize>, Diagnostic> {
        if data.len() >= self.limits.max_tensor_elements
            && !matches!(value, Value::List(items) if items.is_empty())
        {
            return Err(self.error(
                span,
                "NR-RUNTIME-003",
                "Tensor literal exceeds the element limit",
            ));
        }
        match value {
            Value::Float(value) => {
                data.push(*value);
                Ok(Vec::new())
            }
            Value::Int(value) => {
                data.push(*value as f32);
                Ok(Vec::new())
            }
            Value::List(items) => {
                let mut child_shape = None;
                for item in items {
                    let shape = self.flatten_literal(item, data, span)?;
                    if child_shape
                        .as_ref()
                        .is_some_and(|previous| previous != &shape)
                    {
                        return Err(self.error(
                            span,
                            "NR-SHAPE-111",
                            "Tensor literals must be rectangular",
                        ));
                    }
                    child_shape = Some(shape);
                }
                let mut shape = vec![items.len()];
                shape.extend(child_shape.unwrap_or_default());
                Ok(shape)
            }
            _ => Err(self.type_error(
                span,
                "numeric tensor literal or nested numeric lists",
                value,
            )),
        }
    }

    fn sgd(
        &mut self,
        params: &Value,
        grads: &Value,
        lr: f32,
        span: Span,
    ) -> Result<Value, Diagnostic> {
        self.tree_sgd(params, grads, lr, span)
    }

    fn format_value(&self, value: &Value, span: Span) -> Result<String, Diagnostic> {
        Ok(match value {
            Value::Unit => "unit".into(),
            Value::Bool(value) => value.to_string(),
            Value::Int(value) => value.to_string(),
            Value::Float(value) => value.to_string(),
            Value::Str(value) => value.clone(),
            Value::Tensor(value) if value.dtype() == DType::I64 => {
                if value.rank() == 0 {
                    self.backend(span, value.to_scalar::<i64>())?.to_string()
                } else if value.elem_count() > 256 {
                    format!("Tensor[i64, {:?}]", value.dims())
                } else {
                    format!(
                        "Tensor[i64](shape={:?}, values={:?})",
                        value.dims(),
                        self.backend(span, value.flatten_all().and_then(|v| v.to_vec1::<i64>()))?
                    )
                }
            }
            Value::Tensor(value) if value.rank() == 0 => {
                self.backend(span, value.to_scalar::<f32>())?.to_string()
            }
            Value::Tensor(value) => {
                // Do not materialize an unbounded text representation of a large tensor.
                if value.elem_count() > 256 {
                    format!("Tensor[f32, {:?}]", value.dims())
                } else {
                    format!(
                        "Tensor(shape={:?}, values={:?})",
                        value.dims(),
                        self.backend(
                            span,
                            value.flatten_all().and_then(|value| value.to_vec1::<f32>())
                        )?
                    )
                }
            }
            Value::Tuple(items) => format!(
                "({})",
                items
                    .iter()
                    .map(|value| self.format_value(value, span))
                    .collect::<Result<Vec<_>, _>>()?
                    .join(", ")
            ),
            Value::List(items) => format!(
                "[{}]",
                items
                    .iter()
                    .map(|value| self.format_value(value, span))
                    .collect::<Result<Vec<_>, _>>()?
                    .join(", ")
            ),
            Value::Range(end) => format!("range({end})"),
            Value::Dataset(dataset) => format!(
                "Dataset(features={}, targets={}, batch_size={})",
                dataset.config.feature_count(),
                dataset.config.target_count(),
                dataset.config.batch_size,
            ),
        })
    }

    fn value_and_grad(
        &mut self,
        args: &[Expr],
        env: &mut Environment,
        span: Span,
    ) -> Result<Value, Diagnostic> {
        if self.in_grad {
            return Err(self.error(
                span,
                "NR-GRAD-101",
                "Nested value_and_grad is not supported",
            ));
        }
        if args.len() < 2 {
            return Err(self.error(
                span,
                "NR-RUNTIME-007",
                "value_and_grad expects a named function and parameters",
            ));
        }
        let ExprKind::Name(name) = &args[0].kind else {
            return Err(self.error(
                span,
                "NR-GRAD-102",
                "value_and_grad requires a named function",
            ));
        };
        if env.get(name).is_some() {
            return Err(self.error(
                args[0].span,
                "NR-GRAD-102",
                format!("Local value {name} is not a named function"),
            ));
        }
        self.validate_grad_function(name, &mut HashSet::new(), &mut HashSet::new(), span)?;
        let values = args[1..]
            .iter()
            .map(|arg| self.expression(arg, env))
            .collect::<Result<Vec<_>, _>>()?;
        let params = &values[0];
        let original_leaves: Vec<Tensor> = self
            .parameter_tree_entries(params, span)?
            .into_iter()
            .map(|(_, tensor)| tensor)
            .collect();
        self.assert_finite(params, "params", span)?;
        let mut identities: HashSet<TensorId> = HashSet::new();
        for leaf in &original_leaves {
            if !identities.insert(leaf.id()) {
                return Err(self.error(span, "NR-GRAD-104", "One tensor handle occurs in multiple parameter positions; use one position repeatedly inside the function"));
            }
        }
        self.in_grad = true;
        let result = (|| {
            let mut leaves = Vec::with_capacity(original_leaves.len());
            for leaf in &original_leaves {
                self.allocation(leaf.dims(), span)?;
                // A physical copy prevents contexts sharing storage with a selected parameter
                // from becoming differentiable through a backend variable identity.
                let copied = self.backend(span, leaf.detach().copy())?;
                let var = self.backend(span, Var::from_tensor(&copied))?;
                leaves.push(var.as_tensor().clone());
            }
            let selected = self.rebuild_parameter_tree(params, leaves.clone(), span)?;
            let mut call_args = vec![selected];
            call_args.extend(values[1..].iter().map(Value::detach));
            let value = self.call_function(name, call_args, span)?;
            let loss = self.tensor_arg(&value, span)?;
            if loss.rank() != 0 || loss.dtype() != DType::F32 {
                return Err(self.error(
                    span,
                    "NR-GRAD-105",
                    "Differentiated function must return a rank-zero Tensor[f32]",
                ));
            }
            self.assert_finite(&Value::Tensor(loss.clone()), "loss", span)?;
            let gradients = self.backend(span, loss.backward())?;
            let mut output = Vec::with_capacity(leaves.len());
            for leaf in &leaves {
                self.allocation(leaf.dims(), span)?;
                let gradient = match gradients.get(leaf) {
                    Some(gradient) => gradient.detach(),
                    None => {
                        self.backend(span, Tensor::zeros(leaf.shape(), DType::F32, &self.device))?
                    }
                };
                if gradient.dims() != leaf.dims() {
                    return Err(self.error(
                        span,
                        "NR-GRAD-106",
                        "Backend gradient shape does not match its parameter",
                    ));
                }
                output.push(gradient);
            }
            let output = self.rebuild_parameter_tree(params, output, span)?;
            self.assert_finite(&output, "gradients", span)?;
            Ok(Value::Tuple(vec![Value::Tensor(loss.detach()), output]))
        })();
        self.in_grad = false;
        result
    }

    fn validate_grad_function(
        &self,
        name: &str,
        visiting: &mut HashSet<String>,
        complete: &mut HashSet<String>,
        span: Span,
    ) -> Result<(), Diagnostic> {
        if complete.contains(name) {
            return Ok(());
        }
        if !visiting.insert(name.to_owned()) {
            return Err(self.error(
                span,
                "NR-GRAD-107",
                "Recursive calls are not permitted inside value_and_grad",
            ));
        }
        if visiting.len() > MAX_CALL_DEPTH {
            return Err(self.error(span, "NR-GRAD-108", "Differentiable call graph is too deep"));
        }
        let function = self.functions.get(name).ok_or_else(|| {
            self.error(
                span,
                "NR-GRAD-102",
                format!("Unknown differentiated function {}", display_name(name)),
            )
        })?;
        for statement in &function.body {
            match &statement.kind {
                StmtKind::Let { value, mutable: false, .. } | StmtKind::Expr(value) | StmtKind::Return(Some(value)) => self.validate_grad_expression(value, visiting, complete)?,
                StmtKind::Return(None) => {},
                _ => return Err(self.error(statement.span, "NR-GRAD-109", "Differentiable functions permit only immutable bindings, straight-line expressions and return")),
            }
        }
        visiting.remove(name);
        complete.insert(name.to_owned());
        Ok(())
    }

    fn validate_grad_expression(
        &self,
        expr: &Expr,
        visiting: &mut HashSet<String>,
        complete: &mut HashSet<String>,
    ) -> Result<(), Diagnostic> {
        let mut pending = vec![expr];
        while let Some(expr) = pending.pop() {
            match &expr.kind {
                ExprKind::Call { callee, args } => {
                    let ExprKind::Name(name) = &callee.kind else {
                        return Err(self.error(
                            expr.span,
                            "NR-GRAD-102",
                            "Only named function calls are supported",
                        ));
                    };
                    if self.functions.contains_key(name) {
                        self.validate_grad_function(name, visiting, complete, expr.span)?;
                    } else if !neura_core::builtins::allowed_in_grad(name) {
                        return Err(self.error(
                            expr.span,
                            "NR-GRAD-109",
                            format!(
                                "{} is not permitted inside a differentiable function",
                                display_name(name)
                            ),
                        ));
                    }
                    pending.extend(args);
                }
                ExprKind::Tuple(items) | ExprKind::List(items) => pending.extend(items),
                ExprKind::Unary { operand, .. } => pending.push(operand),
                ExprKind::Binary { left, right, .. } => {
                    pending.push(left);
                    pending.push(right);
                }
                ExprKind::Index { value, index } => {
                    pending.push(value);
                    pending.push(index);
                }
                _ => {}
            }
        }
        Ok(())
    }
}

fn same_type(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Dataset(left), Value::Dataset(right)) => {
            left.config.feature_count() == right.config.feature_count()
                && left.config.target_count() == right.config.target_count()
        }
        (Value::Tensor(left), Value::Tensor(right)) => {
            left.dims() == right.dims() && left.dtype() == right.dtype()
        }
        (Value::Tuple(left), Value::Tuple(right)) | (Value::List(left), Value::List(right)) => {
            left.len() == right.len()
                && left
                    .iter()
                    .zip(right)
                    .all(|(left, right)| same_type(left, right))
        }
        _ => left.kind() == right.kind(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn interpreter() -> Interpreter<'static, 'static> {
        let source = Box::leak(Box::new(Source::new("runtime-test.nr", "")));
        let program = Box::leak(Box::new(Program {
            imports: Vec::new(),
            functions: Vec::new(),
        }));
        Interpreter::new(
            source,
            program,
            RuntimeLimits {
                max_steps: 100_000,
                ..RuntimeLimits::default()
            },
        )
    }

    fn tensor(data: Vec<f32>, dims: &[usize]) -> Value {
        Value::Tensor(Tensor::from_vec(data, dims, &Device::Cpu).unwrap())
    }

    fn values(value: &Value) -> Vec<f32> {
        let Value::Tensor(tensor) = value else {
            panic!("expected tensor")
        };
        tensor.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }

    #[test]
    fn tensor_broadcast_and_shared_leaf_gradients() {
        let mut runtime = interpreter();
        let x =
            Var::from_tensor(&Tensor::from_vec(vec![1.0f32, 2.0], (2, 1), &Device::Cpu).unwrap())
                .unwrap();
        let bias = Var::from_tensor(
            &Tensor::from_vec(vec![3.0f32, 4.0, 5.0], (1, 3), &Device::Cpu).unwrap(),
        )
        .unwrap();
        let output = runtime
            .binary(
                BinaryOp::Add,
                Value::Tensor(x.as_tensor().clone()),
                Value::Tensor(bias.as_tensor().clone()),
                Span::default(),
            )
            .unwrap();
        let Value::Tensor(output) = output else {
            unreachable!()
        };
        let grads = output.sum_all().unwrap().backward().unwrap();
        assert_eq!(
            grads.get(&x).unwrap().to_vec2::<f32>().unwrap(),
            vec![vec![3.0], vec![3.0]]
        );
        assert_eq!(
            grads.get(&bias).unwrap().to_vec2::<f32>().unwrap(),
            vec![vec![2.0, 2.0, 2.0]]
        );
        let square = runtime
            .binary(
                BinaryOp::Mul,
                Value::Tensor(x.as_tensor().clone()),
                Value::Tensor(x.as_tensor().clone()),
                Span::default(),
            )
            .unwrap();
        let result = runtime
            .binary(
                BinaryOp::Add,
                square,
                Value::Tensor(x.as_tensor().clone()),
                Span::default(),
            )
            .unwrap();
        let Value::Tensor(result) = result else {
            unreachable!()
        };
        let grads = result.sum_all().unwrap().backward().unwrap();
        assert_eq!(
            grads.get(&x).unwrap().to_vec2::<f32>().unwrap(),
            vec![vec![3.0], vec![5.0]]
        );
    }

    #[test]
    fn zero_contraction_and_empty_broadcast_have_defined_values() {
        let mut runtime = interpreter();
        let result = runtime
            .binary(
                BinaryOp::MatMul,
                tensor(Vec::new(), &[2, 0]),
                tensor(Vec::new(), &[0, 3]),
                Span::default(),
            )
            .unwrap();
        assert_eq!(values(&result), vec![0.0; 6]);
        let result = runtime
            .binary(
                BinaryOp::Add,
                tensor(Vec::new(), &[0]),
                tensor(vec![2.0], &[1]),
                Span::default(),
            )
            .unwrap();
        assert!(values(&result).is_empty());
        assert_eq!(
            values(
                &runtime
                    .builtin("sum", vec![result.clone()], Span::default())
                    .unwrap()
            ),
            vec![0.0]
        );
        assert_eq!(
            runtime
                .builtin("mean", vec![result], Span::default())
                .unwrap_err()
                .code,
            "NR-SHAPE-109"
        );
    }

    #[test]
    fn sgd_preserves_old_values_and_discards_tape() {
        let mut runtime = interpreter();
        let param = tensor(vec![1.0, 2.0], &[2]);
        let next = runtime
            .sgd(&param, &tensor(vec![2.0, 4.0], &[2]), 0.25, Span::default())
            .unwrap();
        assert_eq!(values(&param), vec![1.0, 2.0]);
        assert_eq!(values(&next), vec![0.5, 1.0]);
        let Value::Tensor(next) = next else {
            unreachable!()
        };
        assert!(next.sorted_nodes().is_empty());
    }

    #[test]
    fn mse_rejects_target_broadcasting_and_matches_analytic_gradient() {
        let mut runtime = interpreter();
        let param =
            Var::from_tensor(&Tensor::from_vec(vec![1.0f32, 3.0], 2, &Device::Cpu).unwrap())
                .unwrap();
        let output = runtime
            .builtin(
                "mse",
                vec![
                    Value::Tensor(param.as_tensor().clone()),
                    tensor(vec![0.0, 1.0], &[2]),
                ],
                Span::default(),
            )
            .unwrap();
        let Value::Tensor(loss) = output else {
            unreachable!()
        };
        assert_eq!(loss.to_scalar::<f32>().unwrap(), 2.5);
        assert_eq!(
            loss.backward()
                .unwrap()
                .get(&param)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            vec![1.0, 2.0]
        );
        assert_eq!(
            runtime
                .builtin(
                    "mse",
                    vec![tensor(vec![1.0, 2.0], &[2, 1]), tensor(vec![1.0], &[1])],
                    Span::default()
                )
                .unwrap_err()
                .code,
            "NR-SHAPE-110"
        );
    }

    #[test]
    fn guards_and_resource_checks_precede_backend_calls() {
        let mut runtime = interpreter();
        assert_eq!(
            runtime
                .builtin("zeros", vec![Value::Int(-1)], Span::default())
                .unwrap_err()
                .code,
            "NR-SHAPE-105"
        );
        assert_eq!(
            runtime
                .builtin("zeros", vec![Value::Int(i64::MAX)], Span::default())
                .unwrap_err()
                .code,
            "NR-RUNTIME-005"
        );
        assert_eq!(
            runtime
                .binary(
                    BinaryOp::Add,
                    Value::Int(i64::MAX),
                    Value::Int(1),
                    Span::default()
                )
                .unwrap_err()
                .code,
            "NR-RUNTIME-013"
        );
        assert_eq!(
            runtime
                .binary(BinaryOp::Div, Value::Int(1), Value::Int(0), Span::default())
                .unwrap_err()
                .code,
            "NR-RUNTIME-013"
        );
    }

    fn run_source(text: &str) -> Result<String, Diagnostic> {
        let source = Source::new("source-test.nr", text);
        let program =
            neura_core::parse(&source).unwrap_or_else(|errors| panic!("parse: {errors:?}"));
        crate::run(&source, &program)
    }

    #[test]
    fn differentiates_only_selected_argument_even_when_context_aliases_it() {
        let output = run_source("fn loss(p: Tensor[f32, 2], x: Tensor[f32, 2]) -> Tensor[f32]:\n    return sum(p * x)\nfn main() -> unit:\n    let w = tensor([2.0, 3.0])\n    let (v, g) = value_and_grad(loss, w, w)\n    assert(item(v) == 13.0)\n    assert(item(mse(g, w)) == 0.0)\n    print(\"selected argument only\")\n").unwrap();
        assert_eq!(output, "selected argument only\n");
    }

    #[test]
    fn flat_parameters_accumulate_shared_uses_and_return_unused_zeros() {
        run_source("fn loss(p: (Tensor[f32, 2], Tensor[f32, 1])) -> Tensor[f32]:\n    return sum(p[0] * p[0] + p[0])\nfn main() -> unit:\n    let p = (tensor([2.0, 3.0]), tensor([8.0]))\n    let (v, g) = value_and_grad(loss, p)\n    assert(item(v) == 18.0)\n    assert(item(mse(g[0], tensor([5.0, 7.0]))) == 0.0)\n    assert(item(sum(g[1])) == 0.0)\n").unwrap();
    }

    #[test]
    fn duplicate_parameter_positions_are_rejected_before_forward() {
        let error = run_source("fn loss(p: (Tensor[f32, 1], Tensor[f32, 1])) -> Tensor[f32]:\n    return sum(p[0] * p[1])\nfn main() -> unit:\n    let w = tensor([2.0])\n    let result = value_and_grad(loss, (w, w))\n").unwrap_err();
        assert_eq!(error.code, "NR-GRAD-104");
    }

    #[test]
    fn differentiated_calls_reject_effects_and_tensor_output() {
        let effect = run_source("fn loss(p: Tensor[f32, 1]) -> Tensor[f32]:\n    print(\"not executed\")\n    return sum(p)\nfn main() -> unit:\n    let result = value_and_grad(loss, tensor([1.0]))\n").unwrap_err();
        assert_eq!(effect.code, "NR-GRAD-109");
        let output = run_source("fn loss(p: Tensor[f32, 1]) -> Tensor[f32, 1]:\n    return p * p\nfn main() -> unit:\n    let result = value_and_grad(loss, tensor([1.0]))\n").unwrap_err();
        assert_eq!(output.code, "NR-GRAD-105");
    }

    #[test]
    fn symbol_bindings_are_per_call_and_return_contracts_are_checked() {
        run_source("fn identity[B](x: Tensor[f32, B]) -> Tensor[f32, B]:\n    return x\nfn main() -> unit:\n    let a = identity(tensor([1.0]))\n    let b = identity(tensor([1.0, 2.0]))\n    assert(item(sum(b)) == 3.0)\n").unwrap();
        let mismatch = run_source("fn pair[B](x: Tensor[f32, B], y: Tensor[f32, B]) -> Tensor[f32, B]:\n    return x\nfn main() -> unit:\n    let result = pair(tensor([1.0]), tensor([1.0, 2.0]))\n").unwrap_err();
        assert_eq!(mismatch.code, "NR-SHAPE-101");
        let bad_return = run_source("fn wrong(x: Tensor[f32, 1]) -> Tensor[f32, 2]:\n    return x\nfn main() -> unit:\n    let result = wrong(tensor([1.0]))\n").unwrap_err();
        assert_eq!(bad_return.code, "NR-SHAPE-101");
    }

    #[test]
    fn blocks_reassign_outer_vars_and_stop_on_return() {
        let output = run_source("fn count(n: i64) -> i64:\n    var total = 0\n    for i in range(n):\n        if i == 3:\n            return total\n        total = total + i\n    return total\nfn main() -> unit:\n    assert(count(10) == 3)\n    assert(count(-1) == 0)\n    print(count(3))\n").unwrap();
        assert_eq!(output, "3\n");
    }

    #[test]
    fn recursion_and_step_budgets_fail_with_diagnostics() {
        let source = Source::new(
            "limit.nr",
            "fn again() -> unit:\n    again()\nfn main() -> unit:\n    again()\n",
        );
        let program = neura_core::parse(&source).unwrap();
        assert_eq!(
            crate::run(&source, &program).unwrap_err().code,
            "NR-RUNTIME-003"
        );
        let source = Source::new(
            "limit.nr",
            "fn main() -> unit:\n    for i in range(1000000000):\n        let x = i\n",
        );
        let program = neura_core::parse(&source).unwrap();
        assert_eq!(
            crate::run_with_limit(&source, &program, 20)
                .unwrap_err()
                .code,
            "NR-RUNTIME-003"
        );
    }

    #[test]
    fn repeated_gradient_results_have_no_ancestor_tapes() {
        let source = Source::new(
            "lifecycle.nr",
            "fn square(p: Tensor[f32, 2]) -> Tensor[f32]:\n    return sum(p * p)\nfn probe(p: Tensor[f32, 2]) -> (Tensor[f32], Tensor[f32, 2]):\n    return value_and_grad(square, p)\n",
        );
        let program = neura_core::parse(&source).unwrap();
        let mut runtime = Interpreter::new(
            &source,
            &program,
            RuntimeLimits {
                max_steps: 100_000,
                ..RuntimeLimits::default()
            },
        );
        let original =
            Var::from_tensor(&Tensor::from_vec(vec![1.0f32, 2.0], 2, &Device::Cpu).unwrap())
                .unwrap();
        let derived = original.affine(2.0, 0.0).unwrap();
        for _ in 0..1000 {
            let result = runtime
                .call_function(
                    "probe",
                    vec![Value::Tensor(derived.clone())],
                    Span::default(),
                )
                .unwrap();
            let Value::Tuple(result) = result else {
                unreachable!()
            };
            assert_eq!(values(&result[0]), vec![20.0]);
            assert_eq!(values(&result[1]), vec![4.0, 8.0]);
            for item in result {
                let Value::Tensor(item) = item else {
                    unreachable!()
                };
                assert!(
                    item.sorted_nodes().is_empty(),
                    "returned values must not retain old tapes"
                );
            }
        }
    }

    #[test]
    fn scalar_parameters_reduce_broadcast_gradients_to_rank_zero() {
        run_source("fn loss(p: Tensor[f32], x: Tensor[f32, 3]) -> Tensor[f32]:\n    return sum(p * x)\nfn main() -> unit:\n    let (v, g) = value_and_grad(loss, tensor(2.0), tensor([1.0, 2.0, 3.0]))\n    assert(item(v) == 12.0)\n    assert(item(g) == 6.0)\n").unwrap();
    }

    #[test]
    fn axis_reductions_normalization_and_cross_entropy_preserve_gradients() {
        run_source("fn loss(p: Tensor[f32, 2, 3], target: Tensor[f32, 2, 3]) -> Tensor[f32]:\n    return -mean(sum(target * log_softmax(p, -1), 1))\nfn main() -> unit:\n    let x = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])\n    assert(item(mse(sum(x, 0), tensor([5.0, 7.0, 9.0]))) == 0.0)\n    assert(item(mse(mean(x, -1), tensor([2.0, 5.0]))) == 0.0)\n    let p = tensor([[1000.0, 1000.0, 1000.0], [-1000.0, -1000.0, -1000.0]])\n    let targets = tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])\n    let probabilities = softmax(p, 1)\n    assert(item(mse(sum(probabilities, 1), tensor([1.0, 1.0]))) < 0.000001)\n    let (value, gradient) = value_and_grad(loss, p, targets)\n    assert(item(value) > 1.0986)\n    assert(item(value) < 1.0987)\n    assert(item(mse(gradient, (probabilities - targets) / 2.0)) < 0.000001)\n").unwrap();
        run_source("fn loss(p: Tensor[f32, 2, 3]) -> Tensor[f32]:\n    return sum(mean(p, 0) * tensor([2.0, 4.0, 6.0]))\nfn main() -> unit:\n    let (value, gradient) = value_and_grad(loss, zeros(2, 3))\n    assert(item(mse(gradient, tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]))) == 0.0)\n").unwrap();
    }

    #[test]
    fn empty_axes_have_explicit_reduction_and_normalization_contracts() {
        run_source("fn main() -> unit:\n    assert(item(sum(sum(zeros(2, 0), 1))) == 0.0)\n    assert(item(sum(mean(zeros(0, 2), 1))) == 0.0)\n    assert(item(sum(softmax(zeros(0, 2), 1))) == 0.0)\n    assert(item(sum(log_softmax(zeros(0, 2), -1))) == 0.0)\n").unwrap();
        run_source("fn loss(p: Tensor[f32, 0, 2]) -> Tensor[f32]:\n    return sum(softmax(p, 1))\nfn main() -> unit:\n    let (value, gradient) = value_and_grad(loss, zeros(0, 2))\n    assert(item(value) == 0.0)\n    assert(item(sum(gradient)) == 0.0)\n").unwrap();
        for operation in [
            "mean(zeros(2, 0), 1)",
            "softmax(zeros(2, 0), 1)",
            "log_softmax(zeros(2, 0), -1)",
        ] {
            assert_eq!(
                run_source(&format!(
                    "fn main() -> unit:\n    let invalid = {operation}\n"
                ))
                .unwrap_err()
                .code,
                "NR-SHAPE-109"
            );
        }
        for operation in [
            "sum(zeros(2, 3), 2)",
            "mean(zeros(2, 3), -3)",
            "softmax(tensor(1.0), 0)",
            "log_softmax(zeros(2), -9223372036854775807)",
        ] {
            assert_eq!(
                run_source(&format!(
                    "fn main() -> unit:\n    let invalid = {operation}\n"
                ))
                .unwrap_err()
                .code,
                "NR-SHAPE-113"
            );
        }
        assert_eq!(
            run_source("fn main() -> unit:\n    let invalid = softmax(zeros(2), 0.0)\n")
                .unwrap_err()
                .code,
            "NR-RUNTIME-004"
        );
    }

    #[test]
    fn aggregate_budgets_bound_repeated_value_cloning_without_the_checker() {
        for list in [false, true] {
            let mut source = String::from("fn main() -> unit:\n    let a0 = 1\n");
            for index in 1..20 {
                let previous = index - 1;
                let (open, close) = if list { ("[", "]") } else { ("(", ")") };
                source.push_str(&format!(
                    "    let a{index} = {open}a{previous}, a{previous}{close}\n"
                ));
            }
            let error = run_source(&source).unwrap_err();
            assert_eq!(error.code, "NR-RUNTIME-003");
            assert!(error.message.contains("Tuple/list"));
        }
        let mut source = String::from("fn main() -> unit:\n    let a0 = 1\n");
        for index in 1..70 {
            source.push_str(&format!("    let a{index} = (a{},)\n", index - 1));
        }
        assert_eq!(run_source(&source).unwrap_err().code, "NR-RUNTIME-003");
        let text = "x".repeat(8192);
        let mut source = format!("fn main() -> unit:\n    let a0 = \"{text}\"\n");
        for index in 1..13 {
            source.push_str(&format!(
                "    let a{index} = (a{}, a{})\n",
                index - 1,
                index - 1
            ));
        }
        assert_eq!(run_source(&source).unwrap_err().code, "NR-RUNTIME-003");
    }

    #[test]
    fn transpose_then_reshape_preserves_first_order_gradients() {
        run_source("fn loss(p: Tensor[f32, 2, 3]) -> Tensor[f32]:\n    let q = reshape(transpose(p), 6)\n    return sum(q * q)\nfn main() -> unit:\n    let p = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])\n    let (v, g) = value_and_grad(loss, p)\n    assert(item(v) == 91.0)\n    assert(item(mse(g, p * 2.0)) == 0.0)\n").unwrap();
    }

    #[test]
    fn constant_loss_returns_zero_and_explicit_stop_gradient_cuts_paths() {
        run_source("fn constant(p: Tensor[f32, 2]) -> Tensor[f32]:\n    return tensor(7.0)\nfn cut(p: Tensor[f32, 2]) -> Tensor[f32]:\n    return sum(stop_gradient(p) * p)\nfn main() -> unit:\n    let p = tensor([2.0, 3.0])\n    let (v, g) = value_and_grad(constant, p)\n    assert(item(v) == 7.0)\n    assert(item(sum(g)) == 0.0)\n    let (w, h) = value_and_grad(cut, p)\n    assert(item(mse(h, p)) == 0.0)\n").unwrap();
    }

    #[test]
    fn depth_budgets_fit_a_small_windows_native_stack() {
        std::thread::Builder::new()
            .stack_size(1_048_576)
            .spawn(|| {
                let recursion = run_source(
                    "fn again() -> unit:\n    again()\nfn main() -> unit:\n    again()\n",
                )
                .unwrap_err();
                assert_eq!(recursion.code, "NR-RUNTIME-003");
                let expr = std::iter::repeat_n("1", 40).collect::<Vec<_>>().join(" + ");
                let source = format!("fn main() -> unit:\n    let value = {expr}\n");
                let depth = run_source(&source).unwrap_err();
                assert_eq!(depth.code, "NR-RUNTIME-003");
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
