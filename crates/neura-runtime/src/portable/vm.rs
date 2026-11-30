//! Checked Neura AST execution on the portable tensor graph.
//! Host control flow uses metadata and explicit scalar reads, never tensor math.
use super::{
    Value,
    graph::{Context, Tensor},
    kernel::{DType, HostData},
};
use crate::{ExecutionOptions, RuntimeEvent, RuntimeObserver};
use neura_core::{Diagnostic, Source, Span, ast::*};
use std::{collections::HashMap, sync::Arc};
mod ops;
mod training;
type Result<T> = std::result::Result<T, Diagnostic>;
const MAX_DEPTH: usize = 32;
const MAX_NODES: usize = 16_384;
const MAX_OUTPUT: usize = 1_048_576;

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
        self.scopes.iter().rev().find_map(|s| s.get(name))
    }
    fn get_mut(&mut self, name: &str) -> Option<&mut Binding> {
        self.scopes.iter_mut().rev().find_map(|s| s.get_mut(name))
    }
}
pub(crate) struct Vm<'a, 'out, 'sink> {
    source: &'a Source,
    functions: HashMap<String, &'a Function>,
    aliases: HashMap<String, &'a TypeAst>,
    pub(super) context: Context,
    options: ExecutionOptions,
    remaining: u64,
    call_depth: usize,
    expression_depth: usize,
    in_grad: bool,
    active_functions: Vec<String>,
    stdout: String,
    observer: Option<&'out mut RuntimeObserver<'sink>>,
}
impl<'a, 'out, 'sink> Vm<'a, 'out, 'sink> {
    pub(crate) fn new(
        source: &'a Source,
        program: &'a Program,
        context: Context,
        options: ExecutionOptions,
        observer: Option<&'out mut RuntimeObserver<'sink>>,
    ) -> Self {
        Self {
            source,
            functions: program
                .functions
                .iter()
                .map(|f| (f.name.clone(), f))
                .collect(),
            aliases: program
                .type_aliases
                .iter()
                .map(|t| (t.name.clone(), &t.ty))
                .collect(),
            context,
            options,
            remaining: options.limits.max_steps,
            call_depth: 0,
            expression_depth: 0,
            in_grad: false,
            active_functions: Vec::new(),
            stdout: String::new(),
            observer,
        }
    }
    fn error(&self, span: Span, message: impl Into<String>) -> Diagnostic {
        Diagnostic::error(self.source, span, "NR-PORTABLE-001", "runtime", message)
    }
    fn at<T>(&self, span: Span, result: std::result::Result<T, String>) -> Result<T> {
        result.map_err(|e| self.error(span, e))
    }
    fn tick(&mut self, span: Span) -> Result<()> {
        self.remaining = self
            .remaining
            .checked_sub(1)
            .ok_or_else(|| self.error(span, "Portable execution step budget exceeded"))?;
        Ok(())
    }
    pub(crate) fn charge_boundary_nodes(&mut self, nodes: usize) -> Result<()> {
        self.remaining = self
            .remaining
            .checked_sub(nodes as u64)
            .ok_or_else(|| self.error(Span::default(), "Resident boundary step budget exceeded"))?;
        Ok(())
    }
    pub(crate) fn run(mut self) -> Result<String> {
        self.call("main", vec![], Span::default())?;
        Ok(self.stdout)
    }
    pub(crate) fn call(&mut self, name: &str, args: Vec<Value>, span: Span) -> Result<Value> {
        self.tick(span)?;
        let f = self
            .functions
            .get(name)
            .copied()
            .ok_or_else(|| self.error(span, format!("Unknown function {name}")))?;
        if self.in_grad && self.active_functions.iter().any(|active| active == name) {
            return Err(self.error(span, "Recursive differentiated calls are not supported"));
        }
        if self.call_depth >= 16 {
            return Err(self.error(span, "Function call depth exceeds 16"));
        }
        if f.params.len() != args.len() {
            return Err(self.error(span, "Function argument count mismatch"));
        }
        let mut env = Environment::new();
        for (parameter, value) in f.params.iter().zip(args) {
            self.at(
                span,
                self.check_type(&value, &parameter.ty, &mut env.symbols, 0),
            )?;
            env.scopes[0].insert(
                parameter.name.clone(),
                Binding {
                    value,
                    mutable: false,
                    ty: Some(parameter.ty.clone()),
                },
            );
        }
        self.call_depth += 1;
        self.active_functions.push(name.to_owned());
        let result = self.block(&f.body, &mut env);
        self.call_depth -= 1;
        self.active_functions.pop();
        let value = result?.unwrap_or(Value::Unit);
        self.at(
            f.span,
            self.check_type(&value, &f.return_type, &mut env.symbols, 0),
        )?;
        Ok(value)
    }
    fn check_type(
        &self,
        value: &Value,
        ty: &TypeAst,
        symbols: &mut HashMap<String, usize>,
        depth: usize,
    ) -> std::result::Result<(), String> {
        if depth > MAX_DEPTH {
            return Err("Type alias/value nesting exceeds 32".into());
        }
        match &ty.kind {
            TypeKind::Named(name) => {
                if let Some(alias) = self.aliases.get(name) {
                    self.check_type(value, alias, symbols, depth + 1)
                } else {
                    let okay = matches!(
                        (name.as_str(), value),
                        ("unit", Value::Unit)
                            | ("bool", Value::Bool(_))
                            | ("i64", Value::Int(_))
                            | ("f32", Value::Float(_))
                            | ("str", Value::Str(_))
                    );
                    if okay {
                        Ok(())
                    } else {
                        Err(format!("Expected {name}, got {}", value.kind()))
                    }
                }
            }
            TypeKind::StringLiteral(expected) => {
                if matches!(value,Value::Str(s) if s.as_ref()==expected) {
                    Ok(())
                } else {
                    Err("Literal tuple tag mismatch".into())
                }
            }
            TypeKind::Tuple(types) => {
                let Value::Tuple(items) = value else {
                    return Err("Expected tuple".into());
                };
                if items.len() != types.len() {
                    return Err("Tuple arity mismatch".into());
                }
                for (item, ty) in items.iter().zip(types) {
                    self.check_type(item, ty, symbols, depth + 1)?;
                }
                Ok(())
            }
            TypeKind::Tensor { dtype, dims } => {
                let t = value.tensor()?;
                if value.dtype() != Some(dtype.as_str()) || t.shape().len() != dims.len() {
                    return Err("Tensor dtype/rank mismatch".into());
                }
                for (actual, expected) in t.shape().iter().zip(dims) {
                    match expected {
                        DimAst::Known(n) if actual != n => {
                            return Err(format!(
                                "Tensor dimension mismatch: expected {n}, got {actual}"
                            ));
                        }
                        DimAst::Symbol(s) => {
                            if let Some(n) = symbols.get(s) {
                                if n != actual {
                                    return Err(format!("Shape parameter {s} mismatch"));
                                }
                            } else {
                                symbols.insert(s.clone(), *actual);
                            }
                        }
                        _ => {}
                    }
                }
                Ok(())
            }
        }
    }
    fn bind(
        &self,
        pattern: &Pattern,
        value: Value,
        mutable: bool,
        ty: Option<TypeAst>,
        env: &mut Environment,
        span: Span,
    ) -> Result<()> {
        match pattern {
            Pattern::Name(name) => {
                let scope = env.scopes.last_mut().unwrap();
                if scope.contains_key(name) {
                    return Err(self.error(span, format!("Duplicate local binding {name}")));
                }
                scope.insert(name.clone(), Binding { value, mutable, ty });
            }
            Pattern::Tuple(patterns) => {
                let Value::Tuple(items) = value else {
                    return Err(self.error(span, "Tuple pattern requires a tuple"));
                };
                if patterns.len() != items.len() {
                    return Err(self.error(span, "Tuple pattern arity mismatch"));
                }
                for (p, v) in patterns.iter().zip(items.iter()) {
                    self.bind(p, v.clone(), mutable, None, env, span)?;
                }
            }
        }
        Ok(())
    }
    fn scoped_block(&mut self, body: &[Stmt], env: &mut Environment) -> Result<Option<Value>> {
        env.scopes.push(HashMap::new());
        let result = self.block(body, env);
        env.scopes.pop();
        result
    }
    fn block(&mut self, body: &[Stmt], env: &mut Environment) -> Result<Option<Value>> {
        for statement in body {
            self.tick(statement.span)?;
            match &statement.kind {
                StmtKind::Let {
                    pattern,
                    ty,
                    value,
                    mutable,
                } => {
                    let v = self.expression(value, env)?;
                    if let Some(ty) = ty {
                        self.at(statement.span, self.check_type(&v, ty, &mut env.symbols, 0))?;
                    }
                    self.bind(pattern, v, *mutable, ty.clone(), env, statement.span)?;
                }
                StmtKind::Assign { name, value } => {
                    let v = self.expression(value, env)?;
                    let old = env.get(name).cloned().ok_or_else(|| {
                        self.error(statement.span, "Assignment to an unknown variable")
                    })?;
                    if !old.mutable {
                        return Err(
                            self.error(statement.span, "Assignment to an immutable binding")
                        );
                    }
                    if let Some(ty) = &old.ty {
                        self.at(statement.span, self.check_type(&v, ty, &mut env.symbols, 0))?;
                    } else {
                        self.at(statement.span, assignment_contract(&old.value, &v, 0))?;
                    }
                    env.get_mut(name).unwrap().value = v;
                }
                StmtKind::Expr(e) => {
                    self.expression(e, env)?;
                }
                StmtKind::Return(e) => {
                    return Ok(Some(match e {
                        Some(e) => self.expression(e, env)?,
                        None => Value::Unit,
                    }));
                }
                StmtKind::If {
                    condition,
                    then_body,
                    else_body,
                } => {
                    let v = self.expression(condition, env)?;
                    let b = self.at(condition.span, v.boolean())?;
                    if let Some(result) =
                        self.scoped_block(if b { then_body } else { else_body }, env)?
                    {
                        return Ok(Some(result));
                    }
                }
                StmtKind::For { name, iter, body } => {
                    let v = self.expression(iter, env)?;
                    let Value::Range(count) = v else {
                        return Err(self.error(iter.span, "Portable loops require range(n)"));
                    };
                    for index in 0..count.max(0) {
                        self.tick(statement.span)?;
                        env.scopes.push(HashMap::from([(
                            name.clone(),
                            Binding {
                                value: Value::Int(index),
                                mutable: false,
                                ty: None,
                            },
                        )]));
                        let result = self.block(body, env);
                        env.scopes.pop();
                        if let Some(result) = result? {
                            return Ok(Some(result));
                        }
                    }
                }
            }
        }
        Ok(None)
    }
    fn expression(&mut self, expr: &Expr, env: &mut Environment) -> Result<Value> {
        self.tick(expr.span)?;
        if self.expression_depth >= 96 {
            return Err(self.error(expr.span, "Expression nesting limit exceeded"));
        }
        self.expression_depth += 1;
        let result = self.expression_inner(expr, env);
        self.expression_depth -= 1;
        result
    }
    fn expression_inner(&mut self, expr: &Expr, env: &mut Environment) -> Result<Value> {
        let span = expr.span;
        Ok(match &expr.kind {
            ExprKind::Int(x) => Value::Int(*x),
            ExprKind::Float(x) => Value::Float(*x),
            ExprKind::Bool(x) => Value::Bool(*x),
            ExprKind::Str(x) => Value::Str(x.as_str().into()),
            ExprKind::Name(name) => env
                .get(name)
                .map(|b| b.value.clone())
                .ok_or_else(|| self.error(span, format!("Unknown local value {name}")))?,
            ExprKind::Tuple(items) | ExprKind::List(items) => {
                if items.len() > MAX_NODES {
                    return Err(self.error(span, "Value collection exceeds node limit"));
                }
                let values: Arc<[Value]> = items
                    .iter()
                    .map(|x| self.expression(x, env))
                    .collect::<Result<Vec<_>>>()?
                    .into();
                if matches!(expr.kind, ExprKind::Tuple(_)) {
                    Value::Tuple(values)
                } else {
                    Value::List(values)
                }
            }
            ExprKind::Unary { op, operand } => {
                let v = self.expression(operand, env)?;
                match (op, v) {
                    (UnaryOp::Not, Value::Bool(x)) => Value::Bool(!x),
                    (UnaryOp::Neg, Value::Int(x)) => Value::Int(
                        x.checked_neg()
                            .ok_or_else(|| self.error(span, "Integer overflow"))?,
                    ),
                    (UnaryOp::Neg, Value::Float(x)) => Value::Float(-x),
                    (UnaryOp::Neg, Value::Tensor(t)) => {
                        Value::Tensor(self.at(span, t.scale(-1.0))?)
                    }
                    _ => return Err(self.error(span, "Invalid unary operand")),
                }
            }
            ExprKind::Binary { op, left, right } => {
                let a = self.expression(left, env)?;
                if *op == BinaryOp::And && matches!(a, Value::Bool(false)) {
                    return Ok(a);
                }
                if *op == BinaryOp::Or && matches!(a, Value::Bool(true)) {
                    return Ok(a);
                }
                let b = self.expression(right, env)?;
                self.binary(*op, a, b, span)?
            }
            ExprKind::Index { value, index } => {
                let v = self.expression(value, env)?;
                let i = self.expression(index, env)?;
                if let Value::Str(tag) = i {
                    let Value::Tuple(items) = v else {
                        return Err(self.error(span, "Named access requires a tuple"));
                    };
                    let mut found = None;
                    for item in items.iter() {
                        self.tick(span)?;
                        if let Value::Tuple(pair) = item
                            && let [Value::Str(name), value] = pair.as_ref()
                            && name == &tag
                        {
                            if found.is_some() {
                                return Err(self.error(span, "Duplicate named field"));
                            }
                            found = Some(value.clone());
                        }
                    }
                    found.ok_or_else(|| self.error(span, format!("Unknown field {tag}")))?
                } else {
                    let i = self.at(span, i.int()).and_then(|v| {
                        usize::try_from(v).map_err(|_| self.error(span, "Negative sequence index"))
                    })?;
                    v.get(i)
                        .ok_or_else(|| self.error(span, "Sequence index outside bounds"))?
                }
            }
            ExprKind::Call { callee, args } => {
                let ExprKind::Name(name) = &callee.kind else {
                    return Err(self.error(span, "Only named functions are callable"));
                };
                if env.get(name).is_some() {
                    return Err(self.error(span, "A local value is not callable"));
                }
                if name == "value_and_grad" {
                    return self.value_and_grad(args, env, span);
                }
                let values = args
                    .iter()
                    .map(|x| self.expression(x, env))
                    .collect::<Result<Vec<_>>>()?;
                if self.functions.contains_key(name) {
                    self.call(name, values, span)?
                } else {
                    self.builtin(name, values, span)?
                }
            }
        })
    }
    fn binary(&self, op: BinaryOp, a: Value, b: Value, span: Span) -> Result<Value> {
        use BinaryOp::*;
        Ok(match (a, b) {
            (Value::Int(a), Value::Int(b)) => match op {
                Add | Sub | Mul | Div => Value::Int(
                    match op {
                        Add => a.checked_add(b),
                        Sub => a.checked_sub(b),
                        Mul => a.checked_mul(b),
                        Div => a.checked_div(b),
                        _ => None,
                    }
                    .ok_or_else(|| self.error(span, "Integer overflow or division by zero"))?,
                ),
                Eq => Value::Bool(a == b),
                Ne => Value::Bool(a != b),
                Lt => Value::Bool(a < b),
                Le => Value::Bool(a <= b),
                Gt => Value::Bool(a > b),
                Ge => Value::Bool(a >= b),
                _ => return Err(self.error(span, "Invalid integer operator")),
            },
            (Value::Float(a), Value::Float(b)) => match op {
                Add => Value::Float(a + b),
                Sub => Value::Float(a - b),
                Mul => Value::Float(a * b),
                Div => Value::Float(a / b),
                Eq => Value::Bool(a == b),
                Ne => Value::Bool(a != b),
                Lt => Value::Bool(a < b),
                Le => Value::Bool(a <= b),
                Gt => Value::Bool(a > b),
                Ge => Value::Bool(a >= b),
                _ => return Err(self.error(span, "Invalid float operator")),
            },
            (Value::Bool(a), Value::Bool(b)) => Value::Bool(match op {
                Eq => a == b,
                Ne => a != b,
                And => a && b,
                Or => a || b,
                _ => return Err(self.error(span, "Invalid boolean operator")),
            }),
            (Value::Str(a), Value::Str(b)) => match op {
                Eq => Value::Bool(a == b),
                Ne => Value::Bool(a != b),
                Add => {
                    if a.len().saturating_add(b.len()) > MAX_OUTPUT {
                        return Err(self.error(span, "String budget exceeded"));
                    }
                    Value::Str(format!("{a}{b}").into())
                }
                _ => return Err(self.error(span, "Invalid string operator")),
            },
            (Value::Tensor(a), Value::Tensor(b)) => Value::Tensor(self.at(
                span,
                match op {
                    Add => a.add(&b),
                    Sub => a.sub(&b),
                    Mul => a.mul(&b),
                    Div => a.div(&b),
                    MatMul => a.matmul(&b),
                    _ => Err("Unsupported tensor operator".into()),
                },
            )?),
            (Value::Tensor(a), Value::Float(b)) => {
                let b = self.at(span, self.context.scalar(b))?;
                Value::Tensor(self.at(
                    span,
                    match op {
                        Add => a.add(&b),
                        Sub => a.sub(&b),
                        Mul => a.mul(&b),
                        Div => a.div(&b),
                        _ => Err("Unsupported tensor/scalar operator".into()),
                    },
                )?)
            }
            (Value::Float(a), Value::Tensor(b)) => {
                let a = self.at(span, self.context.scalar(a))?;
                Value::Tensor(self.at(
                    span,
                    match op {
                        Add => a.add(&b),
                        Sub => a.sub(&b),
                        Mul => a.mul(&b),
                        Div => a.div(&b),
                        _ => Err("Unsupported scalar/tensor operator".into()),
                    },
                )?)
            }
            _ => return Err(self.error(span, "Binary operand kinds do not match")),
        })
    }
    fn emit(&mut self, event: RuntimeEvent, span: Span) -> Result<()> {
        if let Some(observer) = self.observer.as_mut() {
            observer(&event)
                .map_err(|e| Diagnostic::error(self.source, span, "NR-OUTPUT-001", "runtime", e))?;
        }
        Ok(())
    }
    pub(crate) fn validate_boundary(&self, value: &Value, finite: bool, span: Span) -> Result<()> {
        fn visit(
            vm: &Vm<'_, '_, '_>,
            v: &Value,
            finite: bool,
            depth: usize,
            nodes: &mut usize,
            bytes: &mut usize,
            span: Span,
        ) -> Result<()> {
            *nodes += 1;
            if depth > MAX_DEPTH || *nodes > MAX_NODES {
                return Err(vm.error(span, "Resident value exceeds depth/node limits"));
            }
            match v {
                Value::Unit | Value::Bool(_) | Value::Int(_) => {}
                Value::Float(x) => {
                    if !x.is_finite() {
                        return Err(vm.error(span, "Resident scalar must be finite"));
                    }
                }
                Value::Str(x) => {
                    *bytes = bytes.saturating_add(x.len());
                    if *bytes > MAX_OUTPUT {
                        return Err(vm.error(span, "Resident string budget exceeded"));
                    }
                }
                Value::Tensor(t) => {
                    if t.shape()
                        .iter()
                        .try_fold(1usize, |n, d| n.checked_mul(*d))
                        .is_none_or(|n| n > vm.options.max_tensor_elements)
                    {
                        return Err(vm.error(span, "Resident tensor limit exceeded"));
                    }
                    if finite && t.dtype() == DType::F32 {
                        vm.at(span, ensure_finite(t))?;
                    }
                }
                Value::Tuple(xs) | Value::List(xs) => {
                    for x in xs.iter() {
                        visit(vm, x, finite, depth + 1, nodes, bytes, span)?;
                    }
                }
                Value::Range(_) => return Err(vm.error(span, "Range cannot be retained as state")),
            }
            Ok(())
        }
        visit(self, value, finite, 0, &mut 0, &mut 0, span)
    }
}
fn assignment_contract(old: &Value, new: &Value, depth: usize) -> std::result::Result<(), String> {
    if depth > MAX_DEPTH {
        return Err("Assignment value exceeds depth limit".into());
    }
    match (old, new) {
        (Value::Tensor(a), Value::Tensor(b))
            if a.shape() == b.shape() && a.dtype() == b.dtype() =>
        {
            Ok(())
        }
        (Value::Tuple(a), Value::Tuple(b)) | (Value::List(a), Value::List(b))
            if a.len() == b.len() =>
        {
            for (a, b) in a.iter().zip(b.iter()) {
                assignment_contract(a, b, depth + 1)?;
            }
            Ok(())
        }
        (Value::Unit, Value::Unit)
        | (Value::Int(_), Value::Int(_))
        | (Value::Float(_), Value::Float(_))
        | (Value::Bool(_), Value::Bool(_))
        | (Value::Str(_), Value::Str(_)) => Ok(()),
        _ => Err(
            "Assignment changes the inferred value kind, structure, tensor shape or dtype".into(),
        ),
    }
}
pub(super) fn scalar(t: &Tensor) -> std::result::Result<f32, String> {
    if !t.shape().is_empty() {
        return Err("Expected a rank-zero scalar Tensor".into());
    }
    match t.read()? {
        HostData::F32(v) if v.len() == 1 => Ok(v[0]),
        _ => Err("Expected f32 scalar Tensor".into()),
    }
}
pub(super) fn ensure_finite(t: &Tensor) -> std::result::Result<(), String> {
    if scalar(&t.all_finite()?)? == 1.0 {
        Ok(())
    } else {
        Err("Non-finite portable tensor".into())
    }
}
pub(crate) fn validate_program(source: &Source, program: &Program) -> Result<()> {
    fn expr(source: &Source, e: &Expr, functions: &HashMap<&str, ()>, depth: usize) -> Result<()> {
        if depth > 128 {
            return Err(Diagnostic::error(
                source,
                e.span,
                "NR-PORTABLE-002",
                "check",
                "Expression nesting limit exceeded",
            ));
        }
        match &e.kind {
            ExprKind::Call { callee, args } => {
                let ExprKind::Name(name) = &callee.kind else {
                    return Err(Diagnostic::error(
                        source,
                        e.span,
                        "NR-PORTABLE-002",
                        "check",
                        "Portable calls require a named function",
                    ));
                };
                if !functions.contains_key(name.as_str()) && !ops::supported(name) {
                    return Err(Diagnostic::error(
                        source,
                        e.span,
                        "NR-PORTABLE-002",
                        "check",
                        format!(
                            "Portable execution does not support {name}; no CPU fallback is performed"
                        ),
                    ));
                }
                for a in args {
                    expr(source, a, functions, depth + 1)?;
                }
            }
            ExprKind::Tuple(xs) | ExprKind::List(xs) => {
                for x in xs {
                    expr(source, x, functions, depth + 1)?;
                }
            }
            ExprKind::Unary { operand, .. } => expr(source, operand, functions, depth + 1)?,
            ExprKind::Binary { left, right, .. }
            | ExprKind::Index {
                value: left,
                index: right,
            } => {
                expr(source, left, functions, depth + 1)?;
                expr(source, right, functions, depth + 1)?;
            }
            _ => {}
        }
        Ok(())
    }
    fn stmts(
        source: &Source,
        xs: &[Stmt],
        functions: &HashMap<&str, ()>,
        depth: usize,
    ) -> Result<()> {
        if depth > 32 {
            return Err(Diagnostic::external(
                "NR-PORTABLE-002",
                "check",
                "Block nesting limit exceeded",
            ));
        }
        for s in xs {
            match &s.kind {
                StmtKind::Let { value, .. }
                | StmtKind::Assign { value, .. }
                | StmtKind::Expr(value) => expr(source, value, functions, 0)?,
                StmtKind::Return(Some(value)) => expr(source, value, functions, 0)?,
                StmtKind::If {
                    condition,
                    then_body,
                    else_body,
                } => {
                    expr(source, condition, functions, 0)?;
                    stmts(source, then_body, functions, depth + 1)?;
                    stmts(source, else_body, functions, depth + 1)?;
                }
                StmtKind::For { iter, body, .. } => {
                    expr(source, iter, functions, 0)?;
                    stmts(source, body, functions, depth + 1)?;
                }
                _ => {}
            }
        }
        Ok(())
    }
    let functions = program
        .functions
        .iter()
        .map(|f| (f.name.as_str(), ()))
        .collect();
    for f in &program.functions {
        stmts(source, &f.body, &functions, 0)?;
    }
    Ok(())
}
