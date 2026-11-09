use std::collections::{HashMap, HashSet};

use serde::Serialize;
use serde_json::{Value, json};

use crate::ast::*;
use crate::diagnostics::{Diagnostic, Source, SourceSpan, Span};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum CheckStatus {
    Verified,
    Guarded,
    Invalid,
    Unsupported,
}

#[derive(Clone, Debug, Serialize)]
pub struct Guard {
    pub kind: String,
    pub span: SourceSpan,
    pub requirement: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct CheckResult {
    pub status: CheckStatus,
    pub diagnostics: Vec<Diagnostic>,
    pub guards: Vec<Guard>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Dim {
    Known(usize),
    Symbol(String),
    Dynamic(u64),
    Broadcast(Box<Dim>, Box<Dim>),
}

impl Dim {
    fn description(&self) -> String {
        match self {
            Self::Known(n) => n.to_string(),
            Self::Symbol(n) => n.clone(),
            Self::Dynamic(n) => format!("?{n}"),
            Self::Broadcast(a, b) => format!("broadcast({}, {})", a.description(), b.description()),
        }
    }
    fn value(&self) -> Value {
        match self {
            Self::Known(n) => json!(n),
            _ => json!(self.description()),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Ty {
    Bool,
    Int,
    Float,
    Str,
    Unit,
    Tensor(Vec<Dim>),
    Tuple(Vec<Ty>),
    List(Vec<Ty>),
    Range,
    Dataset { features: Dim, targets: Dim },
    Error,
}

impl Ty {
    fn value(&self) -> Value {
        match self {
            Self::Tensor(dims) => json!({"type":"Tensor", "dtype":"f32", "device":"cpu",
                "shape":dims.iter().map(Dim::value).collect::<Vec<_>>()}),
            Self::Tuple(items) => {
                json!({"type":"tuple", "items":items.iter().map(Ty::value).collect::<Vec<_>>()})
            }
            Self::List(items) => {
                json!({"type":"list", "items":items.iter().map(Ty::value).collect::<Vec<_>>()})
            }
            Self::Dataset { features, targets } => json!({
                "type":"Dataset", "feature_count":features.value(), "target_count":targets.value(),
            }),
            other => json!({"type": match other {
                Self::Bool=>"bool", Self::Int=>"i64", Self::Float=>"f32", Self::Str=>"str",
                Self::Unit=>"unit", Self::Range=>"range", _=>"error",
            }}),
        }
    }
    fn parameters(&self) -> bool {
        match self {
            Self::Tensor(_) => true,
            Self::Tuple(items) => {
                !items.is_empty() && items.iter().all(|t| matches!(t, Ty::Tensor(_)))
            }
            _ => false,
        }
    }
}

#[derive(Clone)]
struct Signature {
    params: Vec<Ty>,
    result: Ty,
}

#[derive(Clone)]
struct Binding {
    declared: Ty,
    current: Ty,
    mutable: bool,
    inferred: bool,
}

type Environment = Vec<HashMap<String, Binding>>;

#[derive(Clone, Debug)]
enum Requirement {
    Equal(Dim, Dim),
    Broadcast(Dim, Dim),
    Numel(Vec<Dim>, Vec<Dim>),
    Nonempty(Vec<Dim>),
    Dimension,
}

#[derive(Clone, Debug)]
struct Obligation {
    requirement: Requirement,
}

struct Checker<'a> {
    source: &'a Source,
    program: &'a Program,
    functions: HashMap<String, usize>,
    signatures: Vec<Signature>,
    states: Vec<u8>,
    obligations: Vec<Vec<Obligation>>,
    current_function: Option<usize>,
    diagnostics: Vec<Diagnostic>,
    guards: Vec<Guard>,
    invalid: bool,
    unsupported: bool,
    next_dimension: u64,
    emitted: HashSet<(String, usize, usize, String)>,
    emitted_guards: HashSet<(usize, usize, String)>,
    analysis_depth: usize,
}

fn display_name(name: &str) -> &str {
    name.rsplit("::").next().unwrap_or(name)
}

pub fn check(source: &Source, program: &Program) -> CheckResult {
    if !program.imports.is_empty() {
        return CheckResult {
            status: CheckStatus::Unsupported,
            diagnostics: program.imports.iter().map(|import| Diagnostic::error(
                source, import.span, "NR-UNSUPPORTED-014", "resolve",
                "Unresolved imports require the module loader; use modules::load before check",
            )).collect(),
            guards: Vec::new(),
        };
    }
    let mut checker = Checker {
        source,
        program,
        functions: HashMap::new(),
        signatures: Vec::new(),
        states: vec![0; program.functions.len()],
        obligations: vec![Vec::new(); program.functions.len()],
        current_function: None,
        diagnostics: Vec::new(),
        guards: Vec::new(),
        invalid: false,
        unsupported: false,
        next_dimension: 0,
        emitted: HashSet::new(),
        emitted_guards: HashSet::new(),
        analysis_depth: 0,
    };
    checker.declare_functions();
    for index in 0..program.functions.len() {
        checker.function(index);
    }
    let status = if checker.invalid {
        CheckStatus::Invalid
    } else if checker.unsupported {
        CheckStatus::Unsupported
    } else if checker.guards.is_empty() {
        CheckStatus::Verified
    } else {
        CheckStatus::Guarded
    };
    CheckResult {
        status,
        diagnostics: checker.diagnostics,
        guards: checker.guards,
    }
}

impl Checker<'_> {
    fn error(
        &mut self,
        span: Span,
        code: &str,
        message: impl Into<String>,
        expected: Option<Value>,
        actual: Option<Value>,
    ) {
        let message = message.into();
        if code.starts_with("NR-UNSUPPORTED-") {
            self.unsupported = true;
        } else {
            self.invalid = true;
        }
        if !self
            .emitted
            .insert((code.into(), span.start, span.end, message.clone()))
        {
            return;
        }
        let phase = if code.starts_with("NR-NAME-") {
            "resolve"
        } else {
            "check"
        };
        let mut diagnostic = Diagnostic::error(self.source, span, code, phase, message);
        diagnostic.expected = expected;
        diagnostic.actual = actual;
        self.diagnostics.push(diagnostic);
    }

    fn type_error(&mut self, span: Span, expected: &Ty, actual: &Ty, message: &str) {
        if *expected != Ty::Error && *actual != Ty::Error {
            self.error(
                span,
                "NR-TYPE-001",
                message,
                Some(expected.value()),
                Some(actual.value()),
            );
        }
    }

    fn dynamic(&mut self) -> Dim {
        let id = self.next_dimension;
        self.next_dimension += 1;
        Dim::Dynamic(id)
    }

    fn lower_type(&mut self, ty: &TypeAst, symbols: &HashMap<String, Dim>) -> Ty {
        match &ty.kind {
            TypeKind::Named(name) => match name.as_str() {
                "bool" => Ty::Bool,
                "i64" => Ty::Int,
                "f32" => Ty::Float,
                "str" => Ty::Str,
                "unit" => Ty::Unit,
                "Dataset" => Ty::Dataset {
                    features: self.dynamic(),
                    targets: self.dynamic(),
                },
                "i8" | "i16" | "i32" | "u8" | "u16" | "u32" | "u64" | "f16" | "f64" => {
                    self.error(
                        ty.span,
                        "NR-UNSUPPORTED-001",
                        format!("Type {name} is outside the implemented type set"),
                        None,
                        None,
                    );
                    Ty::Error
                }
                _ => {
                    self.error(
                        ty.span,
                        "NR-TYPE-002",
                        format!("Unknown type {name}"),
                        None,
                        None,
                    );
                    Ty::Error
                }
            },
            TypeKind::Tuple(items) => {
                Ty::Tuple(items.iter().map(|t| self.lower_type(t, symbols)).collect())
            }
            TypeKind::Tensor { dtype, dims } => {
                if dtype != "f32" {
                    self.error(
                        ty.span,
                        "NR-UNSUPPORTED-002",
                        format!("Tensor dtype {dtype} is not implemented; use f32"),
                        None,
                        None,
                    );
                    return Ty::Error;
                }
                let mut result = Vec::new();
                for dim in dims {
                    result.push(match dim {
                        DimAst::Known(n) => Dim::Known(*n),
                        DimAst::Dynamic => self.dynamic(),
                        DimAst::Symbol(name) => match symbols.get(name) {
                            Some(dim) => dim.clone(),
                            None => {
                                self.error(
                                    ty.span,
                                    "NR-NAME-002",
                                    format!("Unbound shape parameter {name}"),
                                    None,
                                    None,
                                );
                                self.dynamic()
                            }
                        },
                    });
                }
                Ty::Tensor(result)
            }
        }
    }

    fn declare_functions(&mut self) {
        for index in 0..self.program.functions.len() {
            let function = self.program.functions[index].clone();
            if self
                .functions
                .insert(function.name.clone(), index)
                .is_some()
                || builtin(&function.name)
            {
                self.error(
                    function.span,
                    "NR-NAME-003",
                    format!(
                        "Duplicate or reserved function name {}",
                        display_name(&function.name)
                    ),
                    None,
                    None,
                );
            }
        }
        for index in 0..self.program.functions.len() {
            let function = self.program.functions[index].clone();
            let mut symbols = HashMap::new();
            for name in &function.shape_params {
                if symbols
                    .insert(name.clone(), Dim::Symbol(format!("{}::{name}", index)))
                    .is_some()
                {
                    self.error(
                        function.span,
                        "NR-NAME-004",
                        format!("Duplicate shape parameter {name}"),
                        None,
                        None,
                    );
                }
            }
            let mut names = HashSet::new();
            let mut params = Vec::new();
            for param in &function.params {
                if !names.insert(param.name.clone()) {
                    self.error(
                        param.span,
                        "NR-NAME-005",
                        format!("Duplicate parameter {}", param.name),
                        None,
                        None,
                    );
                }
                params.push(self.lower_type(&param.ty, &symbols));
            }
            let result = self.lower_type(&function.return_type, &symbols);
            for (name, dim) in &symbols {
                if contains_dim(&result, dim) && !params.iter().any(|ty| contains_dim(ty, dim)) {
                    self.error(
                        function.return_type.span,
                        "NR-SHAPE-002",
                        format!("Return shape parameter {name} must be bound by an input"),
                        None,
                        None,
                    );
                }
            }
            self.signatures.push(Signature { params, result });
        }
    }

    fn symbols_for(&self, index: usize) -> HashMap<String, Dim> {
        self.program.functions[index]
            .shape_params
            .iter()
            .map(|n| (n.clone(), Dim::Symbol(format!("{index}::{n}"))))
            .collect()
    }

    fn function(&mut self, index: usize) {
        if self.states[index] == 2 {
            return;
        }
        if self.states[index] == 1 {
            self.error(
                self.program.functions[index].span,
                "NR-UNSUPPORTED-003",
                "Recursive functions are outside the initial execution contract",
                None,
                None,
            );
            return;
        }
        if self.analysis_depth >= 64 {
            self.error(
                self.program.functions[index].span,
                "NR-UNSUPPORTED-013",
                "Function call graph exceeds the prototype analysis depth limit of 64",
                None,
                None,
            );
            return;
        }
        self.analysis_depth += 1;
        self.states[index] = 1;
        let previous = self.current_function.replace(index);
        let function = self.program.functions[index].clone();
        let signature = self.signatures[index].clone();
        let mut env = vec![HashMap::new()];
        for (param, ty) in function.params.iter().zip(&signature.params) {
            env[0].insert(
                param.name.clone(),
                Binding {
                    declared: ty.clone(),
                    current: ty.clone(),
                    mutable: false,
                    inferred: false,
                },
            );
        }
        let returns = self.block(&function.body, &mut env, &signature.result);
        if signature.result != Ty::Unit && signature.result != Ty::Error && !returns {
            self.error(
                function.span,
                "NR-TYPE-003",
                format!(
                    "Function {} does not return a value on every path",
                    display_name(&function.name)
                ),
                Some(signature.result.value()),
                Some(Ty::Unit.value()),
            );
        }
        self.states[index] = 2;
        self.current_function = previous;
        self.analysis_depth -= 1;
    }

    fn block(&mut self, statements: &[Stmt], env: &mut Environment, result: &Ty) -> bool {
        let mut returns = false;
        for stmt in statements {
            let this_returns = self.statement(stmt, env, result);
            returns |= this_returns;
        }
        returns
    }

    fn statement(&mut self, stmt: &Stmt, env: &mut Environment, result: &Ty) -> bool {
        match &stmt.kind {
            StmtKind::Let {
                pattern,
                ty,
                value,
                mutable,
            } => {
                let actual = self.expr(value, env);
                let declared = match ty {
                    Some(ty) => {
                        let symbols = self
                            .current_function
                            .map(|i| self.symbols_for(i))
                            .unwrap_or_default();
                        let expected = self.lower_type(ty, &symbols);
                        self.compatible(&expected, &actual, value.span);
                        expected
                    }
                    None => actual.clone(),
                };
                self.bind_pattern(
                    pattern,
                    &declared,
                    &actual,
                    (*mutable, ty.is_none()),
                    stmt.span,
                    env,
                );
                false
            }
            StmtKind::Assign { name, value } => {
                let actual = self.expr(value, env);
                let frame = env.iter().rposition(|scope| scope.contains_key(name));
                if let Some(frame) = frame {
                    let binding = env[frame][name].clone();
                    if !binding.mutable {
                        self.error(
                            stmt.span,
                            "NR-TYPE-004",
                            format!(
                                "Cannot reassign immutable binding {name}; declare it with var"
                            ),
                            None,
                            None,
                        );
                    }
                    if binding.inferred {
                        self.inferred_assignment(&binding.declared, &actual, value.span);
                    } else {
                        self.compatible(&binding.declared, &actual, value.span);
                    }
                    env[frame].get_mut(name).unwrap().current = actual;
                } else {
                    self.error(
                        stmt.span,
                        "NR-NAME-001",
                        format!("Unknown binding {name}"),
                        None,
                        None,
                    );
                }
                false
            }
            StmtKind::Expr(expr) => {
                self.expr(expr, env);
                false
            }
            StmtKind::Return(value) => {
                let actual = value
                    .as_ref()
                    .map(|v| self.expr(v, env))
                    .unwrap_or(Ty::Unit);
                self.compatible(result, &actual, stmt.span);
                true
            }
            StmtKind::If {
                condition,
                then_body,
                else_body,
            } => {
                let condition_ty = self.expr(condition, env);
                self.compatible(&Ty::Bool, &condition_ty, condition.span);
                let mut then_env = env.clone();
                then_env.push(HashMap::new());
                let a = self.block(then_body, &mut then_env, result);
                then_env.pop();
                let mut else_env = env.clone();
                else_env.push(HashMap::new());
                let b = self.block(else_body, &mut else_env, result);
                else_env.pop();
                if a && !b {
                    *env = else_env;
                } else if b && !a {
                    *env = then_env;
                } else {
                    self.merge_environments(env, &then_env, &else_env);
                }
                a && b
            }
            StmtKind::For { name, iter, body } => {
                let iterator = self.expr(iter, env);
                let item = match &iterator {
                    Ty::Range => Ty::Int,
                    Ty::Dataset { features, targets } => {
                        let batch = self.dynamic();
                        Ty::Tuple(vec![
                            Ty::Tensor(vec![batch.clone(), features.clone()]),
                            Ty::Tensor(vec![batch, targets.clone()]),
                        ])
                    }
                    Ty::Error => Ty::Error,
                    other => {
                        self.error(
                            iter.span,
                            "NR-TYPE-010",
                            "for requires range or Dataset",
                            Some(json!({"types":["range", "Dataset"]})),
                            Some(other.value()),
                        );
                        Ty::Error
                    }
                };
                let before = env.clone();
                let mut after = env.clone();
                // A later iteration observes assignments made by an earlier one.
                // Rechecking only the first iteration's refined shapes is unsound.
                for scope in &mut after {
                    for binding in scope.values_mut() {
                        if binding.mutable {
                            binding.current = if binding.inferred {
                                binding.declared.clone()
                            } else {
                                self.fresh_dynamic_type(&binding.declared)
                            };
                        }
                    }
                }
                after.push(HashMap::new());
                after.last_mut().unwrap().insert(
                    name.clone(),
                    Binding {
                        declared: item.clone(),
                        current: item,
                        mutable: false,
                        inferred: true,
                    },
                );
                self.block(body, &mut after, result);
                after.pop();
                self.merge_environments(env, &before, &after);
                false
            }
        }
    }

    fn merge_environments(
        &mut self,
        out: &mut Environment,
        left: &Environment,
        right: &Environment,
    ) {
        for (index, scope) in out.iter_mut().enumerate() {
            for (name, binding) in scope {
                if let (Some(a), Some(b)) = (left[index].get(name), right[index].get(name)) {
                    binding.current = self.join(&a.current, &b.current);
                }
            }
        }
    }

    fn join(&mut self, a: &Ty, b: &Ty) -> Ty {
        if a == b {
            return a.clone();
        }
        match (a, b) {
            (Ty::Tensor(a), Ty::Tensor(b)) if a.len() == b.len() => Ty::Tensor(
                a.iter()
                    .zip(b)
                    .map(|(a, b)| if a == b { a.clone() } else { self.dynamic() })
                    .collect(),
            ),
            (Ty::Tuple(a), Ty::Tuple(b)) if a.len() == b.len() => {
                Ty::Tuple(a.iter().zip(b).map(|(a, b)| self.join(a, b)).collect())
            }
            (
                Ty::Dataset {
                    features: af,
                    targets: at,
                },
                Ty::Dataset {
                    features: bf,
                    targets: bt,
                },
            ) => Ty::Dataset {
                features: if af == bf { af.clone() } else { self.dynamic() },
                targets: if at == bt { at.clone() } else { self.dynamic() },
            },
            _ => Ty::Error,
        }
    }

    fn fresh_dynamic_type(&mut self, ty: &Ty) -> Ty {
        match ty {
            Ty::Tensor(shape) => Ty::Tensor(
                shape
                    .iter()
                    .map(|dim| {
                        if matches!(dim, Dim::Dynamic(_)) {
                            self.dynamic()
                        } else {
                            dim.clone()
                        }
                    })
                    .collect(),
            ),
            Ty::Tuple(items) => Ty::Tuple(
                items
                    .iter()
                    .map(|item| self.fresh_dynamic_type(item))
                    .collect(),
            ),
            Ty::Dataset { features, targets } => Ty::Dataset {
                features: if matches!(features, Dim::Dynamic(_)) {
                    self.dynamic()
                } else {
                    features.clone()
                },
                targets: if matches!(targets, Dim::Dynamic(_)) {
                    self.dynamic()
                } else {
                    targets.clone()
                },
            },
            other => other.clone(),
        }
    }

    fn bind_pattern(
        &mut self,
        pattern: &Pattern,
        declared: &Ty,
        actual: &Ty,
        binding_mode: (bool, bool),
        span: Span,
        env: &mut Environment,
    ) {
        let (mutable, inferred) = binding_mode;
        match pattern {
            Pattern::Name(name) => {
                let scope = env.last_mut().unwrap();
                if scope.contains_key(name) {
                    self.error(
                        span,
                        "NR-NAME-006",
                        format!("Binding {name} is already declared in this scope"),
                        None,
                        None,
                    );
                }
                scope.insert(
                    name.clone(),
                    Binding {
                        declared: declared.clone(),
                        current: actual.clone(),
                        mutable,
                        inferred,
                    },
                );
            }
            Pattern::Tuple(patterns) => {
                if let (Ty::Tuple(ds), Ty::Tuple(xs)) = (declared, actual)
                    && patterns.len() == xs.len()
                    && ds.len() == xs.len()
                {
                    for ((pattern, declared), actual) in patterns.iter().zip(ds).zip(xs) {
                        self.bind_pattern(
                            pattern,
                            declared,
                            actual,
                            (mutable, inferred),
                            span,
                            env,
                        );
                    }
                    return;
                }
                if *actual != Ty::Error {
                    self.error(
                        span,
                        "NR-TYPE-005",
                        "Tuple destructuring requires a tuple of the same length",
                        Some(json!({"tuple_length":patterns.len()})),
                        Some(actual.value()),
                    );
                }
                for pattern in patterns {
                    self.bind_pattern(
                        pattern,
                        &Ty::Error,
                        &Ty::Error,
                        (mutable, inferred),
                        span,
                        env,
                    );
                }
            }
        }
    }

    fn expr(&mut self, expr: &Expr, env: &mut Environment) -> Ty {
        match &expr.kind {
            ExprKind::Int(_) => Ty::Int,
            ExprKind::Float(_) => Ty::Float,
            ExprKind::Bool(_) => Ty::Bool,
            ExprKind::Str(_) => Ty::Str,
            ExprKind::Name(name) => {
                if let Some(binding) = env.iter().rev().find_map(|scope| scope.get(name)) {
                    binding.current.clone()
                } else if self.functions.contains_key(name) || builtin(name) {
                    self.error(expr.span, "NR-UNSUPPORTED-004", "First-class function values are not implemented; call a named function directly", None, None);
                    Ty::Error
                } else {
                    self.error(
                        expr.span,
                        "NR-NAME-001",
                        format!("Unknown name {}", display_name(name)),
                        None,
                        None,
                    );
                    Ty::Error
                }
            }
            ExprKind::Tuple(items) => Ty::Tuple(items.iter().map(|e| self.expr(e, env)).collect()),
            ExprKind::List(items) => Ty::List(items.iter().map(|e| self.expr(e, env)).collect()),
            ExprKind::Unary { op, operand } => {
                let ty = self.expr(operand, env);
                match op {
                    UnaryOp::Not => {
                        self.compatible(&Ty::Bool, &ty, operand.span);
                        Ty::Bool
                    }
                    UnaryOp::Neg
                        if matches!(ty, Ty::Int | Ty::Float | Ty::Tensor(_) | Ty::Error) =>
                    {
                        ty
                    }
                    _ => {
                        self.type_error(
                            expr.span,
                            &Ty::Float,
                            &ty,
                            "Unary negation requires a number or Tensor",
                        );
                        Ty::Error
                    }
                }
            }
            ExprKind::Binary { op, left, right } => {
                let a = self.expr(left, env);
                let b = self.expr(right, env);
                self.binary(*op, &a, &b, expr.span)
            }
            ExprKind::Call { callee, args } => self.call(callee, args, expr.span, env),
            ExprKind::Index { value, index } => {
                let ty = self.expr(value, env);
                let index_ty = self.expr(index, env);
                self.compatible(&Ty::Int, &index_ty, index.span);
                match ty {
                    Ty::Tuple(items) | Ty::List(items) => {
                        if let Some(i) = constant_int(index) {
                            if i < 0 || i as usize >= items.len() {
                                self.error(
                                    index.span,
                                    "NR-TYPE-006",
                                    "Collection index is out of bounds",
                                    Some(json!({"length":items.len()})),
                                    Some(json!({"index":i})),
                                );
                                Ty::Error
                            } else {
                                items[i as usize].clone()
                            }
                        } else if matches!(&value.kind, ExprKind::List(_))
                            && !items.is_empty()
                            && items.iter().all(|t| t == &items[0])
                        {
                            items[0].clone()
                        } else {
                            self.error(index.span, "NR-UNSUPPORTED-005", "An index into a tuple or literal collection must be a constant integer", None, None);
                            Ty::Error
                        }
                    }
                    Ty::Error => Ty::Error,
                    _ => {
                        self.error(value.span, "NR-UNSUPPORTED-006", "Only tuple and list indexing is implemented; Tensor indexing is not implemented", None, Some(ty.value()));
                        Ty::Error
                    }
                }
            }
        }
    }

    fn binary(&mut self, op: BinaryOp, a: &Ty, b: &Ty, span: Span) -> Ty {
        use BinaryOp::*;
        if *a == Ty::Error || *b == Ty::Error {
            return Ty::Error;
        }
        match op {
            And | Or => {
                self.compatible(&Ty::Bool, a, span);
                self.compatible(&Ty::Bool, b, span);
                Ty::Bool
            }
            Eq | Ne | Lt | Le | Gt | Ge => {
                let valid = a == b
                    && (matches!(a, Ty::Int | Ty::Float)
                        || matches!(op, Eq | Ne) && matches!(a, Ty::Bool | Ty::Str));
                if !valid {
                    self.type_error(span, a, b, "Comparisons require matching scalar types; Tensor comparisons are not implemented");
                }
                Ty::Bool
            }
            MatMul => {
                if let (Ty::Tensor(left), Ty::Tensor(right)) = (a, b) {
                    if left.len() != 2 || right.len() != 2 {
                        self.error(
                            span,
                            "NR-SHAPE-001",
                            "Matrix multiplication requires two rank-two Tensors",
                            Some(json!({"ranks":[2,2]})),
                            Some(json!({"ranks":[left.len(),right.len()]})),
                        );
                        Ty::Error
                    } else {
                        self.require(Requirement::Equal(left[1].clone(), right[0].clone()), span);
                        Ty::Tensor(vec![left[0].clone(), right[1].clone()])
                    }
                } else {
                    self.type_error(
                        span,
                        &Ty::Tensor(vec![]),
                        if !matches!(a, Ty::Tensor(_)) { a } else { b },
                        "Matrix multiplication requires Tensor operands",
                    );
                    Ty::Error
                }
            }
            Add | Sub | Mul | Div => match (a, b) {
                (Ty::Int, Ty::Int) => Ty::Int,
                (Ty::Float, Ty::Float) => Ty::Float,
                (Ty::Tensor(a), Ty::Tensor(b)) => Ty::Tensor(self.broadcast(a, b, span)),
                (Ty::Tensor(a), Ty::Float) | (Ty::Float, Ty::Tensor(a)) => Ty::Tensor(a.clone()),
                _ => {
                    self.type_error(span, a, b, "Arithmetic requires matching numeric types or Tensor/f32 operands; convert i64 explicitly");
                    Ty::Error
                }
            },
        }
    }

    fn compatible(&mut self, expected: &Ty, actual: &Ty, span: Span) {
        if *expected == Ty::Error || *actual == Ty::Error {
            return;
        }
        match (expected, actual) {
            (Ty::Tensor(a), Ty::Tensor(b)) if a.len() == b.len() => {
                for (a, b) in a.iter().zip(b) {
                    if !matches!(a, Dim::Dynamic(_)) {
                        self.require(Requirement::Equal(a.clone(), b.clone()), span);
                    }
                }
            }
            (Ty::Tuple(a), Ty::Tuple(b)) if a.len() == b.len() => {
                for (a, b) in a.iter().zip(b) {
                    self.compatible(a, b, span);
                }
            }
            (
                Ty::Dataset {
                    features: af,
                    targets: at,
                },
                Ty::Dataset {
                    features: bf,
                    targets: bt,
                },
            ) => {
                for (expected, actual) in [(af, bf), (at, bt)] {
                    if !matches!(expected, Dim::Dynamic(_)) {
                        self.require(Requirement::Equal(expected.clone(), actual.clone()), span);
                    }
                }
            }
            _ if expected == actual => {}
            _ => self.type_error(
                span,
                expected,
                actual,
                "Value does not satisfy the declared type",
            ),
        }
    }

    fn inferred_assignment(&mut self, expected: &Ty, actual: &Ty, span: Span) {
        match (expected, actual) {
            (
                Ty::Dataset {
                    features: af,
                    targets: at,
                },
                Ty::Dataset {
                    features: bf,
                    targets: bt,
                },
            ) => {
                self.require(Requirement::Equal(af.clone(), bf.clone()), span);
                self.require(Requirement::Equal(at.clone(), bt.clone()), span);
            }
            (Ty::Tensor(a), Ty::Tensor(b)) if a.len() == b.len() => {
                for (a, b) in a.iter().zip(b) {
                    self.require(Requirement::Equal(a.clone(), b.clone()), span);
                }
            }
            (Ty::Tuple(a), Ty::Tuple(b)) | (Ty::List(a), Ty::List(b)) if a.len() == b.len() => {
                for (a, b) in a.iter().zip(b) {
                    self.inferred_assignment(a, b, span);
                }
            }
            _ => self.compatible(expected, actual, span),
        }
    }

    fn broadcast(&mut self, a: &[Dim], b: &[Dim], span: Span) -> Vec<Dim> {
        let rank = a.len().max(b.len());
        let mut result = Vec::new();
        for i in 0..rank {
            let left = if i + a.len() >= rank {
                a[i + a.len() - rank].clone()
            } else {
                Dim::Known(1)
            };
            let right = if i + b.len() >= rank {
                b[i + b.len() - rank].clone()
            } else {
                Dim::Known(1)
            };
            let dim = if left == right || right == Dim::Known(1) {
                left
            } else if left == Dim::Known(1) {
                right
            } else {
                self.require(Requirement::Broadcast(left.clone(), right.clone()), span);
                match (&left, &right) {
                    (Dim::Known(_), _) => left,
                    (_, Dim::Known(_)) => right,
                    _ => Dim::Broadcast(Box::new(left), Box::new(right)),
                }
            };
            result.push(dim);
        }
        result
    }

    fn require(&mut self, requirement: Requirement, span: Span) {
        let (valid, kind, description, expected, actual) = match &requirement {
            Requirement::Equal(a, b) => (
                if a == b {
                    Some(true)
                } else if let (Dim::Known(a), Dim::Known(b)) = (a, b) {
                    Some(a == b)
                } else {
                    None
                },
                "dimension_equality",
                format!("{} == {}", a.description(), b.description()),
                json!({"dimension":a.value()}),
                json!({"dimension":b.value()}),
            ),
            Requirement::Broadcast(a, b) => (
                if a == b || *a == Dim::Known(1) || *b == Dim::Known(1) {
                    Some(true)
                } else if let (Dim::Known(a), Dim::Known(b)) = (a, b) {
                    Some(a == b || *a == 1 || *b == 1)
                } else {
                    None
                },
                "broadcast",
                format!(
                    "{} == {} or {} == 1 or {} == 1",
                    a.description(),
                    b.description(),
                    a.description(),
                    b.description()
                ),
                json!({"broadcastable_with":a.value()}),
                json!({"dimension":b.value()}),
            ),
            Requirement::Numel(a, b) => {
                let av = numel(a);
                let bv = numel(b);
                let mut ac = a.iter().map(Dim::description).collect::<Vec<_>>();
                ac.sort();
                let mut bc = b.iter().map(Dim::description).collect::<Vec<_>>();
                bc.sort();
                (
                    if ac == bc {
                        Some(true)
                    } else {
                        av.zip(bv).map(|(a, b)| a == b)
                    },
                    "numel",
                    format!(
                        "numel({}) == numel({})",
                        shape_description(a),
                        shape_description(b)
                    ),
                    json!({"shape":a.iter().map(Dim::value).collect::<Vec<_>>(),"numel":av}),
                    json!({"shape":b.iter().map(Dim::value).collect::<Vec<_>>(),"numel":bv}),
                )
            }
            Requirement::Nonempty(shape) => (
                if shape.contains(&Dim::Known(0)) {
                    Some(false)
                } else if shape.iter().all(|d| matches!(d, Dim::Known(_))) {
                    Some(true)
                } else {
                    None
                },
                "nonempty_reduction",
                format!("numel({}) > 0", shape_description(shape)),
                json!({"minimum_numel":1}),
                json!({"shape":shape.iter().map(Dim::value).collect::<Vec<_>>()}),
            ),
            Requirement::Dimension => (
                None,
                "dimension",
                "Tensor dimensions are nonnegative integers".into(),
                json!({"minimum":0}),
                json!({"value":"runtime i64"}),
            ),
        };
        match valid {
            Some(true) => {}
            Some(false) => self.error(
                span,
                "NR-SHAPE-001",
                format!("Tensor shape constraint is not satisfied: {description}"),
                Some(expected),
                Some(actual),
            ),
            None => {
                if let Some(index) = self.current_function {
                    self.obligations[index].push(Obligation { requirement });
                }
                if self
                    .emitted_guards
                    .insert((span.start, span.end, description.clone()))
                {
                    self.guards.push(Guard {
                        kind: kind.into(),
                        span: self.source.source_span(span),
                        requirement: description,
                    });
                }
            }
        }
    }

    fn data_width(&mut self, expr: &Expr) -> Dim {
        let ExprKind::Str(columns) = &expr.kind else {
            return self.dynamic();
        };
        let mut seen = HashSet::new();
        let names: Vec<_> = columns.split(',').map(str::trim).collect();
        if names.iter().any(|name| name.is_empty()) {
            self.error(
                expr.span,
                "NR-DATA-102",
                "Dataset column selections must contain nonempty comma-separated names",
                None,
                None,
            );
        }
        for name in &names {
            if !seen.insert(*name) {
                self.error(
                    expr.span,
                    "NR-DATA-103",
                    format!("Dataset column {name} is selected more than once"),
                    None,
                    None,
                );
            }
        }
        Dim::Known(names.len())
    }

    fn arity(&mut self, name: &str, actual: usize, expected: usize, span: Span) -> bool {
        if actual == expected {
            true
        } else {
            self.error(
                span,
                "NR-TYPE-007",
                format!(
                    "{} expects {expected} argument(s), got {actual}",
                    display_name(name)
                ),
                Some(json!({"arguments":expected})),
                Some(json!({"arguments":actual})),
            );
            false
        }
    }

    fn tensor_arg(&mut self, ty: &Ty, span: Span) -> Option<Vec<Dim>> {
        match ty {
            Ty::Tensor(dims) => Some(dims.clone()),
            Ty::Error => None,
            _ => {
                self.type_error(span, &Ty::Tensor(vec![]), ty, "Expected a Tensor argument");
                None
            }
        }
    }

    fn call(&mut self, callee: &Expr, args: &[Expr], span: Span, env: &mut Environment) -> Ty {
        let ExprKind::Name(name) = &callee.kind else {
            self.expr(callee, env);
            for arg in args {
                self.expr(arg, env);
            }
            self.error(
                callee.span,
                "NR-UNSUPPORTED-007",
                "Calls require a named function; higher-order calls are not implemented",
                None,
                None,
            );
            return Ty::Error;
        };
        if env.iter().rev().any(|scope| scope.contains_key(name)) {
            for arg in args {
                self.expr(arg, env);
            }
            self.error(
                callee.span,
                "NR-TYPE-008",
                format!("Local value {name} is not callable"),
                None,
                None,
            );
            return Ty::Error;
        }
        if name == "value_and_grad" {
            return self.value_and_grad(args, span, env);
        }
        let types: Vec<_> = args.iter().map(|arg| self.expr(arg, env)).collect();
        if let Some(index) = self.functions.get(name).copied() {
            return self.function_call(index, &types, span);
        }
        match name.as_str() {
            "print" => Ty::Unit,
            "assert" => {
                if self.arity(name, types.len(), 1, span) {
                    self.compatible(&Ty::Bool, &types[0], args[0].span);
                }
                Ty::Unit
            }
            "range" => {
                if self.arity(name, types.len(), 1, span) {
                    self.compatible(&Ty::Int, &types[0], args[0].span);
                }
                Ty::Range
            }
            "csv_batches" | "data_batches" => {
                if !self.arity(name, types.len(), 4, span) {
                    return Ty::Error;
                }
                for index in 0..3 {
                    self.compatible(&Ty::Str, &types[index], args[index].span);
                }
                self.compatible(&Ty::Int, &types[3], args[3].span);
                if let Some(size) = constant_int(&args[3])
                    && size <= 0
                {
                    self.error(
                        args[3].span,
                        "NR-DATA-101",
                        "Dataset batch_size must be positive",
                        Some(json!({"minimum":1})),
                        Some(json!({"batch_size":size})),
                    );
                }
                let features = self.data_width(&args[1]);
                let targets = self.data_width(&args[2]);
                Ty::Dataset { features, targets }
            }
            "save_tensors" | "load_tensors" => {
                if !self.arity(name, types.len(), 2, span) {
                    return Ty::Error;
                }
                self.compatible(&Ty::Str, &types[0], args[0].span);
                if !types[1].parameters() && types[1] != Ty::Error {
                    self.error(
                        args[1].span,
                        "NR-TYPE-009",
                        "Weights must be a Tensor or nonempty flat tuple of Tensors",
                        None,
                        Some(types[1].value()),
                    );
                }
                if name == "save_tensors" {
                    Ty::Unit
                } else {
                    types[1].clone()
                }
            }
            "f32" => {
                if self.arity(name, types.len(), 1, span)
                    && !matches!(types[0], Ty::Int | Ty::Float | Ty::Error)
                {
                    self.type_error(
                        args[0].span,
                        &Ty::Int,
                        &types[0],
                        "f32 conversion accepts an i64 or f32 scalar",
                    );
                }
                Ty::Float
            }
            "tensor" => {
                if !self.arity(name, types.len(), 1, span) {
                    return Ty::Error;
                }
                match self.literal_shape(&types[0], args[0].span) {
                    Some(shape) => Ty::Tensor(shape.into_iter().map(Dim::Known).collect()),
                    None => Ty::Error,
                }
            }
            "zeros" => Ty::Tensor(self.dimensions(args, &types, span)),
            "reshape" => {
                if args.is_empty() {
                    self.error(
                        span,
                        "NR-TYPE-007",
                        "reshape expects a Tensor followed by zero or more target dimensions",
                        None,
                        None,
                    );
                    return Ty::Error;
                }
                let shape = self.dimensions(&args[1..], &types[1..], span);
                if let Some(input) = self.tensor_arg(&types[0], args[0].span) {
                    self.require(Requirement::Numel(input, shape.clone()), span);
                }
                Ty::Tensor(shape)
            }
            "transpose" => {
                if !self.arity(name, types.len(), 1, span) {
                    return Ty::Error;
                }
                if let Some(shape) = self.tensor_arg(&types[0], args[0].span) {
                    if shape.len() != 2 {
                        self.error(
                            span,
                            "NR-SHAPE-001",
                            "transpose requires a rank-two Tensor",
                            Some(json!({"rank":2})),
                            Some(json!({"rank":shape.len()})),
                        );
                        Ty::Error
                    } else {
                        Ty::Tensor(vec![shape[1].clone(), shape[0].clone()])
                    }
                } else {
                    Ty::Error
                }
            }
            "sum" | "mean" | "tanh" | "relu" | "stop_gradient" | "item" => {
                if !self.arity(name, types.len(), 1, span) {
                    return Ty::Error;
                }
                if let Some(shape) = self.tensor_arg(&types[0], args[0].span) {
                    match name.as_str() {
                        "sum" => Ty::Tensor(vec![]),
                        "mean" => {
                            self.require(Requirement::Nonempty(shape), span);
                            Ty::Tensor(vec![])
                        }
                        "item" => {
                            if !shape.is_empty() {
                                self.error(
                                    span,
                                    "NR-SHAPE-001",
                                    "item requires a rank-zero Tensor",
                                    Some(json!({"shape":[]})),
                                    Some(types[0].value()),
                                );
                            }
                            Ty::Float
                        }
                        _ => Ty::Tensor(shape),
                    }
                } else {
                    Ty::Error
                }
            }
            "mse" => {
                if !self.arity(name, types.len(), 2, span) {
                    return Ty::Error;
                }
                let a = self.tensor_arg(&types[0], args[0].span);
                let b = self.tensor_arg(&types[1], args[1].span);
                if let (Some(a), Some(b)) = (a, b) {
                    if a.len() != b.len() {
                        self.error(
                            span,
                            "NR-SHAPE-001",
                            "MSE requires exactly equal shapes; targets are not broadcast",
                            Some(types[0].value()),
                            Some(types[1].value()),
                        );
                    } else {
                        for (a, b) in a.iter().zip(&b) {
                            self.require(Requirement::Equal(a.clone(), b.clone()), span);
                        }
                    }
                    self.require(Requirement::Nonempty(a), span);
                }
                Ty::Tensor(vec![])
            }
            "sgd" => {
                if !self.arity(name, types.len(), 3, span) {
                    return Ty::Error;
                }
                if !types[0].parameters() && types[0] != Ty::Error {
                    self.error(
                        args[0].span,
                        "NR-TYPE-009",
                        "SGD parameters must be a Tensor or nonempty flat tuple of Tensors",
                        None,
                        Some(types[0].value()),
                    );
                }
                self.exact_structure(&types[0], &types[1], args[1].span);
                self.compatible(&Ty::Float, &types[2], args[2].span);
                types[0].clone()
            }
            "randn" | "grad" | "sin" | "cos" | "exp" | "log" | "sqrt" | "len" | "read_file" => {
                self.error(
                    span,
                    "NR-UNSUPPORTED-008",
                    format!(
                        "Builtin {} is outside the implemented operation registry",
                        display_name(name)
                    ),
                    None,
                    None,
                );
                Ty::Error
            }
            _ => {
                self.error(
                    callee.span,
                    "NR-NAME-001",
                    format!("Unknown function {}", display_name(name)),
                    None,
                    None,
                );
                Ty::Error
            }
        }
    }

    fn exact_structure(&mut self, expected: &Ty, actual: &Ty, span: Span) {
        match (expected, actual) {
            (Ty::Tensor(a), Ty::Tensor(b)) if a.len() == b.len() => {
                for (a, b) in a.iter().zip(b) {
                    self.require(Requirement::Equal(a.clone(), b.clone()), span);
                }
            }
            (Ty::Tuple(a), Ty::Tuple(b)) if a.len() == b.len() => {
                for (a, b) in a.iter().zip(b) {
                    self.exact_structure(a, b, span);
                }
            }
            _ => self.type_error(
                span,
                expected,
                actual,
                "Parameter and gradient structures must have exactly matching Tensor shapes",
            ),
        }
    }

    fn literal_shape(&mut self, ty: &Ty, span: Span) -> Option<Vec<usize>> {
        match ty {
            Ty::Int | Ty::Float => Some(vec![]),
            Ty::List(items) => {
                let mut inner: Option<Vec<usize>> = None;
                for item in items {
                    let shape = self.literal_shape(item, span)?;
                    if let Some(previous) = &inner {
                        if previous != &shape {
                            self.error(
                                span,
                                "NR-SHAPE-003",
                                "Tensor literal must be rectangular",
                                Some(json!({"nested_shape":previous})),
                                Some(json!({"nested_shape":shape})),
                            );
                            return None;
                        }
                    } else {
                        inner = Some(shape);
                    }
                }
                let mut shape = vec![items.len()];
                shape.extend(inner.unwrap_or_default());
                Some(shape)
            }
            Ty::Error => None,
            _ => {
                self.error(
                    span,
                    "NR-TYPE-010",
                    "tensor accepts a numeric scalar or rectangular nested numeric list",
                    None,
                    Some(ty.value()),
                );
                None
            }
        }
    }

    fn dimensions(&mut self, expressions: &[Expr], types: &[Ty], span: Span) -> Vec<Dim> {
        let mut result = Vec::new();
        for (expr, ty) in expressions.iter().zip(types) {
            self.compatible(&Ty::Int, ty, expr.span);
            match constant_int(expr) {
                Some(n) if n >= 0 => result.push(Dim::Known(n as usize)),
                Some(n) => {
                    self.error(
                        expr.span,
                        "NR-SHAPE-004",
                        "Tensor dimensions cannot be negative",
                        Some(json!({"minimum":0})),
                        Some(json!({"dimension":n})),
                    );
                    result.push(self.dynamic());
                }
                None => {
                    self.require(Requirement::Dimension, span);
                    result.push(self.dynamic());
                }
            }
        }
        if result.iter().all(|d| matches!(d, Dim::Known(_))) && numel(&result).is_none() {
            self.error(
                span,
                "NR-SHAPE-005",
                "Tensor element count overflows the supported allocation size",
                None,
                None,
            );
        } else if let Some(n) = numel(&result)
            && n.checked_mul(std::mem::size_of::<f32>()).is_none()
        {
            self.error(
                span,
                "NR-SHAPE-005",
                "Tensor byte count overflows the supported allocation size",
                None,
                None,
            );
        }
        result
    }

    fn function_call(&mut self, index: usize, actual: &[Ty], span: Span) -> Ty {
        self.function(index);
        let signature = self.signatures[index].clone();
        if !self.arity(
            &self.program.functions[index].name,
            actual.len(),
            signature.params.len(),
            span,
        ) {
            return Ty::Error;
        }
        let mut substitutions = HashMap::new();
        for (expected, actual) in signature.params.iter().zip(actual) {
            self.argument(expected, actual, &mut substitutions, span);
        }
        let obligations = self.obligations[index].clone();
        for obligation in obligations {
            let requirement =
                self.instantiate_requirement(&obligation.requirement, &mut substitutions);
            self.require(requirement, span);
        }
        self.instantiate_type(&signature.result, &mut substitutions)
    }

    fn argument(
        &mut self,
        expected: &Ty,
        actual: &Ty,
        substitutions: &mut HashMap<Dim, Dim>,
        span: Span,
    ) {
        if *expected == Ty::Error || *actual == Ty::Error {
            return;
        }
        match (expected, actual) {
            (Ty::Tensor(a), Ty::Tensor(b)) if a.len() == b.len() => {
                for (expected, actual) in a.iter().zip(b) {
                    match expected {
                        Dim::Symbol(_) => {
                            if let Some(previous) = substitutions.get(expected).cloned() {
                                self.require(Requirement::Equal(previous, actual.clone()), span);
                            } else {
                                substitutions.insert(expected.clone(), actual.clone());
                            }
                        }
                        Dim::Dynamic(_) => {
                            substitutions.insert(expected.clone(), actual.clone());
                        }
                        _ => {
                            self.require(Requirement::Equal(expected.clone(), actual.clone()), span)
                        }
                    }
                }
            }
            (Ty::Tuple(a), Ty::Tuple(b)) if a.len() == b.len() => {
                for (a, b) in a.iter().zip(b) {
                    self.argument(a, b, substitutions, span);
                }
            }
            (
                Ty::Dataset {
                    features: af,
                    targets: at,
                },
                Ty::Dataset {
                    features: bf,
                    targets: bt,
                },
            ) => {
                for (expected, actual) in [(af, bf), (at, bt)] {
                    if matches!(expected, Dim::Dynamic(_) | Dim::Symbol(_)) {
                        substitutions.insert(expected.clone(), actual.clone());
                    } else {
                        self.require(Requirement::Equal(expected.clone(), actual.clone()), span);
                    }
                }
            }
            _ if expected == actual => {}
            _ => self.type_error(
                span,
                expected,
                actual,
                "Function argument does not satisfy its parameter contract",
            ),
        }
    }

    fn instantiate_dim(&mut self, dim: &Dim, substitutions: &mut HashMap<Dim, Dim>) -> Dim {
        if let Some(value) = substitutions.get(dim) {
            return value.clone();
        }
        match dim {
            Dim::Known(_) => dim.clone(),
            Dim::Broadcast(a, b) => {
                let a = self.instantiate_dim(a, substitutions);
                let b = self.instantiate_dim(b, substitutions);
                if a == b || b == Dim::Known(1) {
                    a
                } else if a == Dim::Known(1) {
                    b
                } else {
                    Dim::Broadcast(Box::new(a), Box::new(b))
                }
            }
            _ => {
                let value = self.dynamic();
                substitutions.insert(dim.clone(), value.clone());
                value
            }
        }
    }

    fn instantiate_type(&mut self, ty: &Ty, substitutions: &mut HashMap<Dim, Dim>) -> Ty {
        match ty {
            Ty::Tensor(shape) => Ty::Tensor(
                shape
                    .iter()
                    .map(|d| self.instantiate_dim(d, substitutions))
                    .collect(),
            ),
            Ty::Tuple(items) => Ty::Tuple(
                items
                    .iter()
                    .map(|t| self.instantiate_type(t, substitutions))
                    .collect(),
            ),
            Ty::Dataset { features, targets } => Ty::Dataset {
                features: self.instantiate_dim(features, substitutions),
                targets: self.instantiate_dim(targets, substitutions),
            },
            other => other.clone(),
        }
    }

    fn instantiate_requirement(
        &mut self,
        requirement: &Requirement,
        substitutions: &mut HashMap<Dim, Dim>,
    ) -> Requirement {
        match requirement {
            Requirement::Equal(a, b) => Requirement::Equal(
                self.instantiate_dim(a, substitutions),
                self.instantiate_dim(b, substitutions),
            ),
            Requirement::Broadcast(a, b) => Requirement::Broadcast(
                self.instantiate_dim(a, substitutions),
                self.instantiate_dim(b, substitutions),
            ),
            Requirement::Numel(a, b) => Requirement::Numel(
                a.iter()
                    .map(|d| self.instantiate_dim(d, substitutions))
                    .collect(),
                b.iter()
                    .map(|d| self.instantiate_dim(d, substitutions))
                    .collect(),
            ),
            Requirement::Nonempty(a) => Requirement::Nonempty(
                a.iter()
                    .map(|d| self.instantiate_dim(d, substitutions))
                    .collect(),
            ),
            Requirement::Dimension => Requirement::Dimension,
        }
    }

    fn value_and_grad(&mut self, args: &[Expr], span: Span, env: &mut Environment) -> Ty {
        if args.len() < 2 {
            for arg in args {
                self.expr(arg, env);
            }
            self.error(
                span,
                "NR-TYPE-007",
                "value_and_grad expects a named function and parameters",
                None,
                None,
            );
            return Ty::Error;
        }
        let types: Vec<_> = args[1..].iter().map(|arg| self.expr(arg, env)).collect();
        let ExprKind::Name(name) = &args[0].kind else {
            self.expr(&args[0], env);
            self.error(
                args[0].span,
                "NR-UNSUPPORTED-009",
                "value_and_grad requires a named function",
                None,
                None,
            );
            return Ty::Error;
        };
        if env.iter().rev().any(|scope| scope.contains_key(name)) {
            self.error(
                args[0].span,
                "NR-TYPE-008",
                format!("Local value {name} is not a named function"),
                None,
                None,
            );
            return Ty::Error;
        }
        let Some(index) = self.functions.get(name).copied() else {
            self.error(
                args[0].span,
                "NR-NAME-001",
                format!("Unknown differentiated function {}", display_name(name)),
                None,
                None,
            );
            return Ty::Error;
        };
        let result = self.function_call(index, &types, span);
        if result != Ty::Error && result != Ty::Tensor(vec![]) {
            self.type_error(
                span,
                &Ty::Tensor(vec![]),
                &result,
                "Differentiated loss must return a rank-zero Tensor[f32]",
            );
        }
        if !types[0].parameters() && types[0] != Ty::Error {
            self.error(
                args[1].span,
                "NR-TYPE-009",
                "Differentiated parameters must be a Tensor or nonempty flat tuple of Tensors",
                None,
                Some(types[0].value()),
            );
        }
        self.grad_function(index, &mut Vec::new(), &mut HashSet::new());
        Ty::Tuple(vec![Ty::Tensor(vec![]), types[0].clone()])
    }

    fn grad_function(
        &mut self,
        index: usize,
        stack: &mut Vec<usize>,
        visited: &mut HashSet<usize>,
    ) {
        if stack.len() >= 64 {
            self.error(
                self.program.functions[index].span,
                "NR-UNSUPPORTED-013",
                "Differentiated call graph exceeds the prototype analysis depth limit of 64",
                None,
                None,
            );
            return;
        }
        if stack.contains(&index) {
            self.error(
                self.program.functions[index].span,
                "NR-UNSUPPORTED-010",
                "Recursive differentiated functions are not implemented",
                None,
                None,
            );
            return;
        }
        if !visited.insert(index) {
            return;
        }
        stack.push(index);
        let body = self.program.functions[index].body.clone();
        self.grad_block(&body, stack, visited);
        stack.pop();
    }

    fn grad_block(
        &mut self,
        statements: &[Stmt],
        stack: &mut Vec<usize>,
        visited: &mut HashSet<usize>,
    ) {
        for stmt in statements {
            match &stmt.kind {
                StmtKind::Let { value, mutable, .. } => {
                    if *mutable {
                        self.grad_restriction(stmt.span, "Mutable bindings");
                    }
                    self.grad_expr(value, stack, visited);
                }
                StmtKind::Assign { value, .. } => {
                    self.grad_restriction(stmt.span, "Mutation");
                    self.grad_expr(value, stack, visited);
                }
                StmtKind::If {
                    condition,
                    then_body,
                    else_body,
                } => {
                    self.grad_restriction(stmt.span, "Branches");
                    self.grad_expr(condition, stack, visited);
                    self.grad_block(then_body, stack, visited);
                    self.grad_block(else_body, stack, visited);
                }
                StmtKind::For { iter, body, .. } => {
                    self.grad_restriction(stmt.span, "Loops");
                    self.grad_expr(iter, stack, visited);
                    self.grad_block(body, stack, visited);
                }
                StmtKind::Expr(expr) => self.grad_expr(expr, stack, visited),
                StmtKind::Return(value) => {
                    if let Some(value) = value {
                        self.grad_expr(value, stack, visited);
                    }
                }
            }
        }
    }

    fn grad_restriction(&mut self, span: Span, feature: &str) {
        self.error(
            span,
            "NR-UNSUPPORTED-011",
            format!("{feature} are outside the initial straight-line differentiable subset"),
            None,
            None,
        );
    }

    fn grad_expr(&mut self, expr: &Expr, stack: &mut Vec<usize>, visited: &mut HashSet<usize>) {
        match &expr.kind {
            ExprKind::Call { callee, args } => {
                if let ExprKind::Name(name) = &callee.kind {
                    if let Some(index) = self.functions.get(name).copied() {
                        self.grad_function(index, stack, visited);
                    } else if !matches!(
                        name.as_str(),
                        "tensor"
                            | "zeros"
                            | "reshape"
                            | "transpose"
                            | "sum"
                            | "mean"
                            | "tanh"
                            | "relu"
                            | "mse"
                            | "stop_gradient"
                            | "f32"
                    ) {
                        self.error(
                            expr.span,
                            "NR-UNSUPPORTED-012",
                            format!(
                                "Call to {} is not permitted inside a differentiated function",
                                display_name(name)
                            ),
                            None,
                            None,
                        );
                    }
                } else {
                    self.grad_restriction(expr.span, "Indirect calls");
                }
                for arg in args {
                    self.grad_expr(arg, stack, visited);
                }
            }
            ExprKind::Tuple(items) | ExprKind::List(items) => {
                for item in items {
                    self.grad_expr(item, stack, visited);
                }
            }
            ExprKind::Unary { operand, .. } => self.grad_expr(operand, stack, visited),
            ExprKind::Binary { left, right, .. } => {
                self.grad_expr(left, stack, visited);
                self.grad_expr(right, stack, visited);
            }
            ExprKind::Index { value, index } => {
                self.grad_expr(value, stack, visited);
                self.grad_expr(index, stack, visited);
            }
            _ => {}
        }
    }
}

fn builtin(name: &str) -> bool {
    matches!(
        name,
        "print"
            | "assert"
            | "range"
            | "f32"
            | "tensor"
            | "zeros"
            | "reshape"
            | "transpose"
            | "sum"
            | "mean"
            | "tanh"
            | "relu"
            | "mse"
            | "stop_gradient"
            | "sgd"
            | "value_and_grad"
            | "item"
            | "csv_batches"
            | "data_batches"
            | "save_tensors"
            | "load_tensors"
    )
}

fn contains_dim(ty: &Ty, dim: &Dim) -> bool {
    match ty {
        Ty::Tensor(shape) => shape.contains(dim),
        Ty::Tuple(items) => items.iter().any(|t| contains_dim(t, dim)),
        _ => false,
    }
}

fn shape_description(shape: &[Dim]) -> String {
    format!(
        "[{}]",
        shape
            .iter()
            .map(Dim::description)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn numel(shape: &[Dim]) -> Option<usize> {
    if shape.contains(&Dim::Known(0)) {
        return Some(0);
    }
    shape.iter().try_fold(1usize, |n, dim| {
        if let Dim::Known(d) = dim {
            n.checked_mul(*d)
        } else {
            None
        }
    })
}

fn constant_int(expr: &Expr) -> Option<i64> {
    match &expr.kind {
        ExprKind::Int(n) => Some(*n),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            operand,
        } => constant_int(operand)?.checked_neg(),
        ExprKind::Binary { op, left, right } => {
            let a = constant_int(left)?;
            let b = constant_int(right)?;
            match op {
                BinaryOp::Add => a.checked_add(b),
                BinaryOp::Sub => a.checked_sub(b),
                BinaryOp::Mul => a.checked_mul(b),
                BinaryOp::Div => a.checked_div(b),
                _ => None,
            }
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_io_check_is_filesystem_free_and_preserves_prototype_shapes() {
        let valid = checked(
            "fn main() -> unit:\n    let original = (zeros(2, 1), tensor(1.0))\n    save_tensors(\"missing/weights.safetensors\", original)\n    let restored = load_tensors(\"absent.safetensors\", original)\n    let output = zeros(3, 2) @ restored[0] + restored[1]\n",
        );
        assert_eq!(
            valid.status,
            CheckStatus::Verified,
            "{:?}",
            valid.diagnostics
        );
        let invalid = checked(
            "fn main() -> unit:\n    let restored = load_tensors(\"absent.safetensors\", zeros(2, 1))\n    let output = zeros(3, 4) @ restored\n",
        );
        assert_eq!(invalid.status, CheckStatus::Invalid);
        for value in ["()", "[zeros(1)]", "(zeros(1), 1.0)", "((zeros(1),),)"] {
            let result = checked(&format!(
                "fn main() -> unit:\n    save_tensors(\"absent\", {value})\n"
            ));
            assert_eq!(result.status, CheckStatus::Invalid);
        }
    }

    #[test]
    fn differentiated_functions_cannot_read_or_write_weights_transitively() {
        for operation in [
            "save_tensors(\"p.safetensors\", p)",
            "load_tensors(\"p.safetensors\", p)",
        ] {
            let result = checked(&format!(
                "fn helper(p: Tensor[f32, 1]) -> Tensor[f32]:\n    let unused = {operation}\n    return sum(p)\nfn loss(p: Tensor[f32, 1]) -> Tensor[f32]:\n    return helper(p)\nfn main() -> unit:\n    let result = value_and_grad(loss, zeros(1))\n"
            ));
            assert_eq!(
                result.status,
                CheckStatus::Unsupported,
                "{:?}",
                result.diagnostics
            );
            assert!(
                result
                    .diagnostics
                    .iter()
                    .any(|error| error.code == "NR-UNSUPPORTED-012")
            );
        }
    }

    #[test]
    fn csv_dataset_check_is_filesystem_free_and_tracks_literal_widths() {
        let simple = checked(
            "fn main() -> unit:\n    let data: Dataset = csv_batches(\"definitely-absent.csv\", \"a,b\", \"target\", 8)\n",
        );
        assert_eq!(simple.status, CheckStatus::Verified);
        let batches = checked(
            "fn main() -> unit:\n    let data = csv_batches(\"absent.csv\", \"a,b\", \"target\", 8)\n    for batch in data:\n        let (x, y) = batch\n        let prediction = x @ zeros(2, 1)\n        let loss = mse(prediction, y)\n",
        );
        assert_eq!(batches.status, CheckStatus::Guarded);
        assert!(batches.diagnostics.is_empty());
        assert!(
            batches
                .guards
                .iter()
                .all(|guard| !guard.requirement.contains(" == "))
        );
        let wrong = checked(
            "fn main() -> unit:\n    let data = csv_batches(\"absent.csv\", \"a,b\", \"target\", 8)\n    for batch in data:\n        let (x, y) = batch\n        let wrong = x @ zeros(3, 1)\n",
        );
        assert_eq!(wrong.status, CheckStatus::Invalid);
    }

    #[test]
    fn dataset_argument_obligations_retain_selected_widths() {
        let result = checked(
            "fn project(data: Dataset) -> unit:\n    for batch in data:\n        let (x, y) = batch\n        let output = x @ zeros(3, 1)\nfn main() -> unit:\n    let data = csv_batches(\"absent.csv\", \"a,b\", \"target\", 8)\n    project(data)\n",
        );
        assert_eq!(result.status, CheckStatus::Invalid);
    }

    #[test]
    fn csv_column_and_batch_contracts_and_grad_effects_are_checked() {
        for selection in ["", "x,", "x,x"] {
            let text = format!(
                "fn main() -> unit:\n    let data = csv_batches(\"missing.csv\", \"{selection}\", \"y\", 2)\n"
            );
            assert_eq!(checked(&text).status, CheckStatus::Invalid);
        }
        assert_eq!(
            checked(
                "fn main() -> unit:\n    let data = csv_batches(\"missing.csv\", \"x\", \"y\", 0)\n"
            )
            .status,
            CheckStatus::Invalid
        );
        let effects = checked(
            "fn load_data() -> Dataset:\n    return csv_batches(\"missing.csv\", \"x\", \"y\", 2)\nfn loss(p: Tensor[f32, 1]) -> Tensor[f32]:\n    let data = load_data()\n    return sum(p)\nfn main() -> unit:\n    let result = value_and_grad(loss, tensor([1.0]))\n",
        );
        assert_eq!(effects.status, CheckStatus::Unsupported);
        assert!(
            effects
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.code == "NR-UNSUPPORTED-012")
        );
    }

    #[test]
    fn unified_data_widths_are_proven_without_reading_any_source_format() {
        for extension in ["csv", "tsv", "jsonl", "unknown"] {
            let result = checked(&format!(
                "fn main() -> unit:\n    let data: Dataset = data_batches(\"definitely-absent.{extension}\", \"a,b\", \"target\", 8)\n    for batch in data:\n        let (x, y) = batch\n        let loss = mse(x @ zeros(2, 1), y)\n"
            ));
            assert_eq!(
                result.status,
                CheckStatus::Guarded,
                "{:?}",
                result.diagnostics
            );
            assert!(result.diagnostics.is_empty());
            // The batch length is dynamic, but the selected widths are known.
            assert!(
                result
                    .guards
                    .iter()
                    .all(|guard| !guard.requirement.contains(" == "))
            );
            let wrong = checked(&format!(
                "fn consume(data: Dataset) -> unit:\n    for batch in data:\n        let (x, y) = batch\n        let wrong = x @ zeros(3, 1)\nfn main() -> unit:\n    consume(data_batches(\"definitely-absent.{extension}\", \"a,b\", \"target\", 8))\n"
            ));
            assert_eq!(wrong.status, CheckStatus::Invalid);
            assert!(
                wrong
                    .diagnostics
                    .iter()
                    .any(|error| error.code == "NR-SHAPE-001")
            );
        }
        let dynamic = checked(
            "fn consume(path: str, features: str, targets: str, size: i64) -> unit:\n    let data = data_batches(path, features, targets, size)\n    for batch in data:\n        let (x, y) = batch\n        let loss = mse(x @ zeros(2, 1), y)\n",
        );
        assert_eq!(dynamic.status, CheckStatus::Guarded);
        assert!(dynamic.diagnostics.is_empty());
        assert!(
            dynamic
                .guards
                .iter()
                .any(|guard| guard.kind == "dimension_equality")
        );
    }

    #[test]
    fn unified_data_rejects_bad_selectors_arity_and_argument_types() {
        for (arguments, code) in [
            ("\"absent.tsv\", \"\", \"y\", 2", "NR-DATA-102"),
            ("\"absent.jsonl\", \"x,x\", \"y\", 2", "NR-DATA-103"),
            ("\"absent.csv\", \"x\", \"y\", 0", "NR-DATA-101"),
            ("\"absent.csv\", \"x\", \"y\", -1", "NR-DATA-101"),
            ("\"absent.csv\", \"x\", \"y\"", "NR-TYPE-007"),
            ("1, \"x\", \"y\", 2", "NR-TYPE-001"),
            ("\"absent.tsv\", \"x\", \"y\", true", "NR-TYPE-001"),
        ] {
            let result = checked(&format!(
                "fn main() -> unit:\n    let data = data_batches({arguments})\n"
            ));
            assert_eq!(result.status, CheckStatus::Invalid, "{arguments}");
            assert!(
                result.diagnostics.iter().any(|error| error.code == code),
                "{:?}",
                result.diagnostics
            );
        }
    }

    #[test]
    fn unified_data_reads_are_rejected_through_differentiated_helpers() {
        let result = checked(
            "fn load_data() -> Dataset:\n    return data_batches(\"absent.jsonl\", \"x\", \"y\", 2)\nfn loss(p: Tensor[f32, 1]) -> Tensor[f32]:\n    let data = load_data()\n    return sum(p)\nfn main() -> unit:\n    let result = value_and_grad(loss, tensor([1.0]))\n",
        );
        assert_eq!(result.status, CheckStatus::Unsupported);
        let diagnostic = result
            .diagnostics
            .iter()
            .find(|error| error.code == "NR-UNSUPPORTED-012")
            .unwrap();
        assert!(diagnostic.message.contains("data_batches"));
    }

    fn checked(text: &str) -> CheckResult {
        let source = Source::new("checker.nr", text);
        let program = crate::parser::parse(&source).expect("valid test syntax");
        check(&source, &program)
    }

    #[test]
    fn known_matrix_shapes_are_proven_and_mismatches_rejected() {
        assert_eq!(
            checked("fn main() -> unit:\n    let x = zeros(2, 3) @ zeros(3, 4)\n").status,
            CheckStatus::Verified
        );
        let result = checked("fn main() -> unit:\n    let x = zeros(2, 3) @ zeros(4, 5)\n");
        assert_eq!(result.status, CheckStatus::Invalid);
        assert!(result.diagnostics.iter().any(|d| d.code == "NR-SHAPE-001"));
    }

    #[test]
    fn independent_unknown_dimensions_need_a_guard() {
        let result = checked(
            "fn multiply(a: Tensor[f32, 2, *], b: Tensor[f32, *, 5]) -> Tensor[f32, 2, 5]:\n    return a @ b\n",
        );
        assert_eq!(result.status, CheckStatus::Guarded);
        assert!(result.guards.iter().any(|g| g.kind == "dimension_equality"));
    }

    #[test]
    fn named_binders_are_scoped_and_checked_at_calls() {
        let result = checked(
            "fn same[B](a: Tensor[f32, B], b: Tensor[f32, B]) -> Tensor[f32, B]:\n    return a + b\nfn main() -> unit:\n    let x = same(zeros(2), zeros(3))\n",
        );
        assert_eq!(result.status, CheckStatus::Invalid);
        let valid = checked(
            "fn f[B](x: Tensor[f32, B]) -> Tensor[f32, B]:\n    return x\nfn g[B](x: Tensor[f32, B]) -> Tensor[f32, B]:\n    return f(x)\n",
        );
        assert_eq!(valid.status, CheckStatus::Verified);
    }

    #[test]
    fn callee_shape_preconditions_are_checked_with_actual_arguments() {
        let result = checked(
            "fn multiply(a: Tensor[f32, 2, *], b: Tensor[f32, *, 5]) -> Tensor[f32, 2, 5]:\n    return a @ b\nfn main() -> unit:\n    let x = multiply(zeros(2, 3), zeros(4, 5))\n",
        );
        assert_eq!(result.status, CheckStatus::Invalid);
    }

    #[test]
    fn validates_dead_branches_and_return_paths() {
        let bad_name = checked("fn main() -> unit:\n    if false:\n        print(missing)\n");
        assert_eq!(bad_name.status, CheckStatus::Invalid);
        let missing_return = checked("fn f(flag: bool) -> i64:\n    if flag:\n        return 1\n");
        assert_eq!(missing_return.status, CheckStatus::Invalid);
        assert!(
            missing_return
                .diagnostics
                .iter()
                .any(|d| d.code == "NR-TYPE-003")
        );
        assert_eq!(checked("fn f(flag: bool) -> i64:\n    if flag:\n        return 1\n    else:\n        return 2\n").status,CheckStatus::Verified);
    }

    #[test]
    fn zero_broadcast_and_empty_reduction_contracts() {
        assert_eq!(
            checked("fn main() -> unit:\n    let x: Tensor[f32, 0] = zeros(0) + zeros(1)\n").status,
            CheckStatus::Verified
        );
        assert_eq!(
            checked("fn main() -> unit:\n    let x = mean(zeros(0))\n").status,
            CheckStatus::Invalid
        );
        assert_eq!(
            checked("fn f(x: Tensor[f32, *]) -> Tensor[f32]:\n    return mean(x)\n").status,
            CheckStatus::Guarded
        );
    }

    #[test]
    fn mutation_does_not_preserve_stale_dynamic_shape_identity() {
        let result = checked(
            "fn main() -> unit:\n    var x: Tensor[f32, *] = zeros(2)\n    let old = x\n    x = zeros(3)\n    let invalid = old + x\n",
        );
        assert_eq!(result.status, CheckStatus::Invalid);
    }

    #[test]
    fn inferred_mutable_shapes_are_fixed_but_explicit_wildcards_can_change() {
        let library =
            "fn replace(a: Tensor[f32, *], b: Tensor[f32, *]) -> unit:\n    var x = a\n    x = b\n";
        let guarded = checked(library);
        assert_eq!(guarded.status, CheckStatus::Guarded);
        assert!(
            guarded
                .guards
                .iter()
                .any(|guard| guard.kind == "dimension_equality")
        );
        let invalid = checked(&format!(
            "{library}fn main() -> unit:\n    replace(zeros(2), zeros(3))\n"
        ));
        assert_eq!(invalid.status, CheckStatus::Invalid);
        let explicit = checked(
            "fn replace(a: Tensor[f32, *], b: Tensor[f32, *]) -> unit:\n    var x: Tensor[f32, *] = a\n    x = b\nfn main() -> unit:\n    replace(zeros(2), zeros(3))\n",
        );
        assert_eq!(explicit.status, CheckStatus::Verified);
    }

    #[test]
    fn loop_analysis_accounts_for_later_iterations() {
        let result = checked(
            "fn f(n: i64) -> Tensor[f32, 1, *]:\n    var x: Tensor[f32, 1, *] = zeros(1, 2)\n    for i in range(n):\n        let y = x @ zeros(2, 1)\n        x = zeros(1, 3)\n    return x\n",
        );
        assert_eq!(result.status, CheckStatus::Guarded);
        assert!(result.guards.iter().any(|g| g.kind == "dimension_equality"));
    }

    #[test]
    fn scalar_reshape_and_explicit_numeric_conversion() {
        assert_eq!(checked("fn main() -> unit:\n    let scalar: Tensor[f32] = reshape(zeros(1))\n    let x = item(scalar) + f32(1)\n").status,CheckStatus::Verified);
        assert_eq!(
            checked("fn main() -> unit:\n    let x = zeros(2) + 1\n").status,
            CheckStatus::Invalid
        );
    }

    #[test]
    fn scalar_user_function_arguments_and_loop_indices_are_typed() {
        let result = checked(
            "fn square(x: i64) -> i64:\n    return x * x\nfn choose(flag: bool, x: f32, label: str) -> f32:\n    if flag:\n        return x\n    else:\n        return 0.0\nfn main() -> unit:\n    var total = 0\n    for i in range(6):\n        total = total + square(i)\n    let selected = choose(true, 1.0, \"value\")\n",
        );
        assert_eq!(
            result.status,
            CheckStatus::Verified,
            "{:?}",
            result.diagnostics
        );
    }

    #[test]
    fn gradients_require_scalar_loss_and_transitive_purity() {
        let bad_loss = checked(
            "fn loss(p: Tensor[f32, 2]) -> Tensor[f32, 2]:\n    return p * p\nfn main() -> unit:\n    let result = value_and_grad(loss, zeros(2))\n",
        );
        assert_eq!(bad_loss.status, CheckStatus::Invalid);
        let impure = checked(
            "fn noisy(p: Tensor[f32, 2]) -> Tensor[f32]:\n    print(p)\n    return sum(p)\nfn loss(p: Tensor[f32, 2]) -> Tensor[f32]:\n    return noisy(p)\nfn main() -> unit:\n    let result = value_and_grad(loss, zeros(2))\n",
        );
        assert_eq!(impure.status, CheckStatus::Unsupported);
        assert!(
            impure
                .diagnostics
                .iter()
                .any(|d| d.code == "NR-UNSUPPORTED-012")
        );
    }

    #[test]
    fn item_and_control_flow_are_rejected_inside_gradients() {
        let result = checked(
            "fn loss(p: Tensor[f32]) -> Tensor[f32]:\n    let x = item(p)\n    return p\nfn main() -> unit:\n    let result = value_and_grad(loss, tensor(1.0))\n",
        );
        assert_eq!(result.status, CheckStatus::Unsupported);
        let branch = checked(
            "fn loss(p: Tensor[f32]) -> Tensor[f32]:\n    if true:\n        return p\n    else:\n        return p\nfn main() -> unit:\n    let result = value_and_grad(loss, tensor(1.0))\n",
        );
        assert_eq!(branch.status, CheckStatus::Unsupported);
    }

    #[test]
    fn errors_have_structured_types_and_source_spans() {
        let result = checked("fn main() -> unit:\n    let x: f32 = 1\n");
        let diagnostic = result
            .diagnostics
            .iter()
            .find(|d| d.code == "NR-TYPE-001")
            .unwrap();
        assert_eq!(diagnostic.expected.as_ref().unwrap()["type"], "f32");
        assert_eq!(diagnostic.actual.as_ref().unwrap()["type"], "i64");
        assert_eq!(diagnostic.primary_span.as_ref().unwrap().line_start, 2);
    }

    #[test]
    fn tensor_literals_are_rectangular_and_mse_does_not_broadcast() {
        assert_eq!(
            checked("fn main() -> unit:\n    let x = tensor([[1.0, 2.0], [3.0]])\n").status,
            CheckStatus::Invalid
        );
        assert_eq!(
            checked("fn main() -> unit:\n    let x = mse(zeros(2), zeros(2, 1))\n").status,
            CheckStatus::Invalid
        );
    }

    #[test]
    fn deep_acyclic_function_graphs_fail_without_overflowing_the_checker_stack() {
        let mut source = String::new();
        for index in 0..128 {
            source.push_str(&format!(
                "fn chain{index}() -> i64:\n    return chain{}()\n",
                index + 1
            ));
        }
        source.push_str("fn chain128() -> i64:\n    return 1\n");
        let result = checked(&source);
        assert_eq!(result.status, CheckStatus::Unsupported);
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.code == "NR-UNSUPPORTED-013")
        );
    }
}
