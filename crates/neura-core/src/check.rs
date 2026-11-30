use std::collections::{HashMap, HashSet};

use serde::Serialize;
use serde_json::{Value, json};

use crate::ast::*;
use crate::builtins::is_builtin as builtin;
use crate::diagnostics::{Diagnostic, Source, SourceSpan, Span};

// Limits cover symbolic work as well as parser/call depth. A small source can
// otherwise expand a constraint DAG or a reused broadcast expression exponentially.
const MAX_CONSTRAINT_WORK: usize = 65_536;
const MAX_SYMBOLIC_DIM_NODES: usize = 256;
const MAX_GUARDS: usize = 1_024;
// The final slot explains that analysis stopped; it is included in this limit.
const MAX_DIAGNOSTICS: usize = 64;
const MAX_TYPE_NODES: usize = 16_384;
const MAX_TYPE_DEPTH: usize = 64;
const MAX_TYPE_WORK: usize = 1_000_000;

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
            Self::Symbol(n) => display_name(n).to_owned(),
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
    StringLiteral(String),
    Unit,
    Tensor(Vec<Dim>),
    IntTensor(Vec<Dim>),
    Tuple(Vec<Ty>),
    List(Vec<Ty>),
    Range,
    Dataset { features: Dim, targets: Dim },
    Error,
}

impl Ty {
    fn value(&self) -> Value {
        match self {
            Self::Tensor(dims) => json!({"type":"Tensor", "dtype":"f32",
                "shape":dims.iter().map(Dim::value).collect::<Vec<_>>()}),
            Self::IntTensor(dims) => json!({"type":"Tensor", "dtype":"i64",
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
            Self::StringLiteral(value) => json!({"type":"str", "literal":value}),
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
                if let [Self::Str | Self::StringLiteral(_), tree] = items.as_slice() {
                    tree.parameters()
                } else {
                    !items.is_empty() && items.iter().all(Self::parameters)
                }
            }
            _ => false,
        }
    }

    fn state_tree(&self, depth: usize, leaves: &mut usize) -> bool {
        if depth > 16 {
            return false;
        }
        match self {
            Self::Tensor(_) | Self::Int => {
                *leaves += 1;
                *leaves <= 1024
            }
            Self::Tuple(items) => {
                !items.is_empty() && items.iter().all(|ty| ty.state_tree(depth + 1, leaves))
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
    constant: Option<Constant>,
}

#[derive(Clone, Copy)]
enum Constant {
    Int(i64),
    Bool(bool),
}

type Environment = Vec<HashMap<String, Binding>>;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Requirement {
    Equal(Dim, Dim),
    Broadcast(Dim, Dim),
    Numel(Vec<Dim>, Vec<Dim>),
    Nonempty(Vec<Dim>),
    Dimension,
    ValueDomain(&'static str, &'static str),
}

#[derive(Clone, Debug)]
struct Obligation {
    requirement: Requirement,
}

struct Checker<'a> {
    source: &'a Source,
    program: &'a Program,
    functions: HashMap<String, usize>,
    aliases: HashMap<String, usize>,
    alias_stack: Vec<usize>,
    lower_depth: usize,
    signatures: Vec<Signature>,
    states: Vec<u8>,
    obligations: Vec<Vec<Obligation>>,
    obligation_sets: Vec<HashSet<Requirement>>,
    current_function: Option<usize>,
    diagnostics: Vec<Diagnostic>,
    guards: Vec<Guard>,
    invalid: bool,
    unsupported: bool,
    next_dimension: u64,
    emitted: HashSet<(String, usize, usize, String)>,
    emitted_guards: HashSet<(usize, usize, Requirement)>,
    analysis_depth: usize,
    constraint_work: usize,
    type_work: usize,
    analysis_exhausted: bool,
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
        aliases: HashMap::new(),
        alias_stack: Vec::new(),
        lower_depth: 0,
        signatures: Vec::new(),
        states: vec![0; program.functions.len()],
        obligations: vec![Vec::new(); program.functions.len()],
        obligation_sets: vec![HashSet::new(); program.functions.len()],
        current_function: None,
        diagnostics: Vec::new(),
        guards: Vec::new(),
        invalid: false,
        unsupported: false,
        next_dimension: 0,
        emitted: HashSet::new(),
        emitted_guards: HashSet::new(),
        analysis_depth: 0,
        constraint_work: 0,
        type_work: 0,
        analysis_exhausted: false,
    };
    checker.declare_aliases();
    checker.declare_functions();
    for index in 0..program.functions.len() {
        if checker.analysis_exhausted {
            break;
        }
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
    fn charge_type(&mut self, ty: &Ty, span: Span) -> bool {
        let Some(cost) = type_cost(ty) else {
            self.exhaust_analysis(span, "static type tree exceeds 16384 nodes or depth 64");
            return false;
        };
        self.charge_type_work(cost, span)
    }

    fn charge_type_work(&mut self, cost: usize, span: Span) -> bool {
        if self.analysis_exhausted {
            return false;
        }
        if self
            .type_work
            .checked_add(cost)
            .is_none_or(|total| total > MAX_TYPE_WORK)
        {
            self.exhaust_analysis(span, "static type work exceeds 1000000 nodes");
            return false;
        }
        self.type_work += cost;
        true
    }

    fn charge_environment(&mut self, env: &Environment, copies: usize, span: Span) -> bool {
        let mut cost = 0usize;
        for binding in env.iter().flat_map(|scope| scope.values()) {
            for ty in [&binding.declared, &binding.current] {
                let Some(nodes) = type_cost(ty) else {
                    self.exhaust_analysis(span, "static environment contains an oversized type");
                    return false;
                };
                cost = cost.saturating_add(nodes.saturating_mul(copies));
                if cost > MAX_TYPE_WORK {
                    self.exhaust_analysis(span, "static environment copy exceeds type work budget");
                    return false;
                }
            }
        }
        self.charge_type_work(cost, span)
    }

    fn exhaust_analysis(&mut self, span: Span, reason: &str) {
        if self.analysis_exhausted {
            return;
        }
        self.analysis_exhausted = true;
        self.error(
            span,
            "NR-UNSUPPORTED-015",
            format!("Static shape analysis limit exceeded: {reason}"),
            None,
            None,
        );
    }

    fn bounded_broadcast(&mut self, a: Dim, b: Dim, span: Span) -> Dim {
        let cost = dimension_cost(&a)
            .zip(dimension_cost(&b))
            .and_then(|(a, b)| a.checked_add(b)?.checked_add(1));
        if cost.is_none_or(|cost| cost > MAX_SYMBOLIC_DIM_NODES) {
            self.exhaust_analysis(span, "symbolic dimension exceeds 256 expression nodes");
            return self.dynamic();
        }
        Dim::Broadcast(Box::new(a), Box::new(b))
    }

    fn charge_constraint(&mut self, requirement: &Requirement, span: Span) -> bool {
        if self.analysis_exhausted {
            return false;
        }
        let mut cost = 1usize;
        let mut add = |dimension: &Dim| {
            cost = cost.checked_add(dimension_cost(dimension)?)?;
            (cost <= MAX_CONSTRAINT_WORK).then_some(())
        };
        let valid = match requirement {
            Requirement::Equal(a, b) | Requirement::Broadcast(a, b) => add(a).and_then(|_| add(b)),
            Requirement::Numel(a, b) => a.iter().chain(b).try_for_each(&mut add),
            Requirement::Nonempty(shape) => shape.iter().try_for_each(&mut add),
            Requirement::Dimension | Requirement::ValueDomain(..) => Some(()),
        };
        if valid.is_none()
            || self
                .constraint_work
                .checked_add(cost)
                .is_none_or(|total| total > MAX_CONSTRAINT_WORK)
        {
            self.exhaust_analysis(span, "constraint work exceeds 65536 expression nodes");
            return false;
        }
        self.constraint_work += cost;
        true
    }

    fn error(
        &mut self,
        span: Span,
        code: &str,
        message: impl Into<String>,
        expected: Option<Value>,
        actual: Option<Value>,
    ) {
        if self.analysis_exhausted && code != "NR-UNSUPPORTED-015" {
            return;
        }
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
        if self.diagnostics.len() >= MAX_DIAGNOSTICS - 1 && code != "NR-UNSUPPORTED-015" {
            self.exhaust_analysis(
                span,
                "diagnostic limit is 64 records including this terminal diagnostic",
            );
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
        if self.analysis_exhausted {
            return Ty::Error;
        }
        if self.lower_depth >= MAX_TYPE_DEPTH {
            self.exhaust_analysis(ty.span, "type alias expansion exceeds depth 64");
            return Ty::Error;
        }
        self.lower_depth += 1;
        let result = self.lower_type_inner(ty, symbols);
        self.lower_depth -= 1;
        result
    }

    fn lower_type_inner(&mut self, ty: &TypeAst, symbols: &HashMap<String, Dim>) -> Ty {
        let result = match &ty.kind {
            TypeKind::StringLiteral(value) => {
                if value.len() > 256 {
                    self.error(
                        ty.span,
                        "NR-TYPE-011",
                        "A literal string type is limited to 256 UTF-8 bytes",
                        None,
                        None,
                    );
                    Ty::Error
                } else {
                    Ty::StringLiteral(value.clone())
                }
            }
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
                    if let Some(index) = self.aliases.get(name).copied() {
                        if self.alias_stack.contains(&index) {
                            self.error(
                                ty.span,
                                "NR-TYPE-010",
                                format!("Cyclic type alias {}", display_name(name)),
                                None,
                                None,
                            );
                            return Ty::Error;
                        }
                        self.alias_stack.push(index);
                        let alias = self.program.type_aliases[index].ty.clone();
                        // Aliases are closed definitions, never capture a caller's shape symbols.
                        let result = self.lower_type(&alias, &HashMap::new());
                        self.alias_stack.pop();
                        return result;
                    }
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
                if !matches!(dtype.as_str(), "f32" | "i64") {
                    self.error(
                        ty.span,
                        "NR-UNSUPPORTED-002",
                        format!("Tensor dtype {dtype} is not implemented; use f32 or i64"),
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
                if dtype == "i64" {
                    Ty::IntTensor(result)
                } else {
                    Ty::Tensor(result)
                }
            }
        };
        if self.charge_type(&result, ty.span) {
            result
        } else {
            Ty::Error
        }
    }

    fn declare_aliases(&mut self) {
        for (index, alias) in self.program.type_aliases.iter().enumerate() {
            if self.aliases.insert(alias.name.clone(), index).is_some()
                || builtin(&alias.name)
                || matches!(
                    alias.name.as_str(),
                    "Tensor"
                        | "unit"
                        | "bool"
                        | "i64"
                        | "f32"
                        | "str"
                        | "Dataset"
                        | "i8"
                        | "i16"
                        | "i32"
                        | "u8"
                        | "u16"
                        | "u32"
                        | "u64"
                        | "f16"
                        | "f64"
                )
                || self
                    .program
                    .functions
                    .iter()
                    .any(|function| function.name == alias.name)
            {
                self.error(
                    alias.span,
                    "NR-NAME-003",
                    format!(
                        "Duplicate or reserved type alias {}",
                        display_name(&alias.name)
                    ),
                    None,
                    None,
                );
            }
        }
        for index in 0..self.program.type_aliases.len() {
            if self.analysis_exhausted {
                break;
            }
            self.alias_stack.push(index);
            let ty = self.program.type_aliases[index].ty.clone();
            self.lower_type(&ty, &HashMap::new());
            self.alias_stack.pop();
        }
    }

    fn declare_functions(&mut self) {
        for index in 0..self.program.functions.len() {
            if self.analysis_exhausted {
                return;
            }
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
            if self.analysis_exhausted {
                return;
            }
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
        let cost = self.signatures[index]
            .params
            .iter()
            .chain(std::iter::once(&self.signatures[index].result))
            .try_fold(0usize, |cost, ty| cost.checked_add(type_cost(ty)?));
        if !self.charge_type_work(cost.unwrap_or(MAX_TYPE_WORK + 1), function.span) {
            self.states[index] = 2;
            self.current_function = previous;
            self.analysis_depth -= 1;
            return;
        }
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
                    constant: None,
                },
            );
        }
        let returns = self.block(&function.body, &mut env, &signature.result);
        if !self.analysis_exhausted
            && signature.result != Ty::Unit
            && signature.result != Ty::Error
            && !returns
        {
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
            if self.analysis_exhausted {
                break;
            }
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
                    (
                        *mutable,
                        ty.is_none(),
                        if *mutable {
                            None
                        } else {
                            constant_value(value, env)
                        },
                    ),
                    stmt.span,
                    env,
                );
                false
            }
            StmtKind::Assign { name, value } => {
                let actual = self.expr(value, env);
                let frame = env.iter().rposition(|scope| scope.contains_key(name));
                if let Some(frame) = frame {
                    let binding = &env[frame][name];
                    if !self.charge_type(&binding.declared, stmt.span)
                        || !self.charge_type(&binding.current, stmt.span)
                    {
                        return false;
                    }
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
                if !self.charge_environment(env, 4, stmt.span) {
                    return false;
                }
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
                if !self.charge_environment(env, 5, stmt.span) {
                    return false;
                }
                let before = env.clone();
                let mut after = env.clone();
                // A later iteration observes assignments made by an earlier one.
                // Rechecking only the first iteration's refined shapes is unsound.
                for scope in &mut after {
                    for binding in scope.values_mut() {
                        if binding.mutable {
                            binding.current = if binding.inferred {
                                widen_mutable_strings(&binding.declared)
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
                        constant: None,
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
            (Ty::Str | Ty::StringLiteral(_), Ty::Str | Ty::StringLiteral(_)) => Ty::Str,
            (Ty::Tensor(a), Ty::Tensor(b)) if a.len() == b.len() => Ty::Tensor(
                a.iter()
                    .zip(b)
                    .map(|(a, b)| if a == b { a.clone() } else { self.dynamic() })
                    .collect(),
            ),
            (Ty::IntTensor(a), Ty::IntTensor(b)) if a.len() == b.len() => Ty::IntTensor(
                a.iter()
                    .zip(b)
                    .map(|(a, b)| if a == b { a.clone() } else { self.dynamic() })
                    .collect(),
            ),
            (Ty::Tuple(a), Ty::Tuple(b)) if a.len() == b.len() => {
                Ty::Tuple(a.iter().zip(b).map(|(a, b)| self.join(a, b)).collect())
            }
            (Ty::List(a), Ty::List(b)) if a.len() == b.len() => {
                Ty::List(a.iter().zip(b).map(|(a, b)| self.join(a, b)).collect())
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
            Ty::IntTensor(shape) => Ty::IntTensor(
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
        binding_mode: (bool, bool, Option<Constant>),
        span: Span,
        env: &mut Environment,
    ) {
        let (mutable, inferred, constant) = binding_mode;
        match pattern {
            Pattern::Name(name) => {
                if !self.charge_type(declared, span) || !self.charge_type(actual, span) {
                    return;
                }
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
                        constant,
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
                            (mutable, inferred, None),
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
                        (mutable, inferred, None),
                        span,
                        env,
                    );
                }
            }
        }
    }

    fn expr(&mut self, expr: &Expr, env: &mut Environment) -> Ty {
        if self.analysis_exhausted {
            return Ty::Error;
        }
        let result = match &expr.kind {
            ExprKind::Int(_) => Ty::Int,
            ExprKind::Float(_) => Ty::Float,
            ExprKind::Bool(_) => Ty::Bool,
            ExprKind::Str(value) if value.len() <= 256 => Ty::StringLiteral(value.clone()),
            ExprKind::Str(_) => Ty::Str,
            ExprKind::Name(name) => {
                if let Some(binding) = env.iter().rev().find_map(|scope| scope.get(name)) {
                    if !self.charge_type(&binding.current, expr.span) {
                        return Ty::Error;
                    }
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
            ExprKind::List(items) => Ty::List(
                items
                    .iter()
                    .map(|e| widen_mutable_strings(&self.expr(e, env)))
                    .collect(),
            ),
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
                if let Ty::StringLiteral(name) = &index_ty {
                    return self.named_field(&ty, name, expr.span);
                }
                self.compatible(&Ty::Int, &index_ty, index.span);
                let homogeneous_list = matches!(&ty, Ty::List(items) if !items.is_empty() && items.iter().all(|item| item == &items[0]));
                match ty {
                    Ty::Tuple(items) | Ty::List(items) => {
                        if let Some(i) = constant_int(index, env) {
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
                        } else if homogeneous_list {
                            items[0].clone()
                        } else {
                            self.error(index.span, "NR-UNSUPPORTED-005", "An index into a tuple or heterogeneous list must be a constant integer", None, None);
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
        };
        if self.charge_type(&result, expr.span) {
            result
        } else {
            Ty::Error
        }
    }

    fn named_field(&mut self, ty: &Ty, name: &str, span: Span) -> Ty {
        if *ty == Ty::Error {
            return Ty::Error;
        }
        if let Ty::Tuple(items) = ty {
            let matches: Vec<_> = items
                .iter()
                .filter_map(|item| match item {
                    Ty::Tuple(pair) => match pair.as_slice() {
                        [Ty::StringLiteral(tag), value] if tag == name => Some(value),
                        _ => None,
                    },
                    _ => None,
                })
                .collect();
            if matches.len() == 1 {
                return matches[0].clone();
            }
            if matches.len() > 1 {
                self.error(
                    span,
                    "NR-TYPE-011",
                    format!("Ambiguous named field {name}: duplicate tags"),
                    None,
                    None,
                );
                return Ty::Error;
            }
        }
        self.error(
            span,
            "NR-TYPE-011",
            format!("Unknown named field {name}; declare literal string tags in the tuple type"),
            None,
            Some(ty.value()),
        );
        Ty::Error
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
                let valid = matches!(op, Eq | Ne)
                    && matches!(a, Ty::Str | Ty::StringLiteral(_))
                    && matches!(b, Ty::Str | Ty::StringLiteral(_))
                    || a == b
                        && (matches!(a, Ty::Int | Ty::Float)
                            || matches!(op, Eq | Ne) && matches!(a, Ty::Bool | Ty::Str));
                if !valid {
                    self.type_error(span, a, b, "Comparisons require matching scalar types; Tensor comparisons are not implemented");
                }
                Ty::Bool
            }
            MatMul => {
                if let (Ty::Tensor(left), Ty::Tensor(right)) = (a, b) {
                    if left.len() < 2 || right.len() < 2 {
                        self.error(
                            span,
                            "NR-SHAPE-001",
                            "Matrix multiplication requires two Tensors with rank at least two",
                            Some(json!({"minimum_ranks":[2,2]})),
                            Some(json!({"ranks":[left.len(),right.len()]})),
                        );
                        Ty::Error
                    } else {
                        self.require(
                            Requirement::Equal(
                                left[left.len() - 1].clone(),
                                right[right.len() - 2].clone(),
                            ),
                            span,
                        );
                        let mut shape = self.broadcast(
                            &left[..left.len() - 2],
                            &right[..right.len() - 2],
                            span,
                        );
                        shape
                            .extend([left[left.len() - 2].clone(), right[right.len() - 1].clone()]);
                        Ty::Tensor(shape)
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
            (Ty::Str, Ty::StringLiteral(_)) => {}
            (Ty::Tensor(a), Ty::Tensor(b)) | (Ty::IntTensor(a), Ty::IntTensor(b))
                if a.len() == b.len() =>
            {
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
            (Ty::Str | Ty::StringLiteral(_), Ty::Str | Ty::StringLiteral(_)) => {}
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
            (Ty::Tensor(a), Ty::Tensor(b)) | (Ty::IntTensor(a), Ty::IntTensor(b))
                if a.len() == b.len() =>
            {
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
                    _ => self.bounded_broadcast(left, right, span),
                }
            };
            result.push(dim);
        }
        result
    }

    fn require(&mut self, requirement: Requirement, span: Span) {
        if !self.charge_constraint(&requirement, span) {
            return;
        }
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
                (
                    if same_dimension_factors(a, b) {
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
            Requirement::ValueDomain(kind, description) => (
                None,
                *kind,
                (*description).into(),
                json!({"requirement":description}),
                json!({"value":"runtime values"}),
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
                if let Some(index) = self.current_function
                    && self.obligation_sets[index].insert(requirement.clone())
                {
                    self.obligations[index].push(Obligation {
                        requirement: requirement.clone(),
                    });
                }
                if self
                    .emitted_guards
                    .insert((span.start, span.end, requirement))
                {
                    if self.guards.len() >= MAX_GUARDS {
                        self.exhaust_analysis(span, "guard count exceeds 1024 records");
                        return;
                    }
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

    fn int_tensor_arg(&mut self, ty: &Ty, span: Span) -> Option<Vec<Dim>> {
        if let Ty::IntTensor(shape) = ty {
            Some(shape.clone())
        } else {
            if *ty != Ty::Error {
                self.type_error(
                    span,
                    &Ty::IntTensor(vec![]),
                    ty,
                    "Expected an i64 Tensor of token IDs",
                );
            }
            None
        }
    }

    fn reduction_axis(
        &mut self,
        expr: &Expr,
        ty: &Ty,
        rank: usize,
        env: &Environment,
    ) -> Option<usize> {
        if *ty != Ty::Int {
            self.compatible(&Ty::Int, ty, expr.span);
            return None;
        }
        let Some(axis) = constant_int(expr, env) else {
            self.error(
                expr.span,
                "NR-UNSUPPORTED-015",
                "Tensor axes must be constant integer expressions so the result shape is known",
                None,
                None,
            );
            return None;
        };
        let normalized = if axis < 0 { axis + rank as i64 } else { axis };
        if normalized < 0 || normalized >= rank as i64 {
            self.error(
                expr.span,
                "NR-SHAPE-001",
                format!("Axis {axis} is out of bounds for a rank-{rank} Tensor"),
                Some(json!({"minimum_axis":-(rank as i64), "maximum_axis":rank as i64 - 1})),
                Some(json!({"axis":axis, "rank":rank})),
            );
            return None;
        }
        Some(normalized as usize)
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
        self.builtin_call(name, args, &types, callee.span, span, env)
    }

    // Keep builtin-specific locals off the recursive user-function/argument
    // analysis path. A new builtin must not multiply its frame by call depth.
    #[inline(never)]
    fn builtin_call(
        &mut self,
        name: &str,
        args: &[Expr],
        types: &[Ty],
        callee_span: Span,
        span: Span,
        env: &mut Environment,
    ) -> Ty {
        match name {
            "print" => Ty::Unit,
            "assert_finite" => {
                if self.arity(name, types.len(), 1, span) && !numeric_structure(&types[0]) {
                    self.error(
                        args[0].span,
                        "NR-TYPE-009",
                        "assert_finite expects numbers, Tensors, or tuples/lists containing them",
                        None,
                        Some(types[0].value()),
                    );
                }
                Ty::Unit
            }
            "emit_metric" => {
                if self.arity(name, types.len(), 3, span) {
                    self.compatible(&Ty::Str, &types[0], args[0].span);
                    self.compatible(&Ty::Float, &types[1], args[1].span);
                    self.compatible(&Ty::Int, &types[2], args[2].span);
                    self.require(
                        Requirement::ValueDomain(
                            "metric_values",
                            "emit_metric name is nonblank and at most 1024 UTF-8 bytes, value is finite, and step is nonnegative",
                        ),
                        span,
                    );
                }
                Ty::Unit
            }
            "fingerprint" => {
                if self.arity(name, types.len(), 1, span) {
                    self.compatible(&Ty::Str, &types[0], args[0].span);
                }
                Ty::Str
            }
            "token_count" | "tokenize" => {
                if !self.arity(name, types.len(), 1, span) {
                    return Ty::Error;
                }
                self.compatible(&Ty::Str, &types[0], args[0].span);
                if name == "token_count" {
                    Ty::Int
                } else {
                    Ty::IntTensor(vec![self.dynamic()])
                }
            }
            "decode_tokens" => {
                if !self.arity(name, types.len(), 1, span) {
                    return Ty::Error;
                }
                if let Some(shape) = self.int_tensor_arg(&types[0], args[0].span)
                    && shape.len() != 1
                {
                    self.error(
                        args[0].span,
                        "NR-SHAPE-001",
                        "decode_tokens requires rank-one token IDs",
                        None,
                        Some(types[0].value()),
                    );
                }
                Ty::Str
            }
            "token_batch" => {
                if !self.arity(name, types.len(), 5, span) {
                    return Ty::Error;
                }
                self.compatible(&Ty::Str, &types[0], args[0].span);
                for index in 1..5 {
                    self.compatible(&Ty::Int, &types[index], args[index].span);
                }
                let dimensions = self.dimensions(&args[1..3], &types[1..3], span, env);
                self.require(Requirement::Nonempty(dimensions.clone()), span);
                let shape = vec![dimensions[1].clone(), dimensions[0].clone()];
                Ty::Tuple(vec![
                    Ty::IntTensor(shape.clone()),
                    Ty::IntTensor(shape),
                    Ty::Int,
                ])
            }
            "save_checkpoint" | "load_checkpoint" => {
                if !self.arity(name, types.len(), 2, span) {
                    return Ty::Error;
                }
                self.compatible(&Ty::Str, &types[0], args[0].span);
                if !checkpoint_structure(&types[1]) {
                    self.error(args[1].span, "NR-TYPE-009", "Checkpoint state must contain only numbers, bools, strings, Tensors, tuples and lists", None, Some(types[1].value()));
                }
                if name == "save_checkpoint" {
                    Ty::Unit
                } else {
                    types[1].clone()
                }
            }
            "embedding" => {
                if !self.arity(name, types.len(), 2, span) {
                    return Ty::Error;
                }
                let Some(weights) = self.tensor_arg(&types[0], args[0].span) else {
                    return Ty::Error;
                };
                let Some(mut ids) = self.int_tensor_arg(&types[1], args[1].span) else {
                    return Ty::Error;
                };
                if weights.len() != 2 {
                    self.error(
                        args[0].span,
                        "NR-SHAPE-001",
                        "embedding weights require shape [vocabulary, width]",
                        None,
                        Some(types[0].value()),
                    );
                    return Ty::Error;
                }
                self.require(
                    Requirement::ValueDomain(
                        "embedding_ids",
                        "embedding token IDs are nonnegative and smaller than the vocabulary",
                    ),
                    span,
                );
                ids.push(weights[1].clone());
                Ty::Tensor(ids)
            }
            "layer_norm" | "rms_norm" => {
                if !(1..=2).contains(&types.len()) {
                    self.error(
                        span,
                        "NR-TYPE-007",
                        "normalization expects a Tensor and optional epsilon",
                        None,
                        None,
                    );
                    return Ty::Error;
                }
                if types.len() == 2 {
                    self.compatible(&Ty::Float, &types[1], args[1].span);
                    self.require(
                        Requirement::ValueDomain(
                            "layer_norm_epsilon",
                            "normalization epsilon is finite and positive",
                        ),
                        span,
                    );
                }
                let Some(shape) = self.tensor_arg(&types[0], args[0].span) else {
                    return Ty::Error;
                };
                let Some(last) = shape.last() else {
                    self.error(
                        span,
                        "NR-SHAPE-001",
                        "normalization requires a Tensor with rank at least one",
                        None,
                        None,
                    );
                    return Ty::Error;
                };
                self.require(Requirement::Nonempty(vec![last.clone()]), span);
                Ty::Tensor(shape)
            }
            "matmul_bf16" => {
                if !self.arity(name, types.len(), 2, span) {
                    return Ty::Error;
                }
                self.binary(BinaryOp::MatMul, &types[0], &types[1], span)
            }
            "rope" => {
                if !self.arity(name, types.len(), 3, span) {
                    return Ty::Error;
                }
                let Some(shape) = self.tensor_arg(&types[0], args[0].span) else {
                    return Ty::Error;
                };
                self.compatible(&Ty::Int, &types[1], args[1].span);
                self.compatible(&Ty::Float, &types[2], args[2].span);
                if shape.len() != 4 {
                    self.error(
                        span,
                        "NR-SHAPE-001",
                        "rope requires shape [batch, heads, sequence, even head width]",
                        None,
                        Some(types[0].value()),
                    );
                    return Ty::Error;
                }
                if let Dim::Known(width) = shape[3] {
                    if width == 0 || !width.is_multiple_of(2) {
                        self.error(
                            span,
                            "NR-SHAPE-001",
                            "rope head width must be positive and even",
                            None,
                            Some(json!({"head_width":width})),
                        );
                    }
                } else {
                    self.require(
                        Requirement::ValueDomain(
                            "rope_width",
                            "rope head width is positive and even",
                        ),
                        span,
                    );
                }
                let offset = constant_int(&args[1], env);
                if offset.is_some_and(|n| !(0..=1_000_000).contains(&n))
                    || matches!((offset, &shape[2]), (Some(n), Dim::Known(t)) if n >= 0 && (n as u64).saturating_add(*t as u64) > 1_000_000)
                {
                    self.error(
                        args[1].span,
                        "NR-SHAPE-001",
                        "rope requires offset >= 0 and offset + sequence length <= 1000000",
                        None,
                        None,
                    );
                } else if offset.is_none() || !matches!(shape[2], Dim::Known(_)) {
                    self.require(
                        Requirement::ValueDomain(
                            "rope_positions",
                            "rope requires offset >= 0 and offset + sequence length <= 1000000",
                        ),
                        span,
                    );
                }
                // Float expressions are deliberately not constant-folded by the
                // checker. The runtime validates theta before making tensors.
                self.require(
                    Requirement::ValueDomain(
                        "rope_theta",
                        "rope theta is finite and greater than one",
                    ),
                    span,
                );
                Ty::Tensor(shape)
            }
            "grouped_attention" | "grouped_causal_attention" => {
                self.grouped_attention_builtin(name, args, types, span)
            }
            "causal_attention" => {
                if !self.arity(name, types.len(), 3, span) {
                    return Ty::Error;
                }
                let Some(q) = self.tensor_arg(&types[0], args[0].span) else {
                    return Ty::Error;
                };
                let Some(k) = self.tensor_arg(&types[1], args[1].span) else {
                    return Ty::Error;
                };
                let Some(v) = self.tensor_arg(&types[2], args[2].span) else {
                    return Ty::Error;
                };
                if q.len() < 2 || q.len() != k.len() || q.len() != v.len() {
                    self.error(
                        span,
                        "NR-SHAPE-001",
                        "causal_attention requires equal ranks of at least two",
                        None,
                        None,
                    );
                    return Ty::Error;
                }
                for (a, b) in q.iter().zip(&k) {
                    self.require(Requirement::Equal(a.clone(), b.clone()), span);
                }
                for (a, b) in q[..q.len() - 1].iter().zip(&v) {
                    self.require(Requirement::Equal(a.clone(), b.clone()), span);
                }
                self.require(Requirement::Nonempty(q[q.len() - 2..].to_vec()), span);
                let mut shape = q;
                *shape.last_mut().unwrap() = v.last().unwrap().clone();
                Ty::Tensor(shape)
            }
            "clip_grad_norm" => {
                if !self.arity(name, types.len(), 2, span) {
                    return Ty::Error;
                }
                if !types[0].parameters() && types[0] != Ty::Error {
                    self.error(
                        args[0].span,
                        "NR-TYPE-009",
                        "Gradient clipping requires an f32 Tensor tree",
                        None,
                        Some(types[0].value()),
                    );
                }
                self.compatible(&Ty::Float, &types[1], args[1].span);
                self.require(
                    Requirement::ValueDomain(
                        "clip_grad_norm",
                        "gradient norm threshold is finite and positive, and gradients are finite",
                    ),
                    span,
                );
                types[0].clone()
            }
            "assert" => {
                if (1..=2).contains(&types.len()) {
                    self.compatible(&Ty::Bool, &types[0], args[0].span);
                    if types.len() == 2 {
                        self.compatible(&Ty::Str, &types[1], args[1].span);
                    }
                } else {
                    self.error(
                        span,
                        "NR-TYPE-007",
                        "assert expects a condition and an optional string message",
                        Some(json!({"minimum_arguments":1, "maximum_arguments":2})),
                        Some(json!({"arguments":types.len()})),
                    );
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
                if let Some(size) = constant_int(&args[3], env)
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
                        "Weights must be an f32 Tensor or a nonempty tree of Tensors and named (str, tree) tuples",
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
            "save_state" | "load_state" => {
                if !self.arity(name, types.len(), 2, span) {
                    return Ty::Error;
                }
                self.compatible(&Ty::Str, &types[0], args[0].span);
                if types[1] != Ty::Error && !types[1].state_tree(0, &mut 0) {
                    self.error(args[1].span, "NR-TYPE-009", "State must be a bounded tree of Tensors, i64 values and nonempty tuples (depth <= 16, leaves <= 1024)", None, Some(types[1].value()));
                }
                if name == "save_state" {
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
            "tensor" | "tensor_i64" => {
                if !self.arity(name, types.len(), 1, span) {
                    return Ty::Error;
                }
                if name == "tensor_i64" && !integer_literal_structure(&types[0]) {
                    self.error(
                        args[0].span,
                        "NR-TYPE-010",
                        "tensor_i64 accepts an i64 scalar or rectangular nested i64 lists",
                        None,
                        Some(types[0].value()),
                    );
                    return Ty::Error;
                }
                match self.literal_shape(&types[0], args[0].span) {
                    Some(shape) => {
                        let shape = shape.into_iter().map(Dim::Known).collect();
                        if name == "tensor_i64" {
                            Ty::IntTensor(shape)
                        } else {
                            Ty::Tensor(shape)
                        }
                    }
                    None => Ty::Error,
                }
            }
            "zeros" => Ty::Tensor(self.dimensions(args, types, span, env)),
            "count_valid" => {
                if !self.arity(name, types.len(), 2, span) {
                    return Ty::Error;
                }
                self.int_tensor_arg(&types[0], args[0].span);
                self.compatible(&Ty::Int, &types[1], args[1].span);
                Ty::Int
            }
            "dim" => {
                if !self.arity(name, types.len(), 2, span) {
                    return Ty::Error;
                }
                let shape = if matches!(types[0], Ty::IntTensor(_)) {
                    self.int_tensor_arg(&types[0], args[0].span)
                } else {
                    self.tensor_arg(&types[0], args[0].span)
                };
                self.compatible(&Ty::Int, &types[1], args[1].span);
                if let Some(shape) = shape {
                    let axis = constant_int(&args[1], env);
                    if shape.is_empty()
                        || axis.is_some_and(|axis| {
                            usize::try_from(axis)
                                .ok()
                                .is_none_or(|axis| axis >= shape.len())
                        })
                    {
                        self.error(
                            args[1].span,
                            "NR-SHAPE-114",
                            "dim axis must be nonnegative and less than the Tensor rank",
                            Some(json!({"minimum_axis":0,"rank":shape.len()})),
                            Some(json!({"axis":axis})),
                        );
                    } else if axis.is_none() && types[1] == Ty::Int {
                        self.require(
                            Requirement::ValueDomain(
                                "tensor_axis",
                                "dim axis is a nonnegative i64 less than the Tensor rank",
                            ),
                            args[1].span,
                        );
                    }
                }
                Ty::Int
            }
            "randn" => {
                if args.is_empty() {
                    self.error(
                        span,
                        "NR-TYPE-007",
                        "randn expects an i64 seed followed by zero or more dimensions",
                        None,
                        None,
                    );
                    return Ty::Error;
                }
                self.compatible(&Ty::Int, &types[0], args[0].span);
                match constant_int(&args[0], env) {
                    Some(seed) if seed < 0 => self.error(
                        args[0].span,
                        "NR-RANDOM-101",
                        "randn seed must be nonnegative",
                        Some(json!({"minimum":0})),
                        Some(json!({"seed":seed})),
                    ),
                    None => self.require(
                        Requirement::ValueDomain("random_seed", "randn seed is a nonnegative i64"),
                        args[0].span,
                    ),
                    _ => {}
                }
                Ty::Tensor(self.dimensions(&args[1..], &types[1..], span, env))
            }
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
                let shape = self.dimensions(&args[1..], &types[1..], span, env);
                let integer = matches!(&types[0], Ty::IntTensor(_));
                let input = if integer {
                    self.int_tensor_arg(&types[0], args[0].span)
                } else {
                    self.tensor_arg(&types[0], args[0].span)
                };
                if let Some(input) = input {
                    self.require(Requirement::Numel(input, shape.clone()), span);
                }
                if integer {
                    Ty::IntTensor(shape)
                } else {
                    Ty::Tensor(shape)
                }
            }
            "narrow" | "concat" => {
                let count = if name == "narrow" { 4 } else { 3 };
                if !self.arity(name, types.len(), count, span) {
                    return Ty::Error;
                }
                let integer = matches!(&types[0], Ty::IntTensor(_));
                let input = if integer {
                    self.int_tensor_arg(&types[0], args[0].span)
                } else {
                    self.tensor_arg(&types[0], args[0].span)
                };
                let Some(mut shape) = input else {
                    return Ty::Error;
                };
                let axis_arg = if name == "narrow" { 1 } else { 2 };
                let Some(axis) =
                    self.reduction_axis(&args[axis_arg], &types[axis_arg], shape.len(), env)
                else {
                    return Ty::Error;
                };
                if name == "narrow" {
                    self.compatible(&Ty::Int, &types[2], args[2].span);
                    self.compatible(&Ty::Int, &types[3], args[3].span);
                    let start = constant_int(&args[2], env);
                    let length = constant_int(&args[3], env);
                    if start.is_some_and(|v| v < 0) || length.is_some_and(|v| v < 0) {
                        self.error(
                            span,
                            "NR-SHAPE-121",
                            "narrow start and length must be nonnegative",
                            None,
                            None,
                        );
                    } else if let (Some(start), Some(length), Dim::Known(size)) =
                        (start, length, &shape[axis])
                    {
                        if (start as u64)
                            .checked_add(length as u64)
                            .is_none_or(|end| end > *size as u64)
                        {
                            self.error(
                                span,
                                "NR-SHAPE-121",
                                "narrow range exceeds the selected axis",
                                None,
                                None,
                            );
                        }
                    } else {
                        self.require(Requirement::ValueDomain("narrow_bounds", "narrow requires 0 <= start and 0 <= length and start + length <= axis size"), span);
                    }
                    shape[axis] = match length {
                        Some(n) if n >= 0 => Dim::Known(n as usize),
                        _ => self.dynamic(),
                    };
                } else {
                    let other = if integer {
                        self.int_tensor_arg(&types[1], args[1].span)
                    } else {
                        self.tensor_arg(&types[1], args[1].span)
                    };
                    let Some(other) = other else { return Ty::Error };
                    if other.len() != shape.len() {
                        self.error(
                            span,
                            "NR-SHAPE-121",
                            "concat requires matching tensor ranks and dtypes",
                            None,
                            None,
                        );
                        return Ty::Error;
                    }
                    for i in 0..shape.len() {
                        if i != axis {
                            self.require(
                                Requirement::Equal(shape[i].clone(), other[i].clone()),
                                span,
                            );
                        }
                    }
                    shape[axis] = match (&shape[axis], &other[axis]) {
                        (Dim::Known(a), Dim::Known(b)) => match a.checked_add(*b) {
                            Some(size) => Dim::Known(size),
                            None => {
                                self.error(
                                    span,
                                    "NR-SHAPE-121",
                                    "concat axis size overflows",
                                    None,
                                    None,
                                );
                                return Ty::Error;
                            }
                        },
                        _ => self.dynamic(),
                    };
                }
                if integer {
                    Ty::IntTensor(shape)
                } else {
                    Ty::Tensor(shape)
                }
            }
            "transpose" => {
                if !matches!(types.len(), 1 | 3) {
                    self.error(
                        span,
                        "NR-TYPE-007",
                        "transpose expects a Tensor, or a Tensor and two constant axes",
                        None,
                        None,
                    );
                    return Ty::Error;
                }
                let integer = matches!(&types[0], Ty::IntTensor(_));
                let input = if integer {
                    self.int_tensor_arg(&types[0], args[0].span)
                } else {
                    self.tensor_arg(&types[0], args[0].span)
                };
                if let Some(mut shape) = input {
                    if types.len() == 3 {
                        let Some(a) = self.reduction_axis(&args[1], &types[1], shape.len(), env)
                        else {
                            return Ty::Error;
                        };
                        let Some(b) = self.reduction_axis(&args[2], &types[2], shape.len(), env)
                        else {
                            return Ty::Error;
                        };
                        shape.swap(a, b);
                        if integer {
                            Ty::IntTensor(shape)
                        } else {
                            Ty::Tensor(shape)
                        }
                    } else if shape.len() != 2 {
                        self.error(
                            span,
                            "NR-SHAPE-001",
                            "transpose requires a rank-two Tensor",
                            Some(json!({"rank":2})),
                            Some(json!({"rank":shape.len()})),
                        );
                        Ty::Error
                    } else {
                        let result = vec![shape[1].clone(), shape[0].clone()];
                        if integer {
                            Ty::IntTensor(result)
                        } else {
                            Ty::Tensor(result)
                        }
                    }
                } else {
                    Ty::Error
                }
            }
            "sum" | "mean" | "softmax" | "log_softmax" => {
                let normalized = matches!(name, "softmax" | "log_softmax");
                if normalized {
                    if !self.arity(name, types.len(), 2, span) {
                        return Ty::Error;
                    }
                } else if !(1..=3).contains(&types.len()) {
                    self.error(
                        span,
                        "NR-TYPE-007",
                        format!("{name} expects a Tensor, an optional constant axis and constant keepdims bool"),
                        Some(json!({"minimum_arguments":1, "maximum_arguments":3})),
                        Some(json!({"arguments":types.len()})),
                    );
                    return Ty::Error;
                }
                let Some(mut shape) = self.tensor_arg(&types[0], args[0].span) else {
                    return Ty::Error;
                };
                if types.len() == 1 {
                    if name == "mean" {
                        self.require(Requirement::Nonempty(shape), span);
                    }
                    return Ty::Tensor(vec![]);
                }
                let Some(axis) = self.reduction_axis(&args[1], &types[1], shape.len(), env) else {
                    return Ty::Error;
                };
                let keepdims = if types.len() == 3 {
                    self.compatible(&Ty::Bool, &types[2], args[2].span);
                    match constant_value(&args[2], env) {
                        Some(Constant::Bool(value)) => value,
                        _ if types[2] == Ty::Bool => {
                            self.error(
                                args[2].span,
                                "NR-UNSUPPORTED-015",
                                "keepdims must be a constant bool so the result rank is known",
                                None,
                                None,
                            );
                            return Ty::Error;
                        }
                        _ => return Ty::Error,
                    }
                } else {
                    false
                };
                if name != "sum" {
                    self.require(Requirement::Nonempty(vec![shape[axis].clone()]), span);
                }
                if !normalized {
                    if keepdims {
                        shape[axis] = Dim::Known(1);
                    } else {
                        shape.remove(axis);
                    }
                }
                Ty::Tensor(shape)
            }
            "tanh" | "relu" | "silu" | "stop_gradient" | "item" => {
                if !self.arity(name, types.len(), 1, span) {
                    return Ty::Error;
                }
                let integer = matches!(name, "stop_gradient" | "item")
                    && matches!(&types[0], Ty::IntTensor(_));
                let input = if integer {
                    self.int_tensor_arg(&types[0], args[0].span)
                } else {
                    self.tensor_arg(&types[0], args[0].span)
                };
                if let Some(shape) = input {
                    match name {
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
                            if integer { Ty::Int } else { Ty::Float }
                        }
                        _ if integer => Ty::IntTensor(shape),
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
            "linear_cross_entropy" => self.linear_cross_entropy_builtin(args, types, span, env),
            "cross_entropy" => {
                if matches!(types.get(1), Some(Ty::IntTensor(_))) {
                    if !matches!(types.len(), 2 | 3) {
                        self.error(
                        span,
                        "NR-TYPE-007",
                        "cross_entropy expects logits, integer targets and optional ignore_index",
                        None,
                        None,
                    );
                        return Ty::Error;
                    }
                    if types.len() == 3 {
                        self.compatible(&Ty::Int, &types[2], args[2].span);
                    }
                    let Some(logits) = self.tensor_arg(&types[0], args[0].span) else {
                        return Ty::Error;
                    };
                    let Some(ids) = self.int_tensor_arg(&types[1], args[1].span) else {
                        return Ty::Error;
                    };
                    if logits.len() != ids.len() + 1 {
                        self.error(span, "NR-SHAPE-001", "cross_entropy logits require target dimensions followed by the class dimension", Some(types[0].value()), Some(types[1].value()));
                        return Ty::Error;
                    }
                    for (a, b) in logits.iter().zip(&ids) {
                        self.require(Requirement::Equal(a.clone(), b.clone()), span);
                    }
                    self.require(Requirement::Nonempty(logits), span);
                    self.require(Requirement::ValueDomain("class_labels", "cross_entropy active logits are finite, class IDs are in range or ignored, and at least one label is not ignored"), span);
                    Ty::Tensor(vec![])
                } else {
                    if !self.arity(name, types.len(), 2, span) {
                        return Ty::Error;
                    }
                    let logits = self.tensor_arg(&types[0], args[0].span);
                    let targets = self.tensor_arg(&types[1], args[1].span);
                    if let (Some(logits), Some(targets)) = (logits, targets) {
                        if logits.len() != 2 || targets.len() != 2 {
                            self.error(span, "NR-SHAPE-001", "cross_entropy requires two rank-two Tensors [B, C] with exactly equal shapes", Some(json!({"rank":2})), Some(json!({"logits_rank":logits.len(),"targets_rank":targets.len()})));
                        } else {
                            for (a, b) in logits.iter().zip(&targets) {
                                self.require(Requirement::Equal(a.clone(), b.clone()), span);
                            }
                            self.require(Requirement::Nonempty(logits), span);
                            self.require(Requirement::ValueDomain("probability_rows", "cross_entropy logits are finite and target rows are finite nonnegative probabilities summing to one"), span);
                        }
                    }
                    Ty::Tensor(vec![])
                }
            }
            "sgd" => {
                if !self.arity(name, types.len(), 3, span) {
                    return Ty::Error;
                }
                if !types[0].parameters() && types[0] != Ty::Error {
                    self.error(
                        args[0].span,
                        "NR-TYPE-009",
                        "SGD parameters must be a Tensor or nonempty tuple of parameter trees (optionally named)",
                        None,
                        Some(types[0].value()),
                    );
                }
                self.exact_structure(&types[0], &types[1], args[1].span);
                self.compatible(&Ty::Float, &types[2], args[2].span);
                types[0].clone()
            }
            "adamw_init" => {
                if !self.arity(name, types.len(), 1, span) {
                    return Ty::Error;
                }
                self.optimizer_parameters(&types[0], args[0].span);
                Self::adamw_state(&types[0])
            }
            "adamw" => {
                if !matches!(types.len(), 4 | 8) {
                    self.error(
                        span,
                        "NR-TYPE-007",
                        format!("adamw expects 4 or 8 arguments, got {}", types.len()),
                        Some(json!({"arguments":[4,8]})),
                        Some(json!({"arguments":types.len()})),
                    );
                    return Ty::Error;
                }
                self.optimizer_parameters(&types[0], args[0].span);
                self.exact_structure(&types[0], &types[1], args[1].span);
                let state = Self::adamw_state(&types[0]);
                self.exact_structure(&state, &types[2], args[2].span);
                for index in 3..types.len() {
                    self.compatible(&Ty::Float, &types[index], args[index].span);
                }
                self.require(Requirement::ValueDomain("adamw_values", "AdamW uses finite lr > 0, beta1/beta2 in [0,1), eps > 0, weight_decay >= 0, finite moments with v >= 0 and a nonnegative nonoverflowing i64 step"), span);
                Ty::Tuple(vec![types[0].clone(), state])
            }
            "grad_accum_init" => {
                if !self.arity(name, types.len(), 1, span) {
                    return Ty::Error;
                }
                if self.accumulation_parameters(&types[0], args[0].span) {
                    Ty::Tuple(vec![types[0].clone(), Ty::Int])
                } else {
                    Ty::Error
                }
            }
            "grad_accum_add" => {
                if !self.arity(name, types.len(), 3, span) {
                    return Ty::Error;
                }
                let Some(gradient) = self.accumulation_state(&types[0], args[0].span) else {
                    return Ty::Error;
                };
                self.exact_structure(&gradient, &types[1], args[1].span);
                self.compatible(&Ty::Int, &types[2], args[2].span);
                let count = accumulator_count(&args[0], env);
                let items = constant_int(&args[2], env);
                if count.is_some_and(|count| count < 0)
                    || items.is_some_and(|items| items <= 0)
                    || count
                        .zip(items)
                        .is_some_and(|(count, items)| count.checked_add(items).is_none())
                {
                    self.error(
                        span,
                        "NR-ACCUM-102",
                        "Gradient accumulation requires a nonnegative previous count, positive items and a nonoverflowing i64 total",
                        None,
                        Some(json!({"count":count,"items":items})),
                    );
                }
                self.require(
                    Requirement::ValueDomain(
                        "grad_accum_add",
                        "Gradient accumulator means and input gradients are finite; count is nonnegative, items positive, and their sum fits i64",
                    ),
                    span,
                );
                Ty::Tuple(vec![gradient, Ty::Int])
            }
            "grad_accum_mean" => {
                if !self.arity(name, types.len(), 1, span) {
                    return Ty::Error;
                }
                let Some(gradient) = self.accumulation_state(&types[0], args[0].span) else {
                    return Ty::Error;
                };
                if accumulator_count(&args[0], env).is_some_and(|count| count <= 0) {
                    self.error(
                        args[0].span,
                        "NR-ACCUM-102",
                        "Gradient accumulator mean requires a positive item count",
                        Some(json!({"minimum_count":1})),
                        Some(json!({"count":accumulator_count(&args[0], env)})),
                    );
                }
                self.require(
                    Requirement::ValueDomain(
                        "grad_accum_mean",
                        "Gradient accumulator mean values are finite and the item count is positive",
                    ),
                    span,
                );
                gradient
            }
            "grad" | "sin" | "cos" | "exp" | "log" | "sqrt" | "len" | "read_file" => {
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
                    callee_span,
                    "NR-NAME-001",
                    format!("Unknown function {}", display_name(name)),
                    None,
                    None,
                );
                Ty::Error
            }
        }
    }

    #[inline(never)]
    fn linear_cross_entropy_builtin(
        &mut self,
        args: &[Expr],
        types: &[Ty],
        span: Span,
        env: &Environment,
    ) -> Ty {
        if !self.arity("linear_cross_entropy", types.len(), 6, span) {
            return Ty::Error;
        }
        let Some(hidden) = self.tensor_arg(&types[0], args[0].span) else {
            return Ty::Error;
        };
        let Some(weight) = self.tensor_arg(&types[1], args[1].span) else {
            return Ty::Error;
        };
        let Some(bias) = self.tensor_arg(&types[2], args[2].span) else {
            return Ty::Error;
        };
        let Some(labels) = self.int_tensor_arg(&types[3], args[3].span) else {
            return Ty::Error;
        };
        self.compatible(&Ty::Int, &types[4], args[4].span);
        self.compatible(&Ty::Int, &types[5], args[5].span);
        if hidden.len() != labels.len() + 1 || weight.len() != 2 || bias.len() != 1 {
            self.error(span, "NR-SHAPE-001", "linear_cross_entropy requires hidden [...,D], weight [D,V], bias [V] and integer labels [...]", None, None);
            return Ty::Error;
        }
        for (a, b) in hidden.iter().zip(&labels) {
            self.require(Requirement::Equal(a.clone(), b.clone()), span);
        }
        self.require(
            Requirement::Equal(hidden.last().unwrap().clone(), weight[0].clone()),
            span,
        );
        self.require(Requirement::Equal(weight[1].clone(), bias[0].clone()), span);
        self.require(Requirement::Nonempty(weight), span);
        if let Some(chunk) = constant_int(&args[4], env)
            && !(1..=65536).contains(&chunk)
        {
            self.error(
                args[4].span,
                "NR-TYPE-009",
                "linear_cross_entropy chunk size must be in 1..65536",
                None,
                None,
            );
            return Ty::Error;
        }
        self.require(Requirement::ValueDomain("linear_cross_entropy", "chunk size is in 1..65536; inputs, projected logits and gradients are finite; integer labels are in range or equal ignore_index; an empty or fully ignored batch returns zero"), span);
        Ty::Tensor(vec![])
    }

    #[inline(never)]
    fn grouped_attention_builtin(
        &mut self,
        name: &str,
        args: &[Expr],
        types: &[Ty],
        span: Span,
    ) -> Ty {
        if !self.arity(name, types.len(), 3, span) {
            return Ty::Error;
        }
        let Some(q) = self.tensor_arg(&types[0], args[0].span) else {
            return Ty::Error;
        };
        let Some(k) = self.tensor_arg(&types[1], args[1].span) else {
            return Ty::Error;
        };
        let Some(v) = self.tensor_arg(&types[2], args[2].span) else {
            return Ty::Error;
        };
        if q.len() != 4 || k.len() != 4 || v.len() != 4 {
            self.error(
                span,
                "NR-SHAPE-001",
                "grouped attention requires rank-four Q,K,V tensors",
                None,
                None,
            );
            return Ty::Error;
        }
        for (a, b) in [
            (&q[0], &k[0]),
            (&q[0], &v[0]),
            (&k[1], &v[1]),
            (&q[3], &k[3]),
            (&k[2], &v[2]),
        ] {
            self.require(Requirement::Equal(a.clone(), b.clone()), span);
        }
        self.require(
            Requirement::Nonempty(vec![q[1].clone(), k[1].clone(), k[2].clone(), q[3].clone()]),
            span,
        );
        if let (Dim::Known(query_heads), Dim::Known(kv_heads)) = (&q[1], &k[1]) {
            if *query_heads == 0 || *kv_heads == 0 || !query_heads.is_multiple_of(*kv_heads) {
                self.error(
                    span,
                    "NR-SHAPE-001",
                    "grouped attention requires positive head counts and Hq divisible by Hkv",
                    None,
                    None,
                );
                return Ty::Error;
            }
        } else {
            self.require(
                Requirement::ValueDomain(
                    "grouped_attention_heads",
                    "grouped attention requires positive head counts and Hq divisible by Hkv",
                ),
                span,
            );
        }
        Ty::Tensor(vec![q[0].clone(), q[1].clone(), q[2].clone(), v[3].clone()])
    }

    fn optimizer_parameters(&mut self, ty: &Ty, span: Span) {
        if *ty != Ty::Error && !ty.parameters() {
            self.error(
                span,
                "NR-TYPE-009",
                "AdamW parameters must be a Tensor or nonempty tuple of parameter trees (optionally named)",
                None,
                Some(ty.value()),
            );
        }
    }

    fn adamw_state(params: &Ty) -> Ty {
        Ty::Tuple(vec![params.clone(), params.clone(), Ty::Int])
    }

    fn accumulation_parameters(&mut self, ty: &Ty, span: Span) -> bool {
        if *ty == Ty::Error {
            return false;
        }
        if ty.parameters() {
            return true;
        }
        self.error(
            span,
            "NR-ACCUM-101",
            "Gradient accumulation requires a Tensor or nonempty recursive tuple of parameter trees (optionally named)",
            None,
            Some(ty.value()),
        );
        false
    }

    fn accumulation_state(&mut self, ty: &Ty, span: Span) -> Option<Ty> {
        if *ty == Ty::Error {
            return None;
        }
        if let Ty::Tuple(items) = ty
            && items.len() == 2
            && items[1] == Ty::Int
        {
            return self
                .accumulation_parameters(&items[0], span)
                .then(|| items[0].clone());
        }
        self.error(
            span,
            "NR-ACCUM-101",
            "Gradient accumulator state must be (parameter-tree, i64)",
            None,
            Some(ty.value()),
        );
        None
    }

    fn exact_structure(&mut self, expected: &Ty, actual: &Ty, span: Span) {
        if let (Some(a), Some(b)) = (named_type_fields(expected), named_type_fields(actual)) {
            let unique_a: HashSet<_> = a.iter().map(|(name, _)| *name).collect();
            let lookup: HashMap<_, _> = b.iter().copied().collect();
            if unique_a.len() != a.len()
                || lookup.len() != b.len()
                || unique_a.len() != lookup.len()
                || unique_a.iter().any(|name| !lookup.contains_key(name))
            {
                self.error(
                    span,
                    "NR-TYPE-011",
                    "Named parameter trees require unique, matching field names",
                    Some(expected.value()),
                    Some(actual.value()),
                );
                return;
            }
            for (name, ty) in a {
                self.exact_structure(ty, lookup[name], span);
            }
            return;
        }
        match (expected, actual) {
            (Ty::Error, _) | (_, Ty::Error) | (Ty::Int, Ty::Int) | (Ty::Str, Ty::Str | Ty::StringLiteral(_)) | (Ty::StringLiteral(_), Ty::Str) => {}
            (Ty::StringLiteral(a), Ty::StringLiteral(b)) if a == b => {}
            (Ty::Tensor(a), Ty::Tensor(b)) | (Ty::IntTensor(a), Ty::IntTensor(b)) if a.len() == b.len() => {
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
                "Parameters, gradients and optimizer state must have exactly matching structures and Tensor shapes",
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

    fn dimensions(
        &mut self,
        expressions: &[Expr],
        types: &[Ty],
        span: Span,
        env: &Environment,
    ) -> Vec<Dim> {
        let mut result = Vec::new();
        for (expr, ty) in expressions.iter().zip(types) {
            self.compatible(&Ty::Int, ty, expr.span);
            match constant_int(expr, env) {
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
        if self.analysis_exhausted {
            return Ty::Error;
        }
        let cost = self.signatures[index]
            .params
            .iter()
            .chain(std::iter::once(&self.signatures[index].result))
            .try_fold(0usize, |cost, ty| cost.checked_add(type_cost(ty)?));
        if !self.charge_type_work(cost.unwrap_or(MAX_TYPE_WORK + 1), span) {
            return Ty::Error;
        }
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
                self.instantiate_requirement(&obligation.requirement, &mut substitutions, span);
            self.require(requirement, span);
            if self.analysis_exhausted {
                return Ty::Error;
            }
        }
        self.instantiate_type(&signature.result, &mut substitutions, span)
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
            (Ty::Str, Ty::StringLiteral(_)) => {}
            (Ty::Tensor(a), Ty::Tensor(b)) | (Ty::IntTensor(a), Ty::IntTensor(b))
                if a.len() == b.len() =>
            {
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

    fn instantiate_dim(
        &mut self,
        dim: &Dim,
        substitutions: &mut HashMap<Dim, Dim>,
        span: Span,
    ) -> Dim {
        if let Some(value) = substitutions.get(dim) {
            return value.clone();
        }
        match dim {
            Dim::Known(_) => dim.clone(),
            Dim::Broadcast(a, b) => {
                let a = self.instantiate_dim(a, substitutions, span);
                let b = self.instantiate_dim(b, substitutions, span);
                if a == b || b == Dim::Known(1) {
                    a
                } else if a == Dim::Known(1) {
                    b
                } else {
                    self.bounded_broadcast(a, b, span)
                }
            }
            _ => {
                let value = self.dynamic();
                substitutions.insert(dim.clone(), value.clone());
                value
            }
        }
    }

    fn instantiate_type(
        &mut self,
        ty: &Ty,
        substitutions: &mut HashMap<Dim, Dim>,
        span: Span,
    ) -> Ty {
        match ty {
            Ty::IntTensor(shape) => Ty::IntTensor(
                shape
                    .iter()
                    .map(|d| self.instantiate_dim(d, substitutions, span))
                    .collect(),
            ),
            Ty::Tensor(shape) => Ty::Tensor(
                shape
                    .iter()
                    .map(|d| self.instantiate_dim(d, substitutions, span))
                    .collect(),
            ),
            Ty::Tuple(items) => Ty::Tuple(
                items
                    .iter()
                    .map(|t| self.instantiate_type(t, substitutions, span))
                    .collect(),
            ),
            Ty::Dataset { features, targets } => Ty::Dataset {
                features: self.instantiate_dim(features, substitutions, span),
                targets: self.instantiate_dim(targets, substitutions, span),
            },
            other => other.clone(),
        }
    }

    fn instantiate_requirement(
        &mut self,
        requirement: &Requirement,
        substitutions: &mut HashMap<Dim, Dim>,
        span: Span,
    ) -> Requirement {
        match requirement {
            Requirement::Equal(a, b) => Requirement::Equal(
                self.instantiate_dim(a, substitutions, span),
                self.instantiate_dim(b, substitutions, span),
            ),
            Requirement::Broadcast(a, b) => Requirement::Broadcast(
                self.instantiate_dim(a, substitutions, span),
                self.instantiate_dim(b, substitutions, span),
            ),
            Requirement::Numel(a, b) => Requirement::Numel(
                a.iter()
                    .map(|d| self.instantiate_dim(d, substitutions, span))
                    .collect(),
                b.iter()
                    .map(|d| self.instantiate_dim(d, substitutions, span))
                    .collect(),
            ),
            Requirement::Nonempty(a) => Requirement::Nonempty(
                a.iter()
                    .map(|d| self.instantiate_dim(d, substitutions, span))
                    .collect(),
            ),
            Requirement::Dimension => Requirement::Dimension,
            Requirement::ValueDomain(kind, description) => {
                Requirement::ValueDomain(kind, description)
            }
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
                "Differentiated parameters must be a Tensor or nonempty tuple of parameter trees (optionally named)",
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
                    } else if !crate::builtins::allowed_in_grad(name) {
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

fn contains_dim(ty: &Ty, dim: &Dim) -> bool {
    match ty {
        Ty::Tensor(shape) | Ty::IntTensor(shape) => shape.contains(dim),
        Ty::Tuple(items) => items.iter().any(|t| contains_dim(t, dim)),
        _ => false,
    }
}

fn named_type_fields(ty: &Ty) -> Option<Vec<(&str, &Ty)>> {
    let Ty::Tuple(items) = ty else {
        return None;
    };
    if items.is_empty() {
        return None;
    }
    items
        .iter()
        .map(|item| match item {
            Ty::Tuple(pair) => match pair.as_slice() {
                [Ty::StringLiteral(name), value] => Some((name.as_str(), value)),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

// Inferred string variables may be reassigned to a different string. A loop's
// later iterations cannot rely on the literal tags seen at initialization.
fn widen_mutable_strings(ty: &Ty) -> Ty {
    match ty {
        Ty::StringLiteral(_) => Ty::Str,
        Ty::Tuple(items) => Ty::Tuple(items.iter().map(widen_mutable_strings).collect()),
        Ty::List(items) => Ty::List(items.iter().map(widen_mutable_strings).collect()),
        other => other.clone(),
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

fn dimension_cost(dim: &Dim) -> Option<usize> {
    let mut pending = vec![dim];
    let mut count = 0usize;
    while let Some(dim) = pending.pop() {
        count += 1;
        if count > MAX_SYMBOLIC_DIM_NODES {
            return None;
        }
        if let Dim::Broadcast(a, b) = dim {
            pending.push(a);
            pending.push(b);
        }
    }
    Some(count)
}

fn type_cost(ty: &Ty) -> Option<usize> {
    let mut pending = vec![(ty, 0usize)];
    let mut count = 0usize;
    while let Some((ty, depth)) = pending.pop() {
        count += 1;
        if count > MAX_TYPE_NODES || depth > MAX_TYPE_DEPTH {
            return None;
        }
        match ty {
            Ty::Tuple(items) | Ty::List(items) => {
                pending.extend(items.iter().map(|ty| (ty, depth + 1)));
            }
            Ty::StringLiteral(value) => {
                count = count.checked_add(value.len())?;
                if count > MAX_TYPE_NODES {
                    return None;
                }
            }
            Ty::Tensor(shape) | Ty::IntTensor(shape) => {
                for dim in shape {
                    count = count.checked_add(dimension_cost(dim)?)?;
                    if count > MAX_TYPE_NODES {
                        return None;
                    }
                }
            }
            Ty::Dataset { features, targets } => {
                count = count.checked_add(dimension_cost(features)?)?;
                count = count.checked_add(dimension_cost(targets)?)?;
            }
            _ => {}
        }
    }
    Some(count)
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

fn accumulator_count(expr: &Expr, env: &Environment) -> Option<i64> {
    match &expr.kind {
        ExprKind::Tuple(items) if items.len() == 2 => constant_int(&items[1], env),
        ExprKind::Call { callee, args } => match &callee.kind {
            ExprKind::Name(name) if name == "grad_accum_init" && args.len() == 1 => Some(0),
            ExprKind::Name(name) if name == "grad_accum_add" && args.len() == 3 => {
                accumulator_count(&args[0], env)?.checked_add(constant_int(&args[2], env)?)
            }
            _ => None,
        },
        _ => None,
    }
}

fn constant_int(expr: &Expr, env: &Environment) -> Option<i64> {
    match constant_value(expr, env)? {
        Constant::Int(value) => Some(value),
        Constant::Bool(_) => None,
    }
}

fn same_dimension_factors(a: &[Dim], b: &[Dim]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut counts = HashMap::new();
    for dim in a {
        *counts.entry(dim).or_insert(0usize) += 1;
    }
    b.iter().all(|dim| {
        counts.get_mut(dim).is_some_and(|count| {
            if *count == 0 {
                false
            } else {
                *count -= 1;
                true
            }
        })
    })
}

fn numeric_structure(ty: &Ty) -> bool {
    match ty {
        Ty::Int | Ty::Float | Ty::Tensor(_) | Ty::IntTensor(_) | Ty::Error => true,
        Ty::Tuple(items) => {
            if let [Ty::Str | Ty::StringLiteral(_), value] = items.as_slice() {
                numeric_structure(value)
            } else {
                items.iter().all(numeric_structure)
            }
        }
        Ty::List(items) => items.iter().all(numeric_structure),
        _ => false,
    }
}

fn integer_literal_structure(ty: &Ty) -> bool {
    match ty {
        Ty::Int | Ty::Error => true,
        Ty::List(items) => items.iter().all(integer_literal_structure),
        _ => false,
    }
}

fn checkpoint_structure(ty: &Ty) -> bool {
    match ty {
        Ty::Int
        | Ty::Float
        | Ty::Bool
        | Ty::Str
        | Ty::StringLiteral(_)
        | Ty::Tensor(_)
        | Ty::IntTensor(_)
        | Ty::Error => true,
        Ty::Tuple(items) | Ty::List(items) => items.iter().all(checkpoint_structure),
        _ => false,
    }
}

fn constant_value(expr: &Expr, env: &Environment) -> Option<Constant> {
    match &expr.kind {
        ExprKind::Int(n) => Some(Constant::Int(*n)),
        ExprKind::Bool(value) => Some(Constant::Bool(*value)),
        ExprKind::Name(name) => env
            .iter()
            .rev()
            .find_map(|scope| scope.get(name))
            .and_then(|binding| binding.constant),
        ExprKind::Unary { op, operand } => match (op, constant_value(operand, env)?) {
            (UnaryOp::Neg, Constant::Int(value)) => value.checked_neg().map(Constant::Int),
            (UnaryOp::Not, Constant::Bool(value)) => Some(Constant::Bool(!value)),
            _ => None,
        },
        ExprKind::Binary { op, left, right } => {
            let a = constant_value(left, env)?;
            let b = constant_value(right, env)?;
            match (a, b) {
                (Constant::Int(a), Constant::Int(b)) => match op {
                    BinaryOp::Add => a.checked_add(b).map(Constant::Int),
                    BinaryOp::Sub => a.checked_sub(b).map(Constant::Int),
                    BinaryOp::Mul => a.checked_mul(b).map(Constant::Int),
                    BinaryOp::Div => a.checked_div(b).map(Constant::Int),
                    BinaryOp::Eq => Some(Constant::Bool(a == b)),
                    BinaryOp::Ne => Some(Constant::Bool(a != b)),
                    BinaryOp::Lt => Some(Constant::Bool(a < b)),
                    BinaryOp::Le => Some(Constant::Bool(a <= b)),
                    BinaryOp::Gt => Some(Constant::Bool(a > b)),
                    BinaryOp::Ge => Some(Constant::Bool(a >= b)),
                    _ => None,
                },
                (Constant::Bool(a), Constant::Bool(b)) => match op {
                    BinaryOp::And => Some(Constant::Bool(a && b)),
                    BinaryOp::Or => Some(Constant::Bool(a || b)),
                    BinaryOp::Eq => Some(Constant::Bool(a == b)),
                    BinaryOp::Ne => Some(Constant::Bool(a != b)),
                    _ => None,
                },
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
    fn bf16_matmul_preserves_batch_shape_contract_and_grad_subset() {
        let valid = checked(
            "fn loss(p: Tensor[f32, 2, 3], x: Tensor[f32, 5, 3, 4]) -> Tensor[f32]:\n    let y: Tensor[f32, 5, 2, 4] = matmul_bf16(p, x)\n    return sum(y)\nfn main() -> unit:\n    let g = value_and_grad(loss, zeros(2, 3), zeros(5, 3, 4))\n",
        );
        assert_eq!(
            valid.status,
            CheckStatus::Verified,
            "{:?}",
            valid.diagnostics
        );
        for expr in [
            "matmul_bf16(zeros(2, 3), zeros(2, 4))",
            "matmul_bf16(tensor_i64([[1, 2]]), zeros(2, 1))",
            "matmul_bf16(zeros(2), zeros(2))",
        ] {
            assert_eq!(
                checked(&format!("fn main() -> unit:\n    let x = {expr}\n")).status,
                CheckStatus::Invalid
            );
        }
    }

    #[test]
    fn rope_checks_static_shape_and_position_bounds_and_keeps_runtime_guards() {
        let valid = checked(
            "fn loss(p: Tensor[f32, 1, 2, 3, 4], offset: i64) -> Tensor[f32]:\n    return sum(rope(p, offset, 10000.0))\nfn main() -> unit:\n    let g = value_and_grad(loss, zeros(1, 2, 3, 4), 7)\n",
        );
        assert_ne!(
            valid.status,
            CheckStatus::Invalid,
            "{:?}",
            valid.diagnostics
        );
        assert!(valid.guards.iter().any(|g| g.kind == "rope_theta"));
        for expr in [
            "rope(zeros(1, 2, 3), 0, 10000.0)",
            "rope(zeros(1, 2, 3, 3), 0, 10000.0)",
            "rope(zeros(1, 2, 3, 0), 0, 10000.0)",
            "rope(zeros(1, 2, 3, 4), -1, 10000.0)",
            "rope(zeros(1, 2, 3, 4), 999999, 10000.0)",
            "rope(zeros(1, 2, 3, 4), 0.0, 10000.0)",
        ] {
            assert_eq!(
                checked(&format!("fn main() -> unit:\n    let x = {expr}\n")).status,
                CheckStatus::Invalid,
                "{expr}"
            );
        }
    }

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
        for value in ["()", "[zeros(1)]", "(zeros(1), 1.0)"] {
            let result = checked(&format!(
                "fn main() -> unit:\n    save_tensors(\"absent\", {value})\n"
            ));
            assert_eq!(result.status, CheckStatus::Invalid);
        }
        let nested = checked(
            "fn main() -> unit:\n    let p = ((zeros(1),),)\n    save_tensors(\"absent\", p)\n    let restored = load_tensors(\"absent\", p)\n    let weight: Tensor[f32, 1] = restored[0][0]\n",
        );
        assert_eq!(nested.status, CheckStatus::Verified);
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

    #[test]
    fn maximum_supported_function_depth_can_end_in_grouped_attention() {
        // Exercise the full existing 64-function allowance. Builtin temporaries
        // must not be retained in every recursive user-call frame.
        let mut source = String::new();
        for index in 0..63 {
            source.push_str(&format!(
                "fn supported{index}() -> Tensor[f32,1,4,2,3]:\n    return supported{}()\n",
                index + 1
            ));
        }
        source.push_str("fn supported63() -> Tensor[f32,1,4,2,3]:\n    return grouped_attention(zeros(1,4,2,2),zeros(1,2,3,2),zeros(1,2,3,3))\n");
        let result = checked(&source);
        assert!(
            matches!(result.status, CheckStatus::Verified | CheckStatus::Guarded),
            "{:?}",
            result.diagnostics
        );
        assert!(result.diagnostics.is_empty());
    }

    #[test]
    fn repeated_callee_obligations_remain_a_bounded_dag_with_callsite_guards() {
        let mut source = String::new();
        for index in 0..35 {
            source.push_str(&format!(
                "fn dag{index}(x: Tensor[f32, *]) -> unit:\n    dag{}(x)\n    dag{}(x)\n",
                index + 1,
                index + 1,
            ));
        }
        source.push_str("fn dag35(x: Tensor[f32, *]) -> unit:\n    mean(x)\n");
        let result = checked(&source);
        assert_eq!(result.status, CheckStatus::Guarded);
        assert!(result.diagnostics.is_empty());
        assert_eq!(result.guards.len(), 71);
        let first_calls: Vec<_> = result
            .guards
            .iter()
            .filter(|guard| matches!(guard.span.line_start, 2 | 3))
            .collect();
        assert_eq!(first_calls.len(), 2, "both callsites retain their guards");

        source.push_str("fn main() -> unit:\n    dag0(zeros(0))\n");
        let invalid = checked(&source);
        assert_eq!(invalid.status, CheckStatus::Invalid);
        let mismatch = invalid
            .diagnostics
            .iter()
            .find(|diagnostic| diagnostic.code == "NR-SHAPE-001")
            .unwrap();
        assert_eq!(mismatch.primary_span.as_ref().unwrap().line_start, 109);
    }

    #[test]
    fn reused_broadcast_dimensions_stop_before_exponential_tree_expansion() {
        let mut source = String::from(
            "fn grow(x: Tensor[f32, *], y: Tensor[f32, *]) -> unit:\n    let a0 = x\n    let a1 = y\n",
        );
        for index in 2..40 {
            source.push_str(&format!(
                "    let a{index} = a{} + a{}\n",
                index - 2,
                index - 1,
            ));
        }
        let result = checked(&source);
        assert_eq!(result.status, CheckStatus::Unsupported);
        assert!(result.diagnostics.iter().any(|diagnostic| {
            diagnostic.code == "NR-UNSUPPORTED-015"
                && diagnostic.message.contains("symbolic dimension")
        }));
        assert!(result.guards.len() < 40);
    }

    #[test]
    fn overall_constraint_work_has_a_terminal_diagnostic() {
        let mut source = String::from(
            "fn f(x: Tensor[f32, *, *, *, *, *, *, *, *, *, *, *, *, *, *, *, *]) -> unit:\n",
        );
        // Each known-compatible matmul still performs constraint work. A cap on
        // emitted guards alone would not bound this repeated proven work.
        for _ in 0..(MAX_CONSTRAINT_WORK / 3 + 1) {
            source.push_str("    zeros(1, 1) @ zeros(1, 1)\n");
        }
        let result = checked(&source);
        assert_eq!(result.status, CheckStatus::Unsupported);
        assert!(result.guards.is_empty());
        assert_eq!(result.diagnostics.len(), 1);
        assert!(result.diagnostics[0].message.contains("constraint work"));
    }

    #[test]
    fn guard_record_limit_does_not_turn_incomplete_analysis_into_verified() {
        let mut source = String::from("fn f(x: Tensor[f32, *]) -> unit:\n");
        for _ in 0..=MAX_GUARDS {
            source.push_str("    mean(x)\n");
        }
        let result = checked(&source);
        assert_eq!(result.status, CheckStatus::Unsupported);
        assert_eq!(result.guards.len(), MAX_GUARDS);
        assert_eq!(result.diagnostics.len(), 1);
        assert!(result.diagnostics[0].message.contains("guard count"));
    }

    #[test]
    fn type_diagnostics_do_not_claim_a_device_before_session_selection() {
        let result = checked(
            "fn f(x: Tensor[f32, 2]) -> f32:\n    return x\nfn main() -> unit:\n    return\n",
        );
        assert_eq!(result.status, CheckStatus::Invalid);
        let tensor = result
            .diagnostics
            .iter()
            .filter_map(|diagnostic| diagnostic.actual.as_ref())
            .find(|value| value["type"] == "Tensor")
            .unwrap();
        assert!(tensor.get("device").is_none());
        assert_eq!(tensor["dtype"], "f32");
    }

    #[test]
    fn diagnostic_limit_includes_the_terminal_analysis_record() {
        let mut source = String::from("fn main() -> unit:\n");
        for index in 0..200 {
            source.push_str(&format!("    unknown{index}()\n"));
        }
        let result = checked(&source);
        // Real errors retain Invalid precedence over the terminal Unsupported.
        assert_eq!(result.status, CheckStatus::Invalid);
        assert_eq!(result.diagnostics.len(), MAX_DIAGNOSTICS);
        assert_eq!(
            result.diagnostics.last().unwrap().code,
            "NR-UNSUPPORTED-015"
        );
        assert!(
            result
                .diagnostics
                .last()
                .unwrap()
                .message
                .contains("64 records")
        );
    }

    #[test]
    fn reused_tuple_and_list_types_are_bounded_before_exponential_cloning() {
        for (open, close) in [("(", ")"), ("[", "]")] {
            let mut source = String::from("fn main() -> unit:\n    let a0 = 1\n");
            for index in 1..40 {
                source.push_str(&format!(
                    "    let a{index} = {open}a{}, a{}{close}\n",
                    index - 1,
                    index - 1,
                ));
            }
            let result = checked(&source);
            assert_eq!(result.status, CheckStatus::Unsupported);
            assert_eq!(result.diagnostics.len(), 1);
            assert!(result.diagnostics[0].message.contains("static type tree"));
        }
    }

    #[test]
    fn alias_created_type_depth_is_bounded_even_with_shallow_ast_nodes() {
        let mut source = String::from("fn main() -> unit:\n    let a0 = 1\n");
        for index in 1..100 {
            source.push_str(&format!("    let a{index} = (a{},)\n", index - 1));
        }
        let result = checked(&source);
        assert_eq!(result.status, CheckStatus::Unsupported);
        assert!(result.diagnostics[0].message.contains("depth 64"));
    }

    #[test]
    fn repeated_environment_copies_consume_the_overall_static_work_budget() {
        let mut source = String::from("fn main() -> unit:\n");
        for index in 0..100 {
            source.push_str(&format!("    let a{index} = zeros(1)\n"));
        }
        for _ in 0..1_000 {
            source.push_str("    if true:\n        print(1)\n");
        }
        let result = checked(&source);
        assert_eq!(result.status, CheckStatus::Unsupported);
        assert_eq!(result.diagnostics.len(), 1);
        assert!(result.diagnostics[0].message.contains("static type work"));
    }

    #[test]
    fn user_facing_shape_names_preserve_internal_proof_identity() {
        let first = Dim::Symbol("1::B".into());
        let second = Dim::Symbol("2::B".into());
        assert_eq!(first.description(), "B");
        assert_eq!(second.description(), "B");
        assert_ne!(first, second);
        assert!(!same_dimension_factors(
            std::slice::from_ref(&first),
            std::slice::from_ref(&second)
        ));
        assert!(same_dimension_factors(
            &[first.clone(), Dim::Known(2)],
            &[Dim::Known(2), first]
        ));
        let checked = checked(
            "fn f[B, C](x: Tensor[f32, B, C]) -> Tensor[f32, B, C]:\n    return x + transpose(x)\n",
        );
        assert_eq!(checked.status, CheckStatus::Guarded);
        assert!(
            checked
                .guards
                .iter()
                .all(|guard| !guard.requirement.contains("::"))
        );
    }

    #[test]
    fn integer_tensor_contracts_keep_dtype_and_shape_bindings() {
        let result = checked(
            "fn same[N](ids: Tensor[i64, N]) -> Tensor[i64, N]:\n    return ids\nfn main() -> unit:\n    let ids: Tensor[i64, 3] = same(tensor_i64([1, 2, 3]))\n    let matrix: Tensor[i64, 1, 3] = reshape(ids, 1, 3)\n    let flipped: Tensor[i64, 3, 1] = transpose(matrix)\n    let constant: Tensor[i64, 3, 1] = stop_gradient(flipped)\n    let scalar: i64 = item(tensor_i64(7))\n",
        );
        assert_eq!(
            result.status,
            CheckStatus::Verified,
            "{:?}",
            result.diagnostics
        );
        for source in [
            "let x = tensor_i64([1.0])",
            "let x = tensor_i64([[1], [2, 3]])",
            "let x: Tensor[i64, 2] = tensor([1, 2])",
            "let x: Tensor[f32, 2] = tensor_i64([1, 2])",
            "let x = softmax(tensor_i64([1, 2]), 0)",
        ] {
            assert_eq!(
                checked(&format!("fn main() -> unit:\n    {source}\n")).status,
                CheckStatus::Invalid,
                "{source}"
            );
        }
        let wrong = checked(
            "fn same[N](x: Tensor[i64, N], y: Tensor[i64, N]) -> unit:\n    print(x)\nfn main() -> unit:\n    same(tensor_i64([1]), tensor_i64([1, 2]))\n",
        );
        assert_eq!(wrong.status, CheckStatus::Invalid);
    }

    #[test]
    fn batched_matmul_and_transpose_prove_result_shapes() {
        let result = checked(
            "fn main() -> unit:\n    let a: Tensor[f32, 4, 2, 5] = zeros(4, 2, 3) @ zeros(3, 5)\n    let b: Tensor[f32, 7, 4, 2, 5] = zeros(7, 1, 2, 3) @ zeros(4, 3, 5)\n    let c: Tensor[f32, 7, 4, 5, 2] = transpose(b, -1, -2)\n",
        );
        assert_eq!(
            result.status,
            CheckStatus::Verified,
            "{:?}",
            result.diagnostics
        );
        for value in [
            "zeros(4, 2, 3) @ zeros(5, 3, 2)",
            "zeros(2, 3) @ zeros(2, 4)",
            "transpose(zeros(2, 3, 4), 0, 3)",
        ] {
            assert_eq!(
                checked(&format!("fn main() -> unit:\n    print({value})\n")).status,
                CheckStatus::Invalid,
                "{value}"
            );
        }
    }

    #[test]
    fn embedding_classification_and_attention_have_shape_and_ad_contracts() {
        let valid = checked(
            "fn loss(p: ((str, Tensor[f32, 4, 3]), (str, Tensor[f32, 3])), ids: Tensor[i64, 2]) -> Tensor[f32]:\n    let logits = embedding(p[0][1], ids) + p[1][1]\n    return cross_entropy(logits, ids, -1)\nfn main() -> unit:\n    let p = ((\"embedding\", zeros(4, 3)), (\"bias\", zeros(3)))\n    let result = value_and_grad(loss, p, tensor_i64([0, 1]))\n    let attention: Tensor[f32, 2, 4, 5] = causal_attention(zeros(2, 4, 3), zeros(2, 4, 3), zeros(2, 4, 5))\n    let normalized: Tensor[f32, 2, 4, 5] = layer_norm(attention, 0.00001)\n",
        );
        assert_eq!(
            valid.status,
            CheckStatus::Guarded,
            "{:?}",
            valid.diagnostics
        );
        for call in [
            "embedding(zeros(2), tensor_i64([1]))",
            "embedding(zeros(2, 3), tensor([1.0]))",
            "cross_entropy(zeros(2, 3), tensor_i64([1]))",
            "cross_entropy(zeros(0, 3), tensor_i64([]))",
            "cross_entropy(zeros(2, 0), tensor_i64([0, 0]))",
            "layer_norm(tensor(1.0), 0.00001)",
            "causal_attention(zeros(2, 4, 3), zeros(2, 4, 2), zeros(2, 4, 5))",
            "causal_attention(zeros(2, 4, 3), zeros(2, 4, 3), zeros(1, 4, 5))",
        ] {
            assert_eq!(
                checked(&format!("fn main() -> unit:\n    print({call})\n")).status,
                CheckStatus::Invalid,
                "{call}"
            );
        }
        let scalar = checked(
            "fn main() -> unit:\n    let loss: Tensor[f32] = cross_entropy(zeros(3), tensor_i64(1))\n",
        );
        assert_eq!(scalar.status, CheckStatus::Guarded);
    }

    #[test]
    fn linear_cross_entropy_shapes_types_and_chunk_bounds_are_checked() {
        let result = checked(
            "fn loss(w: Tensor[f32,2,5]) -> Tensor[f32]:\n    return linear_cross_entropy(zeros(3,2),w,zeros(5),tensor_i64([0,-1,4]),2,-1)\nfn main() -> unit:\n    let result=value_and_grad(loss,zeros(2,5))\n    let empty=linear_cross_entropy(zeros(0,2),zeros(2,5),zeros(5),tensor_i64([]),65536,-1)\n    let scalar=linear_cross_entropy(zeros(2),zeros(2,5),zeros(5),tensor_i64(4),1,-1)\n",
        );
        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        for expression in [
            "linear_cross_entropy(zeros(2,3),zeros(4,5),zeros(5),tensor_i64([0,1]),2,-1)",
            "linear_cross_entropy(zeros(2,3),zeros(3,5),zeros(4),tensor_i64([0,1]),2,-1)",
            "linear_cross_entropy(zeros(2,3),zeros(3,5),zeros(5),tensor_i64([0]),2,-1)",
            "linear_cross_entropy(zeros(2,3),zeros(3,5),zeros(5),zeros(2),2,-1)",
            "linear_cross_entropy(zeros(2,3),zeros(3,0),zeros(0),tensor_i64([0,1]),2,-1)",
            "linear_cross_entropy(zeros(2,3),zeros(3,5),zeros(5),tensor_i64([0,1]),0,-1)",
            "linear_cross_entropy(zeros(2,3),zeros(3,5),zeros(5),tensor_i64([0,1]),65537,-1)",
            "linear_cross_entropy(zeros(2,3),zeros(3,5),zeros(5),tensor_i64([0,1]),2.0,-1)",
            "linear_cross_entropy(zeros(2,3))",
        ] {
            assert_eq!(
                checked(&format!(
                    "fn main() -> unit:\n    let result={expression}\n"
                ))
                .status,
                CheckStatus::Invalid,
                "{expression}"
            );
        }
    }

    #[test]
    fn grouped_attention_shapes_and_head_divisibility_are_checked() {
        let valid = checked(
            "fn main() -> unit:\n    let x: Tensor[f32,2,8,3,5] = grouped_attention(zeros(2,8,3,4),zeros(2,2,7,4),zeros(2,2,7,5))\n    let y: Tensor[f32,2,8,3,5] = grouped_causal_attention(zeros(2,8,3,4),zeros(2,2,7,4),zeros(2,2,7,5))\n",
        );
        assert_ne!(
            valid.status,
            CheckStatus::Invalid,
            "{:?}",
            valid.diagnostics
        );
        for call in [
            "grouped_attention(zeros(1,3,2,4),zeros(1,2,7,4),zeros(1,2,7,5))",
            "grouped_attention(zeros(1,4,2,4),zeros(1,0,7,4),zeros(1,0,7,5))",
            "grouped_attention(zeros(1,4,2,4),zeros(1,2,7,4),zeros(1,1,7,5))",
            "grouped_attention(zeros(1,4,2,4),zeros(1,2,7,3),zeros(1,2,7,5))",
            "grouped_causal_attention(zeros(1,4,2,4),zeros(1,2,7,4),zeros(1,2,6,5))",
            "grouped_attention(zeros(4,2,4),zeros(2,7,4),zeros(2,7,5))",
            "grouped_attention(tensor_i64([1]),zeros(1,2,7,4),zeros(1,2,7,5))",
        ] {
            assert_eq!(
                checked(&format!("fn main() -> unit:\n    print({call})\n")).status,
                CheckStatus::Invalid,
                "{call}"
            );
        }
        let grad = checked(
            "fn loss(p: Tensor[f32,1,2,3,2]) -> Tensor[f32]:\n    return sum(grouped_attention(zeros(1,4,2,2),p,p))\nfn main() -> unit:\n    let result=value_and_grad(loss,zeros(1,2,3,2))\n",
        );
        assert_ne!(grad.status, CheckStatus::Invalid, "{:?}", grad.diagnostics);
    }

    #[test]
    fn optimizer_state_and_checkpoints_preserve_named_parameter_tree_types() {
        let valid = checked(
            "fn main() -> unit:\n    let p = ((\"w\", randn(42, 2, 3)), (\"b\", zeros(3)))\n    let g = clip_grad_norm(p, 1.0)\n    let state = adamw_init(p)\n    let next = adamw(p, g, state, 0.001, 0.9, 0.999, 0.00000001, 0.01)\n    let model = sgd(next[0], g, 0.1)\n    let snapshot = (model, next[1], 12, 42, fingerprint(\"absent.txt\"), [true, \"v1\"], tensor_i64([1, 2]))\n    save_checkpoint(\"absent.bin\", snapshot)\n    let restored = load_checkpoint(\"absent.bin\", snapshot)\n    let w: Tensor[f32, 2, 3] = restored[0][0][1]\n    save_tensors(\"absent.safetensors\", model)\n",
        );
        assert_eq!(
            valid.status,
            CheckStatus::Guarded,
            "{:?}",
            valid.diagnostics
        );
        for call in [
            "adamw_init(tensor_i64([1]))",
            "adamw_init((\"name\", 1))",
            "adamw(zeros(2), zeros(3), adamw_init(zeros(2)), 0.1, 0.9, 0.999, 0.00001, 0.0)",
            "adamw(zeros(2), zeros(2), adamw_init(zeros(3)), 0.1, 0.9, 0.999, 0.00001, 0.0)",
            "save_checkpoint(\"absent\", csv_batches(\"absent.csv\", \"x\", \"y\", 2))",
        ] {
            assert_eq!(
                checked(&format!("fn main() -> unit:\n    let x = {call}\n")).status,
                CheckStatus::Invalid,
                "{call}"
            );
        }
    }

    #[test]
    fn token_stream_shapes_are_explicit_and_text_effects_stay_outside_autodiff() {
        let valid = checked(
            "fn main() -> unit:\n    let sequence = 16\n    let batch = 2\n    let count: i64 = token_count(\"absent.txt\")\n    let tokens: Tensor[i64, *] = tokenize(\"hello\")\n    let text: str = decode_tokens(tokens)\n    let part = token_batch(\"absent.txt\", sequence, batch, 42, 0)\n    let x: Tensor[i64, 2, 16] = part[0]\n    let y: Tensor[i64, 2, 16] = part[1]\n    let cursor: i64 = part[2]\n",
        );
        assert_eq!(
            valid.status,
            CheckStatus::Verified,
            "{:?}",
            valid.diagnostics
        );
        assert_eq!(
            checked("fn main() -> unit:\n    token_batch(\"absent\", 0, 2, 42, 0)\n").status,
            CheckStatus::Invalid
        );
        for effect in [
            "tokenize(\"hi\")",
            "token_batch(\"absent\", 2, 2, 42, 0)",
            "fingerprint(\"absent\")",
            "randn(42, 2)",
            "adamw_init(p)",
            "save_checkpoint(\"absent\", p)",
        ] {
            let result = checked(&format!(
                "fn loss(p: Tensor[f32, 2]) -> Tensor[f32]:\n    let side = {effect}\n    return sum(p)\nfn main() -> unit:\n    print(value_and_grad(loss, zeros(2)))\n"
            ));
            assert_eq!(result.status, CheckStatus::Unsupported, "{effect}");
        }
    }

    #[test]
    fn list_types_survive_branch_loop_and_nested_joins() {
        for control in ["if true:", "for i in range(2):"] {
            for (initial, assigned, invalid, valid) in [
                ("[a]", "[b]", "xs + 1", "sum(xs[0])"),
                ("([a],)", "([b],)", "xs[0] + 1", "sum(xs[0][0])"),
                ("[[a]]", "[[b]]", "xs[0] + 1", "sum(xs[0][0])"),
            ] {
                let source = format!(
                    "fn probe(a: Tensor[f32, *], b: Tensor[f32, *]) -> unit:\n    var xs = {initial}\n    {control}\n        xs = {assigned}\n    print({invalid})\n"
                );
                let result = checked(&source);
                assert_eq!(result.status, CheckStatus::Invalid, "{source}");
                assert!(
                    result
                        .diagnostics
                        .iter()
                        .any(|diagnostic| diagnostic.code == "NR-TYPE-001")
                );
                let result = checked(&source.replace(invalid, valid));
                assert_eq!(result.status, CheckStatus::Guarded);
                assert!(result.diagnostics.is_empty());
            }
        }
    }

    #[test]
    fn homogeneous_list_indices_depend_on_type_not_literal_syntax() {
        let result = checked(
            "fn main() -> unit:\n    let xs = [1.0, 2.0]\n    let alias = xs\n    for i in range(2):\n        let a: f32 = alias[i]\n        let b: f32 = [1.0, 2.0][i]\n",
        );
        assert_eq!(result.status, CheckStatus::Verified);
        for collection in ["[1, true]", "(1, 2)", "[]"] {
            let result = checked(&format!(
                "fn main() -> unit:\n    let xs = {collection}\n    for i in range(2):\n        print(xs[i])\n"
            ));
            assert_eq!(result.status, CheckStatus::Unsupported, "{collection}");
        }
    }

    #[test]
    fn immutable_scalar_constants_preserve_shapes_axes_and_index_checks() {
        let result = checked(
            "fn main() -> unit:\n    let width = 1 + 2\n    let axis = width - 2\n    let keep = not false\n    let x: Tensor[f32, 2, 3] = zeros(2, width)\n    let a: Tensor[f32, 2, 1] = mean(x, axis=axis, keepdims=keep)\n    let b: Tensor[f32, 2] = sum(x, axis, false)\n    let c: Tensor[f32, 6] = reshape(x, 2 * width)\n    let i = 0\n    let chosen: i64 = (1, true)[i]\n",
        );
        assert_eq!(
            result.status,
            CheckStatus::Verified,
            "{:?}",
            result.diagnostics
        );
        let invalid = checked(
            "fn main() -> unit:\n    let width = 2\n    let x: Tensor[f32, 3] = zeros(width)\n",
        );
        assert_eq!(invalid.status, CheckStatus::Invalid);
        let invalid = checked("fn main() -> unit:\n    let index = 2\n    print([1, 2][index])\n");
        assert_eq!(invalid.status, CheckStatus::Invalid);
        for declaration in ["var axis = 1", "var mutable = 1\n    let axis = mutable"] {
            let result = checked(&format!(
                "fn main() -> unit:\n    {declaration}\n    print(sum(zeros(2, 3), axis))\n"
            ));
            assert_eq!(result.status, CheckStatus::Unsupported);
        }
        let guarded = checked(
            "fn main() -> unit:\n    let width = 9223372036854775807 + 1\n    print(zeros(width))\n",
        );
        assert_eq!(
            guarded.status,
            CheckStatus::Guarded,
            "Overflow must not become a wrapped static dimension"
        );
    }

    #[test]
    fn keepdims_preserves_rank_and_requires_known_bool() {
        let result = checked(
            "fn main() -> unit:\n    let a: Tensor[f32, 2, 1] = sum(zeros(2, 0), axis=-1, keepdims=true)\n    let b: Tensor[f32, 1, 3] = mean(zeros(2, 3), keepdims=true, axis=0)\n    let c: Tensor[f32, 2] = mean(zeros(2, 3), 1, false)\n    let d: Tensor[f32, 2, 3] = softmax(zeros(2, 3), axis=1)\n",
        );
        assert_eq!(
            result.status,
            CheckStatus::Verified,
            "{:?}",
            result.diagnostics
        );
        let unknown =
            checked("fn apply(keep: bool) -> unit:\n    print(mean(zeros(2, 3), 1, keep))\n");
        assert_eq!(unknown.status, CheckStatus::Unsupported);
        let empty = checked("fn main() -> unit:\n    print(mean(zeros(2, 0), 1, true))\n");
        assert_eq!(empty.status, CheckStatus::Invalid);
    }

    #[test]
    fn metric_and_finite_checks_have_types_and_transitive_effect_restrictions() {
        let valid = checked(
            "fn main() -> unit:\n    assert_finite((zeros(2), [1.0, 2]))\n    emit_metric(\"loss\", 0.5, 1)\n",
        );
        assert_eq!(valid.status, CheckStatus::Guarded);
        for call in [
            "assert_finite(true)",
            "assert_finite((zeros(1), \"bad\"))",
            "emit_metric(1, 0.5, 1)",
            "emit_metric(\"loss\", tensor(0.5), 1)",
            "emit_metric(\"loss\", 0.5, 1.0)",
        ] {
            assert_eq!(
                checked(&format!("fn main() -> unit:\n    {call}\n")).status,
                CheckStatus::Invalid,
                "{call}"
            );
        }
        for effect in ["assert_finite(p)", "emit_metric(\"loss\", 0.5, 1)"] {
            let result = checked(&format!(
                "fn helper(p: Tensor[f32]) -> Tensor[f32]:\n    {effect}\n    return p * p\nfn loss(p: Tensor[f32]) -> Tensor[f32]:\n    return helper(p)\nfn main() -> unit:\n    print(value_and_grad(loss, tensor(1.0)))\n"
            ));
            assert_eq!(result.status, CheckStatus::Unsupported, "{effect}");
        }
    }

    #[test]
    fn metric_value_constraints_are_reported_as_runtime_guards() {
        for arguments in [
            "\"loss\", 0.5, -1",
            "\"   \", 0.5, 1",
            "\"loss\", 1.0 / 0.0, 1",
        ] {
            let result = checked(&format!(
                "fn main() -> unit:\n    emit_metric({arguments})\n"
            ));
            assert_eq!(result.status, CheckStatus::Guarded, "{arguments}");
            assert!(result.guards.iter().any(|guard| {
                guard.kind == "metric_values"
                    && guard.requirement.contains("1024 UTF-8 bytes")
                    && guard.requirement.contains("value is finite")
                    && guard.requirement.contains("step is nonnegative")
            }));
        }
    }

    #[test]
    fn assertions_accept_an_optional_string_message() {
        let valid = checked(
            "fn main() -> unit:\n    assert(true)\n    assert(true, \"training data must be nonempty\")\n",
        );
        assert_eq!(valid.status, CheckStatus::Verified);
        for arguments in ["", "1", "true, 1", "true, \"message\", false"] {
            let result = checked(&format!("fn main() -> unit:\n    assert({arguments})\n"));
            assert_eq!(result.status, CheckStatus::Invalid, "{arguments}");
        }
    }

    #[test]
    fn axis_reductions_preserve_unreduced_shape_and_normalize_negative_axes() {
        let result = checked(
            "fn main() -> unit:\n    let x = zeros(2, 3, 4)\n    let a: Tensor[f32, 2, 4] = sum(x, 1)\n    let b: Tensor[f32, 2, 3] = mean(x, -1)\n    let c: Tensor[f32, 3, 4] = sum(x, 1 - 1)\n    let d: Tensor[f32] = sum(zeros(2), -1)\n    let e: Tensor[f32] = mean(x)\n    let f: Tensor[f32, 2, 3, 4] = softmax(x, -2)\n    let g: Tensor[f32, 2, 3, 4] = log_softmax(x, 2)\n",
        );
        assert_eq!(
            result.status,
            CheckStatus::Verified,
            "{:?}",
            result.diagnostics
        );
        let wrong =
            checked("fn main() -> unit:\n    let x: Tensor[f32, 2, 3] = sum(zeros(2, 3, 4), 1)\n");
        assert_eq!(wrong.status, CheckStatus::Invalid);
    }

    #[test]
    fn reduction_axes_require_constant_in_bounds_integer_expressions() {
        for operation in ["sum", "mean", "softmax", "log_softmax"] {
            for (tensor, axis) in [
                ("zeros(2, 3)", "2"),
                ("zeros(2, 3)", "-3"),
                ("tensor(1.0)", "0"),
            ] {
                let result = checked(&format!(
                    "fn main() -> unit:\n    let x = {operation}({tensor}, {axis})\n"
                ));
                assert_eq!(
                    result.status,
                    CheckStatus::Invalid,
                    "{operation} {tensor} {axis}"
                );
                assert!(result.diagnostics.iter().any(|d| d.code == "NR-SHAPE-001"));
            }
            let dynamic = checked(&format!(
                "fn apply(axis: i64) -> unit:\n    let x = {operation}(zeros(2, 3), axis)\n"
            ));
            assert_eq!(dynamic.status, CheckStatus::Unsupported);
            assert!(
                dynamic
                    .diagnostics
                    .iter()
                    .any(|d| d.code == "NR-UNSUPPORTED-015")
            );
            let bad_type = checked(&format!(
                "fn main() -> unit:\n    let x = {operation}(zeros(2, 3), true)\n"
            ));
            assert_eq!(bad_type.status, CheckStatus::Invalid);
        }
    }

    #[test]
    fn axis_reduction_empty_contract_depends_only_on_selected_axis() {
        let allowed = checked(
            "fn main() -> unit:\n    let a: Tensor[f32, 2] = sum(zeros(2, 0), 1)\n    let b: Tensor[f32, 0] = mean(zeros(0, 2), 1)\n    let c: Tensor[f32, 0, 2] = softmax(zeros(0, 2), 1)\n    let d: Tensor[f32, 0, 2] = log_softmax(zeros(0, 2), -1)\n",
        );
        assert_eq!(
            allowed.status,
            CheckStatus::Verified,
            "{:?}",
            allowed.diagnostics
        );
        for operation in ["mean", "softmax", "log_softmax"] {
            let invalid = checked(&format!(
                "fn main() -> unit:\n    let x = {operation}(zeros(2, 0), 1)\n"
            ));
            assert_eq!(invalid.status, CheckStatus::Invalid);
            let guarded = checked(&format!(
                "fn apply(x: Tensor[f32, *, *]) -> unit:\n    let y = {operation}(x, 1)\n"
            ));
            assert_eq!(guarded.status, CheckStatus::Guarded);
            assert!(
                guarded
                    .guards
                    .iter()
                    .any(|guard| guard.kind == "nonempty_reduction")
            );
            let called = checked(&format!(
                "fn apply(x: Tensor[f32, *, *]) -> unit:\n    let y = {operation}(x, 1)\nfn main() -> unit:\n    apply(zeros(2, 0))\n"
            ));
            assert_eq!(called.status, CheckStatus::Invalid);
        }
    }

    #[test]
    fn classification_loss_using_log_softmax_is_differentiable() {
        let result = checked(
            "fn loss[B](weights: Tensor[f32, 2, 3], x: Tensor[f32, B, 2], targets: Tensor[f32, B, 3]) -> Tensor[f32]:\n    let logits = x @ weights\n    return -mean(sum(targets * log_softmax(logits, 1), -1))\nfn probabilities[B](weights: Tensor[f32, 2, 3], x: Tensor[f32, B, 2]) -> Tensor[f32]:\n    return sum(softmax(x @ weights, -1))\nfn main() -> unit:\n    let a = value_and_grad(loss, zeros(2, 3), zeros(4, 2), zeros(4, 3))\n    let b = value_and_grad(probabilities, zeros(2, 3), zeros(4, 2))\n",
        );
        assert_eq!(
            result.status,
            CheckStatus::Guarded,
            "{:?}",
            result.diagnostics
        );
        assert!(result.diagnostics.is_empty());
    }

    #[test]
    fn axis_operations_reject_wrong_arity_and_non_tensor_inputs() {
        for call in [
            "sum()",
            "sum(zeros(2), 0, 1)",
            "mean()",
            "mean(zeros(2), 0, 1)",
            "softmax(zeros(2))",
            "log_softmax(zeros(2))",
            "softmax(zeros(2), 0, 1)",
            "log_softmax(zeros(2), 0, 1)",
            "sum(1.0, 0)",
            "mean(1.0, 0)",
            "softmax(1.0, 0)",
            "log_softmax(1.0, 0)",
        ] {
            let result = checked(&format!("fn main() -> unit:\n    let x = {call}\n"));
            assert_eq!(result.status, CheckStatus::Invalid, "{call}");
        }
    }

    #[test]
    fn model_metric_function_remains_available_and_emission_is_distinct() {
        let result = checked(
            "fn metric() -> str:\n    return \"loss\"\nfn train() -> unit:\n    emit_metric(metric(), 0.5, 1)\nfn main() -> unit:\n    train()\n",
        );
        assert_eq!(
            result.status,
            CheckStatus::Guarded,
            "{:?}",
            result.diagnostics
        );
        assert!(!builtin("metric"));
        assert!(builtin("emit_metric"));
    }

    #[test]
    fn new_type_variants_and_optimizer_results_obey_target_resource_budgets() {
        for scalar in ["zeros(1)", "tensor_i64([1])"] {
            let mut code = format!("fn main() -> unit:\n    let p0 = {scalar}\n");
            for index in 1..14 {
                code.push_str(&format!(
                    "    let p{index} = (p{}, p{})\n",
                    index - 1,
                    index - 1
                ));
            }
            let result = checked(&code);
            assert_eq!(result.status, CheckStatus::Unsupported);
            assert_eq!(
                result.diagnostics.last().unwrap().code,
                "NR-UNSUPPORTED-015"
            );
        }
        let mut code = String::from("fn main() -> unit:\n    let p0 = zeros(1)\n");
        for index in 1..13 {
            code.push_str(&format!(
                "    let p{index} = (p{}, p{})\n",
                index - 1,
                index - 1
            ));
        }
        code.push_str("    let state = adamw_init(p12)\n");
        assert_eq!(checked(&code).status, CheckStatus::Unsupported);
    }
}
