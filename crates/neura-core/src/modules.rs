//! Resolve local, declaration-only modules into one source-mapped program.

use crate::builtins::is_builtin as builtin;

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::ast::*;
use crate::diagnostics::{Diagnostic, Source, Span};
use crate::parser::parse;

const MAX_MODULES: usize = 64;
const MAX_IMPORT_DEPTH: usize = 32;
const MAX_FILE_BYTES: usize = 1024 * 1024;
const MAX_TOTAL_BYTES: usize = 4 * 1024 * 1024;
const MAX_DIAGNOSTICS: usize = 64;

#[derive(Clone, Debug)]
pub struct LoadedProgram {
    pub source: Source,
    pub program: Program,
}

#[derive(Clone, Copy)]
struct Origin {
    module: usize,
    span: Span,
}

struct Module {
    source: Source,
    program: Program,
    dependencies: Vec<Option<usize>>,
    visiting: bool,
    height: usize,
}

struct Loader {
    root: PathBuf,
    modules: Vec<Module>,
    paths: HashMap<PathBuf, usize>,
    failed: HashSet<PathBuf>,
    total_bytes: usize,
    diagnostics: Vec<Diagnostic>,
}

/// Load one entry file and its explicit local imports. No user code is executed.
/// Directory-to-main.nr selection belongs to the CLI, not this file API.
pub fn load(path: impl AsRef<Path>) -> Result<LoadedProgram, Vec<Diagnostic>> {
    let requested = path.as_ref();
    let canonical = std::fs::canonicalize(requested).map_err(|error| {
        vec![Diagnostic::external(
            "NR-IO-001",
            "load",
            format!("Cannot open {}: {error}", requested.display()),
        )]
    })?;
    let root = canonical.parent().unwrap_or(Path::new("")).to_owned();
    let mut loader = Loader {
        root,
        modules: Vec::new(),
        paths: HashMap::new(),
        failed: HashSet::new(),
        total_bytes: 0,
        diagnostics: Vec::new(),
    };
    loader.visit(canonical, None, 0);
    if !loader.diagnostics.is_empty() {
        return Err(loader.diagnostics);
    }
    let bindings = loader.bindings();
    if !loader.diagnostics.is_empty() {
        return Err(loader.diagnostics);
    }
    let sources = loader
        .modules
        .iter()
        .map(|module| module.source.clone())
        .collect();
    let (source, offsets) = Source::bundle(sources);
    let mut functions = Vec::new();
    let mut type_aliases = Vec::new();
    for (id, module) in loader.modules.iter().enumerate() {
        for original in &module.program.type_aliases {
            let mut alias = original.clone();
            alias.name = internal_name(id, &alias.name);
            rewrite_type(&mut alias.ty, &bindings[id], id);
            rebase(&mut alias.span, offsets[id]);
            rebase_type(&mut alias.ty, offsets[id]);
            type_aliases.push(alias);
        }
        for original in &module.program.functions {
            let mut function = original.clone();
            for parameter in &mut function.params {
                rewrite_type(&mut parameter.ty, &bindings[id], id);
            }
            rewrite_type(&mut function.return_type, &bindings[id], id);
            let mut locals = vec![function.params.iter().map(|p| p.name.clone()).collect()];
            rewrite_block(&mut function.body, &bindings[id], &mut locals, id);
            function.name = internal_name(id, &function.name);
            rebase_function(&mut function, offsets[id]);
            functions.push(function);
        }
    }
    Ok(LoadedProgram {
        source,
        program: Program {
            imports: Vec::new(),
            type_aliases,
            functions,
        },
    })
}

impl Loader {
    fn push(&mut self, diagnostic: Diagnostic) {
        if self.diagnostics.len() < MAX_DIAGNOSTICS {
            self.diagnostics.push(diagnostic);
        }
    }

    fn error(
        &mut self,
        origin: Option<Origin>,
        code: &str,
        phase: &str,
        message: impl Into<String>,
    ) {
        let message = message.into();
        let diagnostic = match origin {
            Some(origin) => Diagnostic::error(
                &self.modules[origin.module].source,
                origin.span,
                code,
                phase,
                message,
            ),
            None => Diagnostic::external(code, phase, message),
        };
        self.push(diagnostic);
    }

    fn visit(&mut self, path: PathBuf, origin: Option<Origin>, depth: usize) -> Option<usize> {
        if self.diagnostics.len() >= MAX_DIAGNOSTICS {
            return None;
        }
        if !path.starts_with(&self.root) {
            self.error(
                origin,
                "NR-MODULE-001",
                "resolve",
                format!("Import escapes the entry directory: {}", path.display()),
            );
            return None;
        }
        if let Some(id) = self.paths.get(&path).copied() {
            if self.modules[id].visiting {
                self.error(
                    origin,
                    "NR-MODULE-002",
                    "resolve",
                    format!("Import cycle reaches {}", path.display()),
                );
            } else if depth + self.modules[id].height > MAX_IMPORT_DEPTH {
                self.error(
                    origin,
                    "NR-MODULE-003",
                    "load",
                    format!(
                        "Import nesting exceeds {MAX_IMPORT_DEPTH} modules through {}",
                        path.display()
                    ),
                );
                return None;
            }
            return Some(id);
        }
        if self.failed.contains(&path) {
            return None;
        }
        if depth >= MAX_IMPORT_DEPTH {
            self.error(
                origin,
                "NR-MODULE-003",
                "load",
                format!("Import nesting exceeds {MAX_IMPORT_DEPTH} modules"),
            );
            return None;
        }
        if self.modules.len() >= MAX_MODULES {
            self.error(
                origin,
                "NR-MODULE-004",
                "load",
                format!("Module graph exceeds {MAX_MODULES} files"),
            );
            return None;
        }
        // Remember unsuccessful reads/parses as well: a diamond does not read a
        // changing or invalid dependency repeatedly during one load operation.
        self.failed.insert(path.clone());
        let mut bytes = Vec::new();
        let read = File::open(&path)
            .and_then(|file| file.take(MAX_FILE_BYTES as u64 + 1).read_to_end(&mut bytes));
        if let Err(error) = read {
            self.error(
                origin,
                "NR-IO-001",
                "load",
                format!("Cannot read {}: {error}", path.display()),
            );
            return None;
        }
        if bytes.len() > MAX_FILE_BYTES {
            self.error(
                origin,
                "NR-MODULE-005",
                "load",
                format!(
                    "Module {} exceeds the {MAX_FILE_BYTES}-byte file limit",
                    path.display()
                ),
            );
            return None;
        }
        if self.total_bytes + bytes.len() > MAX_TOTAL_BYTES {
            self.error(
                origin,
                "NR-MODULE-006",
                "load",
                format!("Module sources exceed the {MAX_TOTAL_BYTES}-byte total limit"),
            );
            return None;
        }
        self.total_bytes += bytes.len();
        let text = match String::from_utf8(bytes) {
            Ok(text) => text,
            Err(error) => {
                self.error(
                    origin,
                    "NR-IO-002",
                    "load",
                    format!("Module {} is not valid UTF-8: {error}", path.display()),
                );
                return None;
            }
        };
        let source = Source::new(path.to_string_lossy().into_owned(), text);
        let program = match parse(&source) {
            Ok(program) => program,
            Err(errors) => {
                for error in errors {
                    self.push(error);
                }
                return None;
            }
        };
        let imports = program.imports.clone();
        let id = self.modules.len();
        self.paths.insert(path.clone(), id);
        self.failed.remove(&path);
        self.modules.push(Module {
            source,
            program,
            dependencies: Vec::new(),
            visiting: true,
            height: 1,
        });
        let parent = path.parent().unwrap_or(&self.root).to_owned();
        for import in imports {
            if self.diagnostics.len() >= MAX_DIAGNOSTICS {
                break;
            }
            let origin = Origin {
                module: id,
                span: import.span,
            };
            let target = self
                .resolve_path(&parent, &import, origin)
                .and_then(|path| self.visit(path, Some(origin), depth + 1));
            self.modules[id].dependencies.push(target);
        }
        self.modules[id].visiting = false;
        self.modules[id].height = 1 + self.modules[id]
            .dependencies
            .iter()
            .flatten()
            .map(|target| self.modules[*target].height)
            .max()
            .unwrap_or(0);
        Some(id)
    }

    fn resolve_path(&mut self, parent: &Path, import: &Import, origin: Origin) -> Option<PathBuf> {
        if import.module.is_empty() || !import.module.iter().all(|part| identifier(part)) {
            self.error(
                Some(origin),
                "NR-MODULE-007",
                "resolve",
                "Module paths must be nonempty dotted identifiers",
            );
            return None;
        }
        let mut requested = parent.to_owned();
        for part in &import.module {
            requested.push(part);
        }
        requested.set_extension("nr");
        match std::fs::canonicalize(&requested) {
            Ok(path) => {
                if path.starts_with(&self.root) {
                    Some(path)
                } else {
                    self.error(
                        Some(origin),
                        "NR-MODULE-001",
                        "resolve",
                        format!(
                            "Import escapes the entry directory: {}",
                            requested.display()
                        ),
                    );
                    None
                }
            }
            Err(error) => {
                self.error(
                    Some(origin),
                    "NR-IO-001",
                    "load",
                    format!("Cannot resolve module {}: {error}", requested.display()),
                );
                None
            }
        }
    }

    fn bindings(&mut self) -> Vec<HashMap<String, String>> {
        let mut result = Vec::new();
        for id in 0..self.modules.len() {
            let program = self.modules[id].program.clone();
            let mut names = HashMap::new();
            for alias in &program.type_aliases {
                if builtin(&alias.name)
                    || primitive_type(&alias.name)
                    || names
                        .insert(alias.name.clone(), internal_name(id, &alias.name))
                        .is_some()
                {
                    self.error(
                        Some(Origin {
                            module: id,
                            span: alias.span,
                        }),
                        "NR-MODULE-008",
                        "resolve",
                        format!("Duplicate or reserved module binding {}", alias.name),
                    );
                }
            }
            for function in &program.functions {
                if builtin(&function.name)
                    || names
                        .insert(function.name.clone(), internal_name(id, &function.name))
                        .is_some()
                {
                    self.error(
                        Some(Origin {
                            module: id,
                            span: function.span,
                        }),
                        "NR-MODULE-008",
                        "resolve",
                        format!("Duplicate or reserved module binding {}", function.name),
                    );
                }
            }
            for (import_index, import) in program.imports.iter().enumerate() {
                let Some(target) = self.modules[id].dependencies[import_index] else {
                    continue;
                };
                for name in &import.names {
                    let local = name.alias.as_ref().unwrap_or(&name.name);
                    let origin = Some(Origin {
                        module: id,
                        span: name.span,
                    });
                    if builtin(local) || primitive_type(local) || names.contains_key(local) {
                        self.error(
                            origin,
                            "NR-MODULE-008",
                            "resolve",
                            format!("Duplicate or reserved import binding {local}"),
                        );
                        continue;
                    }
                    if !self.modules[target]
                        .program
                        .functions
                        .iter()
                        .any(|function| function.name == name.name)
                        && !self.modules[target]
                            .program
                            .type_aliases
                            .iter()
                            .any(|alias| alias.name == name.name)
                    {
                        self.error(origin, "NR-MODULE-009", "resolve", format!("Module {} does not declare function or type {}; imported aliases are not re-exported", import.module.join("."), name.name));
                        continue;
                    }
                    names.insert(local.clone(), internal_name(target, &name.name));
                }
            }
            result.push(names);
        }
        result
    }
}

fn identifier(text: &str) -> bool {
    let mut chars = text.chars();
    chars
        .next()
        .is_some_and(|ch| ch == '_' || ch.is_alphabetic())
        && chars.all(|ch| ch == '_' || ch.is_alphanumeric())
}

fn internal_name(module: usize, name: &str) -> String {
    if module == 0 {
        name.into()
    } else {
        format!("__module{module}::{name}")
    }
}

fn primitive_type(name: &str) -> bool {
    matches!(
        name,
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
}

fn rewrite_type(ty: &mut TypeAst, globals: &HashMap<String, String>, module: usize) {
    match &mut ty.kind {
        TypeKind::Named(name) if !primitive_type(name) => {
            if let Some(replacement) = globals.get(name) {
                *name = replacement.clone();
            } else if module != 0 {
                *name = format!("__module{module}::unbound::{name}");
            }
        }
        TypeKind::Tuple(items) => {
            for item in items {
                rewrite_type(item, globals, module);
            }
        }
        _ => {}
    }
}

fn bind_pattern(pattern: &Pattern, scope: &mut HashSet<String>) {
    match pattern {
        Pattern::Name(name) => {
            scope.insert(name.clone());
        }
        Pattern::Tuple(items) => {
            for item in items {
                bind_pattern(item, scope);
            }
        }
    }
}

fn rewrite_block(
    statements: &mut [Stmt],
    globals: &HashMap<String, String>,
    locals: &mut Vec<HashSet<String>>,
    module: usize,
) {
    for statement in statements {
        match &mut statement.kind {
            StmtKind::Let {
                pattern, value, ty, ..
            } => {
                if let Some(ty) = ty {
                    rewrite_type(ty, globals, module);
                }
                rewrite_expr(value, globals, locals, module);
                bind_pattern(pattern, locals.last_mut().expect("function scope"));
            }
            StmtKind::Assign { value, .. } | StmtKind::Expr(value) => {
                rewrite_expr(value, globals, locals, module)
            }
            StmtKind::Return(value) => {
                if let Some(value) = value {
                    rewrite_expr(value, globals, locals, module);
                }
            }
            StmtKind::If {
                condition,
                then_body,
                else_body,
            } => {
                rewrite_expr(condition, globals, locals, module);
                locals.push(HashSet::new());
                rewrite_block(then_body, globals, locals, module);
                locals.pop();
                locals.push(HashSet::new());
                rewrite_block(else_body, globals, locals, module);
                locals.pop();
            }
            StmtKind::For { name, iter, body } => {
                rewrite_expr(iter, globals, locals, module);
                locals.push(HashSet::from([name.clone()]));
                rewrite_block(body, globals, locals, module);
                locals.pop();
            }
        }
    }
}

fn rewrite_expr(
    expr: &mut Expr,
    globals: &HashMap<String, String>,
    locals: &[HashSet<String>],
    module: usize,
) {
    match &mut expr.kind {
        ExprKind::Name(name) => {
            if !locals.iter().rev().any(|scope| scope.contains(name)) {
                if let Some(replacement) = globals.get(name) {
                    *name = replacement.clone();
                } else if module != 0 && !builtin(name) {
                    // Unimported names must not accidentally resolve to root globals
                    // after flattening the module graph into one function namespace.
                    *name = format!("__module{module}::unbound::{name}");
                }
            }
        }
        ExprKind::Tuple(items) | ExprKind::List(items) => {
            for item in items {
                rewrite_expr(item, globals, locals, module);
            }
        }
        ExprKind::Unary { operand, .. } => rewrite_expr(operand, globals, locals, module),
        ExprKind::Binary { left, right, .. } => {
            rewrite_expr(left, globals, locals, module);
            rewrite_expr(right, globals, locals, module);
        }
        ExprKind::Call { callee, args } => {
            rewrite_expr(callee, globals, locals, module);
            for arg in args {
                rewrite_expr(arg, globals, locals, module);
            }
        }
        ExprKind::Index { value, index } => {
            rewrite_expr(value, globals, locals, module);
            rewrite_expr(index, globals, locals, module);
        }
        _ => {}
    }
}

fn rebase(span: &mut Span, offset: usize) {
    span.start += offset;
    span.end += offset;
}

fn rebase_type(ty: &mut TypeAst, offset: usize) {
    rebase(&mut ty.span, offset);
    if let TypeKind::Tuple(items) = &mut ty.kind {
        for item in items {
            rebase_type(item, offset);
        }
    }
}

fn rebase_function(function: &mut Function, offset: usize) {
    rebase(&mut function.span, offset);
    for parameter in &mut function.params {
        rebase(&mut parameter.span, offset);
        rebase_type(&mut parameter.ty, offset);
    }
    rebase_type(&mut function.return_type, offset);
    rebase_block(&mut function.body, offset);
}

fn rebase_block(statements: &mut [Stmt], offset: usize) {
    for statement in statements {
        rebase(&mut statement.span, offset);
        match &mut statement.kind {
            StmtKind::Let { ty, value, .. } => {
                if let Some(ty) = ty {
                    rebase_type(ty, offset);
                }
                rebase_expr(value, offset);
            }
            StmtKind::Assign { value, .. } | StmtKind::Expr(value) => rebase_expr(value, offset),
            StmtKind::Return(value) => {
                if let Some(value) = value {
                    rebase_expr(value, offset);
                }
            }
            StmtKind::If {
                condition,
                then_body,
                else_body,
            } => {
                rebase_expr(condition, offset);
                rebase_block(then_body, offset);
                rebase_block(else_body, offset);
            }
            StmtKind::For { iter, body, .. } => {
                rebase_expr(iter, offset);
                rebase_block(body, offset);
            }
        }
    }
}

fn rebase_expr(expr: &mut Expr, offset: usize) {
    rebase(&mut expr.span, offset);
    match &mut expr.kind {
        ExprKind::Tuple(items) | ExprKind::List(items) => {
            for item in items {
                rebase_expr(item, offset);
            }
        }
        ExprKind::Unary { operand, .. } => rebase_expr(operand, offset),
        ExprKind::Binary { left, right, .. } => {
            rebase_expr(left, offset);
            rebase_expr(right, offset);
        }
        ExprKind::Call { callee, args } => {
            rebase_expr(callee, offset);
            for arg in args {
                rebase_expr(arg, offset);
            }
        }
        ExprKind::Index { value, index } => {
            rebase_expr(value, offset);
            rebase_expr(index, offset);
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::check::{CheckStatus, check};
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_DIRECTORY: AtomicU64 = AtomicU64::new(0);

    struct Files {
        root: PathBuf,
        files: Vec<PathBuf>,
        directories: Vec<PathBuf>,
    }

    impl Files {
        fn new() -> Self {
            let root = std::env::temp_dir().join(format!(
                "neura-module-{}-{}",
                std::process::id(),
                NEXT_DIRECTORY.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&root).unwrap();
            Self {
                root: root.clone(),
                files: Vec::new(),
                directories: vec![root],
            }
        }
        fn write(&mut self, name: &str, text: &str) -> PathBuf {
            let path = self.root.join(name);
            let parent = path.parent().unwrap();
            if !parent.exists() {
                let mut missing = Vec::new();
                let mut current = parent;
                while !current.exists() {
                    missing.push(current.to_owned());
                    current = current.parent().unwrap();
                }
                for directory in missing.into_iter().rev() {
                    std::fs::create_dir(&directory).unwrap();
                    self.directories.push(directory);
                }
            }
            std::fs::write(&path, text).unwrap();
            if !self.files.contains(&path) {
                self.files.push(path.clone());
            }
            path
        }
        fn entry(&self) -> PathBuf {
            self.root.join("main.nr")
        }
    }

    impl Drop for Files {
        fn drop(&mut self) {
            for path in self.files.iter().rev() {
                let _ = std::fs::remove_file(path);
            }
            for path in self.directories.iter().rev() {
                let _ = std::fs::remove_dir(path);
            }
        }
    }

    #[test]
    fn imports_aliases_and_diamond_dependencies_have_one_function_copy() {
        let mut files = Files::new();
        files.write("shared.nr", "fn helper(x: i64) -> i64:\n    return x + 1\n");
        files.write(
            "left.nr",
            "from shared import helper\nfn apply(x: i64) -> i64:\n    return helper(x)\n",
        );
        files.write("right.nr", "from shared import helper as increment\nfn apply(x: i64) -> i64:\n    return increment(x)\n");
        files.write("main.nr", "from left import apply as a\nfrom right import apply as b\nfn main() -> unit:\n    assert(a(1) == b(1))\n");
        let loaded = load(files.entry()).unwrap();
        assert!(loaded.program.imports.is_empty());
        assert_eq!(loaded.program.functions.len(), 4);
        assert_eq!(
            loaded
                .program
                .functions
                .iter()
                .filter(|f| f.name.ends_with("::helper"))
                .count(),
            1
        );
        assert_eq!(
            check(&loaded.source, &loaded.program).status,
            CheckStatus::Verified
        );
    }

    #[test]
    fn imported_bare_cr_spans_retain_real_source_hash_bytes_and_lines() {
        let mut files = Files::new();
        let text = "\u{feff}fn broken() -> unit:\r    let имя = \"🧠\"\r    unknown()\r";
        let imported = files.write("broken.nr", text);
        files.write(
            "main.nr",
            "from broken import broken\nfn main() -> unit:\n    broken()\n",
        );
        let loaded = load(files.entry()).unwrap();
        let result = check(&loaded.source, &loaded.program);
        let diagnostic = result
            .diagnostics
            .iter()
            .find(|diagnostic| diagnostic.code == "NR-NAME-001")
            .unwrap();
        let span = diagnostic.primary_span.as_ref().unwrap();
        assert_eq!(
            Path::new(&span.path),
            std::fs::canonicalize(imported).unwrap()
        );
        assert_eq!((span.line_start, span.column_start), (3, 5));
        assert_eq!(span.byte_start, text.find("unknown").unwrap());
        assert_eq!(span.byte_end, span.byte_start + "unknown".len());
        assert_eq!(span.source_sha256, Source::new("original.nr", text).sha256);
    }

    #[test]
    fn private_helpers_and_imported_main_are_namespaced() {
        let mut files = Files::new();
        files.write("left.nr", "fn helper() -> i64:\n    return 1\nfn apply() -> i64:\n    return helper()\nfn main() -> unit:\n    return\n");
        files.write(
            "right.nr",
            "fn helper() -> i64:\n    return 2\nfn apply() -> i64:\n    return helper()\n",
        );
        files.write("main.nr", "from left import apply as a, main as library_main\nfrom right import apply as b\nfn main() -> unit:\n    assert(a() != b())\n");
        let loaded = load(files.entry()).unwrap();
        assert_eq!(
            loaded
                .program
                .functions
                .iter()
                .filter(|f| f.name == "main")
                .count(),
            1
        );
        assert_eq!(
            check(&loaded.source, &loaded.program).status,
            CheckStatus::Verified
        );
    }

    #[test]
    fn rewriting_respects_parameters_locals_initializers_and_block_scopes() {
        let mut files = Files::new();
        files.write("tools.nr", "fn helper() -> i64:\n    return 1\nfn scoped(helper: i64) -> i64:\n    return helper\nfn initialized() -> i64:\n    let helper = helper()\n    return helper\nfn branch() -> i64:\n    if true:\n        let helper = 2\n        print(helper)\n    for helper in range(1):\n        print(helper)\n    return helper()\n");
        files.write("main.nr", "from tools import scoped, initialized, branch\nfn main() -> unit:\n    assert(scoped(3) == 3)\n    assert(initialized() == branch())\n");
        let loaded = load(files.entry()).unwrap();
        assert_eq!(
            check(&loaded.source, &loaded.program).status,
            CheckStatus::Verified
        );
        let scoped = loaded
            .program
            .functions
            .iter()
            .find(|f| f.name.ends_with("::scoped"))
            .unwrap();
        assert!(
            matches!(&scoped.body[0].kind,StmtKind::Return(Some(Expr{kind:ExprKind::Name(name),..})) if name=="helper")
        );
    }

    #[test]
    fn imported_gradient_function_and_transitive_helpers_are_rewritten() {
        let mut files = Files::new();
        files.write("losses.nr", "fn helper(p: Tensor[f32, 2]) -> Tensor[f32, 2]:\n    return p * p\nfn loss(p: Tensor[f32, 2]) -> Tensor[f32]:\n    return sum(helper(p))\n");
        files.write("main.nr", "from losses import loss as objective\nfn main() -> unit:\n    let (loss, gradients) = value_and_grad(objective, zeros(2))\n");
        let loaded = load(files.entry()).unwrap();
        assert_eq!(
            check(&loaded.source, &loaded.program).status,
            CheckStatus::Verified
        );
    }

    #[test]
    fn unknown_module_references_cannot_capture_root_functions() {
        let mut files = Files::new();
        let dependency = files.write("tools.nr", "fn apply() -> i64:\n    return secret()\n");
        files.write("main.nr", "from tools import apply\nfn secret() -> i64:\n    return 7\nfn main() -> unit:\n    print(apply())\n");
        let loaded = load(files.entry()).unwrap();
        let result = check(&loaded.source, &loaded.program);
        assert_eq!(result.status, CheckStatus::Invalid);
        let span = result
            .diagnostics
            .iter()
            .find(|d| d.code == "NR-NAME-001")
            .unwrap()
            .primary_span
            .clone()
            .unwrap();
        assert_eq!(
            Path::new(&span.path),
            std::fs::canonicalize(dependency).unwrap()
        );
        assert_eq!(span.line_start, 2);
    }

    #[test]
    fn parse_and_type_diagnostics_keep_real_file_bytes_and_hashes() {
        let mut files = Files::new();
        let text = "\u{feff}fn bad(x: (Tensor[f32, 2], Tensor[f32, 3])) -> Tensor[f32, 2]:\r\n    let note = \"я🌍\"\r\n    return x[1]\r\n";
        let dependency = files.write("bad.nr", text);
        files.write(
            "main.nr",
            "from bad import bad\nfn main() -> unit:\n    return\n",
        );
        let loaded = load(files.entry()).unwrap();
        let result = check(&loaded.source, &loaded.program);
        assert_eq!(result.status, CheckStatus::Invalid);
        let span = result
            .diagnostics
            .iter()
            .find(|d| d.code == "NR-SHAPE-001")
            .unwrap()
            .primary_span
            .clone()
            .unwrap();
        assert_eq!(
            Path::new(&span.path),
            std::fs::canonicalize(dependency).unwrap()
        );
        assert_eq!(span.source_sha256, Source::new("irrelevant", text).sha256);
        assert_eq!(span.line_start, 3);
        assert_eq!(&text[span.byte_start..span.byte_end], "return x[1]");
        files.write("bad.nr", "fn broken() -> unit:\n    let x =\n");
        let errors = load(files.entry()).unwrap_err();
        assert_eq!(errors[0].phase, "parse");
        assert!(
            errors[0]
                .primary_span
                .as_ref()
                .unwrap()
                .path
                .ends_with("bad.nr")
        );
    }

    #[test]
    fn cycles_missing_files_exports_reexports_and_duplicate_aliases_are_errors() {
        for (dependency, entry, code) in [
            (
                "from main import main\nfn f() -> unit:\n    return\n",
                "from dep import f\nfn main() -> unit:\n    return\n",
                "NR-MODULE-002",
            ),
            (
                "fn f() -> unit:\n    return\n",
                "from dep import missing\nfn main() -> unit:\n    return\n",
                "NR-MODULE-009",
            ),
            (
                "fn f() -> unit:\n    return\n",
                "from dep import f as print\nfn main() -> unit:\n    return\n",
                "NR-MODULE-008",
            ),
            (
                "fn f() -> unit:\n    return\n",
                "from dep import f as data_batches\nfn main() -> unit:\n    return\n",
                "NR-MODULE-008",
            ),
            (
                "fn f() -> unit:\n    return\n",
                "from dep import f, f\nfn main() -> unit:\n    return\n",
                "NR-MODULE-008",
            ),
            (
                "fn f() -> unit:\n    return\n",
                "from dep import f as main\nfn main() -> unit:\n    return\n",
                "NR-MODULE-008",
            ),
        ] {
            let mut files = Files::new();
            files.write("dep.nr", dependency);
            files.write("main.nr", entry);
            let errors = load(files.entry()).unwrap_err();
            assert!(errors.iter().any(|error| error.code == code), "{errors:?}");
            assert!(errors.iter().all(|error| error.primary_span.is_some()));
        }
        let mut files = Files::new();
        files.write(
            "main.nr",
            "from absent import f\nfn main() -> unit:\n    return\n",
        );
        assert_eq!(load(files.entry()).unwrap_err()[0].code, "NR-IO-001");
        files.write("base.nr", "fn f() -> unit:\n    return\n");
        files.write(
            "middle.nr",
            "from base import f\nfn own() -> unit:\n    return\n",
        );
        files.write(
            "main.nr",
            "from middle import f\nfn main() -> unit:\n    return\n",
        );
        assert_eq!(load(files.entry()).unwrap_err()[0].code, "NR-MODULE-009");
    }

    #[test]
    fn nested_modules_resolve_relative_to_the_importing_file() {
        let mut files = Files::new();
        files.write("pkg/helper.nr", "fn number() -> i64:\n    return 1\n");
        files.write(
            "pkg/tools.nr",
            "from helper import number\nfn get() -> i64:\n    return number()\n",
        );
        files.write(
            "main.nr",
            "from pkg.tools import get\nfn main() -> unit:\n    print(get())\n",
        );
        let loaded = load(files.entry()).unwrap();
        assert_eq!(
            check(&loaded.source, &loaded.program).status,
            CheckStatus::Verified
        );
    }

    #[test]
    fn missing_root_and_invalid_utf8_do_not_fabricate_spans() {
        let mut files = Files::new();
        assert!(load(files.entry()).unwrap_err()[0].primary_span.is_none());
        let entry = files.write("main.nr", "");
        std::fs::write(&entry, [0xff, 0xfe]).unwrap();
        let errors = load(entry).unwrap_err();
        assert_eq!(errors[0].code, "NR-IO-002");
        assert!(errors[0].primary_span.is_none());
    }

    #[test]
    fn file_and_import_depth_limits_are_diagnostic() {
        let mut files = Files::new();
        files.write("main.nr", &"#".repeat(MAX_FILE_BYTES + 1));
        assert_eq!(load(files.entry()).unwrap_err()[0].code, "NR-MODULE-005");
        for id in 0..MAX_IMPORT_DEPTH + 1 {
            let next = if id < MAX_IMPORT_DEPTH {
                format!("from chain{} import f\n", id + 1)
            } else {
                String::new()
            };
            files.write(
                &format!("chain{id}.nr"),
                &format!("{next}fn f() -> unit:\n    return\n"),
            );
        }
        files.write(
            "main.nr",
            "from chain0 import f\nfn main() -> unit:\n    return\n",
        );
        assert!(
            load(files.entry())
                .unwrap_err()
                .iter()
                .any(|error| error.code == "NR-MODULE-003")
        );
    }

    #[test]
    fn canonical_containment_and_identifier_validation_reject_escape() {
        let mut files = Files::new();
        files.write("main.nr", "fn main() -> unit:\n    return\n");
        let canonical = std::fs::canonicalize(files.entry()).unwrap();
        let root = canonical.parent().unwrap().to_owned();
        let mut loader = Loader {
            root: root.clone(),
            modules: Vec::new(),
            paths: HashMap::new(),
            failed: HashSet::new(),
            total_bytes: 0,
            diagnostics: Vec::new(),
        };
        loader.visit(canonical, None, 0).unwrap();
        let import = Import {
            module: vec!["..".into(), "outside".into()],
            names: Vec::new(),
            span: Span::new(0, 2),
        };
        assert!(
            loader
                .resolve_path(
                    &root,
                    &import,
                    Origin {
                        module: 0,
                        span: import.span
                    }
                )
                .is_none()
        );
        assert_eq!(loader.diagnostics[0].code, "NR-MODULE-007");
        let outside = std::fs::canonicalize(std::env::temp_dir()).unwrap();
        assert!(
            loader
                .visit(
                    outside,
                    Some(Origin {
                        module: 0,
                        span: Span::new(0, 2)
                    }),
                    1
                )
                .is_none()
        );
        assert_eq!(loader.diagnostics[1].code, "NR-MODULE-001");
    }

    #[test]
    fn symlink_to_a_file_outside_the_entry_directory_is_rejected() {
        let mut files = Files::new();
        let mut outside = Files::new();
        let target = outside.write("outside.nr", "fn f() -> unit:\n    return\n");
        files.write(
            "main.nr",
            "from linked import f\nfn main() -> unit:\n    return\n",
        );
        let link = files.root.join("linked.nr");
        #[cfg(windows)]
        let result = std::os::windows::fs::symlink_file(&target, &link);
        #[cfg(unix)]
        let result = std::os::unix::fs::symlink(&target, &link);
        #[cfg(not(any(windows, unix)))]
        let result: std::io::Result<()> = Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "symlink test is unsupported on this platform",
        ));
        if let Err(error) = result {
            #[cfg(windows)]
            if error.raw_os_error() == Some(1314) {
                eprintln!(
                    "NOT VERIFIED: symlink containment requires Windows symlink privilege (error 1314): {error}"
                );
                return;
            }
            panic!("cannot create containment test symlink: {error}");
        }
        files.files.push(link);
        let errors = load(files.entry()).unwrap_err();
        let error = errors
            .iter()
            .find(|error| error.code == "NR-MODULE-001")
            .unwrap();
        assert_eq!(error.phase, "resolve");
        let span = error.primary_span.as_ref().unwrap();
        assert_eq!(
            Path::new(&span.path),
            std::fs::canonicalize(files.entry()).unwrap()
        );
        assert_eq!(span.line_start, 1);
    }

    #[test]
    fn module_count_and_total_source_byte_budgets_are_enforced() {
        let mut files = Files::new();
        let mut entry = String::new();
        for id in 0..MAX_MODULES {
            files.write(&format!("leaf{id}.nr"), "fn f() -> unit:\n    return\n");
            entry.push_str(&format!("from leaf{id} import f as leaf_fn{id}\n"));
        }
        entry.push_str("fn main() -> unit:\n    return\n");
        files.write("main.nr", &entry);
        let errors = load(files.entry()).unwrap_err();
        assert!(errors.iter().any(|error| error.code == "NR-MODULE-004"));

        let mut bytes_files = Files::new();
        let padding = format!("#{}\nfn f() -> unit:\n    return\n", "x".repeat(900_000));
        let mut entry = String::new();
        for id in 0..5 {
            bytes_files.write(&format!("large{id}.nr"), &padding);
            entry.push_str(&format!("from large{id} import f as large_fn{id}\n"));
        }
        entry.push_str("fn main() -> unit:\n    return\n");
        bytes_files.write("main.nr", &entry);
        let errors = load(bytes_files.entry()).unwrap_err();
        assert!(errors.iter().any(|error| error.code == "NR-MODULE-006"));
        assert!(!errors.iter().any(|error| error.code == "NR-MODULE-005"));
    }

    #[test]
    fn loader_rewrite_and_rebase_fit_a_one_mib_stack_at_allowed_import_depth() {
        let mut files = Files::new();
        let count = MAX_IMPORT_DEPTH - 1;
        for id in 0..count {
            let (import, value) = if id + 1 < count {
                (
                    format!("from chain{} import f as next_value\n", id + 1),
                    "next_value()",
                )
            } else {
                (String::new(), "1")
            };
            let expression = format!("{}{value}", "-".repeat(24));
            files.write(
                &format!("chain{id}.nr"),
                &format!("{import}fn f() -> i64:\n    return {expression}\n"),
            );
        }
        files.write(
            "main.nr",
            "from chain0 import f\nfn main() -> unit:\n    print(f())\n",
        );
        let entry = files.entry();
        let loaded = std::thread::Builder::new()
            .name("module-one-mib-stack".into())
            .stack_size(1024 * 1024)
            .spawn(move || load(entry))
            .unwrap()
            .join()
            .unwrap()
            .unwrap();
        assert_eq!(loaded.program.functions.len(), MAX_IMPORT_DEPTH);
        assert!(loaded.program.imports.is_empty());
        for function in &loaded.program.functions {
            let span = loaded.source.source_span(function.span);
            assert!(span.path.ends_with(".nr"));
            assert!(span.byte_start < span.byte_end);
        }
    }

    #[test]
    fn cached_diamond_subtrees_cannot_bypass_import_depth_limits() {
        let mut files = Files::new();
        for id in 0..8 {
            let import = if id < 7 {
                format!("from tail{} import f as next_value\n", id + 1)
            } else {
                String::new()
            };
            files.write(
                &format!("tail{id}.nr"),
                &format!("{import}fn f() -> unit:\n    return\n"),
            );
        }
        for chain_count in [24, 23] {
            for id in 0..chain_count {
                let target = if id + 1 < chain_count {
                    format!("chain{}", id + 1)
                } else {
                    "tail0".into()
                };
                files.write(
                    &format!("chain{id}.nr"),
                    &format!("from {target} import f as next_value\nfn f() -> unit:\n    return\n"),
                );
            }
            for imports in [
                "from tail0 import f as short_path\nfrom chain0 import f as long_path\n",
                "from chain0 import f as long_path\nfrom tail0 import f as short_path\n",
            ] {
                files.write(
                    "main.nr",
                    &format!("{imports}fn main() -> unit:\n    return\n"),
                );
                let result = load(files.entry());
                if chain_count == 24 {
                    let errors = result.unwrap_err();
                    assert!(
                        errors.iter().any(|error| error.code == "NR-MODULE-003"),
                        "{errors:?}"
                    );
                } else {
                    assert!(
                        result.is_ok(),
                        "boundary depth must not depend on import order: {result:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn imported_losses_keep_axis_operations_as_builtins() {
        let mut files = Files::new();
        files.write("losses.nr", "fn loss(p: Tensor[f32, 2, 3]) -> Tensor[f32]:\n    let probabilities = softmax(p, -1)\n    return -mean(sum(probabilities * log_softmax(p, 1), 1))\n");
        files.write("main.nr", "from losses import loss\nfn main() -> unit:\n    let (loss_value, gradients) = value_and_grad(loss, zeros(2, 3))\n");
        let loaded = load(files.entry()).unwrap();
        let result = check(&loaded.source, &loaded.program);
        assert_eq!(
            result.status,
            CheckStatus::Verified,
            "{:?}",
            result.diagnostics
        );
        files.write(
            "main.nr",
            "from losses import loss as softmax\nfn main() -> unit:\n    return\n",
        );
        assert!(
            load(files.entry())
                .unwrap_err()
                .iter()
                .any(|d| d.code == "NR-MODULE-008")
        );
    }

    #[test]
    fn imported_symbolic_guards_use_source_names_and_original_spans() {
        let mut files = Files::new();
        let dependency = files.write("shapes.nr", "fn loss[B, C](x: Tensor[f32, B, C]) -> Tensor[f32]:\n    return mean(x + transpose(x))\n");
        files.write(
            "main.nr",
            "from shapes import loss\nfn main() -> unit:\n    return\n",
        );
        let loaded = load(files.entry()).unwrap();
        let result = check(&loaded.source, &loaded.program);
        assert_eq!(result.status, CheckStatus::Guarded);
        assert!(!result.guards.is_empty());
        for guard in &result.guards {
            assert!(!guard.requirement.contains("::"), "{}", guard.requirement);
            assert_eq!(
                Path::new(&guard.span.path),
                std::fs::canonicalize(&dependency).unwrap()
            );
            assert_eq!(guard.span.line_start, 2);
        }
    }

    #[test]
    fn imported_training_modules_share_the_new_builtin_registry() {
        let mut files = Files::new();
        files.write("training.nr", "fn loss(p: Tensor[f32, 257, 8], ids: Tensor[i64, 2, 4]) -> Tensor[f32]:\n    let x = embedding(p, ids)\n    let hidden = layer_norm(causal_attention(x, x, x), 0.00001)\n    let logits = hidden @ transpose(p)\n    return cross_entropy(logits, ids, -1)\nfn train() -> unit:\n    let batch = token_batch(\"missing.txt\", 4, 2, 42, 0)\n    let p = randn(42, 257, 8)\n    let result = value_and_grad(loss, p, batch[0])\n    let g = clip_grad_norm(result[1], 1.0)\n    let updated = adamw(p, g, adamw_init(p), 0.001, 0.9, 0.999, 0.00000001, 0.01)\n    assert_finite(updated[0])\n    emit_metric(\"loss\", item(result[0]), 0)\n    let state = (updated, batch[2], fingerprint(\"missing.txt\"))\n    save_checkpoint(\"missing.ckpt\", state)\n    let restored = load_checkpoint(\"missing.ckpt\", state)\n    print(token_count(\"missing.txt\"), decode_tokens(tokenize(\"hello\")))\n");
        files.write(
            "main.nr",
            "from training import train\nfn main() -> unit:\n    train()\n",
        );
        let loaded = load(files.entry()).unwrap();
        let result = check(&loaded.source, &loaded.program);
        assert_eq!(
            result.status,
            CheckStatus::Guarded,
            "{:?}",
            result.diagnostics
        );
    }

    #[test]
    fn imported_aliases_are_namespaced_and_keep_their_original_error_spans() {
        let mut files = Files::new();
        files.write(
            "small.nr",
            "type Weight = Tensor[f32, 2]\nfn f(x: Weight) -> Weight:\n    return x\n",
        );
        files.write(
            "large.nr",
            "type Weight = Tensor[f32, 3]\nfn f(x: Weight) -> Weight:\n    return x\n",
        );
        files.write("main.nr", "from small import Weight as Small, f as small\nfrom large import Weight as Large, f as large\nfn main() -> unit:\n    let x: Small = small(zeros(2))\n    let y: Large = large(zeros(3))\n");
        let loaded = load(files.entry()).unwrap();
        assert_eq!(loaded.program.type_aliases.len(), 2);
        assert_eq!(
            check(&loaded.source, &loaded.program).status,
            CheckStatus::Verified
        );
        let bad_path = files.write(
            "large.nr",
            "type Weight = Missing\nfn f(x: Weight) -> Weight:\n    return x\n",
        );
        let loaded = load(files.entry()).unwrap();
        let checked = check(&loaded.source, &loaded.program);
        assert_eq!(checked.status, CheckStatus::Invalid);
        let error = checked
            .diagnostics
            .iter()
            .find(|d| d.code == "NR-TYPE-002")
            .unwrap();
        let span = error.primary_span.as_ref().unwrap();
        assert_eq!(
            Path::new(&span.path),
            std::fs::canonicalize(bad_path).unwrap()
        );
        assert_eq!(span.line_start, 1);
    }

    #[test]
    fn unimported_aliases_cannot_capture_root_types_and_imports_do_not_reexport() {
        let mut files = Files::new();
        files.write("child.nr", "fn f(x: Root) -> Root:\n    return x\n");
        files.write(
            "main.nr",
            "from child import f\ntype Root = i64\nfn main() -> unit:\n    print(f(1))\n",
        );
        let loaded = load(files.entry()).unwrap();
        assert_eq!(
            check(&loaded.source, &loaded.program).status,
            CheckStatus::Invalid
        );
        files.write("types.nr", "type Params = Tensor[f32, 2]\n");
        files.write("child.nr", "from types import Params\n");
        files.write("main.nr", "from child import Params\n");
        let errors = load(files.entry()).unwrap_err();
        assert!(errors.iter().any(|d| d.code == "NR-MODULE-009"));
    }
}
