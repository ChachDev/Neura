use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use neura_core::{CheckStatus, Source, Span, check, modules, parse};

static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let timestamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let temporary_root = std::env::temp_dir().canonicalize().unwrap();
        let path = temporary_root.join(format!(
            "neura-runtime-modules-{}-{}-{timestamp}",
            std::process::id(),
            NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        let path = path.canonicalize().unwrap();
        assert_eq!(path.parent(), Some(temporary_root.as_path()));
        Self(path)
    }

    fn write(&self, name: &str, content: &str) -> PathBuf {
        let path = self.0.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, content).unwrap();
        path.canonicalize().unwrap()
    }

    fn load(&self) -> modules::LoadedProgram {
        modules::load(self.0.join("main.nr"))
            .unwrap_or_else(|diagnostics| panic!("module loading failed: {diagnostics:?}"))
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let temporary_root = std::env::temp_dir().canonicalize();
        let owned_name = self
            .0
            .file_name()
            .is_some_and(|name| name.to_string_lossy().starts_with("neura-runtime-modules-"));
        if owned_name && temporary_root.as_ref().ok().map(PathBuf::as_path) == self.0.parent() {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
}

fn assert_checkable(loaded: &modules::LoadedProgram) {
    assert!(loaded.program.imports.is_empty());
    let result = check(&loaded.source, &loaded.program);
    assert!(
        matches!(result.status, CheckStatus::Verified | CheckStatus::Guarded),
        "unexpected check status {:?}: {:?}",
        result.status,
        result.diagnostics
    );
    assert!(result.diagnostics.is_empty());
}

fn assert_original_span(
    span: &neura_core::diagnostics::SourceSpan,
    path: &Path,
    original: &str,
    expected: Span,
) {
    let expected_source = Source::new(path.to_string_lossy(), original);
    let expected_span = expected_source.source_span(expected);
    assert_eq!(span.path, path.to_string_lossy());
    assert_eq!(span.source_sha256, expected_source.sha256);
    assert_eq!(span.byte_start, expected_span.byte_start);
    assert_eq!(span.byte_end, expected_span.byte_end);
    assert_eq!(span.line_start, expected_span.line_start);
    assert_eq!(span.column_start, expected_span.column_start);
    assert_eq!(span.line_end, expected_span.line_end);
    assert_eq!(span.column_end, expected_span.column_end);
}

#[test]
fn public_single_source_apis_reject_unresolved_imports() {
    let source = Source::new(
        "main.nr",
        "from absent import loss\nfn main() -> unit:\n    return\n",
    );
    let program = parse(&source).unwrap();
    let checked = check(&source, &program);
    assert_eq!(checked.status, CheckStatus::Unsupported);
    assert_eq!(checked.diagnostics[0].code, "NR-UNSUPPORTED-014");
    assert!(checked.diagnostics[0].message.contains("module loader"));
    let error = neura_runtime::run(&source, &program).unwrap_err();
    assert_eq!(error.code, "NR-RUNTIME-015");
    assert!(error.message.contains("module loader"));
}

#[test]
fn imported_loss_and_forward_support_parameter_tuple_gradients() {
    let fixture = Fixture::new();
    fixture.write("models/kernels.nr", "fn project[B](p: (Tensor[f32, 2, 1], Tensor[f32, 1]), x: Tensor[f32, B, 2]) -> Tensor[f32, B, 1]:\n    return x @ p[0] + p[1]\n");
    fixture.write("models/model.nr", "from kernels import project as linear\nfn loss[B](p: (Tensor[f32, 2, 1], Tensor[f32, 1]), x: Tensor[f32, B, 2], y: Tensor[f32, B, 1]) -> Tensor[f32]:\n    return mse(linear(p, x), y)\n");
    fixture.write("main.nr", "from models.model import loss as objective\nfn main() -> unit:\n    let p = (tensor([[1.0], [2.0]]), tensor([0.5]))\n    let x = tensor([[1.0, 0.0], [0.0, 1.0]])\n    let (value, g) = value_and_grad(objective, p, x, zeros(2, 1))\n    assert(item(value) == 4.25)\n    assert(item(mse(g[0], tensor([[1.5], [2.5]]))) == 0.0)\n    assert(item(mse(g[1], tensor([4.0]))) == 0.0)\n    print(\"imported gradients passed\")\n");
    let loaded = fixture.load();
    assert_checkable(&loaded);
    assert_eq!(
        neura_runtime::run(&loaded.source, &loaded.program).unwrap(),
        "imported gradients passed\n"
    );
}

#[test]
fn imported_type_aliases_and_named_fields_preserve_gradients_and_guards() {
    let fixture = Fixture::new();
    fixture.write("shape.nr", "type Weight = Tensor[f32, 2, 1]\n");
    fixture.write("model.nr", "from shape import Weight\ntype Params = ((\"w\", Weight), (\"bias\", Tensor[f32, 1]))\nfn loss(p: Params, x: Tensor[f32, 2, 2]) -> Tensor[f32]:\n    return sum(x @ p.w + p.bias)\n");
    fixture.write("main.nr", "from model import Params as P, loss\ntype Done = unit\nfn main() -> Done:\n    let p: P = ((\"w\", tensor([[1.0], [2.0]])), (\"bias\", tensor([0.5])))\n    let (value, g) = value_and_grad(loss, p, tensor([[1.0, 0.0], [0.0, 1.0]]))\n    assert(item(value) == 4.0)\n    assert(item(sum(g.w)) == 2.0)\n    assert(item(sum(g.bias)) == 2.0)\n    let accum = grad_accum_add(grad_accum_init(p), g, 3)\n    let mean: P = grad_accum_mean(accum)\n    assert(item(sum(mean.w)) == 2.0)\n    assert(count_valid(tensor_i64([1, -1, 2]), -1) == 2)\n    print(\"aliases passed\")\n");
    let loaded = fixture.load();
    assert_checkable(&loaded);
    assert_eq!(
        neura_runtime::run(&loaded.source, &loaded.program).unwrap(),
        "aliases passed\n"
    );
}

#[test]
fn literal_tag_and_alias_contracts_are_enforced_without_static_preflight() {
    let source = Source::new(
        "alias-guard.nr",
        "type P = ((\"query\", Tensor[f32, 2]),)\nfn f(p: P) -> unit:\n    return\nfn main() -> unit:\n    f(((\"key\", zeros(2)),))\n",
    );
    let program = parse(&source).unwrap();
    let error = neura_runtime::run(&source, &program).unwrap_err();
    assert_eq!(error.code, "NR-RUNTIME-004");
    let source = Source::new(
        "alias-guard.nr",
        "type Loop = (Loop,)\nfn f(x: Loop) -> unit:\n    return\nfn main() -> unit:\n    f((1,))\n",
    );
    let program = parse(&source).unwrap();
    assert!(neura_runtime::run(&source, &program).is_err());
}

#[test]
fn destructuring_alias_retains_explicit_dynamic_assignment_contracts() {
    let source = Source::new(
        "alias-destructure.nr",
        "type Pair = (Tensor[f32, *], i64)\nfn main() -> unit:\n    var (x, step): Pair = (zeros(2), 0)\n    x = zeros(3)\n    step = 1\n    assert(dim(x, 0) == 3)\n    assert(step == 1)\n",
    );
    let program = parse(&source).unwrap();
    assert_eq!(check(&source, &program).status, CheckStatus::Verified);
    neura_runtime::run(&source, &program).unwrap();
}

#[test]
fn same_private_function_and_shape_parameter_names_are_module_local() {
    let fixture = Fixture::new();
    fixture.write("quadratic.nr", "fn helper[B](p: Tensor[f32, B]) -> Tensor[f32]:\n    return sum(p * p)\nfn loss[B](p: Tensor[f32, B]) -> Tensor[f32]:\n    return helper(p)\n");
    fixture.write("linear.nr", "fn helper[B](p: Tensor[f32, B]) -> Tensor[f32]:\n    return sum(p * 3.0)\nfn loss[B](p: Tensor[f32, B]) -> Tensor[f32]:\n    return helper(p)\n");
    fixture.write("main.nr", "from quadratic import loss as square_loss\nfrom linear import loss as linear_loss\nfn main() -> unit:\n    let (a, ga) = value_and_grad(square_loss, tensor([2.0, 3.0]))\n    let (b, gb) = value_and_grad(linear_loss, tensor([1.0, 2.0, 3.0]))\n    assert(item(a) == 13.0)\n    assert(item(b) == 18.0)\n    assert(item(mse(ga, tensor([4.0, 6.0]))) == 0.0)\n    assert(item(mse(gb, tensor([3.0, 3.0, 3.0]))) == 0.0)\n");
    let loaded = fixture.load();
    assert_checkable(&loaded);
    neura_runtime::run(&loaded.source, &loaded.program).unwrap();
}

#[test]
fn imported_gradient_alias_differentiates_only_the_selected_argument() {
    let fixture = Fixture::new();
    fixture.write(
        "ops.nr",
        "fn loss(p: Tensor[f32, 2], x: Tensor[f32, 2]) -> Tensor[f32]:\n    return sum(p * x)\n",
    );
    fixture.write("main.nr", "from ops import loss as aliased_loss\nfn main() -> unit:\n    let w = tensor([2.0, 3.0])\n    let (value, gradient) = value_and_grad(aliased_loss, w, w)\n    assert(item(value) == 13.0)\n    assert(item(mse(gradient, w)) == 0.0)\n");
    let loaded = fixture.load();
    assert_checkable(&loaded);
    neura_runtime::run(&loaded.source, &loaded.program).unwrap();
}

#[test]
fn imported_runtime_operation_error_keeps_original_utf8_crlf_span() {
    // Keep the dimension dynamic; immutable aliases are now checked statically.
    let fixture = Fixture::new();
    let module = "# Размеры 🧠\r\nfn loss(p: Tensor[f32, *], x: Tensor[f32, *]) -> Tensor[f32]:\r\n    return sum(p + x)\r\n";
    let path = fixture.write("guarded.nr", module);
    fixture.write("main.nr", "from guarded import loss\nfn main() -> unit:\n    var n = 3\n    let result = value_and_grad(loss, tensor([1.0, 2.0]), zeros(n))\n");
    let loaded = fixture.load();
    assert_checkable(&loaded);
    let error = neura_runtime::run(&loaded.source, &loaded.program).unwrap_err();
    assert_eq!(error.phase, "runtime");
    assert_eq!(error.code, "NR-SHAPE-104");
    let start = module.find("p + x").unwrap();
    assert_original_span(
        error.primary_span.as_ref().unwrap(),
        &path,
        module,
        Span::new(start, start + "p + x".len()),
    );
}

#[test]
fn imported_return_contract_error_points_to_its_declaration() {
    let fixture = Fixture::new();
    let module =
        "fn resize[B](x: Tensor[f32, B], n: i64) -> Tensor[f32, B]:\n    return zeros(n)\n";
    let path = fixture.write("resizing.nr", module);
    fixture.write("main.nr", "from resizing import resize\nfn main() -> unit:\n    let result = resize(tensor([1.0, 2.0]), 3)\n");
    let loaded = fixture.load();
    assert_checkable(&loaded);
    let error = neura_runtime::run(&loaded.source, &loaded.program).unwrap_err();
    assert_eq!(error.code, "NR-SHAPE-101");
    let start = module.rfind("Tensor[f32, B]").unwrap();
    assert_original_span(
        error.primary_span.as_ref().unwrap(),
        &path,
        module,
        Span::new(start, start + "Tensor[f32, B]".len()),
    );
}

#[test]
fn imported_input_contract_error_stays_at_the_call_site() {
    // Exercise the runtime boundary independently of constant propagation.
    let fixture = Fixture::new();
    fixture.write(
        "fixed.nr",
        "fn needs_three(x: Tensor[f32, 3]) -> unit:\n    return\n",
    );
    let main = "from fixed import needs_three as take\nfn main() -> unit:\n    var n = 2\n    let x = zeros(n)\n    take(x)\n";
    let path = fixture.write("main.nr", main);
    let loaded = fixture.load();
    assert_checkable(&loaded);
    let error = neura_runtime::run(&loaded.source, &loaded.program).unwrap_err();
    assert_eq!(error.code, "NR-SHAPE-101");
    let start = main.find("take(x)").unwrap();
    assert_original_span(
        error.primary_span.as_ref().unwrap(),
        &path,
        main,
        Span::new(start, start + "take(x)".len()),
    );
}

#[test]
fn parameter_local_initializer_and_block_scopes_preserve_import_shadowing() {
    let fixture = Fixture::new();
    fixture.write("ops.nr", "fn square(x: f32) -> f32:\n    return x * x\n");
    fixture.write("model.nr", "from ops import square as activation\nfn loss(activation: Tensor[f32, 2]) -> Tensor[f32]:\n    return sum(activation * activation)\nfn weighted(p: Tensor[f32, 2]) -> Tensor[f32]:\n    let activation = activation(2.0)\n    return sum(p * activation)\n");
    fixture.write("main.nr", "from ops import square as activation\nfrom model import loss, weighted\nfn main() -> unit:\n    let p = tensor([2.0, 3.0])\n    let (a, ga) = value_and_grad(loss, p)\n    let (b, gb) = value_and_grad(weighted, p)\n    assert(item(a) == 13.0)\n    assert(item(b) == 20.0)\n    assert(item(mse(ga, p * 2.0)) == 0.0)\n    assert(item(mse(gb, tensor([4.0, 4.0]))) == 0.0)\n    if true:\n        let activation = 9\n        assert(activation == 9)\n    for activation in range(1):\n        assert(activation == 0)\n    assert(activation(f32(2.0)) == 4.0)\n");
    let loaded = fixture.load();
    assert_checkable(&loaded);
    neura_runtime::run(&loaded.source, &loaded.program).unwrap();
}

#[test]
fn a_local_value_shadowing_an_import_cannot_be_called_or_differentiated() {
    let fixture = Fixture::new();
    fixture.write(
        "ops.nr",
        "fn loss(p: Tensor[f32, 1]) -> Tensor[f32]:\n    return sum(p * p)\n",
    );
    fixture.write("main.nr", "from ops import loss as objective\nfn main() -> unit:\n    let (objective, other) = (tensor([1.0]), 1)\n    let result = value_and_grad(objective, tensor([2.0]))\n");
    let loaded = fixture.load();
    let result = check(&loaded.source, &loaded.program);
    assert_eq!(result.status, CheckStatus::Invalid);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "NR-TYPE-008")
    );
    let runtime = neura_runtime::run(&loaded.source, &loaded.program).unwrap_err();
    assert_eq!(runtime.code, "NR-GRAD-102");
    assert!(runtime.message.contains("Local value objective"));
}

#[test]
fn local_values_shadow_builtins_intrinsics_and_named_gradient_targets() {
    let cases = [
        (
            "fn main() -> unit:\n    let (print, other) = (1, 2)\n    print(\"must not run\")\n",
            "NR-RUNTIME-011",
        ),
        (
            "fn loss(p: Tensor[f32, 1]) -> Tensor[f32]:\n    return sum(p * p)\nfn main() -> unit:\n    let value_and_grad = 1\n    let result = value_and_grad(loss, tensor([2.0]))\n",
            "NR-RUNTIME-011",
        ),
        (
            "fn loss(p: Tensor[f32, 1]) -> Tensor[f32]:\n    return sum(p * p)\nfn main() -> unit:\n    let (loss, other) = (tensor([1.0]), 1)\n    let result = value_and_grad(loss, tensor([2.0]))\n",
            "NR-GRAD-102",
        ),
    ];
    for (text, code) in cases {
        let source = Source::new("shadow.nr", text);
        let program = parse(&source).unwrap();
        let checked = check(&source, &program);
        assert_eq!(checked.status, CheckStatus::Invalid);
        assert!(
            checked
                .diagnostics
                .iter()
                .any(|error| error.code == "NR-TYPE-008")
        );
        let runtime = neura_runtime::run(&source, &program).unwrap_err();
        assert_eq!(runtime.code, code);
    }
}

#[test]
fn imported_function_diagnostics_hide_internal_symbol_names() {
    let fixture = Fixture::new();
    fixture.write(
        "ops.nr",
        "fn loss(p: Tensor[f32, 1]) -> Tensor[f32]:\n    return sum(p)\n",
    );
    fixture.write(
        "main.nr",
        "from ops import loss as objective\nfn main() -> unit:\n    let result = objective()\n",
    );
    let loaded = fixture.load();
    let checked = check(&loaded.source, &loaded.program);
    let arity = checked
        .diagnostics
        .iter()
        .find(|error| error.code == "NR-TYPE-007")
        .unwrap();
    assert!(arity.message.contains("loss expects"));
    assert!(!arity.message.contains("::"));
    assert!(!arity.message.contains("__module"));
    let runtime = neura_runtime::run(&loaded.source, &loaded.program).unwrap_err();
    assert_eq!(runtime.code, "NR-RUNTIME-007");
    assert!(runtime.message.contains("loss expects"));
    assert!(!runtime.message.contains("::"));
    assert!(!runtime.message.contains("__module"));

    fixture.write("ops.nr", "fn unfinished() -> f32:\n    let value = 1.0\n");
    fixture.write(
        "main.nr",
        "from ops import unfinished\nfn main() -> unit:\n    let result = unfinished()\n",
    );
    let loaded = fixture.load();
    let checked = check(&loaded.source, &loaded.program);
    let missing_return = checked
        .diagnostics
        .iter()
        .find(|error| error.code == "NR-TYPE-003")
        .unwrap();
    assert!(missing_return.message.contains("Function unfinished"));
    assert!(!missing_return.message.contains("::"));
    assert!(!missing_return.message.contains("__module"));
}
