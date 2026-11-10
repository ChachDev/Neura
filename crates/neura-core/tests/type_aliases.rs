use neura_core::{CheckStatus, Source, check, parse};

fn checked(code: &str) -> neura_core::CheckResult {
    let source = Source::new("aliases.nr", code);
    check(&source, &parse(&source).unwrap())
}

#[test]
fn aliases_and_named_fields_preserve_shapes_and_autodiff() {
    let result = checked(
        r#"
type Weight = Tensor[f32, 2, 1]
type Attention = (("query", Weight), ("bias", Tensor[f32, 1]))
type Params = (("attention", Attention),)
fn forward[B](p: Params, x: Tensor[f32, B, 2]) -> Tensor[f32, B, 1]:
    return x @ p.attention.query + p.attention.bias
fn loss(p: Params, x: Tensor[f32, 2, 2]) -> Tensor[f32]:
    return sum(forward(p, x))
fn main() -> unit:
    let p: Params = (("attention", (("query", zeros(2, 1)), ("bias", zeros(1)))),)
    let (loss_value, gradient) = value_and_grad(loss, p, zeros(2, 2))
    let state = grad_accum_add(grad_accum_init(p), gradient, 3)
    let g: Params = grad_accum_mean(state)
    let q: Weight = g.attention.query
    let n: i64 = count_valid(tensor_i64([1, -1, 2]), -1)
"#,
    );
    assert!(
        matches!(result.status, CheckStatus::Verified | CheckStatus::Guarded),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn named_fields_reject_typographical_errors_ambiguous_tags_and_wrong_schemas() {
    for code in [
        "type P = ((\"query\", Tensor[f32, 2]),)\nfn f(p: P) -> Tensor[f32, 2]:\n    return p.qurey\n",
        "fn main() -> unit:\n    let p = ((\"w\", zeros(2)), (\"w\", zeros(2)))\n    print(p.w)\n",
        "type P = ((\"query\", Tensor[f32, 2]),)\nfn main() -> unit:\n    let p: P = ((\"key\", zeros(2)),)\n",
        "type P = ((str, Tensor[f32, 2]),)\nfn f(p: P) -> Tensor[f32, 2]:\n    return p.query\n",
    ] {
        let result = checked(code);
        assert_eq!(
            result.status,
            CheckStatus::Invalid,
            "{code}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn aliases_are_closed_and_reject_cycles_duplicates_and_reserved_names() {
    for code in [
        "type A = B\ntype B = A\n",
        "type A = (A,)\n",
        "type A = Missing\n",
        "type A = i64\ntype A = f32\n",
        "type Tensor = i64\n",
        "type f = i64\nfn f() -> unit:\n    return\n",
        "type A = Tensor[f32, B]\nfn f[B](x: A) -> A:\n    return x\n",
    ] {
        let result = checked(code);
        assert_eq!(
            result.status,
            CheckStatus::Invalid,
            "{code}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn alias_expansion_is_bounded_for_deep_and_exponential_definitions() {
    let mut deep = String::from("type A0 = i64\n");
    for n in 1..100 {
        deep.push_str(&format!("type A{n} = A{}\n", n - 1));
    }
    let result = checked(&deep);
    assert_eq!(result.status, CheckStatus::Unsupported);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.code == "NR-UNSUPPORTED-015")
    );
    let mut wide = String::from("type A0 = Tensor[f32, 2]\n");
    for n in 1..25 {
        wide.push_str(&format!("type A{n} = (A{}, A{})\n", n - 1, n - 1));
    }
    let result = checked(&wide);
    assert_eq!(result.status, CheckStatus::Unsupported);
}

#[test]
fn recursive_accumulation_matches_names_when_gradient_order_changes() {
    let result = checked(
        "fn main() -> unit:\n    let p = ((\"w\", zeros(2, 3)), (\"b\", zeros(3)))\n    let g = ((\"b\", zeros(3)), (\"w\", zeros(2, 3)))\n    let a = grad_accum_add(grad_accum_init(p), g, 4)\n    let w: Tensor[f32, 2, 3] = grad_accum_mean(a).w\n",
    );
    assert!(
        matches!(result.status, CheckStatus::Verified | CheckStatus::Guarded),
        "{:?}",
        result.diagnostics
    );
    let bad = checked(
        "fn main() -> unit:\n    let p = ((\"w\", zeros(2)),)\n    let g = ((\"other\", zeros(2)),)\n    let a = grad_accum_add(grad_accum_init(p), g, 4)\n",
    );
    assert_eq!(bad.status, CheckStatus::Invalid);
}

#[test]
fn string_literals_keep_existing_string_and_list_behavior() {
    let result = checked(
        "fn identity(s: str) -> str:\n    return s\nfn main() -> unit:\n    var s = \"a\"\n    s = \"b\"\n    assert(s != \"a\")\n    let words = [\"one\", \"two\"]\n    for i in range(2):\n        print(identity(words[i]))\n",
    );
    assert_eq!(
        result.status,
        CheckStatus::Verified,
        "{:?}",
        result.diagnostics
    );
    let nested = checked(
        "fn main() -> unit:\n    let rows = [(\"one\", 1), (\"two\", 2)]\n    for i in range(2):\n        let row = rows[i]\n        print(row[0], row[1])\n",
    );
    assert_eq!(
        nested.status,
        CheckStatus::Verified,
        "{:?}",
        nested.diagnostics
    );
}

#[test]
fn count_valid_is_integer_only_and_stays_outside_grad() {
    let wrong = checked("fn main() -> unit:\n    print(count_valid(zeros(2), -1))\n");
    assert_eq!(wrong.status, CheckStatus::Invalid);
    let impure = checked(
        "fn loss(p: Tensor[f32, 2]) -> Tensor[f32]:\n    let n = count_valid(tensor_i64([1]), -1)\n    return sum(p)\nfn main() -> unit:\n    print(value_and_grad(loss, zeros(2)))\n",
    );
    assert_eq!(impure.status, CheckStatus::Unsupported);
}

#[test]
fn alias_destructuring_and_mutation_preserve_declared_schema_contracts() {
    let result = checked(
        "type P = ((\"w\", Tensor[f32, 2]),)\ntype Pair = (Tensor[f32, *], i64)\nfn main() -> unit:\n    var p: P = ((\"w\", zeros(2)),)\n    for i in range(2):\n        let w: Tensor[f32, 2] = p.w\n        p = ((\"w\", w + 1.0),)\n    var (x, step): Pair = (zeros(2), 0)\n    x = zeros(3)\n    step = 1\n",
    );
    assert_eq!(
        result.status,
        CheckStatus::Verified,
        "{:?}",
        result.diagnostics
    );
    let wrong = checked(
        "type P = ((\"w\", Tensor[f32, 2]),)\nfn main() -> unit:\n    var p: P = ((\"w\", zeros(2)),)\n    p = ((\"other\", zeros(2)),)\n",
    );
    assert_eq!(wrong.status, CheckStatus::Invalid);
}

#[test]
fn mutable_string_tags_are_not_treated_as_constants_on_later_loop_iterations() {
    let result = checked(
        "fn main() -> unit:\n    let p = ((\"small\", zeros(2)), (\"large\", zeros(3)))\n    var key = \"small\"\n    for i in range(2):\n        let row: Tensor[f32, 2] = p[key]\n        key = \"large\"\n",
    );
    assert_eq!(result.status, CheckStatus::Invalid);
}
