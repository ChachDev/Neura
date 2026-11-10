use neura_core::{CheckStatus, Diagnostic, Source, check, parse};
use neura_runtime::{ExecutionLimits, run_with_limits};

fn execute(text: &str, steps: u64) -> Result<String, Diagnostic> {
    let source = Source::new("value-resources.nr", text);
    let program = parse(&source).unwrap();
    let checked = check(&source, &program);
    assert!(
        matches!(checked.status, CheckStatus::Verified | CheckStatus::Guarded),
        "{:?}",
        checked.diagnostics
    );
    run_with_limits(
        &source,
        &program,
        ExecutionLimits {
            max_steps: steps,
            ..ExecutionLimits::default()
        },
    )
}

#[test]
fn logical_list_expansion_consumes_work_before_repeated_value_clones() {
    let mut text = "fn main() -> unit:\n    let a0 = [1]\n".to_string();
    for index in 1..=10 {
        text.push_str(&format!(
            "    let a{index} = [a{}, a{}]\n",
            index - 1,
            index - 1
        ));
    }
    text.push_str("    print(1)\n");
    let error = execute(&text, 1000).unwrap_err();
    assert_eq!(error.code, "NR-RUNTIME-003");
}

#[test]
fn linear_nested_values_have_a_native_stack_depth_limit() {
    let mut text = "fn main() -> unit:\n    let a0 = 1\n".to_string();
    for index in 1..=34 {
        text.push_str(&format!("    let a{index} = [a{}]\n", index - 1));
    }
    let error = execute(&text, 10_000).unwrap_err();
    assert_eq!(error.code, "NR-RUNTIME-003");
    assert!(error.message.contains("depth"));
}

#[test]
fn shared_values_preserve_rebinding_indexing_destructuring_and_output() {
    let text = "fn main() -> unit:\n    var x = [1, 2]\n    let saved = x\n    let pair = (saved, \"ok\")\n    x = [3, 4]\n    let (old, label) = pair\n    assert(old[0] == 1)\n    assert(x[0] == 3)\n    print((old, (label, true)))\n";
    assert_eq!(execute(text, 1000).unwrap(), "([1, 2], (ok, true))\n");
}

#[test]
fn captured_output_counts_utf8_spaces_and_newline_at_the_exact_boundary() {
    // Eight copies + seven spaces + newline are exactly 1 MiB of UTF-8.
    let literal = format!("{}x", "é".repeat(65_535));
    let program = |copies: usize| {
        format!(
            "fn main() -> unit:\n    let text = \"{literal}\"\n    print({})\n",
            vec!["text"; copies].join(", ")
        )
    };
    let output = execute(&program(8), 1000).unwrap();
    assert_eq!(output.len(), 1_048_576);
    assert!(output.starts_with("éé") && output.ends_with("x\n"));
    let error = execute(&program(9), 1000).unwrap_err();
    assert_eq!(error.code, "NR-RUNTIME-003");
    assert!(error.message.contains("output budget"));
}
