use neura_core::{CheckStatus, Diagnostic, Source, check, parse};
use neura_runtime::{DeviceRequest, ExecutionLimits, ExecutionSession};

fn run(session: &ExecutionSession, text: &str, elements: u64) -> Result<String, Diagnostic> {
    let source = Source::new("scalar-budget.nr", text);
    let program = parse(&source).unwrap();
    let checked = check(&source, &program);
    assert!(
        matches!(checked.status, CheckStatus::Verified | CheckStatus::Guarded),
        "{:?}",
        checked.diagnostics
    );
    session.run(
        &source,
        &program,
        ExecutionLimits {
            max_total_elements: elements,
            ..ExecutionLimits::default()
        },
    )
}

fn scalar_lift_cases(session: &ExecutionSession) {
    let scalar_elements = if session.info().selected == "cuda" {
        2
    } else {
        1
    };
    let total_elements = 2 + scalar_elements;
    let print_elements = if session.info().selected == "cuda" {
        3
    } else {
        1
    };
    for expression in ["zeros(1) + 1.0", "1.0 + zeros(1)"] {
        let source = format!("fn main() -> unit:\n    print({expression})\n");
        // Tensor::new owns the lifted CPU scalar; CUDA also uploads a second
        // buffer. The source tensor and result each own one further element.
        let error = run(session, &source, total_elements - 1).unwrap_err();
        assert_eq!(error.code, "NR-RUNTIME-003", "{expression}");
        let actual = error.actual.as_ref().unwrap();
        assert_eq!(actual["previous_total_elements"], total_elements - 1);
        assert_eq!(actual["requested_charge_elements"], 1);
        assert_eq!(
            run(session, &source, total_elements + print_elements).unwrap(),
            "Tensor(shape=[1], values=[1.0])\n"
        );
    }
}

fn empty_output_case(session: &ExecutionSession) {
    let scalar_elements = if session.info().selected == "cuda" {
        2
    } else {
        1
    };
    let source = "fn main() -> unit:\n    let x = zeros(0)\n    for step in range(1000):\n        let y = x + 1.0\n    print(\"done\")\n";
    // Empty broadcast outputs have zero elements, but the scalar lift does
    // allocate. Previously all 1000 iterations succeeded with a budget of one.
    let error = run(session, source, scalar_elements).unwrap_err();
    assert_eq!(error.code, "NR-RUNTIME-003");
    let actual = error.actual.as_ref().unwrap();
    assert_eq!(actual["previous_total_elements"], scalar_elements);
    assert_eq!(actual["requested_charge_elements"], 1);
    assert_eq!(
        run(
            session,
            &source.replace("range(1000)", "range(1)"),
            scalar_elements
        )
        .unwrap(),
        "done\n"
    );
}

#[test]
fn scalar_lifting_is_charged_for_both_operand_orders() {
    scalar_lift_cases(&ExecutionSession::new(DeviceRequest::Cpu).unwrap());
}

#[test]
fn empty_broadcasts_cannot_bypass_the_scalar_allocation_budget() {
    empty_output_case(&ExecutionSession::new(DeviceRequest::Cpu).unwrap());
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an explicitly available real CUDA device"]
fn cuda_scalar_lifts_obey_the_same_logical_budget() {
    let ordinal = std::env::var("NEURA_TEST_CUDA_ORDINAL")
        .map(|value| value.parse::<usize>().unwrap())
        .unwrap_or(0);
    let session = ExecutionSession::new(DeviceRequest::Cuda { ordinal }).unwrap();
    assert_eq!(session.info().selected, "cuda");
    scalar_lift_cases(&session);
    empty_output_case(&session);
}
