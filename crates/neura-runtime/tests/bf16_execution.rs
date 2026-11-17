use neura_core::{CheckStatus, Diagnostic, Source, check, parse};
use neura_runtime::{DeviceRequest, ExecutionLimits, ExecutionSession};

fn run(session: &ExecutionSession, text: &str, elements: u64) -> Result<String, Diagnostic> {
    let source = Source::new("bf16-execution.nr", text);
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

const EMPTY_PRODUCTS: &str = r#"fn empty_loss(p: Tensor[f32,2,3]) -> Tensor[f32]:
    return sum(matmul_bf16(narrow(p,1,0,0), zeros(0,4)))
fn main() -> unit:
    let contraction = matmul_bf16(zeros(2,0),zeros(0,3))
    assert(dim(contraction,0) == 2)
    assert(dim(contraction,1) == 3)
    assert(item(sum(contraction + 1.0)) == 6.0)
    let batch = matmul_bf16(zeros(0,2,3),zeros(3,4))
    assert(dim(batch,0) == 0)
    assert(dim(batch,1) == 2)
    assert(dim(batch,2) == 4)
    assert(item(sum(batch)) == 0.0)
    let rows = matmul_bf16(zeros(0,2),zeros(2,3))
    assert(dim(rows,0) == 0)
    assert(dim(rows,1) == 3)
    let columns = matmul_bf16(zeros(2,3),zeros(3,0))
    assert(dim(columns,0) == 2)
    assert(dim(columns,1) == 0)
    let (value, gradient) = value_and_grad(empty_loss, tensor([[1.0,2.0,3.0],[4.0,5.0,6.0]]))
    assert(item(value) == 0.0)
    assert(item(mse(gradient,zeros(2,3))) == 0.0)
    print("empty products and gradients passed")
"#;

const SUPPORTED_PRODUCT: &str = r#"fn loss(p: Tensor[f32,2,2]) -> Tensor[f32]:
    let weights = tensor([[[2.0,0.0],[0.0,3.0]],[[1.0,0.0],[0.0,1.0]]])
    return sum(matmul_bf16(reshape(p,1,2,2),weights))
fn main() -> unit:
    let (value, gradient) = value_and_grad(loss,tensor([[1.0,2.0],[3.0,4.0]]))
    assert(item(value) == 36.0)
    assert(item(mse(gradient,tensor([[3.0,4.0],[3.0,4.0]]))) == 0.0)
    print("supported forward, broadcast and gradients passed")
"#;

#[test]
fn cpu_bf16_support_and_empty_products_preserve_the_f32_contract() {
    let cpu = ExecutionSession::new(DeviceRequest::Cpu).unwrap();
    cpu.require_bf16_matmul().unwrap();
    assert_eq!(
        run(&cpu, EMPTY_PRODUCTS, 1_000_000).unwrap(),
        "empty products and gradients passed\n"
    );
    assert_eq!(
        run(&cpu, SUPPORTED_PRODUCT, 1_000_000).unwrap(),
        "supported forward, broadcast and gradients passed\n"
    );
}

fn empty_budget(session: &ExecutionSession) {
    let source = "fn main() -> unit:\n    let product = matmul_bf16(zeros(2,0),zeros(0,3))\n    print(\"done\")\n";
    // Six output elements plus both existing six-element output charges;
    // all operands and input conversion reservations have zero elements.
    assert_eq!(run(session, source, 17).unwrap_err().code, "NR-RUNTIME-003");
    assert_eq!(run(session, source, 18).unwrap(), "done\n");
}

#[test]
fn empty_bf16_products_keep_the_conservative_output_budget() {
    empty_budget(&ExecutionSession::new(DeviceRequest::Cpu).unwrap());
}

#[cfg(feature = "cuda")]
fn gpu() -> ExecutionSession {
    let ordinal = std::env::var("NEURA_TEST_CUDA_ORDINAL")
        .map(|s| s.parse().unwrap())
        .unwrap_or(0);
    let session = ExecutionSession::new(DeviceRequest::Cuda { ordinal })
        .expect("explicit CUDA tests require working hardware");
    assert_eq!(session.info().selected, "cuda");
    assert_eq!(session.info().ordinal, Some(ordinal));
    assert!(session.info().fallback_reason.is_none());
    session
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires explicitly requested working CUDA hardware"]
fn cuda_empty_bf16_products_need_no_bf16_kernels_and_keep_the_budget() {
    let gpu = gpu();
    // Populate the same capability cache that doctor/preflight uses. Empty
    // products must still succeed when this build rejects nonempty BF16.
    let _ = gpu.require_bf16_matmul();
    assert_eq!(
        run(&gpu, EMPTY_PRODUCTS, 1_000_000).unwrap(),
        "empty products and gradients passed\n"
    );
    empty_budget(&gpu);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires explicitly requested working CUDA hardware"]
fn cuda_bf16_support_is_checked_before_nonempty_operations_without_cpu_fallback() {
    let gpu = gpu();
    match gpu.require_bf16_matmul() {
        Ok(()) => assert_eq!(
            run(&gpu, SUPPORTED_PRODUCT, 1_000_000).unwrap(),
            "supported forward, broadcast and gradients passed\n"
        ),
        Err(error) => {
            assert_eq!(error.code, "NR-BF16-001");
            assert!(error.message.contains("f32"));
            let source = "fn main() -> unit:\n    print(matmul_bf16(zeros(2,2),zeros(2,2)))\n";
            let error = run(&gpu, source, 1_000_000).unwrap_err();
            assert_eq!(error.code, "NR-BF16-001");
            assert_eq!(error.primary_span.as_ref().unwrap().line_start, 2);
        }
    }
    assert_eq!(
        run(
            &gpu,
            "fn main() -> unit:\n    print(item(sum(zeros(2,2) + 1.0)))\n",
            1000
        )
        .unwrap(),
        "4\n"
    );
    assert_eq!(gpu.info().selected, "cuda");
    assert!(gpu.info().fallback_reason.is_none());
}
