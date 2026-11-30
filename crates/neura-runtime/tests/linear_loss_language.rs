//! Interpreter/portable VM integration; no GPU selection or probing.
use neura_core::{Source, check, parse};
use neura_runtime::{DeviceRequest, ExecutionOptions, ExecutionSession};

fn execute(device: DeviceRequest, code: &str, max_tensor: usize) -> Result<Vec<f32>, String> {
    let source = Source::new("linear-loss.nr", code);
    let ast = parse(&source).unwrap();
    let checked = check(&source, &ast);
    assert!(checked.diagnostics.is_empty(), "{:?}", checked.diagnostics);
    let session = ExecutionSession::new(device).unwrap();
    let program = session.prepare(&source, &ast).unwrap();
    let options = ExecutionOptions {
        max_tensor_elements: max_tensor,
        ..Default::default()
    };
    let value = session
        .call_prepared(&program, "probe", &[], options, None)
        .map_err(|error| format!("{error:?}"))?;
    Ok(session
        .export_f32(&value, options)
        .map_err(|error| format!("{error:?}"))?
        .values)
}

fn model(fused: bool, chunk: usize) -> String {
    let loss = if fused {
        format!("linear_cross_entropy(p.hidden,p.weight,p.bias,tensor_i64([0,-1,3]),{chunk},-1)")
    } else {
        "cross_entropy(p.hidden @ p.weight + p.bias,tensor_i64([0,-1,3]),-1)".into()
    };
    format!(
        "type P = ((\"hidden\", Tensor[f32,3,2]), (\"weight\", Tensor[f32,2,4]), (\"bias\", Tensor[f32,4]))\nfn loss(p: P) -> Tensor[f32]:\n    return {loss}\nfn probe() -> Tensor[f32,19]:\n    let p=((\"hidden\",tensor([[0.2,-0.4],[0.3,0.1],[-0.5,0.6]])),(\"weight\",tensor([[0.1,0.2,-0.3,0.4],[-0.2,0.3,0.5,-0.1]])),(\"bias\",tensor([0.1,-0.2,0.05,0.0])))\n    let (value,g)=value_and_grad(loss,p)\n    return concat(concat(reshape(value,1),reshape(g.hidden,6),0),concat(reshape(g.weight,8),g.bias,0),0)\n"
    )
}

#[test]
fn both_interpreters_preserve_dense_loss_and_all_parameter_gradients() {
    for device in [DeviceRequest::Cpu, DeviceRequest::PortableCpu] {
        let expected = execute(device, &model(false, 1), 1024).unwrap();
        for chunk in [1, 3, 4, 65536] {
            let actual = execute(device, &model(true, chunk), 1024).unwrap();
            for (a, b) in actual.iter().zip(&expected) {
                assert!((a - b).abs() < 3e-6, "{device:?} chunk={chunk}: {a} vs {b}");
            }
        }
    }
}

#[test]
fn ignored_and_empty_batches_produce_connected_zero_gradients() {
    for device in [DeviceRequest::Cpu, DeviceRequest::PortableCpu] {
        for (hidden, labels) in [
            ("zeros(2,2)", "tensor_i64([-1,-1])"),
            ("zeros(0,2)", "tensor_i64([])"),
        ] {
            let code = format!(
                "fn loss(w: Tensor[f32,2,3]) -> Tensor[f32]:\n    return linear_cross_entropy({hidden},w,zeros(3),{labels},2,-1)\nfn probe() -> Tensor[f32,7]:\n    let (value,g)=value_and_grad(loss,zeros(2,3))\n    return concat(reshape(value,1),reshape(g,6),0)\n"
            );
            assert_eq!(execute(device, &code, 1024).unwrap(), vec![0.0; 7]);
        }
    }
}

#[test]
fn compact_execution_fits_but_dense_compatibility_rejects_before_allocation() {
    let code = "fn probe() -> Tensor[f32]:\n    return linear_cross_entropy(zeros(16,2),zeros(2,32),zeros(32),reshape(tensor_i64([0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]),16),4,-1)\n";
    let compact = execute(DeviceRequest::PortableCpu, code, 128).unwrap();
    assert!((compact[0] - 32f32.ln()).abs() < 1e-6);
    let error = execute(DeviceRequest::Cpu, code, 128).unwrap_err();
    assert!(
        error.contains("NR-RUNTIME-003") && error.contains("--max-tensor-elements"),
        "{error}"
    );
}

#[test]
fn class_ids_are_not_rounded_or_silently_ignored() {
    for device in [DeviceRequest::Cpu, DeviceRequest::PortableCpu] {
        for label in ["-2", "3", "9223372036854775807"] {
            let code = format!(
                "fn probe() -> Tensor[f32]:\n    return linear_cross_entropy(zeros(2),zeros(2,3),zeros(3),tensor_i64({label}),2,-1)\n"
            );
            assert!(execute(device, &code, 1024).is_err());
        }
        let code = "fn probe() -> Tensor[f32]:\n    return linear_cross_entropy(zeros(2),zeros(2,3),zeros(3),tensor_i64(-9223372036854775808),2,-9223372036854775808)\n";
        assert_eq!(execute(device, code, 1024).unwrap(), vec![0.0]);
    }
}
