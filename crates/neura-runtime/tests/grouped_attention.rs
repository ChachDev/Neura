//! Host-only grouped attention qualification. The scalar f64 oracle does not
//! use the portable graph, tensor kernels, or Candle attention implementation.
use neura_runtime::portable::{
    graph::{Context, Limits, Tensor},
    kernel::{Backend, DType, HostData, Kernel, TensorSpec, grouped_attention_shape},
    reference::ReferenceBackend,
};
use std::sync::Arc;

const B: usize = 2;
const HQ: usize = 4;
const HK: usize = 2;
const Q: usize = 2;
const K: usize = 3;
const D: usize = 2;
const DV: usize = 3;
fn values(n: usize, seed: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32 + seed) * 0.37).sin() * 0.4)
        .collect()
}
fn floats(t: &Tensor) -> Vec<f32> {
    match t.read().unwrap() {
        HostData::F32(v) => v,
        _ => panic!("expected f32"),
    }
}
fn oracle(q: &[f64], k: &[f64], v: &[f64], causal: bool) -> Vec<f64> {
    let mut result = vec![0.0; B * HQ * Q * DV];
    for b in 0..B {
        for h in 0..HQ {
            for t in 0..Q {
                let kh = h / (HQ / HK);
                let count = if causal { K.min(t + 1) } else { K };
                let mut scores = vec![0.0; count];
                for (j, score) in scores.iter_mut().enumerate() {
                    for d in 0..D {
                        *score +=
                            q[((b * HQ + h) * Q + t) * D + d] * k[((b * HK + kh) * K + j) * D + d];
                    }
                    *score /= (D as f64).sqrt();
                }
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let sum = scores.iter().map(|x| (x - max).exp()).sum::<f64>();
                for (j, &score) in scores.iter().enumerate() {
                    for d in 0..DV {
                        result[((b * HQ + h) * Q + t) * DV + d] +=
                            (score - max).exp() / sum * v[((b * HK + kh) * K + j) * DV + d];
                    }
                }
            }
        }
    }
    result
}
fn coefficients() -> Vec<f32> {
    (0..B * HQ * Q * DV)
        .map(|i| (i as f32 % 7.0 - 3.0) / 11.0)
        .collect()
}
fn close(actual: &[f32], expected: &[f64], tol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && (f64::from(a) - b).abs() <= tol * (1.0 + b.abs()),
            "element {i}: {a} vs {b}"
        );
    }
}
fn evaluate(
    context: &Context,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    causal: bool,
) -> (Vec<f32>, [Vec<f32>; 3]) {
    let q = context
        .from_f32(vec![B, HQ, Q, D], q.to_vec())
        .unwrap()
        .variable()
        .unwrap();
    let k = context
        .from_f32(vec![B, HK, K, D], k.to_vec())
        .unwrap()
        .variable()
        .unwrap();
    let v = context
        .from_f32(vec![B, HK, K, DV], v.to_vec())
        .unwrap()
        .variable()
        .unwrap();
    let out = q.grouped_attention(&k, &v, causal).unwrap();
    let weights = context
        .from_f32(vec![B, HQ, Q, DV], coefficients())
        .unwrap();
    let gradients = out
        .mul(&weights)
        .unwrap()
        .sum(None, false)
        .unwrap()
        .backward()
        .unwrap();
    assert_eq!(gradients[&k.id()].shape(), k.shape());
    assert_eq!(gradients[&v.id()].shape(), v.shape());
    (
        floats(&out),
        [
            floats(&gradients[&q.id()]),
            floats(&gradients[&k.id()]),
            floats(&gradients[&v.id()]),
        ],
    )
}
#[test]
fn grouped_attention_forward_and_all_gradients_match_independent_f64_finite_differences() {
    let q = values(B * HQ * Q * D, 0.3);
    let k = values(B * HK * K * D, 1.9);
    let v = values(B * HK * K * DV, 4.1);
    for causal in [false, true] {
        let context = Context::new(Arc::new(ReferenceBackend::default()));
        let (forward, gradients) = evaluate(&context, &q, &k, &v, causal);
        let mut inputs = [
            q.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
            k.iter().map(|&x| f64::from(x)).collect(),
            v.iter().map(|&x| f64::from(x)).collect(),
        ];
        close(
            &forward,
            &oracle(&inputs[0], &inputs[1], &inputs[2], causal),
            2e-6,
        );
        let weights = coefficients();
        let objective = |x: &[Vec<f64>; 3]| {
            oracle(&x[0], &x[1], &x[2], causal)
                .iter()
                .zip(&weights)
                .map(|(x, &w)| x * f64::from(w))
                .sum::<f64>()
        };
        for (which, gradient) in gradients.iter().enumerate() {
            let originals = inputs[which].clone();
            for (i, &original) in originals.iter().enumerate() {
                let epsilon = 1e-5;
                inputs[which][i] = original + epsilon;
                let plus = objective(&inputs);
                inputs[which][i] = original - epsilon;
                let minus = objective(&inputs);
                inputs[which][i] = original;
                close(&[gradient[i]], &[(plus - minus) / (2.0 * epsilon)], 2e-5);
            }
        }
    }
}
#[test]
fn grouped_attention_forward_uses_compressed_kv_storage_and_validates_heads() {
    // One fixed session cap; forward and explicit export use separate immutable
    // per-call handles so the export staging reservation is accounted honestly.
    let backend = Arc::new(ReferenceBackend::new(2048));
    let export_context = Context::new(backend.clone()).with_limits(Limits {
        max_live_bytes: 2048,
        ..Default::default()
    });
    let context = export_context.with_limits(Limits {
        max_live_bytes: 1600,
        ..Default::default()
    });
    let q = context.fill(vec![1, 8, 4, 2], 0.0).unwrap();
    let k = context.fill(vec![1, 2, 16, 2], 0.0).unwrap();
    let v = context
        .from_f32(
            vec![1, 2, 16, 3],
            (0..96).map(|i| if i < 48 { 2.0 } else { 7.0 }).collect(),
        )
        .unwrap();
    let out = q.grouped_attention(&k, &v, false).unwrap();
    assert!(backend.stats().peak_bytes <= 1600);
    let export = export_context.from_raw(out.raw().clone()).unwrap();
    let result = floats(&export);
    // Four query heads share each KV head; all 16 values within that head
    // are constant, so the uniform weighted means are exactly 2 and 7.
    assert_eq!(result, [vec![2.0; 48], vec![7.0; 48]].concat());
    assert!(backend.stats().peak_bytes <= 2048);
    // Expanded K+V alone need 2560 bytes; the native path fits all inputs,
    // output, and row scratch below that size.
    assert!(grouped_attention_shape(&[1, 3, 2, 2], &[1, 2, 3, 2], &[1, 2, 3, 3]).is_err());
    assert!(grouped_attention_shape(&[1, 4, 2, 2], &[1, 0, 3, 2], &[1, 0, 3, 3]).is_err());
    assert!(grouped_attention_shape(&[1, 4, 2, 2], &[1, 2, 3, 2], &[1, 1, 3, 3]).is_err());
    let wrong = TensorSpec {
        shape: vec![1, 8, 4, 2],
        dtype: DType::F32,
    };
    assert!(
        backend
            .execute(
                &Kernel::GroupedAttention { causal: false },
                &[q.raw().clone(), k.raw().clone(), v.raw().clone()],
                &wrong
            )
            .is_err()
    );
}
#[test]
fn grouped_attention_equal_heads_agrees_with_existing_attention() {
    let context = Context::new(Arc::new(ReferenceBackend::default()));
    let q = context
        .from_f32(vec![1, 2, 2, 2], values(8, 0.1))
        .unwrap()
        .variable()
        .unwrap();
    let k = context
        .from_f32(vec![1, 2, 3, 2], values(12, 0.6))
        .unwrap()
        .variable()
        .unwrap();
    let v = context
        .from_f32(vec![1, 2, 3, 3], values(18, 1.2))
        .unwrap()
        .variable()
        .unwrap();
    for causal in [false, true] {
        let old = q.attention(&k, &v, causal).unwrap();
        let grouped = q.grouped_attention(&k, &v, causal).unwrap();
        assert_eq!(old.read().unwrap(), grouped.read().unwrap());
        let og = old.sum(None, false).unwrap().backward().unwrap();
        let gg = grouped.sum(None, false).unwrap().backward().unwrap();
        for t in [&q, &k, &v] {
            assert_eq!(og[&t.id()].read().unwrap(), gg[&t.id()].read().unwrap());
        }
    }
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires explicit NEURA_TEST_WGPU_ORDINAL; no automatic adapter or hardware execution"]
fn grouped_attention_gpu_matches_independent_cpu_without_kv_expansion() {
    let ordinal = std::env::var("NEURA_TEST_WGPU_ORDINAL")
        .expect("Set explicit adapter ordinal")
        .parse()
        .unwrap();
    let gpu = Arc::new(
        neura_runtime::portable::wgpu::WgpuBackend::new(ordinal, 64 * 1024 * 1024).unwrap(),
    );
    let context = Context::new(gpu.clone());
    let q = values(B * HQ * Q * D, 0.3);
    let k = values(B * HK * K * D, 1.9);
    let v = values(B * HK * K * DV, 4.1);
    for causal in [false, true] {
        let cpu = Context::new(Arc::new(ReferenceBackend::default()));
        let expected = evaluate(&cpu, &q, &k, &v, causal);
        let actual = evaluate(&context, &q, &k, &v, causal);
        close(
            &actual.0,
            &expected.0.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
            3e-4,
        );
        for (actual, expected) in actual.1.iter().zip(&expected.1) {
            close(
                actual,
                &expected.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
                5e-4,
            );
        }
    }
}

#[test]
fn grouped_candle_expansion_is_budgeted_before_allocation_while_native_fits() {
    use neura_core::{Source, parse};
    use neura_runtime::{
        DeviceRequest, ExecutionOptions, ExecutionSession, ResidentInput, TensorData,
    };
    let source = Source::new(
        "grouped-budget.nr",
        "fn run(p: Tensor[f32,1,2,16,2]) -> Tensor[f32,1,8,4,2]:\n    return grouped_attention(zeros(1,8,4,2),p,p)\n",
    );
    let program = parse(&source).unwrap();
    let input = TensorData {
        shape: vec![1, 2, 16, 2],
        values: vec![1.0; 64],
    };
    let options = ExecutionOptions {
        max_tensor_elements: 100,
        ..Default::default()
    };
    let candle = ExecutionSession::new(DeviceRequest::Cpu).unwrap();
    let prepared = candle.prepare(&source, &program).unwrap();
    let error = candle
        .call_prepared(
            &prepared,
            "run",
            &[ResidentInput::F32Tensor(&input)],
            options,
            None,
        )
        .unwrap_err();
    assert_eq!(error.code, "NR-RUNTIME-003");
    let native = ExecutionSession::new(DeviceRequest::PortableCpu).unwrap();
    let prepared = native.prepare(&source, &program).unwrap();
    let out = native
        .call_prepared(
            &prepared,
            "run",
            &[ResidentInput::F32Tensor(&input)],
            options,
            None,
        )
        .unwrap();
    assert_eq!(
        native.export_f32(&out, options).unwrap().values,
        vec![1.0; 64]
    );
}
