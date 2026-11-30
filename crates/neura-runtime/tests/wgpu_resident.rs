#![cfg(feature = "wgpu")]
// This file is compiled by ordinary feature checks. Every test is ignored:
// hardware is touched only after --ignored AND an explicit adapter environment
// variable. There is no default ordinal, software fallback, or NVIDIA restriction.
use neura_runtime::portable::{
    graph::{Context, Tensor},
    kernel::{Backend, DType, HostData, Kernel, ReduceOp, TensorSpec, UnaryOp},
    reference::ReferenceBackend,
    wgpu::WgpuBackend,
};
use std::{io::Cursor, sync::Arc};

fn hardware(limit: u64) -> Arc<WgpuBackend> {
    let ordinal = std::env::var("NEURA_TEST_WGPU_ORDINAL")
        .expect("Set NEURA_TEST_WGPU_ORDINAL explicitly before --ignored")
        .parse::<usize>()
        .expect("NEURA_TEST_WGPU_ORDINAL must be a nonnegative integer");
    let backend =
        Arc::new(WgpuBackend::new(ordinal, limit).expect("Selected resident GPU unavailable"));
    eprintln!(
        "resident adapter: {:?}; binding bytes: {}",
        backend.adapter(),
        backend.max_tensor_bytes()
    );
    backend
}
fn floats(tensor: &Tensor) -> Vec<f32> {
    match tensor.read().unwrap() {
        HostData::F32(v) => v,
        _ => panic!("expected f32"),
    }
}
fn near(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= tolerance * (1.0 + b.abs()),
            "element {i}: GPU={a}, reference={b}, tolerance={tolerance}"
        );
    }
}
fn tiny_lm(context: &Context, weights: &[f32]) -> (Tensor, Tensor) {
    let table = context
        .from_f32(vec![5, 4], weights.to_vec())
        .unwrap()
        .variable()
        .unwrap();
    let ids = context.from_i64(vec![1, 3], vec![1, 2, 1]).unwrap();
    let labels = context.from_i64(vec![3], vec![2, -100, 1]).unwrap();
    let x = table
        .embedding(&ids)
        .unwrap()
        .rms_norm(1e-5)
        .unwrap()
        .reshape(vec![1, 1, 3, 4])
        .unwrap();
    let q = x.rope(7, 10_000.0).unwrap();
    let attention = q.attention(&q, &x, true).unwrap();
    let flat = attention.reshape(vec![3, 4]).unwrap().silu().unwrap();
    let logits = flat.matmul(&table.transpose(0, 1).unwrap()).unwrap();
    let loss = logits.cross_entropy(&labels, -100).unwrap();
    (table, loss)
}

#[test]
#[ignore = "requires explicit NEURA_TEST_WGPU_ORDINAL and --ignored; never run on ordinary CI"]
fn resident_lm_forward_backward_matches_independent_cpu_and_finite_difference() {
    let gpu = hardware(64 * 1024 * 1024);
    let gc = Context::new(gpu.clone());
    let cc = Context::new(Arc::new(ReferenceBackend::default()));
    let weights: Vec<_> = (0..20)
        .map(|i| ((i as f32 + 0.7) * 0.31).sin() * 0.3)
        .collect();
    let before = gpu.stats();
    let (gp, gl) = tiny_lm(&gc, &weights);
    let gg = gl.backward().unwrap();
    // Only four exact index validation statuses: embedding/CE forward/backward.
    // No activation, parameter, or gradient download happened.
    assert_eq!(
        gpu.stats().host_download_bytes - before.host_download_bytes,
        16
    );
    let (cp, cl) = tiny_lm(&cc, &weights);
    let cg = cl.backward().unwrap();
    near(&floats(&gl), &floats(&cl), 5e-4);
    let actual = floats(gg.get(&gp.id()).unwrap());
    near(&actual, &floats(cg.get(&cp.id()).unwrap()), 2e-3);
    for i in 0..weights.len() {
        let mut plus = weights.clone();
        plus[i] += 1e-3;
        let mut minus = weights.clone();
        minus[i] -= 1e-3;
        let positive = floats(&tiny_lm(&cc, &plus).1)[0];
        let negative = floats(&tiny_lm(&cc, &minus).1)[0];
        near(&[actual[i]], &[(positive - negative) / 0.002], 8e-3);
    }
}

#[test]
#[ignore = "requires explicit NEURA_TEST_WGPU_ORDINAL and --ignored; never run on ordinary CI"]
fn resident_exact_i64_streaming_views_and_invalid_token_bounds() {
    let gpu = hardware(32 * 1024 * 1024);
    let gc = Context::new(gpu.clone());
    let cc = Context::new(Arc::new(ReferenceBackend::default()));
    let values = vec![i64::MIN, -100, 16_777_217, i64::MAX];
    let mut bytes = Cursor::new(
        values
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let raw = gpu
        .upload_reader(
            &TensorSpec {
                shape: vec![2, 2],
                dtype: DType::I64,
            },
            &mut bytes,
        )
        .unwrap();
    assert_eq!(
        gpu.read_range(&raw, 1, 2).unwrap(),
        HostData::I64(vec![-100, 16_777_217])
    );
    let gt = gc.from_raw(raw).unwrap();
    let ct = cc.from_i64(vec![2, 2], values).unwrap();
    let views = |x: &Tensor| {
        let b = x
            .broadcast_to(vec![2, 2, 2])
            .unwrap()
            .transpose(0, 2)
            .unwrap();
        Tensor::cat(&[b.clone(), b], 1)
            .unwrap()
            .narrow(1, 1, 2)
            .unwrap()
    };
    assert_eq!(views(&gt).read().unwrap(), views(&ct).read().unwrap());
    assert_eq!(
        gt.count_valid(i64::MIN).unwrap().read().unwrap(),
        HostData::I64(vec![3])
    );
    let labels = gc.from_i64(vec![3], vec![-100, -3, 1]).unwrap();
    let logits = gc.fill(vec![3, 2], 0.5).unwrap();
    assert!(
        logits
            .cross_entropy(&labels, -100)
            .unwrap_err()
            .contains("Token ID")
    );
    let table = gc.fill(vec![2, 3], 1.0).unwrap();
    assert!(table.embedding(&labels).is_err());
    // Narrowed valid subsets must not inherit an overbroad min/max rejection.
    let valid = labels.narrow(0, 2, 1).unwrap();
    near(&floats(&table.embedding(&valid).unwrap()), &[1.0; 3], 0.0);
    let huge = gc.from_i64(vec![1], vec![i64::MAX]).unwrap();
    assert!(table.embedding(&huge).is_err());
    // Explicit integer validation errors do not corrupt previous allocations.
    near(&floats(&table), &[1.0; 6], 0.0);
}

#[test]
#[ignore = "requires explicit NEURA_TEST_WGPU_ORDINAL and --ignored; never run on ordinary CI"]
fn resident_norm_softmax_attention_extremes_and_shape_gradients() {
    let gpu = hardware(64 * 1024 * 1024);
    let gc = Context::new(gpu.clone());
    let cc = Context::new(Arc::new(ReferenceBackend::default()));
    for logits in [vec![f32::MIN; 3], vec![1e20; 3]] {
        let run = |context: &Context| {
            let x = context
                .from_f32(vec![1, 3], logits.clone())
                .unwrap()
                .variable()
                .unwrap();
            let labels = context.from_i64(vec![1], vec![0]).unwrap();
            let ls = x.log_softmax(1).unwrap();
            let ce = x.cross_entropy(&labels, -100).unwrap();
            let gradients = ce.backward().unwrap();
            (
                floats(&ls),
                floats(&ce),
                floats(gradients.get(&x.id()).unwrap()),
            )
        };
        let g = run(&gc);
        let c = run(&cc);
        near(&g.0, &c.0, 2e-5);
        near(&g.1, &c.1, 2e-5);
        near(&g.2, &c.2, 2e-5);
    }
    for width in [7, 65] {
        let run = |context: &Context| {
            let x = context
                .from_f32(vec![1, width], vec![1e30; width])
                .unwrap()
                .variable()
                .unwrap();
            let normalized = x.layer_norm(1e-4).unwrap();
            let weights = context
                .from_f32(
                    vec![1, width],
                    (0..width).map(|i| i as f32 / width as f32).collect(),
                )
                .unwrap();
            let loss = normalized.mul(&weights).unwrap().sum(None, false).unwrap();
            let gradients = loss.backward().unwrap();
            (floats(&normalized), floats(gradients.get(&x.id()).unwrap()))
        };
        let g = run(&gc);
        let c = run(&cc);
        near(&g.0, &vec![0.0; width], 0.0);
        near(&g.1, &c.1, 2e-3);
    }
    // Online attention must not overflow its unnormalized V accumulator when
    // the actual weighted mean is representable.
    let q = gc.fill(vec![1, 1, 3, 4], 0.0).unwrap();
    let k = gc.fill(vec![1, 1, 5, 4], 0.0).unwrap();
    let v = gc.fill(vec![1, 1, 5, 2], 1e38).unwrap();
    near(
        &floats(&q.attention(&k, &v, false).unwrap()),
        &[1e38; 6],
        3e-5,
    );
    let run = |context: &Context| {
        let x = context
            .from_f32(vec![2, 4], vec![0.3, 0.7, 1.1, 1.8, 0.4, 0.9, 1.3, 2.1])
            .unwrap()
            .variable()
            .unwrap();
        let left = x.narrow(1, 0, 2).unwrap();
        let right = x.narrow(1, 2, 2).unwrap();
        let joined = Tensor::cat(&[right, left], 1)
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        let y = joined
            .layer_norm(1e-4)
            .unwrap()
            .unary(UnaryOp::Tanh)
            .unwrap();
        let extra = x
            .sqrt()
            .unwrap()
            .log()
            .unwrap()
            .exp()
            .unwrap()
            .mean(Some(0), true)
            .unwrap()
            .broadcast_to(vec![2, 4])
            .unwrap()
            .relu()
            .unwrap();
        let loss = y
            .mul(&y)
            .unwrap()
            .sum(None, false)
            .unwrap()
            .add(&extra.sum(None, false).unwrap())
            .unwrap();
        let gradients = loss.backward().unwrap();
        (floats(&loss), floats(gradients.get(&x.id()).unwrap()))
    };
    let g = run(&gc);
    let c = run(&cc);
    near(&g.0, &c.0, 1e-4);
    near(&g.1, &c.1, 2e-3);
}

#[test]
#[ignore = "requires explicit NEURA_TEST_WGPU_ORDINAL and --ignored; never run on ordinary CI"]
fn resident_lifetime_budget_reductions_and_attention_scratch_stay_bounded() {
    let gpu = hardware(32 * 1024);
    let context = Context::new(gpu.clone());
    let baseline = gpu.stats().live_bytes;
    {
        let x = context.fill(vec![1024], 0.5).unwrap();
        let alias = x.reshape(vec![32, 32]).unwrap();
        assert_eq!(gpu.stats().live_bytes, baseline + 4096);
        let before = gpu.stats().host_download_bytes;
        let y = alias.silu().unwrap();
        assert_eq!(gpu.stats().host_download_bytes, before);
        assert_eq!(gpu.stats().live_bytes, baseline + 8192);
        let too_big = TensorSpec {
            shape: vec![16_384],
            dtype: DType::F32,
        };
        assert!(
            gpu.execute(&Kernel::Fill { value: 1.0 }, &[], &too_big)
                .is_err()
        );
        assert!(gpu.stats().peak_bytes <= 32 * 1024);
        drop(y);
        drop(alias);
        assert_eq!(gpu.stats().live_bytes, baseline + 4096);
    }
    gpu.synchronize().unwrap();
    assert_eq!(gpu.stats().live_bytes, baseline);
    // The same 256-token attention whose full score matrix needs 256 KiB fits
    // this 32 KiB buffer budget, including backward auxiliary storage.
    {
        let q = context
            .fill(vec![1, 1, 256, 2], 0.1)
            .unwrap()
            .variable()
            .unwrap();
        let k = context
            .fill(vec![1, 1, 256, 2], 0.2)
            .unwrap()
            .variable()
            .unwrap();
        let v = context
            .fill(vec![1, 1, 256, 2], 0.3)
            .unwrap()
            .variable()
            .unwrap();
        let before = gpu.stats().host_download_bytes;
        let out = q.attention(&k, &v, true).unwrap();
        let loss = out.sum(None, false).unwrap();
        let grads = loss.backward().unwrap();
        assert_eq!(gpu.stats().host_download_bytes, before);
        assert_eq!(grads.len(), 3);
        assert!(gpu.stats().peak_bytes <= 32 * 1024);
        near(&floats(&loss), &[153.6], 3e-4);
    }
    assert_eq!(gpu.stats().live_bytes, baseline);
    // Multiple reduction blocks exercise the hierarchy and NaN propagation.
    let larger = hardware(128 * 1024);
    let lc = Context::new(larger);
    let x = lc.fill(vec![10_001], 0.25).unwrap();
    near(&floats(&x.sum(None, false).unwrap()), &[2500.25], 1e-5);
    near(&floats(&x.mean(None, false).unwrap()), &[0.25], 1e-5);
    near(&floats(&x.all_finite().unwrap()), &[1.0], 0.0);
    let mut values = vec![0.25; 10_001];
    values[5000] = f32::NAN;
    let nan = lc.from_f32(vec![10_001], values).unwrap();
    near(&floats(&nan.all_finite().unwrap()), &[0.0], 0.0);
    assert!(floats(&nan.reduce(ReduceOp::MaxAbs, None, false).unwrap())[0].is_nan());
}
