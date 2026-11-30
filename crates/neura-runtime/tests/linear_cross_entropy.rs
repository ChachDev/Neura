//! Host-only fused projection/loss qualification; no adapter discovery.
use neura_runtime::portable::{
    graph::{Context, Limits, Tensor},
    kernel::{
        Backend, DType, HostData, Kernel, TensorSpec, linear_cross_entropy_shape,
        linear_cross_entropy_work,
    },
    reference::ReferenceBackend,
};
use std::sync::Arc;

fn context() -> Context {
    Context::new(Arc::new(ReferenceBackend::default()))
}
fn values(t: &Tensor) -> Vec<f32> {
    match t.read().unwrap() {
        HostData::F32(v) => v,
        _ => panic!("expected f32"),
    }
}
fn close(actual: &[f32], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite()
                && b.is_finite()
                && (f64::from(a) - b).abs() <= tolerance * (1.0 + b.abs()),
            "{i}: {a} != {b}"
        );
    }
}
fn sample(n: usize, phase: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32 + phase) * 0.37).sin() * 0.4)
        .collect()
}
/// Independent dense f64 oracle; does not invoke portable kernels or AD.
fn oracle(h: &[f32], w: &[f32], b: &[f32], labels: &[i64], ignore: i64) -> (f64, [Vec<f64>; 3]) {
    let vocabulary = b.len();
    let width = w.len() / vocabulary;
    let valid = labels.iter().filter(|&&id| id != ignore).count();
    let mut grads = [vec![0.0; h.len()], vec![0.0; w.len()], vec![0.0; b.len()]];
    let mut loss = 0.0;
    for (row, &label) in labels.iter().enumerate() {
        if label == ignore {
            continue;
        }
        let logits = (0..vocabulary)
            .map(|v| {
                f64::from(b[v])
                    + (0..width)
                        .map(|d| f64::from(h[row * width + d]) * f64::from(w[d * vocabulary + v]))
                        .sum::<f64>()
            })
            .collect::<Vec<_>>();
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum = logits.iter().map(|x| (x - max).exp()).sum::<f64>();
        loss += ((max - logits[label as usize]) + sum.ln()) / valid as f64;
        for v in 0..vocabulary {
            let g = ((logits[v] - max).exp() / sum - if label as usize == v { 1.0 } else { 0.0 })
                / valid as f64;
            grads[2][v] += g;
            for d in 0..width {
                grads[0][row * width + d] += g * f64::from(w[d * vocabulary + v]);
                grads[1][d * vocabulary + v] += f64::from(h[row * width + d]) * g;
            }
        }
    }
    (loss, grads)
}

#[test]
fn chunks_and_masked_gradients_match_independent_dense_oracle_without_readback() {
    let h = sample(12, 0.2);
    let w = sample(21, 0.9);
    let b = sample(7, 1.7);
    let labels = [0, -9, 6, 2];
    let (expected, grads) = oracle(&h, &w, &b, &labels, -9);
    for chunk in [1, 3, 7, 65_536] {
        let c = context();
        let h = c
            .from_f32(vec![2, 2, 3], h.clone())
            .unwrap()
            .variable()
            .unwrap();
        let w = c
            .from_f32(vec![3, 7], w.clone())
            .unwrap()
            .variable()
            .unwrap();
        let b = c.from_f32(vec![7], b.clone()).unwrap().variable().unwrap();
        let labels = c.from_i64(vec![2, 2], labels.to_vec()).unwrap();
        let loss = h.linear_cross_entropy(&w, &b, &labels, chunk, -9).unwrap();
        let actual = loss.scale(1.7).unwrap().backward().unwrap();
        assert_eq!(c.stats().host_download_bytes, 0);
        close(&values(&loss), &[expected], 2e-6);
        for (i, tensor) in [&h, &w, &b].iter().enumerate() {
            close(
                &values(&actual[&tensor.id()]),
                &grads[i].iter().map(|v| v * 1.7).collect::<Vec<_>>(),
                3e-6,
            );
        }
    }
}

#[test]
fn all_three_derivatives_match_finite_differences() {
    let data = [sample(6, 0.5), sample(15, 0.9), sample(5, 1.3)];
    let evaluate = |data: &[Vec<f32>; 3]| {
        let c = context();
        let h = c
            .from_f32(vec![2, 3], data[0].clone())
            .unwrap()
            .variable()
            .unwrap();
        let w = c
            .from_f32(vec![3, 5], data[1].clone())
            .unwrap()
            .variable()
            .unwrap();
        let b = c
            .from_f32(vec![5], data[2].clone())
            .unwrap()
            .variable()
            .unwrap();
        let labels = c.from_i64(vec![2], vec![1, 4]).unwrap();
        let loss = h.linear_cross_entropy(&w, &b, &labels, 2, -1).unwrap();
        (loss, [h, w, b])
    };
    let (loss, tensors) = evaluate(&data);
    let gradients = loss.backward().unwrap();
    for input in 0..3 {
        let mut expected = Vec::new();
        for index in 0..data[input].len() {
            let mut plus = data.clone();
            let mut minus = data.clone();
            plus[input][index] += 0.001;
            minus[input][index] -= 0.001;
            expected.push(
                f64::from(values(&evaluate(&plus).0)[0] - values(&evaluate(&minus).0)[0]) / 0.002,
            );
        }
        close(&values(&gradients[&tensors[input].id()]), &expected, 2e-4);
    }
}

#[test]
fn scalar_labels_empty_batches_and_all_ignored_have_defined_gradients() {
    assert_eq!(
        linear_cross_entropy_shape(&[3], &[3, 5], &[5], &[], 9).unwrap(),
        (1, 3, 5)
    );
    for (shape, label_shape, labels) in [
        (vec![3], vec![], vec![i64::MIN]),
        (vec![2, 3], vec![2], vec![i64::MIN; 2]),
        (vec![0, 3], vec![0], vec![]),
    ] {
        let c = context();
        let h = c.fill(shape, 0.2).unwrap().variable().unwrap();
        let w = c.fill(vec![3, 5], 0.3).unwrap().variable().unwrap();
        let b = c.fill(vec![5], 0.4).unwrap().variable().unwrap();
        let labels = c.from_i64(label_shape, labels).unwrap();
        let loss = h
            .linear_cross_entropy(&w, &b, &labels, 2, i64::MIN)
            .unwrap();
        assert_eq!(values(&loss), vec![0.0]);
        let gradients = loss.backward().unwrap();
        for input in [&h, &w, &b] {
            assert!(values(&gradients[&input.id()]).iter().all(|&x| x == 0.0));
        }
    }
    let c = context();
    let h = c.fill(vec![3], 0.0).unwrap();
    let w = c.fill(vec![3, 5], 0.0).unwrap();
    let b = c.fill(vec![5], 0.0).unwrap();
    let labels = c.from_i64(vec![], vec![4]).unwrap();
    close(
        &values(&h.linear_cross_entropy(&w, &b, &labels, 3, -1).unwrap()),
        &[5f64.ln()],
        1e-6,
    );
}

#[test]
fn shape_dtype_chunk_and_exact_i64_label_contracts_are_validated() {
    for (h, w, b, l, chunk) in [
        (vec![], vec![1, 2], vec![2], vec![], 1),
        (vec![2, 3], vec![4, 5], vec![5], vec![2], 1),
        (vec![2, 3], vec![3, 0], vec![0], vec![2], 1),
        (vec![2, 0], vec![0, 5], vec![5], vec![2], 1),
        (vec![2, 3], vec![3, 5], vec![1, 5], vec![2], 1),
        (vec![2, 3], vec![3, 5], vec![5], vec![1, 2], 1),
        (vec![2, 3], vec![3, 5], vec![5], vec![2], 0),
        (vec![2, 3], vec![3, 5], vec![5], vec![2], 65_537),
    ] {
        assert!(linear_cross_entropy_shape(&h, &w, &b, &l, chunk).is_err());
    }
    let c = context();
    let h = c.fill(vec![2, 3], 0.1).unwrap();
    let w = c.fill(vec![3, 5], 0.2).unwrap();
    let b = c.fill(vec![5], 0.3).unwrap();
    let float_labels = c.fill(vec![2], 0.0).unwrap();
    assert!(
        h.linear_cross_entropy(&w, &b, &float_labels, 2, -1)
            .is_err()
    );
    let bad_w = c.from_i64(vec![3, 5], vec![0; 15]).unwrap();
    let labels = c.from_i64(vec![2], vec![0, 1]).unwrap();
    assert!(h.linear_cross_entropy(&bad_w, &b, &labels, 2, -1).is_err());
    for id in [-2, i64::MIN, 5, 4_294_967_296, i64::MAX] {
        let labels = c.from_i64(vec![2], vec![0, id]).unwrap();
        let before = c.stats().live_bytes;
        assert!(
            h.linear_cross_entropy(&w, &b, &labels, 2, -1)
                .unwrap_err()
                .contains("label")
        );
        assert_eq!(c.stats().live_bytes, before);
    }
    let mut raw = vec![
        h.raw().clone(),
        w.raw().clone(),
        b.raw().clone(),
        labels.raw().clone(),
        c.scalar(1.0).unwrap().raw().clone(),
    ];
    let output = TensorSpec {
        shape: vec![2, 3],
        dtype: DType::F32,
    };
    assert!(
        c.backend()
            .execute(
                &Kernel::LinearCrossEntropyBackward {
                    chunk_size: 2,
                    ignore_index: -1,
                    input: 3
                },
                &raw,
                &output
            )
            .is_err()
    );
    raw[4] = c.fill(vec![1], 1.0).unwrap().raw().clone();
    assert!(
        c.backend()
            .execute(
                &Kernel::LinearCrossEntropyBackward {
                    chunk_size: 2,
                    ignore_index: -1,
                    input: 0
                },
                &raw,
                &output
            )
            .is_err()
    );
}

#[test]
fn nonfinite_inputs_projections_and_upstream_are_rejected_even_for_ignored_rows() {
    for input in 0..3 {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let c = context();
            let mut data = [vec![0.1; 6], vec![0.2; 15], vec![0.3; 5]];
            data[input][0] = bad;
            let h = c.from_f32(vec![2, 3], data[0].clone()).unwrap();
            let w = c.from_f32(vec![3, 5], data[1].clone()).unwrap();
            let b = c.from_f32(vec![5], data[2].clone()).unwrap();
            let labels = c.from_i64(vec![2], vec![-1; 2]).unwrap();
            let before = c.stats().live_bytes;
            assert!(
                h.linear_cross_entropy(&w, &b, &labels, 2, -1)
                    .unwrap_err()
                    .contains("finite")
            );
            assert_eq!(c.stats().live_bytes, before);
        }
    }
    let c = context();
    let h = c.fill(vec![1, 2], 1e30).unwrap().variable().unwrap();
    let w = c.fill(vec![2, 3], 1e30).unwrap();
    let b = c.fill(vec![3], 0.0).unwrap();
    let ignored = c.from_i64(vec![1], vec![-1]).unwrap();
    assert!(
        h.linear_cross_entropy(&w, &b, &ignored, 2, -1)
            .unwrap_err()
            .contains("projected")
    );
    let w = c.fill(vec![2, 3], 0.0).unwrap();
    let loss = h.linear_cross_entropy(&w, &b, &ignored, 2, -1).unwrap();
    assert!(
        loss.scale(f32::INFINITY)
            .unwrap()
            .backward()
            .unwrap_err()
            .contains("finite")
    );
    let empty = c.fill(vec![0, 2], 0.0).unwrap();
    let labels = c.from_i64(vec![0], vec![]).unwrap();
    let bad_bias = c.fill(vec![3], f32::NAN).unwrap();
    assert!(
        empty
            .linear_cross_entropy(&w, &bad_bias, &labels, 2, -1)
            .is_err()
    );
}

#[test]
fn large_common_offsets_and_mean_reduction_do_not_lose_normalization_or_overflow() {
    let c = context();
    let h = c.fill(vec![4, 2], 0.0).unwrap();
    let w = c.fill(vec![2, 7], 0.0).unwrap();
    let b = c.fill(vec![7], 1e30).unwrap().variable().unwrap();
    let labels = c.from_i64(vec![4], vec![0, 1, 2, 3]).unwrap();
    let loss = h.linear_cross_entropy(&w, &b, &labels, 3, -1).unwrap();
    close(&values(&loss), &[7f64.ln()], 1e-6);
    close(
        &values(&loss.backward().unwrap()[&b.id()]),
        &(0..7)
            .map(|i| 1.0 / 7.0 - if i < 4 { 0.25 } else { 0.0 })
            .collect::<Vec<_>>(),
        1e-6,
    );
    let w = c.fill(vec![2, 2], 0.0).unwrap();
    let b = c.from_f32(vec![2], vec![0.0, 1e38]).unwrap();
    let labels = c.from_i64(vec![4], vec![0; 4]).unwrap();
    close(
        &values(&h.linear_cross_entropy(&w, &b, &labels, 1, -1).unwrap()),
        &[1e38],
        1e-6,
    );
    // The first row's unnormalized NLL exceeds f32, but its contribution to
    // the two-row mean is representable. The second row predicts correctly.
    let h = c
        .from_f32(vec![2, 1], vec![1.0, -1.0])
        .unwrap()
        .variable()
        .unwrap();
    let w = c
        .from_f32(vec![1, 2], vec![-3e38, 3e38])
        .unwrap()
        .variable()
        .unwrap();
    let b = c.fill(vec![2], 0.0).unwrap().variable().unwrap();
    let labels = c.from_i64(vec![2], vec![0, 0]).unwrap();
    for chunk in [1, 2, 65_536] {
        let loss = h.linear_cross_entropy(&w, &b, &labels, chunk, -1).unwrap();
        close(&values(&loss), &[3e38], 1e-6);
        let gradients = loss.backward().unwrap();
        close(&values(&gradients[&h.id()]), &[3e38, 0.0], 1e-6);
        close(&values(&gradients[&w.id()]), &[-0.5, 0.5], 1e-6);
        close(&values(&gradients[&b.id()]), &[-0.5, 0.5], 1e-6);
    }
    // With only the difficult row valid, the final mean itself cannot fit.
    let labels = c.from_i64(vec![2], vec![0, -1]).unwrap();
    assert!(
        h.linear_cross_entropy(&w, &b, &labels, 1, -1)
            .unwrap_err()
            .contains("finite")
    );
}

#[test]
fn tied_embedding_and_output_weight_accumulate_into_one_leaf() {
    let evaluate = |fused: bool| {
        let c = context();
        let table = c
            .from_f32(vec![5, 3], sample(15, 0.7))
            .unwrap()
            .variable()
            .unwrap();
        let ids = c.from_i64(vec![3], vec![1, 1, 4]).unwrap();
        let labels = c.from_i64(vec![3], vec![2, 4, 0]).unwrap();
        let h = table.embedding(&ids).unwrap();
        let w = table.transpose(0, 1).unwrap();
        let b = c.fill(vec![5], 0.0).unwrap();
        let loss = if fused {
            h.linear_cross_entropy(&w, &b, &labels, 2, -1).unwrap()
        } else {
            h.matmul(&w)
                .unwrap()
                .add(&b)
                .unwrap()
                .cross_entropy(&labels, -1)
                .unwrap()
        };
        let grads = loss.backward().unwrap();
        assert_eq!(grads.len(), 1);
        (values(&loss), values(&grads[&table.id()]))
    };
    let (loss, grad) = evaluate(true);
    let (dense_loss, dense_grad) = evaluate(false);
    close(
        &loss,
        &dense_loss.into_iter().map(f64::from).collect::<Vec<_>>(),
        2e-6,
    );
    close(
        &grad,
        &dense_grad.into_iter().map(f64::from).collect::<Vec<_>>(),
        2e-6,
    );
}

#[test]
fn scratch_and_recompute_are_charged_and_compact_loss_fits_where_dense_logits_do_not() {
    let backend = Arc::new(ReferenceBackend::new(20_000));
    let c = Context::new(backend.clone()).with_limits(Limits {
        max_live_bytes: 20_000,
        max_tensor_elements: 2048,
        ..Limits::default()
    });
    let h = c.fill(vec![64, 4], 0.1).unwrap().variable().unwrap();
    let w = c.fill(vec![4, 256], 0.2).unwrap().variable().unwrap();
    let b = c.fill(vec![256], 0.0).unwrap().variable().unwrap();
    let labels = c.from_i64(vec![64], vec![0; 64]).unwrap();
    let before = c.usage();
    let loss = h.linear_cross_entropy(&w, &b, &labels, 8, -1).unwrap();
    assert_eq!(c.usage().0 - before.0, 64 * (8 + 4) + 1);
    assert_eq!(
        c.usage().1 - before.1,
        linear_cross_entropy_work(64, 4, 256, false).unwrap()
    );
    let work_before = c.usage().1;
    let grads = loss.backward().unwrap();
    assert_eq!(
        c.usage().1 - work_before,
        1 + 3 * linear_cross_entropy_work(64, 4, 256, true).unwrap()
    );
    assert_eq!(grads.len(), 3);
    assert!(backend.stats().peak_bytes < 20_000);
    assert!(h.matmul(&w).is_err());
    assert!(
        h.linear_cross_entropy(&w, &b, &labels, 64, -1)
            .unwrap_err()
            .contains("workspace")
    );

    let live = backend.stats().live_bytes;
    let small = c.with_limits(Limits {
        max_live_bytes: live + 4 + 64 * (8 + 4) * 4 - 1,
        ..Limits::default()
    });
    let scoped_h = h.rebind(&small).unwrap();
    let before = backend.stats().live_bytes;
    assert!(
        scoped_h
            .linear_cross_entropy(&w, &b, &labels, 8, -1)
            .is_err()
    );
    assert_eq!(backend.stats().live_bytes, before);
    let limited = c.with_limits(Limits {
        max_matmul_work: linear_cross_entropy_work(64, 4, 256, false).unwrap() - 1,
        ..Limits::default()
    });
    assert!(
        h.rebind(&limited)
            .unwrap()
            .linear_cross_entropy(&w, &b, &labels, 8, -1)
            .unwrap_err()
            .contains("compute")
    );
}
