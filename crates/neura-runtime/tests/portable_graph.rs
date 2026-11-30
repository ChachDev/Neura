use neura_runtime::portable::{
    graph::{Context, Limits, Tensor},
    kernel::{Backend, DType, HostData, TensorSpec},
    reference::ReferenceBackend,
};
use std::{io::Cursor, sync::Arc};
fn context() -> Context {
    Context::new(Arc::new(ReferenceBackend::default()))
}
fn values(t: &Tensor) -> Vec<f32> {
    match t.read().unwrap() {
        HostData::F32(v) => v,
        _ => panic!("expected f32"),
    }
}
fn scalar(t: &Tensor) -> f32 {
    values(t)[0]
}
fn near(actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &e) in actual.iter().zip(expected) {
        assert!(
            a.is_finite() && e.is_finite() && (a - e).abs() <= tol * (1.0 + e.abs()),
            "{a} != {e}"
        );
    }
}
fn finite_difference(
    shape: &[usize],
    input: &[f32],
    loss: impl Fn(&Context, &Tensor) -> Tensor,
) -> Vec<f32> {
    (0..input.len())
        .map(|i| {
            let c = context();
            let mut plus = input.to_vec();
            let mut minus = input.to_vec();
            plus[i] += 0.001;
            minus[i] -= 0.001;
            let hi = scalar(&loss(&c, &c.from_f32(shape.to_vec(), plus).unwrap()));
            let lo = scalar(&loss(&c, &c.from_f32(shape.to_vec(), minus).unwrap()));
            (hi - lo) / 0.002
        })
        .collect()
}
#[test]
fn diamond_graph_broadcast_reductions_and_matmul_gradients() {
    let c = context();
    let x = c
        .from_f32(vec![2, 3], vec![0.2, -0.3, 0.7, 0.5, 0.1, -0.4])
        .unwrap()
        .variable()
        .unwrap();
    let w = c
        .from_f32(vec![3, 2], vec![0.1, -0.6, 0.7, 0.2, -0.3, 0.8])
        .unwrap();
    let y = x.matmul(&w).unwrap();
    let loss = y
        .mul(&y)
        .unwrap()
        .sum(None, false)
        .unwrap()
        .add(&x.sum(None, false).unwrap())
        .unwrap();
    let grads = loss.backward().unwrap();
    let fd = finite_difference(x.shape(), &values(&x), |c, x| {
        let w = c
            .from_f32(vec![3, 2], vec![0.1, -0.6, 0.7, 0.2, -0.3, 0.8])
            .unwrap();
        let y = x.matmul(&w).unwrap();
        y.mul(&y)
            .unwrap()
            .sum(None, false)
            .unwrap()
            .add(&x.sum(None, false).unwrap())
            .unwrap()
    });
    near(&values(&grads[&x.id()]), &fd, 0.002);
    let repeated = x
        .mul(&x)
        .unwrap()
        .add(&x)
        .unwrap()
        .sum(None, false)
        .unwrap()
        .backward()
        .unwrap();
    near(
        &values(&repeated[&x.id()]),
        &values(&x)
            .into_iter()
            .map(|v| 2.0 * v + 1.0)
            .collect::<Vec<_>>(),
        1e-6,
    );
}
#[test]
fn batched_matmul_rhs_broadcast_gradient_sums_batches() {
    let c = context();
    let x = c.from_f32(vec![2, 1, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let w = c
        .from_f32(vec![2, 2], vec![0.5, 0.2, -0.1, 0.3])
        .unwrap()
        .variable()
        .unwrap();
    let result = x.matmul(&w).unwrap();
    assert_eq!(result.shape(), &[2, 1, 2]);
    let gradient = result.sum(None, false).unwrap().backward().unwrap();
    near(&values(&gradient[&w.id()]), &[4.0, 4.0, 6.0, 6.0], 1e-6);
}
#[test]
fn transpose_narrow_concat_and_reshape_route_gradients() {
    let c = context();
    let x = c
        .from_f32(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .variable()
        .unwrap();
    let a = x.transpose(0, 1).unwrap().narrow(0, 1, 2).unwrap();
    let joined = Tensor::cat(&[a.clone(), a], 1)
        .unwrap()
        .reshape(vec![8])
        .unwrap();
    let grads = joined.sum(None, false).unwrap().backward().unwrap();
    near(
        &values(&grads[&x.id()]),
        &[0.0, 2.0, 2.0, 0.0, 2.0, 2.0],
        0.0,
    );
}
#[test]
fn repeated_embedding_ids_accumulate_and_integer_labels_are_exact() {
    let c = context();
    let table = c.fill(vec![4, 2], 0.5).unwrap().variable().unwrap();
    let ids = c.from_i64(vec![4], vec![2, 0, 2, 3]).unwrap();
    let g = table
        .embedding(&ids)
        .unwrap()
        .sum(None, false)
        .unwrap()
        .backward()
        .unwrap();
    near(
        &values(&g[&table.id()]),
        &[1.0, 1.0, 0.0, 0.0, 2.0, 2.0, 1.0, 1.0],
        0.0,
    );
    let bad = c.from_i64(vec![1], vec![16_777_217]).unwrap();
    assert!(table.embedding(&bad).is_err());
    let labels = c.from_i64(vec![3], vec![-100, -3, 1]).unwrap();
    let logits = c.fill(vec![3, 4], 0.0).unwrap();
    assert!(logits.cross_entropy(&labels, -100).is_err());
    assert_eq!(
        labels.count_valid(-100).unwrap().read().unwrap(),
        HostData::I64(vec![2])
    );
}
#[test]
fn normalized_activation_derivatives_match_finite_differences() {
    let input = vec![0.4, -0.3, 0.8, 0.7, 0.1, -0.5];
    for rms in [false, true] {
        let c = context();
        let x = c
            .from_f32(vec![2, 3], input.clone())
            .unwrap()
            .variable()
            .unwrap();
        let make = |c: &Context, x: &Tensor| {
            let normalized = if rms {
                x.rms_norm(1e-4).unwrap()
            } else {
                x.layer_norm(1e-4).unwrap()
            };
            normalized
                .silu()
                .unwrap()
                .mul(
                    &c.from_f32(vec![2, 3], vec![1.0, -0.2, 0.3, 0.7, 0.5, -0.1])
                        .unwrap(),
                )
                .unwrap()
                .sum(None, false)
                .unwrap()
        };
        let loss = make(&c, &x);
        let grads = loss.backward().unwrap();
        let expected = finite_difference(&[2, 3], &input, make);
        near(&values(&grads[&x.id()]), &expected, 0.004);
    }
}
#[test]
fn normalizations_remain_finite_at_large_finite_magnitudes() {
    let c = context();
    let x = c
        .from_f32(vec![1, 4], vec![1e30, -1e30, 1e30, -1e30])
        .unwrap()
        .variable()
        .unwrap();
    for output in [x.rms_norm(1e-5).unwrap(), x.layer_norm(1e-5).unwrap()] {
        near(&values(&output), &[1.0, -1.0, 1.0, -1.0], 1e-5);
        let loss = output
            .mul(&c.from_f32(vec![1, 4], vec![1.0, 0.0, 0.5, 0.2]).unwrap())
            .unwrap()
            .sum(None, false)
            .unwrap();
        assert!(
            values(&loss.backward().unwrap()[&x.id()])
                .iter()
                .all(|v| v.is_finite())
        );
    }
}
#[test]
fn attention_all_three_gradients_match_finite_differences_without_score_matrix() {
    let q = vec![0.1, -0.4, 0.8, 0.2];
    let k = vec![0.2, 0.6, -0.3, 0.7];
    let v = vec![0.5, -0.2, 0.9, 0.1];
    for causal in [false, true] {
        for input in 0..3 {
            let c = context();
            let tensors =
                [q.clone(), k.clone(), v.clone()].map(|a| c.from_f32(vec![1, 1, 2, 2], a).unwrap());
            let mut vars = tensors.to_vec();
            vars[input] = vars[input].variable().unwrap();
            let loss = vars[0]
                .attention(&vars[1], &vars[2], causal)
                .unwrap()
                .mul(
                    &c.from_f32(vec![1, 1, 2, 2], vec![1.0, -0.3, 0.5, 0.7])
                        .unwrap(),
                )
                .unwrap()
                .sum(None, false)
                .unwrap();
            let grads = loss.backward().unwrap();
            let fd = finite_difference(
                &[1, 1, 2, 2],
                &[q.clone(), k.clone(), v.clone()][input],
                |c, x| {
                    let mut args = [q.clone(), k.clone(), v.clone()]
                        .map(|a| c.from_f32(vec![1, 1, 2, 2], a).unwrap())
                        .to_vec();
                    args[input] = x.clone();
                    args[0]
                        .attention(&args[1], &args[2], causal)
                        .unwrap()
                        .mul(
                            &c.from_f32(vec![1, 1, 2, 2], vec![1.0, -0.3, 0.5, 0.7])
                                .unwrap(),
                        )
                        .unwrap()
                        .sum(None, false)
                        .unwrap()
                },
            );
            near(&values(&grads[&vars[input].id()]), &fd, 0.004);
        }
    }
}
#[test]
fn attention_forward_matches_independent_dense_f64_oracle() {
    let c = context();
    let q = [0.1f64, -0.4, 0.8, 0.2];
    let k = [0.2f64, 0.6, -0.3, 0.7];
    let v = [0.5f64, -0.2, 0.9, 0.1];
    let tensor = |v: &[f64]| {
        c.from_f32(vec![1, 1, 2, 2], v.iter().map(|&x| x as f32).collect())
            .unwrap()
    };
    let got = tensor(&q)
        .attention(&tensor(&k), &tensor(&v), false)
        .unwrap();
    let mut expected = vec![];
    for row in 0..2 {
        let scores = (0..2)
            .map(|j| (q[row * 2] * k[j * 2] + q[row * 2 + 1] * k[j * 2 + 1]) / 2f64.sqrt())
            .collect::<Vec<_>>();
        let denom = scores.iter().map(|x| x.exp()).sum::<f64>();
        for d in 0..2 {
            expected.push(
                (0..2)
                    .map(|j| scores[j].exp() / denom * v[j * 2 + d])
                    .sum::<f64>() as f32,
            );
        }
    }
    near(&values(&got), &expected, 2e-6);
}
#[test]
fn rope_gradient_and_cross_entropy_ignore_contracts() {
    let c = context();
    let x = c
        .from_f32(vec![1, 1, 2, 2], vec![0.1, 0.3, -0.2, 0.4])
        .unwrap()
        .variable()
        .unwrap();
    let g = x
        .rope(2, 10000.0)
        .unwrap()
        .sum(None, false)
        .unwrap()
        .backward()
        .unwrap();
    let expected = [2f64, 3f64]
        .into_iter()
        .flat_map(|a| [(a.cos() + a.sin()) as f32, (a.cos() - a.sin()) as f32])
        .collect::<Vec<_>>();
    near(&values(&g[&x.id()]), &expected, 2e-6);
    let logits = c.fill(vec![3, 2], 0.0).unwrap().variable().unwrap();
    let labels = c.from_i64(vec![3], vec![0, -1, 1]).unwrap();
    let loss = logits.cross_entropy(&labels, -1).unwrap();
    near(&[scalar(&loss)], &[2f32.ln()], 1e-6);
    near(
        &values(&loss.backward().unwrap()[&logits.id()]),
        &[-0.25, 0.25, 0.0, 0.0, 0.25, -0.25],
        1e-6,
    );
}
#[test]
fn no_implicit_readback_and_live_storage_is_released_with_tape() {
    let backend = Arc::new(ReferenceBackend::new(4096));
    let c = Context::new(backend.clone());
    {
        let x = c
            .from_f32(vec![2], vec![0.2, 0.4])
            .unwrap()
            .variable()
            .unwrap();
        let loss = x.mul(&x).unwrap().sum(None, false).unwrap();
        let grads = loss.backward().unwrap();
        assert_eq!(backend.stats().host_download_bytes, 0);
        assert!(backend.stats().live_bytes > 0);
        let next = c.with_limits(Limits {
            max_total_elements: 8,
            ..Limits::default()
        });
        let migrated = grads[&x.id()].rebind(&next).unwrap();
        assert!(!migrated.requires_grad());
        assert_eq!(next.usage(), (2, 0));
    }
    assert_eq!(backend.stats().live_bytes, 0);
    assert!(backend.stats().peak_bytes <= 4096);
    let tiny = c.with_limits(Limits {
        max_tensor_elements: 2,
        ..Limits::default()
    });
    assert!(tiny.fill(vec![3], 0.0).is_err());
}
#[test]
fn streaming_readers_preserve_i64_and_refuse_truncation_without_leaks() {
    let backend = Arc::new(ReferenceBackend::new(1024));
    let c = Context::new(backend.clone());
    let spec = TensorSpec {
        shape: vec![3],
        dtype: DType::I64,
    };
    let ids = [i64::MIN, 9_007_199_254_740_999, i64::MAX];
    let bytes = ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
    let tensor = c
        .from_reader(spec.clone(), &mut Cursor::new(bytes))
        .unwrap();
    assert_eq!(
        tensor.read_range(1, 1).unwrap(),
        HostData::I64(vec![ids[1]])
    );
    let before = backend.stats().live_bytes;
    assert!(c.from_reader(spec, &mut Cursor::new(vec![0u8; 3])).is_err());
    assert_eq!(backend.stats().live_bytes, before);
}
#[test]
fn one_training_step_reduces_loss_and_shapes_fail_before_allocation() {
    let c = context();
    let x = c.from_f32(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]).unwrap();
    let weights = c.fill(vec![2, 2], 0.0).unwrap().variable().unwrap();
    let y = c.from_i64(vec![2], vec![0, 1]).unwrap();
    let loss = x.matmul(&weights).unwrap().cross_entropy(&y, -1).unwrap();
    let g = loss.backward().unwrap();
    let next = weights
        .detach()
        .sub(&g[&weights.id()].scale(0.5).unwrap())
        .unwrap();
    let new_loss = x.matmul(&next).unwrap().cross_entropy(&y, -1).unwrap();
    assert!(scalar(&new_loss) < scalar(&loss));
    let count = c.stats().allocations;
    assert!(x.reshape(vec![8]).is_err());
    assert!(x.narrow(0, 1, 2).is_err());
    assert!(x.transpose(0, 3).is_err());
    assert_eq!(c.stats().allocations, count);
    assert!(c.fill(vec![0, usize::MAX, usize::MAX], 0.0).is_err());
}

#[test]
fn constant_large_layer_norm_and_equal_large_logits_remain_well_scaled() {
    let c = context();
    let x = c
        .from_f32(vec![1, 4], vec![1e30; 4])
        .unwrap()
        .variable()
        .unwrap();
    let y = x.layer_norm(1e-4).unwrap();
    near(&values(&y), &[0.0; 4], 0.0);
    let loss = y
        .mul(&c.from_f32(vec![1, 4], vec![1.0, 0.0, 0.0, 0.0]).unwrap())
        .unwrap()
        .sum(None, false)
        .unwrap();
    near(
        &values(&loss.backward().unwrap()[&x.id()]),
        &[75.0, -25.0, -25.0, -25.0],
        1e-4,
    );
    let logits = c
        .from_f32(vec![1, 4], vec![1e20; 4])
        .unwrap()
        .variable()
        .unwrap();
    let labels = c.from_i64(vec![1], vec![2]).unwrap();
    let loss = logits.cross_entropy(&labels, -1).unwrap();
    near(&values(&loss), &[4.0f32.ln()], 1e-6);
    near(
        &values(&loss.backward().unwrap()[&logits.id()]),
        &[0.25, 0.25, -0.75, 0.25],
        1e-6,
    );
    near(
        &values(&logits.log_softmax(1).unwrap()),
        &[-4.0f32.ln(); 4],
        1e-6,
    );
    let q = c.from_f32(vec![1, 1, 2, 1], vec![1e10; 2]).unwrap();
    let k = c.from_f32(vec![1, 1, 2, 1], vec![1e10; 2]).unwrap();
    let v = c
        .from_f32(vec![1, 1, 2, 1], vec![2.0, 4.0])
        .unwrap()
        .variable()
        .unwrap();
    let out = q.attention(&k, &v, false).unwrap();
    near(&values(&out), &[3.0, 3.0], 1e-6);
    near(
        &values(&out.sum(None, false).unwrap().backward().unwrap()[&v.id()]),
        &[1.0, 1.0],
        1e-6,
    );
}

#[test]
fn frozen_matmul_weights_do_not_allocate_or_compute_unused_weight_gradients() {
    use neura_runtime::portable::graph::Limits;
    let c = context().with_limits(Limits {
        max_matmul_work: 23,
        ..Limits::default()
    });
    let x = c
        .from_f32(vec![1, 2], vec![2.0, 3.0])
        .unwrap()
        .variable()
        .unwrap();
    let frozen = c.from_f32(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let loss = x.matmul(&frozen).unwrap().sum(None, false).unwrap();
    let grads = loss.backward().unwrap();
    assert_eq!(grads.len(), 1);
    near(&values(&grads[&x.id()]), &[3.0, 7.0], 0.0);
    // Budget admits one input gradient, but not the unused weight gradient.
    assert!(c.usage().1 <= 23);
}
#[test]
fn constant_large_layer_norm_is_centered_for_non_power_of_two_widths() {
    let c = context();
    for width in [7, 65] {
        let x = c.from_f32(vec![1, width], vec![1e30; width]).unwrap();
        near(
            &values(&x.layer_norm(1e-4).unwrap()),
            &vec![0.0; width],
            0.0,
        );
    }
}

#[test]
fn cross_entropy_mean_does_not_overflow_a_representable_average() {
    let c = context();
    let x = c
        .from_f32(vec![4, 2], vec![1e38, 0.0, 1e38, 0.0, 1e38, 0.0, 1e38, 0.0])
        .unwrap();
    let ids = c.from_i64(vec![4], vec![1, 1, 1, 1]).unwrap();
    near(&values(&x.cross_entropy(&ids, -1).unwrap()), &[1e38], 1e-6);
}

#[test]
fn per_call_memory_handles_bound_readback_and_can_raise_the_next_profile() {
    let backend = Arc::new(ReferenceBackend::new(64));
    let c = Context::new(backend.clone()).with_limits(Limits {
        max_live_bytes: 16,
        ..Limits::default()
    });
    let x = c.from_f32(vec![3], vec![1.0, 2.0, 3.0]).unwrap();
    assert!(
        x.read().is_err(),
        "readback workspace must fit the call cap"
    );
    assert_eq!(backend.stats().host_download_bytes, 0);
    assert!(c.fill(vec![2], 0.0).is_err());
    let larger = c.with_limits(Limits {
        max_live_bytes: 64,
        ..Limits::default()
    });
    let shared = x.rebind(&larger).unwrap();
    assert_eq!(shared.read().unwrap(), HostData::F32(vec![1.0, 2.0, 3.0]));
    let extra = larger.fill(vec![8], 0.0).unwrap();
    assert_eq!(backend.stats().live_bytes, 44);
    assert!(c.scalar(0.0).is_err());
    drop(extra);
    drop(shared);
    drop(x);
    assert_eq!(backend.stats().live_bytes, 0);
}
#[test]
fn concurrent_scoped_cpu_allocations_cannot_race_past_the_shared_limit() {
    use std::sync::Barrier;
    let backend = Arc::new(ReferenceBackend::new(128));
    let gate = Arc::new(Barrier::new(3));
    let mut workers = Vec::new();
    for _ in 0..2 {
        let scope = backend.with_memory_limit(32);
        let gate = gate.clone();
        workers.push(std::thread::spawn(move || {
            let result = scope.upload_host(
                &HostData::F32(vec![0.0; 5]),
                &TensorSpec {
                    shape: vec![5],
                    dtype: DType::F32,
                },
            );
            gate.wait();
            result
        }));
    }
    gate.wait();
    let results = workers
        .into_iter()
        .map(|w| w.join().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 1);
    assert_eq!(backend.stats().live_bytes, 20);
    drop(results);
    assert_eq!(backend.stats().live_bytes, 0);
}
#[test]
fn attention_scratch_is_charged_before_reference_execution() {
    let backend = Arc::new(ReferenceBackend::new(256));
    let c = Context::new(backend.clone()).with_limits(Limits {
        max_live_bytes: 40,
        ..Limits::default()
    });
    let q = c.from_f32(vec![1, 1, 1, 1], vec![1.0]).unwrap();
    let k = c.from_f32(vec![1, 1, 2, 1], vec![1.0, 2.0]).unwrap();
    let v = c.from_f32(vec![1, 1, 2, 1], vec![3.0, 4.0]).unwrap();
    // Inputs20 + output4 + row scratch16 fits exactly.
    let out = q.attention(&k, &v, false).unwrap();
    assert_eq!(backend.stats().peak_bytes, 40);
    drop(out);
    let smaller = c.with_limits(Limits {
        max_live_bytes: 39,
        ..Limits::default()
    });
    let q = q.rebind(&smaller).unwrap();
    let k = k.rebind(&smaller).unwrap();
    let v = v.rebind(&smaller).unwrap();
    assert!(q.attention(&k, &v, false).is_err());
    assert_eq!(backend.stats().live_bytes, 20);
}
