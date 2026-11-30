#![cfg(feature = "wgpu")]
// Future device qualification only. Ordinary builds compile these tests but
// never create an Instance/Adapter: --ignored plus an explicit ordinal is needed.
use neura_runtime::portable::{
    kernel::{Backend, BackendStats, DType, HostData, Kernel, RawTensor, TensorSpec},
    reference::ReferenceBackend,
    wgpu::WgpuBackend,
};

fn hardware(limit: u64) -> WgpuBackend {
    let ordinal = std::env::var("NEURA_TEST_WGPU_ORDINAL")
        .expect("Set NEURA_TEST_WGPU_ORDINAL explicitly before --ignored")
        .parse::<usize>()
        .expect("GPU ordinal must be a nonnegative integer");
    let gpu = WgpuBackend::new(ordinal, limit).expect("Selected resident GPU unavailable");
    eprintln!("linear CE qualification adapter: {:?}", gpu.adapter());
    gpu
}
fn upload(backend: &dyn Backend, shape: &[usize], data: &HostData) -> RawTensor {
    backend
        .upload_host(
            data,
            &TensorSpec {
                shape: shape.to_vec(),
                dtype: data.dtype(),
            },
        )
        .unwrap()
}
fn read(backend: &dyn Backend, tensor: &RawTensor) -> Vec<f32> {
    match backend.read(tensor).unwrap() {
        HostData::F32(v) => v,
        _ => panic!("expected f32"),
    }
}
fn near(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= 8e-4 * (1.0 + b.abs()),
            "element{i}: {a} vs {b}"
        );
    }
}
fn evaluate(
    backend: &dyn Backend,
    data: &[HostData; 4],
    shapes: &[Vec<usize>; 4],
    chunk: usize,
    ignore: i64,
    check_transfers: bool,
) -> (Vec<f32>, [Vec<f32>; 3], BackendStats) {
    let inputs: Vec<_> = data
        .iter()
        .zip(shapes)
        .map(|(data, shape)| upload(backend, shape, data))
        .collect();
    let before = backend.stats().host_download_bytes;
    let loss = backend
        .execute(
            &Kernel::LinearCrossEntropy {
                chunk_size: chunk,
                ignore_index: ignore,
            },
            &inputs,
            &TensorSpec {
                shape: vec![],
                dtype: DType::F32,
            },
        )
        .unwrap();
    if check_transfers {
        assert!(
            backend.stats().host_download_bytes - before <= 12,
            "Forward downloaded more than three diagnostic status words"
        );
    }
    let g = upload(backend, &[], &HostData::F32(vec![0.7]));
    let mut backward_inputs = inputs.clone();
    backward_inputs.push(g);
    let gradients: [RawTensor; 3] = std::array::from_fn(|input| {
        let before = backend.stats().host_download_bytes;
        let gradient = backend
            .execute(
                &Kernel::LinearCrossEntropyBackward {
                    chunk_size: chunk,
                    ignore_index: ignore,
                    input,
                },
                &backward_inputs,
                &inputs[input].spec,
            )
            .unwrap();
        if check_transfers {
            assert!(
                backend.stats().host_download_bytes - before <= 16,
                "Backward downloaded more than four diagnostic status words"
            );
        }
        gradient
    });
    let values = read(backend, &loss);
    let gradients = gradients.map(|t| read(backend, &t));
    // Explicit exports are the only payload downloads, and inputs remain immutable.
    for (i, input) in inputs.iter().enumerate() {
        assert_eq!(backend.read(input).unwrap(), data[i]);
    }
    (values, gradients, backend.stats())
}
fn compare(
    gpu: &dyn Backend,
    data: &[HostData; 4],
    shapes: &[Vec<usize>; 4],
    chunk: usize,
    ignore: i64,
) {
    let cpu = ReferenceBackend::default();
    let expected = evaluate(&cpu, data, shapes, chunk, ignore, false);
    let actual = evaluate(gpu, data, shapes, chunk, ignore, true);
    near(&actual.0, &expected.0);
    for (actual, expected) in actual.1.iter().zip(&expected.1) {
        near(actual, expected);
    }
}
#[test]
#[ignore = "requires explicit NEURA_TEST_WGPU_ORDINAL and --ignored; never run on ordinary CI"]
fn linear_ce_gpu_forward_and_all_gradients_match_cpu_for_chunks_masks_and_empty_rows() {
    let gpu = hardware(8 * 1024 * 1024);
    let ignore = i64::MIN;
    let shapes = [vec![2, 3, 4], vec![4, 7], vec![7], vec![2, 3]];
    let mut data = [
        HostData::F32(
            (0..24)
                .map(|i| ((i as f32 + 0.3) * 0.4).sin() * 0.3)
                .collect(),
        ),
        HostData::F32(
            (0..28)
                .map(|i| ((i as f32 + 1.7) * 0.2).cos() * 0.4)
                .collect(),
        ),
        HostData::F32((0..7).map(|i| i as f32 * 0.03 - 0.1).collect()),
        HostData::I64(vec![0, ignore, 6, 2, ignore, 1]),
    ];
    for chunk in [1, 3, 7] {
        compare(&gpu, &data, &shapes, chunk, ignore);
    }
    data[2] = HostData::F32(vec![1e20; 7]);
    compare(&gpu, &data, &shapes, 3, ignore);
    data[3] = HostData::I64(vec![ignore; 6]);
    compare(&gpu, &data, &shapes, 3, ignore);
    let empty = [
        HostData::F32(vec![]),
        data[1].clone(),
        data[2].clone(),
        HostData::I64(vec![]),
    ];
    compare(
        &gpu,
        &empty,
        &[vec![0, 4], vec![4, 7], vec![7], vec![0]],
        3,
        ignore,
    );
    // The raw target difference overflows, while the final mean is representable.
    compare(
        &gpu,
        &[
            HostData::F32(vec![1.0, 0.0]),
            HostData::F32(vec![-3e38, 3e38]),
            HostData::F32(vec![0.0, 0.0]),
            HostData::I64(vec![0, 0]),
        ],
        &[vec![2, 1], vec![1, 2], vec![2], vec![2]],
        1,
        ignore,
    );
}
#[test]
#[ignore = "requires explicit NEURA_TEST_WGPU_ORDINAL and --ignored; never run on ordinary CI"]
fn linear_ce_gpu_rejects_invalid_ids_and_nonfinite_inputs_projections_and_gradients() {
    let gpu = hardware(4 * 1024 * 1024);
    let ignore = i64::MIN;
    let scalar = TensorSpec {
        shape: vec![],
        dtype: DType::F32,
    };
    let h = upload(&gpu, &[1, 1], &HostData::F32(vec![f32::MAX]));
    let w = upload(&gpu, &[1, 2], &HostData::F32(vec![2.0, 0.0]));
    let b = upload(&gpu, &[2], &HostData::F32(vec![0.0, 0.0]));
    let ignored = upload(&gpu, &[1], &HostData::I64(vec![ignore]));
    let inputs = [h, w, b, ignored];
    let before = gpu.stats().live_bytes;
    let error = gpu
        .execute(
            &Kernel::LinearCrossEntropy {
                chunk_size: 1,
                ignore_index: ignore,
            },
            &inputs,
            &scalar,
        )
        .unwrap_err();
    assert!(
        error.contains("projection") && error.contains("nonfinite"),
        "{error}"
    );
    assert_eq!(gpu.stats().live_bytes, before);
    let invalid = upload(&gpu, &[1], &HostData::I64(vec![-3]));
    let mut bad = inputs.to_vec();
    bad[3] = invalid;
    assert!(
        gpu.execute(
            &Kernel::LinearCrossEntropy {
                chunk_size: 1,
                ignore_index: ignore
            },
            &bad,
            &scalar
        )
        .unwrap_err()
        .contains("Token ID")
    );
    let empty_h = upload(&gpu, &[0, 1], &HostData::F32(vec![]));
    let bad_w = upload(&gpu, &[1, 2], &HostData::F32(vec![f32::NAN, 0.0]));
    let empty_labels = upload(&gpu, &[0], &HostData::I64(vec![]));
    assert!(
        gpu.execute(
            &Kernel::LinearCrossEntropy {
                chunk_size: 1,
                ignore_index: ignore
            },
            &[empty_h, bad_w, inputs[2].clone(), empty_labels],
            &scalar
        )
        .unwrap_err()
        .contains("nonfinite")
    );
    let h = upload(&gpu, &[1, 1], &HostData::F32(vec![0.0]));
    let w = upload(&gpu, &[1, 2], &HostData::F32(vec![0.0, 1e30]));
    let labels = upload(&gpu, &[1], &HostData::I64(vec![0]));
    let g = upload(&gpu, &[], &HostData::F32(vec![1e30]));
    let error = gpu
        .execute(
            &Kernel::LinearCrossEntropyBackward {
                chunk_size: 1,
                ignore_index: ignore,
                input: 0,
            },
            &[h, w, inputs[2].clone(), labels, g],
            &TensorSpec {
                shape: vec![1, 1],
                dtype: DType::F32,
            },
        )
        .unwrap_err();
    assert!(
        error.contains("gradient") && error.contains("nonfinite"),
        "{error}"
    );
}
#[test]
#[ignore = "requires explicit NEURA_TEST_WGPU_ORDINAL and --ignored; never run on ordinary CI"]
fn linear_ce_gpu_peak_budget_excludes_a_full_projection_tensor() {
    let budget = 12 * 1024;
    let gpu = hardware(budget);
    // A full [64,65] projection alone needs 16640 bytes > the whole session cap.
    // Chunk size four fits the original operands, all three gradients, workspace
    // and explicit readback staging without weakening any allocation accounting.
    let shapes = [vec![64, 3], vec![3, 65], vec![65], vec![64]];
    let data = [
        HostData::F32((0..192).map(|i| (i as f32 * 0.17).sin() * 0.2).collect()),
        HostData::F32((0..195).map(|i| (i as f32 * 0.07).cos() * 0.3).collect()),
        HostData::F32(vec![0.0; 65]),
        HostData::I64(
            (0..64)
                .map(|i| if i % 5 == 0 { -100 } else { (i % 65) as i64 })
                .collect(),
        ),
    ];
    let cpu = ReferenceBackend::default();
    let expected = evaluate(&cpu, &data, &shapes, 4, -100, false);
    let actual = evaluate(&gpu, &data, &shapes, 4, -100, true);
    near(&actual.0, &expected.0);
    for (actual, expected) in actual.1.iter().zip(&expected.1) {
        near(actual, expected);
    }
    assert!(gpu.stats().peak_bytes <= budget);
    assert_eq!(
        gpu.stats().live_bytes,
        8,
        "Only the backend's shared empty binding remains"
    );
}
