use neura_core::{Source, parse};
use neura_runtime::{
    DeviceRequest, ExecutionOptions, ExecutionSession, IntTensorData, PreparedProgram,
    ResidentInput as Input, ResidentValue, TensorData,
};

fn setup(text: &str) -> (ExecutionSession, PreparedProgram) {
    let session = ExecutionSession::new(DeviceRequest::Cpu).unwrap();
    let source = Source::new("resident.nr", text);
    let prepared = session.prepare(&source, &parse(&source).unwrap()).unwrap();
    (session, prepared)
}

fn call(
    session: &ExecutionSession,
    program: &PreparedProgram,
    name: &str,
    args: &[Input<'_>],
) -> ResidentValue {
    session
        .call_prepared(program, name, args, ExecutionOptions::default(), None)
        .unwrap()
}

fn floats(session: &ExecutionSession, value: &ResidentValue) -> Vec<f32> {
    session
        .export_f32(value, ExecutionOptions::default())
        .unwrap()
        .values
}

#[test]
fn owns_checked_source_and_accepts_multiple_typed_inputs() {
    let (session, program) = setup(
        r#"fn evaluate[N](p: Tensor[f32, 3, 2], ids: Tensor[i64, N], offset: i64, scale: f32, tag: str, flag: bool) -> (Tensor[f32, N, 2], i64, str, bool):
    return (embedding(p, ids) * scale, offset + 1, tag, flag)
"#,
    );
    // Source and AST owned by setup have already been dropped.
    let p = TensorData {
        shape: vec![3, 2],
        values: vec![1., 2., 3., 4., 5., 6.],
    };
    let ids = IntTensorData {
        shape: vec![2],
        values: vec![2, 0],
    };
    let result = call(
        &session,
        &program,
        "evaluate",
        &[
            Input::F32Tensor(&p),
            Input::I64Tensor(&ids),
            Input::Int(7),
            Input::Float(2.),
            Input::Str("cache"),
            Input::Bool(true),
        ],
    );
    assert_eq!(result.len(), Some(4));
    let logits = result.get(0).unwrap();
    assert_eq!(logits.tensor_shape(), Some(&[2, 2][..]));
    assert_eq!(logits.tensor_dtype(), Some("f32"));
    assert_eq!(floats(&session, &logits), vec![10., 12., 2., 4.]);
    assert_eq!(result.get(1).unwrap().as_i64(), Some(8));
    assert_eq!(result.get(2).unwrap().as_str(), Some("cache"));
    assert_eq!(result.get(3).unwrap().as_bool(), Some(true));
    assert!(result.get(4).is_none());
    assert_eq!(p.values, vec![1., 2., 3., 4., 5., 6.]);
}

const TRAINING: &str = r#"type Params = (("weights", Tensor[f32, 2]),)
type Optimizer = (Params, Params, i64)
type State = (Params, Optimizer)
fn loss(p: Params, target: Tensor[f32, 2]) -> Tensor[f32]:
    return mse(p.weights, target)
fn init() -> State:
    let p = (("weights", tensor([2.0, -1.0])),)
    return (p, adamw_init(p))
fn update(state: State, target: Tensor[f32, 2]) -> State:
    let (value, gradient) = value_and_grad(loss, state[0], target)
    return adamw(state[0], gradient, state[1], 0.03)
fn full(target: Tensor[f32, 2]) -> State:
    var state: State = init()
    for step in range(6):
        state = update(state, target)
    return state
"#;

#[test]
fn repeated_adamw_calls_match_one_execution_and_preserve_old_state() {
    let (session, program) = setup(TRAINING);
    let target = TensorData {
        shape: vec![2],
        values: vec![0.5, 1.5],
    };
    let original = call(&session, &program, "init", &[]);
    let original_weights = original.get(0).unwrap().get(0).unwrap().get(1).unwrap();
    let mut current = original.clone();
    for step in 1..=6 {
        current = call(
            &session,
            &program,
            "update",
            &[Input::Value(&current), Input::F32Tensor(&target)],
        );
        assert_eq!(current.get(1).unwrap().get(2).unwrap().as_i64(), Some(step));
    }
    let full = call(&session, &program, "full", &[Input::F32Tensor(&target)]);
    for component in [0, 1] {
        let resident = current.get(component).unwrap();
        let expected = full.get(component).unwrap();
        if component == 0 {
            assert_eq!(
                floats(&session, &resident.get(0).unwrap().get(1).unwrap()),
                floats(&session, &expected.get(0).unwrap().get(1).unwrap())
            );
        } else {
            for moment in [0, 1] {
                assert_eq!(
                    floats(
                        &session,
                        &resident
                            .get(moment)
                            .unwrap()
                            .get(0)
                            .unwrap()
                            .get(1)
                            .unwrap()
                    ),
                    floats(
                        &session,
                        &expected
                            .get(moment)
                            .unwrap()
                            .get(0)
                            .unwrap()
                            .get(1)
                            .unwrap()
                    )
                );
            }
        }
    }
    assert_eq!(floats(&session, &original_weights), vec![2., -1.]);
    assert_eq!(original.get(1).unwrap().get(2).unwrap().as_i64(), Some(0));
}

#[test]
fn rejects_foreign_session_programs_values_and_exports_even_on_cpu() {
    let (one, program) =
        setup("fn identity[N](x: Tensor[f32, N]) -> Tensor[f32, N]:\n    return x\n");
    let (two, other_program) =
        setup("fn identity[N](x: Tensor[f32, N]) -> Tensor[f32, N]:\n    return x\n");
    let data = TensorData {
        shape: vec![1],
        values: vec![3.],
    };
    let value = call(&one, &program, "identity", &[Input::F32Tensor(&data)]);
    for result in [
        two.call_prepared(
            &program,
            "identity",
            &[Input::Value(&value)],
            ExecutionOptions::default(),
            None,
        ),
        two.call_prepared(
            &other_program,
            "identity",
            &[Input::Value(&value)],
            ExecutionOptions::default(),
            None,
        ),
    ] {
        assert_eq!(result.unwrap_err().code, "NR-RESIDENT-002");
    }
    assert_eq!(
        two.export_f32(&value, ExecutionOptions::default())
            .unwrap_err()
            .code,
        "NR-RESIDENT-002"
    );
    assert_eq!(floats(&one, &value), vec![3.]);
}

#[test]
fn finite_and_contract_checks_fail_without_poisoning_prior_handles() {
    let (session, program) = setup(
        "fn identity(x: Tensor[f32, 2]) -> Tensor[f32, 2]:\n    return x\nfn bad(x: Tensor[f32, 2]) -> Tensor[f32, 2]:\n    return x / 0.0\nfn scalar(x: f32) -> f32:\n    return x\n",
    );
    let data = TensorData {
        shape: vec![2],
        values: vec![1., 2.],
    };
    let valid = call(&session, &program, "identity", &[Input::F32Tensor(&data)]);
    let errors = [
        session.call_prepared(
            &program,
            "bad",
            &[Input::Value(&valid)],
            ExecutionOptions::default(),
            None,
        ),
        session.call_prepared(
            &program,
            "scalar",
            &[Input::Float(f32::NAN)],
            ExecutionOptions::default(),
            None,
        ),
        session.call_prepared(
            &program,
            "identity",
            &[Input::F32Tensor(&TensorData {
                shape: vec![2],
                values: vec![0., f32::INFINITY],
            })],
            ExecutionOptions::default(),
            None,
        ),
    ];
    for result in errors {
        assert_eq!(result.unwrap_err().code, "NR-RUNTIME-016");
    }
    for input in [
        Input::Int(1),
        Input::I64Tensor(&IntTensorData {
            shape: vec![2],
            values: vec![1, 2],
        }),
        Input::F32Tensor(&TensorData {
            shape: vec![1],
            values: vec![1.],
        }),
    ] {
        assert!(
            session
                .call_prepared(
                    &program,
                    "identity",
                    &[input],
                    ExecutionOptions::default(),
                    None
                )
                .is_err()
        );
    }
    assert_eq!(
        session
            .call_prepared(&program, "identity", &[], ExecutionOptions::default(), None)
            .unwrap_err()
            .code,
        "NR-RUNTIME-007"
    );
    assert_eq!(
        floats(
            &session,
            &call(&session, &program, "identity", &[Input::Value(&valid)])
        ),
        vec![1., 2.]
    );
}

#[test]
fn fresh_budgets_and_explicit_export_bounds_apply_on_every_call() {
    let (session, program) =
        setup("fn identity[N](x: Tensor[f32, N]) -> Tensor[f32, N]:\n    return x\n");
    let data = TensorData {
        shape: vec![2],
        values: vec![1., 2.],
    };
    let mut options = ExecutionOptions::default();
    // Input logical charge (2), output logical charge (2), finite masks (6), scalar (1).
    options.limits.max_total_elements = 11;
    let mut value = session
        .call_prepared(
            &program,
            "identity",
            &[Input::F32Tensor(&data)],
            options,
            None,
        )
        .unwrap();
    for _ in 0..30 {
        value = session
            .call_prepared(&program, "identity", &[Input::Value(&value)], options, None)
            .unwrap();
    }
    options.limits.max_total_elements = 10;
    assert_eq!(
        session
            .call_prepared(&program, "identity", &[Input::Value(&value)], options, None)
            .unwrap_err()
            .code,
        "NR-RUNTIME-003"
    );
    options.limits.max_total_elements = 1;
    assert_eq!(
        session.export_f32(&value, options).unwrap_err().code,
        "NR-RUNTIME-003"
    );
    options = ExecutionOptions::default();
    options.max_tensor_elements = 1;
    assert_eq!(
        session
            .call_prepared(&program, "identity", &[Input::Value(&value)], options, None)
            .unwrap_err()
            .code,
        "NR-RUNTIME-003"
    );
    assert_eq!(floats(&session, &value), data.values);
}

#[test]
fn integer_roundtrip_and_tuple_scalar_construction() {
    let (session, program) = setup(
        "fn identity[N](x: (Tensor[i64, N], i64, str)) -> (Tensor[i64, N], i64, str):\n    return x\n",
    );
    let data = IntTensorData {
        shape: vec![3],
        values: vec![i64::MIN, 0, i64::MAX],
    };
    let value = call(
        &session,
        &program,
        "identity",
        &[Input::Tuple(vec![
            Input::I64Tensor(&data),
            Input::Int(9),
            Input::Str("named"),
        ])],
    );
    assert_eq!(
        session
            .export_i64(&value.get(0).unwrap(), ExecutionOptions::default())
            .unwrap(),
        data
    );
    assert!(
        session
            .export_f32(&value.get(0).unwrap(), ExecutionOptions::default())
            .is_err()
    );
    assert_eq!(value.get(1).unwrap().as_i64(), Some(9));
    assert_eq!(value.get(2).unwrap().as_str(), Some("named"));
}

#[test]
fn preparation_rejects_invalid_program_and_runtime_bounds_nested_input() {
    let session = ExecutionSession::new(DeviceRequest::Cpu).unwrap();
    let source = Source::new("bad.nr", "fn invalid() -> i64:\n    return true\n");
    assert!(session.prepare(&source, &parse(&source).unwrap()).is_err());
    let (session, program) = setup("fn identity(x: i64) -> i64:\n    return x\n");
    let mut input = Input::Int(1);
    for _ in 0..34 {
        input = Input::Tuple(vec![input]);
    }
    assert_eq!(
        session
            .call_prepared(
                &program,
                "identity",
                &[input],
                ExecutionOptions::default(),
                None
            )
            .unwrap_err()
            .code,
        "NR-RESIDENT-003"
    );
    assert_eq!(
        session
            .call_prepared(
                &program,
                "identity",
                &[Input::Str(&"x".repeat(1_048_577))],
                ExecutionOptions::default(),
                None
            )
            .unwrap_err()
            .code,
        "NR-RESIDENT-003"
    );
}

#[test]
fn observer_failure_keeps_previous_state_usable() {
    let (session, program) = setup(
        "fn initial() -> i64:\n    return 7\nfn update(x: i64) -> i64:\n    print(x)\n    return x + 1\n",
    );
    let initial = call(&session, &program, "initial", &[]);
    let mut observer = |_event: &neura_runtime::RuntimeEvent| Err("closed".to_owned());
    assert!(
        session
            .call_prepared(
                &program,
                "update",
                &[Input::Value(&initial)],
                ExecutionOptions::default(),
                Some(&mut observer)
            )
            .is_err()
    );
    assert_eq!(initial.as_i64(), Some(7));
    assert_eq!(
        call(&session, &program, "update", &[Input::Value(&initial)]).as_i64(),
        Some(8)
    );
}

#[test]
fn symbolic_argument_and_return_contracts_are_checked_on_each_call() {
    let (session, program) = setup(
        "fn pair[N](x: Tensor[f32, N], ids: Tensor[i64, N]) -> unit:\n    return\nfn shorter[N](x: Tensor[f32, N], keep: i64) -> Tensor[f32, N]:\n    return narrow(x, 0, 0, keep)\n",
    );
    let data = TensorData {
        shape: vec![2],
        values: vec![3., 4.],
    };
    let ids = IntTensorData {
        shape: vec![1],
        values: vec![0],
    };
    assert_eq!(
        session
            .call_prepared(
                &program,
                "pair",
                &[Input::F32Tensor(&data), Input::I64Tensor(&ids)],
                ExecutionOptions::default(),
                None
            )
            .unwrap_err()
            .code,
        "NR-SHAPE-101"
    );
    assert_eq!(
        session
            .call_prepared(
                &program,
                "shorter",
                &[Input::F32Tensor(&data), Input::Int(1)],
                ExecutionOptions::default(),
                None
            )
            .unwrap_err()
            .code,
        "NR-SHAPE-101"
    );
    let good = call(
        &session,
        &program,
        "shorter",
        &[Input::F32Tensor(&data), Input::Int(2)],
    );
    assert_eq!(floats(&session, &good), data.values);
}

#[test]
fn exports_strided_views_with_copy_budget_and_integer_boundaries_charge_i64_width() {
    let (session, program) = setup(
        "fn view() -> Tensor[f32, 2, 2]:\n    return narrow(transpose(tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])), 0, 1, 2)\nfn integers(x: Tensor[i64, 3]) -> Tensor[i64, 3]:\n    return x\n",
    );
    let value = call(&session, &program, "view", &[]);
    let mut options = ExecutionOptions::default();
    options.limits.max_total_elements = 7;
    assert_eq!(
        session.export_f32(&value, options).unwrap_err().code,
        "NR-RUNTIME-003"
    );
    options.limits.max_total_elements = 8;
    assert_eq!(
        session.export_f32(&value, options).unwrap().values,
        vec![2., 5., 3., 6.]
    );
    let data = IntTensorData {
        shape: vec![3],
        values: vec![1, 2, 3],
    };
    options.limits.max_total_elements = 11;
    assert_eq!(
        session
            .call_prepared(
                &program,
                "integers",
                &[Input::I64Tensor(&data)],
                options,
                None
            )
            .unwrap_err()
            .code,
        "NR-RUNTIME-003"
    );
    options.limits.max_total_elements = 12;
    let value = session
        .call_prepared(
            &program,
            "integers",
            &[Input::I64Tensor(&data)],
            options,
            None,
        )
        .unwrap();
    assert_eq!(session.export_i64(&value, options).unwrap(), data);
}
