use std::process::Command;

fn run(extra: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_neura"))
        .args([
            "run",
            concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/hello.nr"),
            "--json",
        ])
        .args(extra)
        .output()
        .unwrap()
}

#[test]
fn explicit_cpu_preserves_default_execution_and_bad_devices_are_cli_errors() {
    let default = run(&[]);
    let cpu = run(&["--device", "cpu"]);
    assert!(default.status.success());
    assert!(cpu.status.success());
    assert_eq!(default.stdout, cpu.stdout);
    assert_eq!(default.stderr, cpu.stderr);
    for extra in [
        &["--device"][..],
        &["--device", "cuda"],
        &["--device", "cuda:-1"],
        &["--device", "cuda:+1"],
        &["--device", "metal"],
        &["--device", "cuda:"],
    ] {
        let result = run(extra);
        assert_eq!(result.status.code(), Some(2));
        assert!(result.stdout.is_empty());
        let diagnostic: serde_json::Value = serde_json::from_slice(&result.stderr).unwrap();
        assert_eq!(diagnostic["code"], "NR-CLI-001");
    }
}

#[cfg(not(feature = "cuda"))]
#[test]
fn cpu_only_binary_refuses_cuda_before_main_without_fallback() {
    let result = run(&["--device", "cuda:0"]);
    assert_eq!(result.status.code(), Some(1));
    assert!(result.stdout.is_empty());
    let diagnostic: serde_json::Value = serde_json::from_slice(&result.stderr).unwrap();
    assert_eq!(diagnostic["code"], "NR-DEVICE-001");
}
