mod data_workflow;
mod label_server;
mod lm_workflow;
mod project;
mod source_input;
mod text_workflow;

use neura_core::{Diagnostic, check, load};
use serde_json::json;
use std::{
    env,
    io::{self, Write},
    path::Path,
    process::ExitCode,
    time::Instant,
};

const HELP: &str = "Neura — experimental ML language\n\nUsage:\n  neura new <new-directory> [--json]\n  neura check <file.nr|directory> [--json] [--strict]\n  neura run <file.nr|directory> [--json] [--device cpu|auto|cuda|cuda:N|wgpu-hybrid:N|portable-cpu|wgpu-resident:N] [--execution-report new.json] [--max-steps N] [--max-total-elements N] [--max-tensor-elements N] [--max-matmul-work N]\n  neura doctor [--device auto|cpu|cuda|cuda:N|wgpu-hybrid:N|portable-cpu|wgpu-resident:N] [--json]\n  neura data --help\n  neura label --help\n  neura text --help\n  neura model --help\n  neura lm --help\n  neura --version\n\nnew creates CSV training, validation and prediction programs.\ntext prepares accepted labels, trains .nr programs, evaluates and proposes text classes.\nDirectories use main.nr. new never overwrites an existing path.\ncheck never executes the program. --strict rejects unresolved shape guards.\nrun defaults to CPU; an explicit device writes its selection to stderr.\nExecution reports describe successful synchronized runs and never overwrite a file.\nTensor element/work budgets are cumulative accounting, not measured live memory.\n--max-total-tensor-elements is an alias for --max-total-elements.\n--max-tensor-elements caps each tensor (default 4194304).\nProgram print and emit_metric events stream immediately; metrics use stderr.\nJSON check diagnostics and summary go to stdout; run/new diagnostics go to stderr.\n";

fn write_diagnostic(diagnostic: &Diagnostic, json_mode: bool, stdout: bool) -> io::Result<()> {
    let rendered = if json_mode {
        serde_json::to_string(diagnostic).expect("diagnostic serialization is infallible")
    } else {
        diagnostic.render()
    };
    if stdout {
        writeln!(io::stdout().lock(), "{rendered}")
    } else {
        writeln!(io::stderr().lock(), "{rendered}")
    }
}

fn device_label(info: &neura_runtime::DeviceInfo) -> String {
    info.ordinal.map_or_else(
        || info.selected.clone(),
        |ordinal| format!("{}:{ordinal}", info.selected),
    )
}

fn summary(
    status: &str,
    diagnostics: usize,
    guards: serde_json::Value,
    json_mode: bool,
) -> io::Result<()> {
    let mut stdout = io::stdout().lock();
    if json_mode {
        writeln!(
            stdout,
            "{}",
            json!({"message_type":"summary", "schema_version":1,
            "status":status, "diagnostics":diagnostics, "guards":guards})
        )?;
    } else {
        writeln!(stdout, "check: {status}")?;
        if let Some(guards) = guards.as_array() {
            for guard in guards {
                if let Some(requirement) = guard.get("requirement").and_then(|v| v.as_str()) {
                    let span = &guard["span"];
                    if let (Some(path), Some(line), Some(column)) = (
                        span["path"].as_str(),
                        span["line_start"].as_u64(),
                        span["column_start"].as_u64(),
                    ) {
                        writeln!(
                            stdout,
                            "  {}:{line}:{column}: runtime guard: {requirement}",
                            path.trim_start_matches("\\\\?\\")
                        )?;
                    } else {
                        writeln!(stdout, "  runtime guard: {requirement}")?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn execute(args: &[String]) -> io::Result<u8> {
    if args.first().is_some_and(|value| value == "lm") {
        return lm_workflow::execute(&args[1..]);
    }
    if args.first().is_some_and(|value| value == "model") {
        return text_workflow::execute_model(&args[1..]);
    }
    if args.first().is_some_and(|value| value == "text") {
        return text_workflow::execute(&args[1..]);
    }
    if args
        .first()
        .is_some_and(|value| value == "data" || value == "label")
    {
        return data_workflow::execute(args);
    }
    if args.is_empty() || args == ["--help"] || args == ["-h"] {
        io::stdout().lock().write_all(HELP.as_bytes())?;
        return Ok(0);
    }
    if args == ["--version"] || args == ["-V"] {
        writeln!(io::stdout().lock(), "neura {}", env!("CARGO_PKG_VERSION"))?;
        return Ok(0);
    }
    let json_mode = args.iter().any(|a| a == "--json");
    let checking = args[0] == "check";
    let cli_error = |message: String| {
        write_diagnostic(
            &Diagnostic::external("NR-CLI-001", "cli", message),
            json_mode,
            checking && json_mode,
        )?;
        if checking {
            summary("invalid", 1, json!([]), json_mode)?;
        }
        Ok(2)
    };
    if args[0] == "doctor" {
        let mut request = "auto";
        let mut seen_device = false;
        let mut arguments = args[1..].iter();
        while let Some(argument) = arguments.next() {
            match argument.as_str() {
                "--json" => {}
                "--device" if !seen_device => {
                    seen_device = true;
                    let Some(value) = arguments.next() else {
                        return cli_error(
                            "--device requires cpu, auto, cuda:N or wgpu-hybrid:N".into(),
                        );
                    };
                    request = value;
                }
                other => return cli_error(format!("unexpected doctor argument '{other}'")),
            }
        }
        return match neura_runtime::DeviceRequest::parse(request)
            .and_then(neura_runtime::ExecutionSession::new)
        {
            Ok(session) => {
                let info = session.info();
                if json_mode {
                    writeln!(
                        io::stdout().lock(),
                        "{}",
                        json!({"message_type":"device_info","schema_version":1,"device":info,
                            "capabilities":session.capabilities(),"available_backends":neura_runtime::available_backends()})
                    )?;
                } else {
                    writeln!(
                        io::stdout().lock(),
                        "Device: {} ({})",
                        device_label(info),
                        info.backend
                    )?;
                    if let Some(reason) = &info.fallback_reason {
                        writeln!(io::stdout().lock(), "Auto fallback: {reason}")?;
                    }
                }
                Ok(0)
            }
            Err(diagnostic) => {
                write_diagnostic(&diagnostic, json_mode, false)?;
                Ok(1)
            }
        };
    }
    let creating = args[0] == "new";
    if !checking && args[0] != "run" && !creating {
        return cli_error(format!("unknown command '{}'; use --help", args[0]));
    }
    let mut path = None;
    let mut strict = false;
    let mut limits = neura_runtime::ExecutionLimits::default();
    let mut max_tensor_elements = neura_runtime::ExecutionOptions::default().max_tensor_elements;
    let mut device = None;
    let mut report_path = None;
    let mut limit_flags = std::collections::HashSet::new();
    let mut arguments = args[1..].iter();
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--json" => {}
            "--strict" if checking => strict = true,
            "--device" if !checking && !creating && device.is_none() => {
                let Some(value) = arguments.next() else {
                    return cli_error(
                        "--device requires cpu, auto, cuda:N or wgpu-hybrid:N".into(),
                    );
                };
                device = Some(value.as_str());
            }
            "--execution-report" if !checking && !creating && report_path.is_none() => {
                let Some(value) = arguments.next() else {
                    return cli_error("--execution-report requires a new file path".into());
                };
                report_path = Some(value.as_str());
            }
            flag @ ("--max-steps"
            | "--max-total-elements"
            | "--max-total-tensor-elements"
            | "--max-tensor-elements"
            | "--max-matmul-work")
                if !checking && !creating =>
            {
                let canonical = if flag == "--max-total-tensor-elements" {
                    "--max-total-elements"
                } else {
                    flag
                };
                if !limit_flags.insert(canonical) {
                    return cli_error(format!("repeated option '{flag}'"));
                }
                let value = match arguments
                    .next()
                    .and_then(|value| value.parse::<u64>().ok())
                    .filter(|value| *value > 0)
                {
                    Some(value) => value,
                    None => return cli_error(format!("{flag} requires a positive integer")),
                };
                match flag {
                    "--max-steps" => limits.max_steps = value,
                    "--max-total-elements" | "--max-total-tensor-elements" => {
                        limits.max_total_elements = value
                    }
                    "--max-tensor-elements" => {
                        max_tensor_elements = match usize::try_from(value) {
                            Ok(value) => value,
                            Err(_) => {
                                return cli_error(format!(
                                    "{flag} exceeds this platform's addressable size"
                                ));
                            }
                        };
                    }
                    "--max-matmul-work" => limits.max_matmul_work = value,
                    _ => unreachable!(),
                }
            }
            flag if flag.starts_with('-') => return cli_error(format!("unknown option '{flag}'")),
            file if path.is_none() => path = Some(file),
            other => return cli_error(format!("unexpected argument '{other}'")),
        }
    }
    let Some(path) = path else {
        return cli_error("expected a source file or project directory".into());
    };
    if creating {
        return match project::create(Path::new(path)) {
            Ok(created) => {
                if json_mode {
                    writeln!(
                        io::stdout().lock(),
                        "{}",
                        json!({"message_type":"project_created", "schema_version":1,
                        "path":created, "files":project::FILES.iter().map(|(name, _)| *name).collect::<Vec<_>>()})
                    )?;
                } else {
                    let mut stdout = io::stdout().lock();
                    writeln!(stdout, "Created Neura project: {}", created.display())?;
                    writeln!(stdout, "  neura check \"{path}\"\n  neura run \"{path}\"")?;
                }
                Ok(0)
            }
            Err(diagnostic) => {
                write_diagnostic(&diagnostic, json_mode, false)?;
                Ok(2)
            }
        };
    }
    // Device selection precedes loading/checking/executing user code. Strict
    // Explicit accelerator requests never execute user code on a fallback device.
    let session = if checking {
        None
    } else {
        match neura_runtime::DeviceRequest::parse(device.unwrap_or("cpu"))
            .and_then(neura_runtime::ExecutionSession::new)
        {
            Ok(session) => Some(session),
            Err(diagnostic) => {
                write_diagnostic(&diagnostic, json_mode, false)?;
                return Ok(1);
            }
        }
    };
    let report_destination = if let Some(path) = report_path {
        match text_workflow::validate_report_destination(Path::new(path)) {
            Ok(path) => Some(path),
            Err(diagnostic) => {
                write_diagnostic(&diagnostic, json_mode, false)?;
                return Ok(2);
            }
        }
    } else {
        None
    };
    if let Some(session) = &session
        && device.is_some()
    {
        if json_mode {
            writeln!(
                io::stderr().lock(),
                "{}",
                json!({"message_type":"execution_device","schema_version":1,"device":session.info(),"capabilities":session.capabilities()})
            )?;
        } else {
            writeln!(
                io::stderr().lock(),
                "Device: {} ({})",
                device_label(session.info()),
                session.info().backend
            )?;
            if let Some(reason) = &session.info().fallback_reason {
                writeln!(io::stderr().lock(), "Auto fallback: {reason}")?;
            }
        }
    }
    let path = Path::new(path);
    let entry = if path.is_dir() {
        path.join("main.nr")
    } else {
        path.to_owned()
    };
    let loaded = match load(&entry) {
        Ok(loaded) => loaded,
        Err(diagnostics) => {
            let unsupported = diagnostics
                .iter()
                .all(|d| d.code.starts_with("NR-UNSUPPORTED-"));
            for diagnostic in &diagnostics {
                write_diagnostic(diagnostic, json_mode, checking && json_mode)?;
            }
            if checking {
                summary(
                    if unsupported {
                        "unsupported"
                    } else {
                        "invalid"
                    },
                    diagnostics.len(),
                    json!([]),
                    json_mode,
                )?;
            }
            return Ok(
                if diagnostics
                    .iter()
                    .any(|diagnostic| diagnostic.phase == "load")
                {
                    2
                } else {
                    1
                },
            );
        }
    };
    let source = loaded.source;
    let program = loaded.program;
    let result = check(&source, &program);
    for diagnostic in &result.diagnostics {
        write_diagnostic(diagnostic, json_mode, checking && json_mode)?;
    }
    let status = serde_json::to_value(result.status).expect("status serializes");
    let status_name = status.as_str().unwrap_or("invalid");
    let accepted = matches!(status_name, "verified" | "guarded");
    if checking {
        summary(
            status_name,
            result.diagnostics.len(),
            serde_json::to_value(&result.guards).expect("guards serialize"),
            json_mode,
        )?;
        return Ok(if accepted && !(strict && status_name == "guarded") {
            0
        } else {
            1
        });
    }
    if !accepted {
        return Ok(1);
    }
    let session = session.expect("run selected a device");
    if let Err(diagnostic) = session.synchronize() {
        write_diagnostic(&diagnostic, json_mode, false)?;
        return Ok(1);
    }
    let started = Instant::now();
    // ExecutionSession already synchronizes successful completion.
    let mut output_error = None;
    let execution = session.run_with_options(
        &source,
        &program,
        neura_runtime::ExecutionOptions {
            limits,
            max_tensor_elements,
            ..neura_runtime::ExecutionOptions::default()
        },
        Some(&mut |event| {
            let result = (|| -> io::Result<()> {
                match event {
                    neura_runtime::RuntimeEvent::Print { text } => {
                        let mut stdout = io::stdout().lock();
                        stdout.write_all(text.as_bytes())?;
                        stdout.flush()
                    }
                    neura_runtime::RuntimeEvent::Metric { name, value, step } => {
                        let mut stderr = io::stderr().lock();
                        if json_mode {
                            writeln!(
                                stderr,
                                "{}",
                                json!({"message_type":"metric", "schema_version":1,
                                "name":name, "value":value, "step":step})
                            )?;
                        } else {
                            writeln!(stderr, "[step {step}] {name} = {value}")?;
                        }
                        stderr.flush()
                    }
                }
            })();
            result.map_err(|error| {
                let message = error.to_string();
                output_error = Some(error);
                message
            })
        }),
    );
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    if let Some(error) = output_error {
        return Err(error);
    }
    match execution {
        Ok(_) => {
            if let Some(path) = report_destination {
                let mut report = json!({"message_type":"execution_report","schema_version":1,"status":"success","device":session.info(),"elapsed_ms":elapsed_ms,"timing_scope":"synchronized_main_execution_excluding_device_initialization","synchronized":true,"capabilities":session.capabilities(),"backend_stats":session.backend_stats(),"limits":{"max_steps":limits.max_steps,"max_total_elements":limits.max_total_elements,"max_tensor_elements":max_tensor_elements,"max_matmul_work":limits.max_matmul_work}});
                if let Some(stats) = session.portable_stats() {
                    report["portable_stats"] = json!(stats);
                }
                if let Err(diagnostic) = text_workflow::write_new_json_report(&path, &report) {
                    write_diagnostic(&diagnostic, json_mode, false)?;
                    return Ok(2);
                }
            }
            Ok(0)
        }
        Err(diagnostic) => {
            write_diagnostic(&diagnostic, json_mode, false)?;
            Ok(1)
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    std::panic::set_hook(Box::new(|_| {}));
    let code = match std::panic::catch_unwind(|| execute(&args)) {
        Ok(Ok(code)) => code,
        Ok(Err(error)) => {
            // stderr itself may be closed. Reporting is best effort; an output
            // failure must not turn into another panic or an internal error.
            let _ = write_diagnostic(
                &Diagnostic::external(
                    "NR-IO-006",
                    "load",
                    format!("cannot write CLI output: {error}"),
                ),
                args.iter().any(|arg| arg == "--json"),
                false,
            );
            2
        }
        Err(_) => {
            let _ = write_diagnostic(
                &Diagnostic::external("NR-INTERNAL-001", "internal", "internal Neura failure"),
                args.iter().any(|a| a == "--json"),
                false,
            );
            3
        }
    };
    ExitCode::from(code)
}
