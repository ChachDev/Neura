mod data_workflow;
mod label_server;
mod project;
mod source_input;

use neura_core::{Diagnostic, check, load};
use serde_json::json;
use std::{
    env,
    io::{self, Write},
    path::Path,
    process::ExitCode,
};

const HELP: &str = "Neura — experimental CPU ML language\n\nUsage:\n  neura new <new-directory> [--json]\n  neura check <file.nr|directory> [--json] [--strict]\n  neura run <file.nr|directory> [--json] [limits]\n  neura data --help\n  neura label --help\n  neura --version\n\nDevice:\n  --device cpu|cuda:N           CPU by default; CUDA requires --features cuda build\n\nRun limits (positive integers):\n  --max-steps N                  Interpreter steps (default 1000000)\n  --max-tensor-elements N        Elements per tensor (default 4194304)\n  --max-total-tensor-elements N  Cumulative tensor work (default 67108864)\n  --max-matmul-work N            Cumulative matmul work (default 200000000)\n\nnew creates CSV training, validation and prediction programs.\nDirectories use main.nr. new never overwrites an existing path.\ncheck never executes the program. --strict rejects unresolved shape guards.\nJSON check diagnostics and summary go to stdout; run/new diagnostics go to stderr.\n";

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
    let creating = args[0] == "new";
    if !checking && args[0] != "run" && !creating {
        return cli_error(format!("unknown command '{}'; use --help", args[0]));
    }
    let mut path = None;
    let mut strict = false;
    let mut limits = neura_runtime::RuntimeLimits::default();
    let mut device = neura_runtime::DeviceSpec::Cpu;
    let mut arguments = args[1..].iter();
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--json" => {}
            "--strict" if checking => strict = true,
            "--device" if !checking && !creating => {
                device = match arguments.next().map(String::as_str) {
                    Some("cpu") => neura_runtime::DeviceSpec::Cpu,
                    Some(value) if value.starts_with("cuda:") => {
                        let ordinal = &value[5..];
                        match ordinal.parse::<usize>().ok().filter(|_| {
                            !ordinal.is_empty() && ordinal.bytes().all(|b| b.is_ascii_digit())
                        }) {
                            Some(ordinal) => neura_runtime::DeviceSpec::Cuda(ordinal),
                            None => return cli_error(
                                "--device expects cpu or cuda:N with a nonnegative device index"
                                    .into(),
                            ),
                        }
                    }
                    _ => return cli_error("--device expects cpu or cuda:N".into()),
                };
            }
            flag @ ("--max-steps"
            | "--max-tensor-elements"
            | "--max-total-tensor-elements"
            | "--max-matmul-work")
                if !checking && !creating =>
            {
                let value = match arguments
                    .next()
                    .and_then(|value| value.parse::<u64>().ok())
                    .filter(|value| *value > 0)
                {
                    Some(value) => value,
                    None => {
                        return cli_error(format!(
                            "{flag} requires a positive integer within the supported range"
                        ));
                    }
                };
                match flag {
                    "--max-steps" => limits.max_steps = value,
                    "--max-tensor-elements" => {
                        limits.max_tensor_elements = match usize::try_from(value) {
                            Ok(value) => value,
                            Err(_) => {
                                return cli_error(format!(
                                    "{flag} exceeds the supported range on this platform"
                                ));
                            }
                        };
                    }
                    "--max-total-tensor-elements" => limits.max_total_tensor_elements = value,
                    "--max-matmul-work" => limits.max_matmul_work = value,
                    _ => unreachable!("only run limit flags reach this match"),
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
    let mut output_error = None;
    let execution = neura_runtime::run_with_options(
        &source,
        &program,
        neura_runtime::RuntimeOptions { limits, device },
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
    if let Some(error) = output_error {
        return Err(error);
    }
    match execution {
        Ok(_) => Ok(0),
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
