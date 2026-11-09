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

const HELP: &str = "Neura — experimental CPU ML language\n\nUsage:\n  neura new <new-directory> [--json]\n  neura check <file.nr|directory> [--json] [--strict]\n  neura run <file.nr|directory> [--json] [--max-steps N]\n  neura data --help\n  neura label --help\n  neura --version\n\nnew creates CSV training, validation and prediction programs.\nDirectories use main.nr. new never overwrites an existing path.\ncheck never executes the program. --strict rejects unresolved shape guards.\nJSON check diagnostics and summary go to stdout; run/new diagnostics go to stderr.\n";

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
                    writeln!(stdout, "  guard: {requirement}")?;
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
    let mut max_steps = 1_000_000;
    let mut arguments = args[1..].iter();
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--json" => {}
            "--strict" if checking => strict = true,
            "--max-steps" if !checking && !creating => {
                max_steps = match arguments
                    .next()
                    .and_then(|value| value.parse::<u64>().ok())
                    .filter(|value| *value > 0)
                {
                    Some(value) => value,
                    None => return cli_error("--max-steps requires a positive integer".into()),
                };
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
    match neura_runtime::run_with_limit(&source, &program, max_steps) {
        Ok(output) => {
            io::stdout().lock().write_all(output.as_bytes())?;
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
