//! Editable Neura models through the existing checkpoint generation engine.
use super::checkpoint_journal as journal;
use super::*;

#[path = "custom_model_state.rs"]
mod state;
use state::Contract;

const KIND: &str = "neura-model-checkpoint-journal";
const RNG_POLICY: &str = "literal-initialization-no-stochastic-training-v1";
const PROBE: &str = "from main import fit\nfrom model import initialize, contract, recipe\n\nfn main() -> unit:\n    let p = initialize()\n    let s = recipe()\n    save_state(\"model-probe.nstate\", (contract(), p, adamw_init(p), 0, tensor([s[0]]), s[1], s[2], s[3], tensor([s[4]])))\n";
const EPOCH: &str = "from main import fit_epoch\n\nfn main() -> unit:\n    let control = load_state(\"_model-control.nstate\", (1, 0))\n    assert(control[0] == 1)\n    assert(control[1] == 0 or control[1] == 1)\n    let boundary = fit_epoch(control[1] == 1)\n    save_state(\"boundary.nstate\", boundary)\n";
const GENERATED: &[&str] = &[
    "_model_probe.nr",
    "_model_epoch.nr",
    "_model-control.nstate",
    "model-probe.nstate",
];
const PAYLOAD: &[&str] = &["model.safetensors", "training.nstate", "boundary.nstate"];
const HELP: &str = "Neura: собственные модели и восстановление\n\n  neura model train <source-dir> <new-run> --checkpoint-dir <new-journal> [--epochs N] [--device cpu|auto|cuda|cuda:N] [--max-steps N] [--max-total-elements N] [--max-matmul-work N] [--json]\n  neura model resume <completed-run> <new-run> --checkpoint-dir <new-journal> --epochs N [--device cpu|auto|cuda|cuda:N] [--json]\n  neura model recover <journal> <new-run> [--device cpu|auto|cuda|cuda:N] [--json]\n\nМодель редактируется в model.nr; main.nr должен совпадать с trainer текущего neura new.\nCheckpoint публикуется после полной эпохи и flush накопления. Recover завершает первоначальный план.\nТекущий контракт: AdamW, CSV в порядке строк, literal initialization, без shuffle/RNG.\n";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Progress {
    epochs_this_run: usize,
    completed_epochs: usize,
    #[serde(deserialize_with = "required_option")]
    parent_receipt_sha256: Option<String>,
    device_override: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    schema_version: u32,
    kind: String,
    boundary: String,
    data_order: String,
    rng: String,
    budget_policy: String,
    runtime_binary_sha256: String,
    device: DeviceInfo,
    device_sha256: String,
    limits: RecordedLimits,
    contract: Contract,
    source_files: BTreeMap<String, String>,
    input_files: BTreeMap<String, String>,
    progress: Progress,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    schema_version: u32,
    format: String,
    runtime_binary_sha256: String,
    device: DeviceInfo,
    limits: RecordedLimits,
    contract: Contract,
    source_files: BTreeMap<String, String>,
    files: BTreeMap<String, String>,
    progress: Progress,
    checkpoint_plan_sha256: String,
    program_stdout: String,
}

fn invalid(message: impl Into<String>) -> Failure {
    problem("NR-MODEL-001", message)
}
fn valid_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn reserved(name: &str) -> bool {
    GENERATED.contains(&name)
        || PAYLOAD.contains(&name)
        || matches!(
            name,
            "model-run.json"
                | "checkpoint.json"
                | "run.json"
                | "_invoke.nr"
                | "_model-update-observation.nstate"
                | "check.jsonl"
                | "train.stdout.txt"
                | "train.stderr.txt"
        )
}
fn sources(root: &Path) -> Result<BTreeMap<String, String>> {
    Ok(journal::inventory(root)?
        .into_iter()
        .filter(|(name, _)| !reserved(name))
        .collect())
}
fn checked_entry(root: &Path, name: &str) -> Result<LoadedProgram> {
    let loaded =
        neura_core::load(root.join(name)).map_err(|d| {
            runtime_error(d.into_iter().next().unwrap_or_else(|| {
                Diagnostic::external("NR-MODEL-001", "load", "Cannot load model")
            }))
        })?;
    let checked = neura_core::check(&loaded.source, &loaded.program);
    if !matches!(checked.status, CheckStatus::Verified | CheckStatus::Guarded) {
        return Err(runtime_error(
            checked.diagnostics.into_iter().next().unwrap_or_else(|| {
                Diagnostic::external("NR-MODEL-001", "check", "Unsupported model contract")
            }),
        ));
    }
    Ok(loaded)
}
fn canonical_trainer(root: &Path) -> Result<()> {
    let expected = crate::project::FILES
        .iter()
        .find(|(name, _)| *name == "main.nr")
        .unwrap()
        .1;
    if read_regular(&root.join("main.nr"), MAX_CODE_BYTES)? != expected.as_bytes() {
        return Err(invalid(
            "Unknown trainer: use main.nr from this binary's neura new; edit model.nr instead",
        ));
    }
    Ok(())
}

// Recovery v1 requires literal declarations; initialization/forward/loss remain
// ordinary pure Neura. This is an AST check, not a second language parser.
fn declarations(root: &Path) -> Result<([i64; 6], [String; 2], Vec<f64>)> {
    let bytes = read_regular(&root.join("model.nr"), 1024 * 1024)?;
    let text = String::from_utf8(bytes).map_err(data_error)?;
    let source = neura_core::Source::new(root.join("model.nr").to_string_lossy(), text);
    let program = neura_core::parse(&source).map_err(|d| {
        runtime_error(d.into_iter().next().unwrap_or_else(|| {
            Diagnostic::external("NR-MODEL-001", "parse", "Cannot parse model contract")
        }))
    })?;
    let literal = |name: &str| -> Result<Vec<Expr>> {
        let function = program
            .functions
            .iter()
            .find(|f| f.name == name)
            .ok_or_else(|| invalid(format!("Missing model.{name}")))?;
        match function.body.as_slice() {
            [
                Stmt {
                    kind:
                        StmtKind::Return(Some(Expr {
                            kind: ExprKind::Tuple(items),
                            ..
                        })),
                    ..
                },
            ] => Ok(items.clone()),
            _ => Err(invalid(format!(
                "Recovery v1 requires model.{name} to return a literal tuple"
            ))),
        }
    };
    let metadata = literal("contract")?;
    let metadata: Vec<_> = metadata
        .iter()
        .map(|e| match e.kind {
            ExprKind::Int(n) => Ok(n),
            _ => Err(invalid("Contract metadata must be literal i64")),
        })
        .collect::<Result<_>>()?;
    let metadata: [i64; 6] = metadata
        .try_into()
        .map_err(|_| invalid("Contract metadata must contain six i64 values"))?;
    let columns = literal("columns")?;
    let columns: Vec<_> = columns
        .iter()
        .map(|e| match &e.kind {
            ExprKind::Str(s) => Ok(s.clone()),
            _ => Err(invalid("Column selection must be literal strings")),
        })
        .collect::<Result<_>>()?;
    let columns: [String; 2] = columns
        .try_into()
        .map_err(|_| invalid("Column selection needs features and targets"))?;
    let recipe: Vec<_> = literal("recipe")?
        .iter()
        .map(|e| match e.kind {
            ExprKind::Float(n) => Ok(f64::from(n)),
            ExprKind::Int(n) => Ok(n as f64),
            _ => Err(invalid("Recovery v1 recipe must contain literal settings")),
        })
        .collect::<Result<_>>()?;
    if recipe.len() != 5 {
        return Err(invalid("Recipe must contain five settings"));
    }
    Ok((metadata, columns, recipe))
}
fn rows(root: &Path, columns: &[String; 2], batch: usize) -> Result<usize> {
    let split = |value: &str| {
        value
            .split(',')
            .map(|s| s.trim().to_owned())
            .collect::<Vec<_>>()
    };
    let mut data = CsvDataset::open(
        &root.join("train.csv"),
        &split(&columns[0]),
        &split(&columns[1]),
        batch,
    )
    .map_err(data_error)?;
    let mut count = 0usize;
    while let Some(batch) = data.next_batch().map_err(data_error)? {
        count = count
            .checked_add(batch.rows)
            .ok_or_else(|| invalid("Dataset row count overflow"))?;
    }
    if count == 0 {
        return Err(invalid("Training data must be nonempty"));
    }
    Ok(count)
}
fn verify_bundle(root: &Path, contract: &Contract) -> Result<()> {
    canonical_trainer(root)?;
    let (metadata, columns, recipe) = declarations(root)?;
    state::validate_contract(contract)?;
    let probe = state::inspect_probe(
        &root.join("model-probe.nstate"),
        columns.clone(),
        rows(root, &columns, contract.batch)?,
    )?;
    if &probe != contract
        || metadata != contract.metadata
        || columns != contract.columns
        || recipe
            != vec![
                f64::from(contract.lr),
                contract.batch as f64,
                contract.accumulation_steps as f64,
                contract.default_epochs as f64,
                f64::from(contract.validation_cap),
            ]
    {
        return Err(invalid(
            "Model declaration, native prototype, data or recorded contract disagree",
        ));
    }
    if read_regular(&root.join("_model_probe.nr"), MAX_FILE_BYTES)? != PROBE.as_bytes()
        || read_regular(&root.join("_model_epoch.nr"), MAX_FILE_BYTES)? != EPOCH.as_bytes()
    {
        return Err(invalid("Unknown model adapter source"));
    }
    checked_entry(root, "_model_epoch.nr")?;
    Ok(())
}
fn limits(options: &Options, inherited: Option<RecordedLimits>) -> Result<RecordedLimits> {
    let default = inherited.unwrap_or_else(|| {
        let d = ExecutionLimits::default();
        RecordedLimits {
            max_steps: d.max_steps,
            max_total_elements: d.max_total_elements,
            max_matmul_work: d.max_matmul_work,
        }
    });
    let limits = RecordedLimits {
        max_steps: options.number("--max-steps", default.max_steps)?,
        max_total_elements: options.number("--max-total-elements", default.max_total_elements)?,
        max_matmul_work: options.number("--max-matmul-work", default.max_matmul_work)?,
    };
    if limits.max_steps == 0 || limits.max_total_elements == 0 || limits.max_matmul_work == 0 {
        return Err(cli("Execution limits must be positive"));
    }
    Ok(limits)
}
fn policy(plan: &Plan) -> Result<journal::GenerationPolicy> {
    Ok(journal::GenerationPolicy {
        epochs_this_run: plan.progress.epochs_this_run,
        base_epochs: plan.progress.completed_epochs - plan.progress.epochs_this_run,
        rows_per_epoch: plan.contract.train_rows,
        updates_per_epoch: state::updates_per_epoch(&plan.contract)?,
        required_files: PAYLOAD.iter().map(|s| (*s).into()).collect(),
    })
}
fn epoch_limits(plan: &Plan) -> Result<ExecutionLimits> {
    let n = plan.progress.epochs_this_run as u64;
    let l = plan.limits;
    if n == 0 || l.max_steps / n == 0 || l.max_total_elements / n == 0 || l.max_matmul_work / n == 0
    {
        return Err(invalid(
            "Limits must provide a positive equal share per requested epoch",
        ));
    }
    Ok(ExecutionLimits {
        max_steps: l.max_steps / n,
        max_total_elements: l.max_total_elements / n,
        max_matmul_work: l.max_matmul_work / n,
    })
}
fn load_run(root: &Path) -> Result<Receipt> {
    journal::directory(root)?;
    let receipt: Receipt = read_json(&root.join("model-run.json"))?;
    if receipt.schema_version != 1
        || receipt.format != "neura-model-run"
        || receipt.runtime_binary_sha256 != binary_sha256()?
        || receipt.progress.completed_epochs == 0
        || receipt.progress.epochs_this_run == 0
        || receipt.progress.epochs_this_run > receipt.progress.completed_epochs
    {
        return Err(invalid("Unknown or incompatible completed model run"));
    }
    neura_runtime::validate_device_info(&receipt.device).map_err(runtime_error)?;
    let mut actual = journal::inventory(root)?;
    actual.remove("model-run.json");
    if actual != receipt.files || sources(root)? != receipt.source_files {
        return Err(invalid("Completed model run inventory changed"));
    }
    let parent = receipt.progress.parent_receipt_sha256.as_deref();
    if !valid_digest(&receipt.checkpoint_plan_sha256)
        || parent.is_some_and(|h| !valid_digest(h))
        || (parent.is_none()
            && (receipt.progress.completed_epochs != receipt.progress.epochs_this_run
                || receipt.progress.device_override))
        || (parent.is_some()
            && receipt.progress.completed_epochs <= receipt.progress.epochs_this_run)
    {
        return Err(invalid(
            "Completed model run lineage or plan digest is inconsistent",
        ));
    }
    verify_bundle(root, &receipt.contract)?;
    state::validate_state(root, &receipt.contract, receipt.progress.completed_epochs)?;
    let checkpoint: journal::Checkpoint = read_json(&root.join("checkpoint.json"))?;
    let expected_files: BTreeMap<String, String> = PAYLOAD
        .iter()
        .map(|name| {
            Ok((
                (*name).into(),
                receipt
                    .files
                    .get(*name)
                    .ok_or_else(|| invalid("Missing checkpoint payload"))?
                    .clone(),
            ))
        })
        .collect::<Result<_>>()?;
    let updates = receipt
        .progress
        .completed_epochs
        .checked_mul(state::updates_per_epoch(&receipt.contract)?)
        .ok_or_else(|| invalid("Update count overflow"))?;
    let rows = receipt
        .progress
        .epochs_this_run
        .checked_mul(receipt.contract.train_rows)
        .ok_or_else(|| invalid("Row count overflow"))?;
    if checkpoint.schema_version != 1
        || checkpoint.boundary != journal::BOUNDARY
        || checkpoint.plan_sha256 != receipt.checkpoint_plan_sha256
        || checkpoint.generation != receipt.progress.epochs_this_run
        || checkpoint.completed_epochs_this_run != receipt.progress.epochs_this_run
        || checkpoint.completed_epochs != receipt.progress.completed_epochs
        || checkpoint.completed_updates != updates
        || checkpoint.completed_train_rows_this_run != rows
        || checkpoint.pending_microbatches != 0
        || checkpoint.files != expected_files
        || (checkpoint.generation == 1 && checkpoint.previous_checkpoint_sha256.is_some())
        || (checkpoint.generation > 1
            && !checkpoint
                .previous_checkpoint_sha256
                .as_deref()
                .is_some_and(valid_digest))
    {
        return Err(invalid(
            "Completed receipt disagrees with its final checkpoint",
        ));
    }
    Ok(receipt)
}
fn validate_plan(root: &Path, plan: &Plan) -> Result<()> {
    if plan.schema_version != 1
        || plan.kind != KIND
        || plan.boundary != journal::BOUNDARY
        || plan.data_order != journal::DATA_ORDER
        || plan.rng != RNG_POLICY
        || plan.budget_policy != journal::BUDGET_POLICY
        || plan.runtime_binary_sha256 != binary_sha256()?
        || plan.device_sha256 != journal::digest_json(&plan.device)?
        || !(1..=10000).contains(&plan.progress.epochs_this_run)
        || !(plan.progress.epochs_this_run..=10000).contains(&plan.progress.completed_epochs)
    {
        return Err(invalid(
            "Unknown or incompatible model journal contract, executable, device or progress",
        ));
    }
    neura_runtime::validate_device_info(&plan.device).map_err(runtime_error)?;
    epoch_limits(plan)?;
    let input = root.join("input");
    let actual_sources: BTreeMap<String, String> = plan
        .input_files
        .iter()
        .filter(|(n, _)| !reserved(n) && !n.starts_with("parent/"))
        .map(|(n, h)| (n.clone(), h.clone()))
        .collect();
    if journal::inventory(&input)? != plan.input_files || actual_sources != plan.source_files {
        return Err(invalid("Model journal full input inventory changed"));
    }
    verify_bundle(&input, &plan.contract)?;
    let base = plan.progress.completed_epochs - plan.progress.epochs_this_run;
    match &plan.progress.parent_receipt_sha256 {
        Some(hash) => {
            if annotations::digest(&read_regular(
                &input.join("parent/model-run.json"),
                MAX_FILE_BYTES,
            )?) != *hash
            {
                return Err(invalid("Model journal parent receipt hash mismatch"));
            }
            let parent = load_run(&input.join("parent"))?;
            if parent.progress.completed_epochs != base
                || parent.contract != plan.contract
                || parent.source_files != plan.source_files
                || (!plan.progress.device_override
                    && (parent.device.selected != plan.device.selected
                        || parent.device.ordinal != plan.device.ordinal))
            {
                return Err(invalid("Model journal parent lineage/contract mismatch"));
            }
            state::validate_state(&input, &plan.contract, base)?;
            for name in PAYLOAD {
                if plan.input_files.get(*name) != parent.files.get(*name) {
                    return Err(invalid("Initial state differs from parent"));
                }
            }
        }
        None if base == 0 && !plan.progress.device_override => {}
        None => return Err(invalid("Missing model parent lineage")),
    }
    journal::directory(&root.join("generations"))?;
    Ok(())
}
fn live(root: &Path, plan: &Plan) -> Result<()> {
    let current: Plan = read_json(&root.join("plan.json"))?;
    if journal::digest_json(&current)? != journal::digest_json(plan)? {
        return Err(invalid("Model plan changed during execution"));
    }
    validate_plan(root, plan)
}
fn validate_original(source: &Path, plan: &Plan) -> Result<()> {
    if sources(source)? != plan.source_files {
        return Err(invalid("Source changed during model training"));
    }
    if let Some(hash) = &plan.progress.parent_receipt_sha256 {
        if annotations::digest(&read_regular(
            &source.join("model-run.json"),
            MAX_FILE_BYTES,
        )?) != *hash
        {
            return Err(invalid(
                "Completed parent receipt changed during model training",
            ));
        }
        load_run(source)?;
    }
    Ok(())
}
fn copy_files(source: &Path, destination: &Path, files: &BTreeMap<String, String>) -> Result<()> {
    for (name, hash) in files {
        journal::copy_file(source, destination, name, hash)?;
    }
    Ok(())
}
fn initial(root: &Path, plan: &Plan) -> journal::Latest {
    journal::Latest {
        epoch: 0,
        hash: None,
        path: root.join("input"),
        files: plan.input_files.clone(),
    }
}
// Opt-in fault instrumentation of the already checked, frozen trainer AST.
// The actual Neura AdamW update remains unchanged. The observed partial state
// is private expendable work and is never part of a committed generation.
fn update_fault_program(loaded: &LoadedProgram) -> Result<neura_core::ast::Program> {
    let source = neura_core::Source::new(
        "<private-update-observer>",
        "fn observer() -> unit:\n    save_state(\"_model-update-observation.nstate\", (p, optimizer))\n    assert(false)\n",
    );
    let mut parsed = neura_core::parse(&source)
        .map_err(|_| invalid("Cannot construct private update observer"))?;
    let injected = parsed.functions.remove(0).body;
    fn walk(body: &mut Vec<Stmt>, injected: &[Stmt], count: &mut usize) {
        let old = std::mem::take(body);
        for mut statement in old {
            match &mut statement.kind {
                StmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    walk(then_body, injected, count);
                    walk(else_body, injected, count);
                }
                StmtKind::For { body, .. } => walk(body, injected, count),
                _ => {}
            }
            let target = matches!(&statement.kind,StmtKind::Assign{name,value:Expr{kind:ExprKind::Name(value),..}} if name=="optimizer"&&value=="next_optimizer");
            let span = statement.span;
            body.push(statement);
            if target {
                for s in injected {
                    let mut s = s.clone();
                    s.span = span;
                    body.push(s);
                }
                *count += 1;
            }
        }
    }
    let mut program = loaded.program.clone();
    let mut count = 0;
    for f in &mut program.functions {
        if f.name.ends_with("::_fit") || f.name == "_fit" {
            walk(&mut f.body, &injected, &mut count);
        }
    }
    if count != 2 {
        return Err(invalid(
            "Unknown trainer update sites for private fault instrumentation",
        ));
    }
    Ok(program)
}
fn run(
    root: &Path,
    destination: &Path,
    plan: &Plan,
    session: &ExecutionSession,
    original: Option<(&Path, &BTreeMap<String, String>)>,
) -> Result<Value> {
    let hash = annotations::digest(&read_regular(&root.join("plan.json"), MAX_FILE_BYTES)?);
    let policy = policy(plan)?;
    let validate = |path: &Path, epochs| state::validate_state(path, &plan.contract, epochs);
    let mut last = journal::scan_latest(root, &hash, initial(root, plan), &policy, validate)?;
    let recovered = last.epoch;
    let stage = Stage::new(destination)?;
    copy_files(&root.join("input"), &stage.path, &plan.source_files)?;
    for name in GENERATED {
        let h = plan
            .input_files
            .get(*name)
            .ok_or_else(|| invalid("Missing model adapter input"))?;
        journal::copy_file(&root.join("input"), &stage.path, name, h)?;
    }
    if last.epoch > 0 || policy.base_epochs > 0 {
        for name in PAYLOAD {
            journal::copy_file(
                &last.path,
                &stage.path,
                name,
                last.files
                    .get(*name)
                    .ok_or_else(|| invalid("Missing model checkpoint state"))?,
            )?;
        }
    }
    let loaded = checked_entry(&stage.path, "_model_epoch.nr")?;
    let mut stdout = String::new();
    for epoch in last.epoch + 1..=policy.epochs_this_run {
        fs::write(
            stage.path.join("_model-control.nstate"),
            control_bytes(1, epoch > 1 || policy.base_epochs > 0)?,
        )
        .map_err(io_error)?;
        let stop = std::env::var("NEURA_MODEL_EPOCH_FAULT").ok().as_deref()
            == Some(&format!("after-update:{epoch}"));
        let marker = stage.path.join("_model-update-observation.nstate");
        let observed = if stop {
            if marker.try_exists().map_err(io_error)? {
                return Err(invalid("Update observer already exists"));
            }
            Some(update_fault_program(&loaded)?)
        } else {
            None
        };
        let result = session.run(
            &loaded.source,
            observed.as_ref().unwrap_or(&loaded.program),
            epoch_limits(plan)?,
        );
        if stop
            && result.as_ref().is_err_and(|e| e.code == "NR-RUNTIME-014")
            && marker.try_exists().map_err(io_error)?
        {
            // The injected assert immediately follows the successful native
            // observation save. Bypass Drop to leave an actual crashed stage.
            std::process::exit(86);
        }
        stdout.push_str(
            &result
                .map_err(runtime_error)
                .map_err(|e| prepared_error(e, &stage.path, &root.join("input")))?,
        );
        if stdout.len() > 1024 * 1024 {
            return Err(invalid("Model output exceeds 1 MiB"));
        }
        live(root, plan)?;
        if let Some((source, _)) = original {
            validate_original(source, plan)?;
        }
        last =
            journal::commit_generation(root, &stage.path, &hash, &last, &policy, epoch, validate)?;
    }
    let checkpoint = read_regular(&last.path.join("checkpoint.json"), MAX_FILE_BYTES)?;
    new_file(&stage.path.join("checkpoint.json"), &checkpoint)?;
    live(root, plan)?;
    journal::scan_latest(root, &hash, initial(root, plan), &policy, validate)?;
    if let Some((source, _)) = original {
        validate_original(source, plan)?;
    }
    // Re-read payload at the boundary even if all epochs were already committed.
    state::validate_state(&stage.path, &plan.contract, plan.progress.completed_epochs)?;
    OpenOptions::new()
        .write(true)
        .open(stage.path.join("_model-control.nstate"))
        .and_then(|file| file.sync_all())
        .map_err(io_error)?;
    let receipt = Receipt {
        schema_version: 1,
        format: "neura-model-run".into(),
        runtime_binary_sha256: plan.runtime_binary_sha256.clone(),
        device: plan.device.clone(),
        limits: plan.limits,
        contract: plan.contract.clone(),
        source_files: plan.source_files.clone(),
        files: journal::inventory(&stage.path)?,
        progress: plan.progress.clone(),
        checkpoint_plan_sha256: hash,
        program_stdout: stdout,
    };
    new_file(&stage.path.join("model-run.json"), &json_bytes(&receipt)?)?;
    load_run(&stage.path)?;
    journal::fault("before-run", last.epoch);
    let output = journal::publish(stage)?;
    Ok(
        json!({"message_type":"model_checkpoint_trained","path":output,"checkpoint_dir":root,
        "progress":receipt.progress,"contract":receipt.contract,"device":receipt.device,
        "recovered_epochs_this_run":recovered,"recovery_boundary":journal::BOUNDARY}),
    )
}
fn start(options: &Options, resumed: bool) -> Result<Value> {
    let early = if !resumed || options.values.contains_key("--device") {
        Some(requested_session(options, DeviceRequest::Cpu)?)
    } else {
        None
    };
    let source = Path::new(&options.positional[0])
        .canonicalize()
        .map_err(io_error)?;
    journal::directory(&source)?;
    let parent = if resumed {
        Some(load_run(&source)?)
    } else {
        None
    };
    let session = match early {
        Some(s) => s,
        None => requested_session(
            options,
            saved_device_request(&parent.as_ref().unwrap().device)?,
        )?,
    };
    let destination = new_destination_outside(
        Path::new(&options.positional[1]),
        &source,
        "Model output must be outside source",
    )?;
    let checkpoint = options
        .values
        .get("--checkpoint-dir")
        .ok_or_else(|| cli("--checkpoint-dir is required"))?;
    let root = new_destination_outside(
        Path::new(checkpoint),
        &source,
        "Model journal must be outside source",
    )?;
    if root.starts_with(&destination) || destination.starts_with(&root) {
        return Err(invalid("Model journal/output must be disjoint"));
    }
    let source_files = if let Some(parent) = &parent {
        parent.source_files.clone()
    } else {
        sources(&source)?
    };
    if source_files.keys().any(|name| name.starts_with("parent/")) {
        return Err(invalid("parent/ is reserved for journal lineage"));
    }
    canonical_trainer(&source)?;
    declarations(&source)?;
    let limits = limits(options, parent.as_ref().map(|p| p.limits))?;
    // All model code is statically checked before probing any initialization.
    let stage = Stage::new(&root)?;
    let input = stage.path.join("input");
    fs::create_dir(&input).map_err(io_error)?;
    copy_files(&source, &input, &source_files)?;
    new_file(&input.join("_model_probe.nr"), PROBE.as_bytes())?;
    new_file(&input.join("_model_epoch.nr"), EPOCH.as_bytes())?;
    new_file(
        &input.join("_model-control.nstate"),
        &control_bytes(1, resumed)?,
    )?;
    let loaded =
        checked_entry(&input, "_model_probe.nr").map_err(|e| prepared_error(e, &input, &source))?;
    session
        .run(&loaded.source, &loaded.program, limits.execution())
        .map_err(runtime_error)
        .map_err(|e| prepared_error(e, &input, &source))?;
    let (_, columns, _) = declarations(&input)?;
    let mut contract = state::inspect_probe(&input.join("model-probe.nstate"), columns.clone(), 1)?;
    contract.train_rows = rows(&input, &columns, contract.batch)?;
    verify_bundle(&input, &contract).map_err(|e| prepared_error(e, &input, &source))?;
    let epochs = options.number(
        "--epochs",
        if resumed { 0 } else { contract.default_epochs },
    )?;
    let base = parent.as_ref().map_or(0, |p| p.progress.completed_epochs);
    let completed = base
        .checked_add(epochs)
        .filter(|v| *v <= 10000)
        .filter(|_| (1..=10000).contains(&epochs))
        .ok_or_else(|| invalid("Requested/total epochs must be in 1..10000"))?;
    let parent_hash = if let Some(parent) = &parent {
        if parent.contract != contract {
            return Err(invalid("Parent model contract changed"));
        }
        let p = input.join("parent");
        fs::create_dir(&p).map_err(io_error)?;
        copy_files(&source, &p, &parent.files)?;
        let receipt = read_regular(&source.join("model-run.json"), MAX_FILE_BYTES)?;
        new_file(&p.join("model-run.json"), &receipt)?;
        for name in PAYLOAD {
            journal::copy_file(&source, &input, name, &parent.files[*name])?;
        }
        Some(annotations::digest(&receipt))
    } else {
        None
    };
    fs::create_dir(stage.path.join("generations")).map_err(io_error)?;
    let plan = Plan {
        schema_version: 1,
        kind: KIND.into(),
        boundary: journal::BOUNDARY.into(),
        data_order: journal::DATA_ORDER.into(),
        rng: RNG_POLICY.into(),
        budget_policy: journal::BUDGET_POLICY.into(),
        runtime_binary_sha256: binary_sha256()?,
        device: session.info().clone(),
        device_sha256: journal::digest_json(session.info())?,
        limits,
        contract,
        source_files: source_files.clone(),
        input_files: journal::inventory(&input)?,
        progress: Progress {
            epochs_this_run: epochs,
            completed_epochs: completed,
            parent_receipt_sha256: parent_hash,
            device_override: resumed && options.values.contains_key("--device"),
        },
    };
    validate_plan(&stage.path, &plan)?;
    validate_original(&source, &plan)?;
    new_file(&stage.path.join("plan.json"), &json_bytes(&plan)?)?;
    journal::sync_directory(&input)?;
    let root = journal::publish(stage)?;
    let _lock = journal::WriterLock::acquire(&root)?;
    run(
        &root,
        &destination,
        &plan,
        &session,
        Some((&source, &source_files)),
    )
}
fn recover(options: &Options) -> Result<Value> {
    let early = if options.values.contains_key("--device") {
        Some(requested_session(options, DeviceRequest::Cpu)?)
    } else {
        None
    };
    let root = Path::new(&options.positional[0])
        .canonicalize()
        .map_err(io_error)?;
    journal::directory(&root)?;
    let destination = new_destination_outside(
        Path::new(&options.positional[1]),
        &root,
        "Recovery output must be outside journal",
    )?;
    let plan: Plan = read_json(&root.join("plan.json"))?;
    validate_plan(&root, &plan)?;
    let session = match early {
        Some(s) => s,
        None => requested_session(options, saved_device_request(&plan.device)?)?,
    };
    if session.info().selected != plan.device.selected
        || session.info().ordinal != plan.device.ordinal
    {
        return Err(invalid(
            "Recovery requires the journal's recorded backend and ordinal",
        ));
    }
    let _lock = journal::WriterLock::acquire(&root)?;
    live(&root, &plan)?;
    run(&root, &destination, &plan, &session, None)
}
pub(super) fn execute(args: &[String]) -> io::Result<u8> {
    if args.is_empty() || args.iter().any(|s| s == "--help" || s == "-h") {
        io::stdout().lock().write_all(HELP.as_bytes())?;
        return Ok(0);
    }
    let json_mode = args.iter().any(|s| s == "--json");
    let result = (|| -> Result<Value> {
        match args[0].as_str() {
            "train" | "resume" => start(
                &Options::parse(
                    &args[1..],
                    &[
                        "--epochs",
                        "--checkpoint-dir",
                        "--device",
                        "--max-steps",
                        "--max-total-elements",
                        "--max-matmul-work",
                    ],
                    2,
                )?,
                args[0] == "resume",
            ),
            "recover" => recover(&Options::parse(&args[1..], &["--device"], 2)?),
            _ => Err(cli("Unknown model command; see neura model --help")),
        }
    })();
    match result {
        Ok(value) => {
            if json_mode {
                writeln!(io::stdout().lock(), "{value}")?;
            } else {
                writeln!(
                    io::stdout().lock(),
                    "Модель обучена: {}\nЗавершено эпох: {}\nЖурнал: {}",
                    value["path"].as_str().unwrap_or(""),
                    value["progress"]["completed_epochs"],
                    value["checkpoint_dir"].as_str().unwrap_or("")
                )?;
            }
            Ok(0)
        }
        Err(error) => {
            crate::write_diagnostic(&error.diagnostic, json_mode, false)?;
            Ok(error.exit)
        }
    }
}
