//! Shared immutable checkpoint generations, with a generated-text adapter.
//! The only commit boundary
//! is a whole epoch: the language flushes its tail before returning to Rust.
//! Published generations and the input snapshot are never rewritten/cleaned.
use super::*;

const JOURNAL_VERSION: u32 = 1;
pub(super) const BOUNDARY: &str = "completed-epoch-empty-accumulator-v1";
pub(super) const DATA_ORDER: &str = "train-csv-file-order-repeat-from-start-v1";
pub(super) const RNG: &str = "initialization-only-no-stochastic-training-v1";
pub(super) const BUDGET_POLICY: &str = "equal-share-per-requested-epoch-v1";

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
    input_files: BTreeMap<String, String>,
    progress: TrainingProgress,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Checkpoint {
    pub(super) schema_version: u32,
    pub(super) boundary: String,
    pub(super) plan_sha256: String,
    #[serde(deserialize_with = "required_option")]
    pub(super) previous_checkpoint_sha256: Option<String>,
    pub(super) generation: usize,
    pub(super) completed_epochs_this_run: usize,
    pub(super) completed_epochs: usize,
    pub(super) completed_updates: usize,
    pub(super) completed_train_rows_this_run: usize,
    pub(super) pending_microbatches: usize,
    pub(super) files: BTreeMap<String, String>,
}

fn invalid(message: impl Into<String>) -> Failure {
    problem("NR-TEXT-114", message)
}
fn journal<T>(result: Result<T>) -> Result<T> {
    result.map_err(|error| invalid(error.diagnostic.message.clone()))
}
pub(super) fn digest_json(value: &impl Serialize) -> Result<String> {
    Ok(annotations::digest(
        &serde_json::to_vec(value).map_err(data_error)?,
    ))
}
pub(super) fn directory(path: &Path) -> Result<()> {
    let meta = fs::symlink_metadata(path).map_err(|e| io_at("inspect directory", path, e))?;
    if !meta.is_dir() || meta.file_type().is_symlink() {
        return Err(invalid(format!(
            "Expected checkpoint directory without a symlink: {}",
            path.display()
        )));
    }
    Ok(())
}
pub(super) fn inventory(root: &Path) -> Result<BTreeMap<String, String>> {
    // Recovery accepts the exact complete inventory, including unused sources.
    // It never follows links, and bounds traversal before allocating payloads.
    fn visit(
        root: &Path,
        dir: &Path,
        depth: usize,
        entries: &mut usize,
        files: &mut BTreeMap<String, String>,
    ) -> Result<()> {
        directory(dir)?;
        if depth > 32 {
            return Err(invalid(
                "Checkpoint inventory exceeds directory depth limit",
            ));
        }
        for entry in fs::read_dir(dir).map_err(|e| io_at("enumerate inventory", dir, e))? {
            let entry = entry.map_err(|e| io_at("read inventory entry", dir, e))?;
            *entries += 1;
            if *entries > 256 {
                return Err(invalid("Checkpoint inventory exceeds 256 entries"));
            }
            let meta = fs::symlink_metadata(entry.path())
                .map_err(|e| io_at("inspect inventory entry", &entry.path(), e))?;
            if meta.file_type().is_symlink() {
                return Err(invalid("Checkpoint inventory contains a symlink"));
            }
            if meta.is_dir() {
                visit(root, &entry.path(), depth + 1, entries, files)?;
            } else {
                let name = entry
                    .path()
                    .strip_prefix(root)
                    .map_err(data_error)?
                    .to_string_lossy()
                    .replace('\\', "/");
                let cap = if matches!(
                    name.as_str(),
                    "model.safetensors" | "optimizer.nstate" | "training.nstate"
                ) {
                    MAX_WEIGHT_BYTES
                } else {
                    MAX_FILE_BYTES
                };
                files.insert(
                    name,
                    annotations::digest(&read_regular(&entry.path(), cap)?),
                );
                if files.len() > 74 {
                    return Err(invalid("Checkpoint inventory exceeds 74 files"));
                }
            }
        }
        Ok(())
    }
    let mut files = BTreeMap::new();
    visit(root, root, 0, &mut 0, &mut files)?;
    Ok(files)
}

/// Keep the lock inode/file forever; removing a lock after unlock races another
/// opener. OS handles release the lock even on kill/exit, with no stale PID test.
pub(super) struct WriterLock {
    _file: File,
}
impl WriterLock {
    pub(super) fn acquire(root: &Path) -> Result<Self> {
        let path = root.join(".writer-lock");
        if let Ok(meta) = fs::symlink_metadata(&path)
            && (!meta.is_file() || meta.file_type().is_symlink())
        {
            return Err(invalid("Invalid checkpoint writer lock"));
        }
        let mut options = OpenOptions::new();
        options.read(true).write(true).create(true).truncate(false);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            options.share_mode(0);
        }
        let file = options.open(&path).map_err(|_| {
            invalid("Checkpoint journal is locked by another process or cannot be locked")
        })?;
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            unsafe extern "C" {
                fn flock(fd: i32, operation: i32) -> i32;
            }
            if unsafe { flock(file.as_raw_fd(), 2 | 4) } != 0 {
                return Err(invalid("Checkpoint journal is locked by another process"));
            }
        }
        #[cfg(not(any(windows, unix)))]
        return Err(invalid(
            "Checkpoint locking is supported on Windows and Unix only",
        ));
        Ok(Self { _file: file })
    }
}

pub(super) fn sync_directory(path: &Path) -> Result<()> {
    #[cfg(unix)]
    File::open(path)
        .and_then(|file| file.sync_all())
        .map_err(|e| io_at("synchronize directory", path, e))?;
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}
pub(super) fn publish(stage: Stage) -> Result<PathBuf> {
    sync_directory(&stage.path)?;
    let output = stage.publish()?;
    sync_directory(output.parent().expect("publication has parent"))?;
    Ok(output)
}
pub(super) fn fault(phase: &str, generation: usize) {
    if std::env::var("NEURA_CHECKPOINT_FAULT").ok().as_deref()
        == Some(&format!("{phase}:{generation}"))
    {
        // Deliberately bypass Drop. This simulates process death, including the
        // unpublished stage; the next process must ignore that stage itself.
        std::process::exit(86);
    }
}
pub(super) fn copy_file(source: &Path, target: &Path, name: &str, hash: &str) -> Result<()> {
    let cap = if matches!(
        name,
        "model.safetensors" | "optimizer.nstate" | "training.nstate"
    ) {
        MAX_WEIGHT_BYTES
    } else {
        MAX_FILE_BYTES
    };
    let bytes = read_regular(&source.join(name), cap)?;
    if annotations::digest(&bytes) != hash {
        return Err(invalid(format!("Checkpoint fingerprint mismatch: {name}")));
    }
    if let Some(parent) = target.join(name).parent() {
        fs::create_dir_all(parent).map_err(|e| io_at("create copy parent", parent, e))?;
    }
    new_file(&target.join(name), &bytes)
}
fn epoch_limits(plan: &Plan) -> Result<ExecutionLimits> {
    let epochs = plan.progress.epochs_this_run as u64;
    let limits = ExecutionLimits {
        max_steps: plan.limits.max_steps / epochs,
        max_total_elements: plan.limits.max_total_elements / epochs,
        max_matmul_work: plan.limits.max_matmul_work / epochs,
    };
    if limits.max_steps == 0 || limits.max_total_elements == 0 || limits.max_matmul_work == 0 {
        return Err(invalid(
            "Execution budgets must allow a positive equal share for every requested epoch",
        ));
    }
    Ok(limits)
}
fn validate_plan(root: &Path, plan: &Plan) -> Result<VerifiedDataset> {
    if plan.schema_version != JOURNAL_VERSION
        || plan.kind != "neura-text-checkpoint-journal"
        || plan.boundary != BOUNDARY
        || plan.data_order != DATA_ORDER
        || plan.rng != RNG
        || plan.budget_policy != BUDGET_POLICY
        || plan.runtime_binary_sha256 != binary_sha256()?
        || plan.device_sha256 != digest_json(&plan.device)?
        || !(1..=10_000).contains(&plan.progress.epochs_this_run)
        || !(plan.progress.epochs_this_run..=10_000).contains(&plan.progress.completed_epochs)
        || plan.progress.checkpoint_contract_version != 1
    {
        return Err(invalid(
            "Unsupported or incompatible checkpoint journal version, executable, device, progress or deterministic contract",
        ));
    }
    neura_runtime::validate_device_info(&plan.device).map_err(runtime_error)?;
    epoch_limits(plan)?;
    let input = root.join("input");
    if inventory(&input)? != plan.input_files {
        return Err(invalid(
            "Checkpoint input code/data/settings/state inventory mismatch",
        ));
    }
    let verified = verify_dataset(&input)?;
    if !exact_generated_code(&input, &verified)? {
        return Err(invalid(
            "Recovery requires the exact versioned generated trainer",
        ));
    }
    let previous = plan.progress.completed_epochs - plan.progress.epochs_this_run;
    if previous == 0 {
        if plan.progress.parent_run_id.is_some()
            || plan.progress.parent_receipt_sha256.is_some()
            || plan.progress.parent_device.is_some()
            || plan.progress.device_override
            || plan.progress.epochs_this_run != verified.settings.epochs
            || plan.input_files.contains_key("model.safetensors")
            || plan.input_files.contains_key("optimizer.nstate")
            || plan.input_files.contains_key("run.json")
        {
            return Err(invalid(
                "Fresh checkpoint journal has inconsistent lineage or initial state",
            ));
        }
        validate_control(&input, verified.settings.epochs, false)?;
    } else {
        let (parent, _, _) = load_run(&input)?;
        if parent.progress.as_ref().map(|p| p.completed_epochs) != Some(previous)
            || plan.progress.parent_run_id.as_ref() != Some(&parent.run_id)
            || plan.progress.parent_receipt_sha256.as_ref()
                != Some(&annotations::digest(&read_regular(
                    &input.join("run.json"),
                    MAX_FILE_BYTES,
                )?))
            || digest_json(&plan.progress.parent_device)? != digest_json(&Some(&parent.device))?
            || (!plan.progress.device_override
                && (parent.device.selected != plan.device.selected
                    || parent.device.ordinal != plan.device.ordinal))
        {
            return Err(invalid(
                "Checkpoint journal parent lineage or device policy mismatch",
            ));
        }
    }
    directory(&root.join("generations"))?;
    Ok(verified)
}

fn validate_live_plan(root: &Path, plan: &Plan) -> Result<VerifiedDataset> {
    let current: Plan = read_json(&root.join("plan.json"))?;
    if digest_json(&current)? != digest_json(plan)? {
        return Err(invalid("Checkpoint plan changed during execution"));
    }
    validate_plan(root, plan)
}

pub(super) fn start(options: &Options, resumed: bool) -> Result<Value> {
    let early = if !resumed || options.values.contains_key("--device") {
        Some(requested_session(options, DeviceRequest::Cpu)?)
    } else {
        None
    };
    let source = Path::new(&options.positional[0])
        .canonicalize()
        .map_err(io_error)?;
    let (parent, verified) = if resumed {
        let (parent, verified, _) = load_run(&source)?;
        if parent.progress.is_none() {
            return Err(invalid("Checkpoint resume requires generated progress"));
        }
        (Some(parent), verified)
    } else {
        (None, verify_dataset(&source)?)
    };
    if !exact_generated_code(&source, &verified)? {
        return Err(invalid(
            "Checkpoint training requires the exact generated trainer; edited programs can use ordinary text train",
        ));
    }
    let epochs = if resumed {
        options.number("--epochs", 0usize)?
    } else {
        verified.settings.epochs
    };
    let previous = parent
        .as_ref()
        .and_then(|p| p.progress.as_ref())
        .map_or(0, |p| p.completed_epochs);
    let completed = previous
        .checked_add(epochs)
        .filter(|total| *total <= 10_000)
        .filter(|_| (1..=10_000).contains(&epochs))
        .ok_or_else(|| invalid("Requested/total checkpoint epochs must be in 1..10000"))?;
    if !resumed {
        validate_control(&source, epochs, false)?;
    }
    let session = match early {
        Some(s) => s,
        None => requested_session(
            options,
            saved_device_request(&parent.as_ref().expect("parent exists").device)?,
        )?,
    };
    let destination = new_destination_outside(
        Path::new(&options.positional[1]),
        &source,
        "Run destination must be outside its source",
    )?;
    let root = new_destination_outside(
        Path::new(&options.values["--checkpoint-dir"]),
        &source,
        "Checkpoint directory must be outside its source",
    )?;
    if root.starts_with(&destination) || destination.starts_with(&root) {
        return Err(invalid("Checkpoint and run destinations must be disjoint"));
    }
    let stage = Stage::new(&root)?;
    let input = stage.path.join("input");
    fs::create_dir(&input).map_err(|e| io_at("create journal input", &input, e))?;
    copy_snapshot(&source, &input, &verified)?;
    let original_control = read_regular(&source.join(CONTROL_FILE), MAX_FILE_BYTES)?;
    new_file(&input.join(CONTROL_FILE), &original_control)?;
    if let Some(parent) = &parent {
        verify_run_hashes(&source, parent)?;
        for (name, hash) in &parent.files {
            if !input.join(name).try_exists().map_err(io_error)? {
                copy_file(&source, &input, name, hash)?;
            }
        }
        new_file(
            &input.join("run.json"),
            &read_regular(&source.join("run.json"), MAX_FILE_BYTES)?,
        )?;
    }
    fs::create_dir(stage.path.join("generations")).map_err(|e| {
        io_at(
            "create generations directory",
            &stage.path.join("generations"),
            e,
        )
    })?;
    let plan = Plan {
        schema_version: 1,
        kind: "neura-text-checkpoint-journal".into(),
        boundary: BOUNDARY.into(),
        data_order: DATA_ORDER.into(),
        rng: RNG.into(),
        budget_policy: BUDGET_POLICY.into(),
        runtime_binary_sha256: binary_sha256()?,
        device: session.info().clone(),
        device_sha256: digest_json(session.info())?,
        limits: training_limits(options, parent.as_ref().map(|p| p.limits))?,
        input_files: inventory(&input)?,
        progress: TrainingProgress {
            checkpoint_contract_version: 1,
            epochs_this_run: epochs,
            completed_epochs: completed,
            parent_run_id: parent.as_ref().map(|p| p.run_id.clone()),
            parent_receipt_sha256: if resumed {
                Some(annotations::digest(&read_regular(
                    &input.join("run.json"),
                    MAX_FILE_BYTES,
                )?))
            } else {
                None
            },
            parent_device: parent.as_ref().map(|p| p.device.clone()),
            device_override: resumed && options.values.contains_key("--device"),
        },
    };
    journal(validate_plan(&stage.path, &plan))?;
    // The original source is checked against the complete input immediately
    // before making the self-contained journal durable, and again at success.
    validate_source(&source, &plan)?;
    new_file(&stage.path.join("plan.json"), &json_bytes(&plan)?)?;
    sync_directory(&input)?;
    sync_directory(&stage.path.join("generations"))?;
    let root = publish(stage)?;
    let _lock = WriterLock::acquire(&root)?;
    run(
        &root,
        &destination,
        &plan,
        &verified,
        &session,
        Some(&source),
    )
}

fn validate_source(source: &Path, plan: &Plan) -> Result<()> {
    for (name, hash) in &plan.input_files {
        if annotations::digest(&read_regular(
            &source.join(name),
            if matches!(name.as_str(), "model.safetensors" | "optimizer.nstate") {
                MAX_WEIGHT_BYTES
            } else {
                MAX_FILE_BYTES
            },
        )?) != *hash
        {
            return Err(invalid(format!(
                "Source changed during checkpoint training: {name}"
            )));
        }
    }
    let code = code_files(source)?;
    if code.len()
        != plan
            .input_files
            .keys()
            .filter(|n| n.ends_with(".nr"))
            .count()
        || code
            .iter()
            .any(|(n, b)| plan.input_files.get(n) != Some(&annotations::digest(b)))
    {
        return Err(invalid(
            "Source inventory changed during checkpoint training",
        ));
    }
    Ok(())
}

pub(super) fn recover(options: &Options) -> Result<Value> {
    let early = if options.values.contains_key("--device") {
        Some(requested_session(options, DeviceRequest::Cpu)?)
    } else {
        None
    };
    let root = Path::new(&options.positional[0])
        .canonicalize()
        .map_err(io_error)?;
    directory(&root)?;
    let destination = new_destination_outside(
        Path::new(&options.positional[1]),
        &root,
        "Recovery destination must be outside its checkpoint journal",
    )?;
    let _lock = WriterLock::acquire(&root)?;
    let plan: Plan = journal(read_json(&root.join("plan.json")))?;
    let verified = journal(validate_plan(&root, &plan))?;
    let session = match early {
        Some(s) => s,
        None => requested_session(options, saved_device_request(&plan.device)?)?,
    };
    if session.info().selected != plan.device.selected
        || session.info().ordinal != plan.device.ordinal
    {
        return Err(invalid(
            "Recovery must use the journal's recorded backend and ordinal; start a separate completed-run resume to change device",
        ));
    }
    run(&root, &destination, &plan, &verified, &session, None)
}

pub(super) struct Latest {
    pub(super) epoch: usize,
    pub(super) hash: Option<String>,
    pub(super) path: PathBuf,
    pub(super) files: BTreeMap<String, String>,
}

/// Workflow adapters supply the independently verified deterministic schedule
/// and a validator for their native payload. Publication, chain traversal and
/// counter checks remain identical for text and custom-model training.
pub(super) struct GenerationPolicy {
    pub(super) epochs_this_run: usize,
    pub(super) base_epochs: usize,
    pub(super) rows_per_epoch: usize,
    pub(super) updates_per_epoch: usize,
    pub(super) required_files: Vec<String>,
}
impl GenerationPolicy {
    fn validate(&self) -> Result<()> {
        if self.epochs_this_run == 0
            || self.rows_per_epoch == 0
            || self.updates_per_epoch == 0
            || self.required_files.is_empty()
            || self.required_files.len() > 74
            || self.required_files.iter().any(|name| {
                name.is_empty()
                    || name == "checkpoint.json"
                    || name.contains('\\')
                    || name.contains(':')
                    || !Path::new(name)
                        .components()
                        .all(|part| matches!(part, Component::Normal(_)))
            })
            || self.required_files.iter().collect::<HashSet<_>>().len() != self.required_files.len()
        {
            return Err(invalid("Invalid checkpoint generation policy"));
        }
        self.counters(self.epochs_this_run)?;
        Ok(())
    }

    fn counters(&self, epoch: usize) -> Result<(usize, usize, usize)> {
        if epoch > self.epochs_this_run {
            return Err(invalid("Checkpoint epoch exceeds the recorded schedule"));
        }
        let epochs = self
            .base_epochs
            .checked_add(epoch)
            .ok_or_else(|| invalid("Checkpoint epoch counter overflow"))?;
        let updates = epochs
            .checked_mul(self.updates_per_epoch)
            .ok_or_else(|| invalid("Checkpoint optimizer counter overflow"))?;
        let rows = epoch
            .checked_mul(self.rows_per_epoch)
            .ok_or_else(|| invalid("Checkpoint row counter overflow"))?;
        Ok((epochs, updates, rows))
    }
}

fn text_policy(plan: &Plan, verified: &VerifiedDataset) -> GenerationPolicy {
    GenerationPolicy {
        epochs_this_run: plan.progress.epochs_this_run,
        base_epochs: plan.progress.completed_epochs - plan.progress.epochs_this_run,
        rows_per_epoch: verified.manifest.counts.train_rows,
        updates_per_epoch: verified
            .manifest
            .counts
            .train_rows
            .div_ceil(verified.settings.batch)
            .div_ceil(verified.settings.accumulation_steps),
        required_files: if verified.settings.recipe == Recipe::Adamw {
            vec!["model.safetensors".into(), "optimizer.nstate".into()]
        } else {
            vec!["model.safetensors".into()]
        },
    }
}

fn latest(root: &Path, plan: &Plan, verified: &VerifiedDataset) -> Result<Latest> {
    let plan_hash = annotations::digest(&read_regular(&root.join("plan.json"), MAX_FILE_BYTES)?);
    scan_latest(
        root,
        &plan_hash,
        Latest {
            epoch: 0,
            hash: None,
            path: root.join("input"),
            files: plan.input_files.clone(),
        },
        &text_policy(plan, verified),
        |path, total_epochs| {
            validate_weights(path, verified.manifest.classes.len())?;
            validate_checkpoint(path, verified, total_epochs)
        },
    )
}

pub(super) fn scan_latest(
    root: &Path,
    plan_hash: &str,
    initial: Latest,
    policy: &GenerationPolicy,
    validate_payload: impl Fn(&Path, usize) -> Result<()>,
) -> Result<Latest> {
    policy.validate()?;
    if initial.epoch != 0 || initial.hash.is_some() || !valid_digest(plan_hash) {
        return Err(invalid("Invalid initial checkpoint or plan digest"));
    }
    directory(&root.join("generations"))?;
    let mut names = Vec::new();
    let mut entries = 0;
    for entry in fs::read_dir(root.join("generations"))
        .map_err(|e| io_at("enumerate generations", &root.join("generations"), e))?
    {
        let entry =
            entry.map_err(|e| io_at("read generation entry", &root.join("generations"), e))?;
        entries += 1;
        if entries > 30_000 {
            return Err(invalid(
                "Checkpoint generation inventory exceeds 30000 entries",
            ));
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        directory(&entry.path())?;
        if name.starts_with(".neura-text-") {
            continue;
        }
        names.push(name);
    }
    names.sort();
    if names.len() > policy.epochs_this_run {
        return Err(invalid("Too many published checkpoint generations"));
    }
    let mut result = initial;
    let required: HashSet<&str> = policy.required_files.iter().map(String::as_str).collect();
    for (index, name) in names.iter().enumerate() {
        let epoch = index + 1;
        if *name != format!("generation-{epoch:06}") {
            return Err(invalid(
                "Checkpoint generations must be contiguous and canonically named",
            ));
        }
        let path = root.join("generations").join(name);
        let bytes = read_regular(&path.join("checkpoint.json"), MAX_FILE_BYTES)?;
        let checkpoint: Checkpoint = serde_json::from_slice(&bytes).map_err(data_error)?;
        let mut expected_files = inventory(&path)?;
        expected_files.remove("checkpoint.json");
        let (completed_epochs, completed_updates, completed_train_rows_this_run) =
            policy.counters(epoch)?;
        if checkpoint.schema_version != 1
            || checkpoint.boundary != BOUNDARY
            || checkpoint.plan_sha256 != plan_hash
            || checkpoint.previous_checkpoint_sha256 != result.hash
            || checkpoint.generation != epoch
            || checkpoint.completed_epochs_this_run != epoch
            || checkpoint.completed_epochs != completed_epochs
            || checkpoint.completed_updates != completed_updates
            || checkpoint.completed_train_rows_this_run != completed_train_rows_this_run
            || checkpoint.pending_microbatches != 0
            || checkpoint.files != expected_files
            || checkpoint
                .files
                .keys()
                .map(String::as_str)
                .collect::<HashSet<_>>()
                != required
        {
            return Err(invalid(format!(
                "Invalid committed checkpoint generation {epoch}: version, hashes, progress, state or inventory"
            )));
        }
        validate_payload(&path, completed_epochs)?;
        result = Latest {
            epoch,
            hash: Some(annotations::digest(&bytes)),
            path,
            files: checkpoint.files,
        };
    }
    Ok(result)
}

fn validate_weights(path: &Path, classes: usize) -> Result<()> {
    // SGD has no optimizer tree to validate its parameters against. Load via
    // native safetensors validation during prediction, and reject invalid
    // shape/nonfinite raw values here before any training is attempted.
    let bytes = read_regular(&path.join("model.safetensors"), MAX_WEIGHT_BYTES)?;
    let length = bytes
        .get(..8)
        .and_then(|b| <[u8; 8]>::try_from(b).ok())
        .map(u64::from_le_bytes)
        .and_then(|n| usize::try_from(n).ok())
        .filter(|n| *n <= 1024 * 1024)
        .ok_or_else(|| invalid("Invalid checkpoint weight header"))?;
    let start = 8 + length;
    let header: BTreeMap<String, Value> = serde_json::from_slice(
        bytes
            .get(8..start)
            .ok_or_else(|| invalid("Torn checkpoint weights"))?,
    )
    .map_err(data_error)?;
    if header.len() != 2 {
        return Err(invalid("Unexpected checkpoint weight inventory"));
    }
    let mut offset = 0;
    for (name, shape) in [("tuple.0", vec![256, classes]), ("tuple.1", vec![classes])] {
        let tensor = header
            .get(name)
            .ok_or_else(|| invalid("Missing checkpoint weight tensor"))?;
        let count: usize = shape.iter().product();
        if tensor["dtype"] != "F32"
            || tensor["shape"] != json!(shape)
            || tensor["data_offsets"] != json!([offset, offset + count * 4])
        {
            return Err(invalid("Invalid checkpoint weight shape or offsets"));
        }
        let data = bytes
            .get(start + offset..start + offset + count * 4)
            .ok_or_else(|| invalid("Torn checkpoint weight data"))?;
        if data
            .as_chunks::<4>()
            .0
            .iter()
            .any(|b| !f32::from_le_bytes(*b).is_finite())
        {
            return Err(invalid("Nonfinite checkpoint weights"));
        }
        offset += count * 4;
    }
    if bytes.len() != start + offset {
        return Err(invalid("Unexpected trailing checkpoint weight data"));
    }
    Ok(())
}

fn commit(
    root: &Path,
    work: &Path,
    plan: &Plan,
    verified: &VerifiedDataset,
    latest: &Latest,
    epoch: usize,
) -> Result<Latest> {
    let plan_hash = annotations::digest(&read_regular(&root.join("plan.json"), MAX_FILE_BYTES)?);
    commit_generation(
        root,
        work,
        &plan_hash,
        latest,
        &text_policy(plan, verified),
        epoch,
        |path, total_epochs| {
            validate_weights(path, verified.manifest.classes.len())?;
            validate_checkpoint(path, verified, total_epochs)
        },
    )
}

pub(super) fn commit_generation(
    root: &Path,
    work: &Path,
    plan_hash: &str,
    latest: &Latest,
    policy: &GenerationPolicy,
    epoch: usize,
    validate_payload: impl Fn(&Path, usize) -> Result<()>,
) -> Result<Latest> {
    policy.validate()?;
    if epoch == 0
        || latest.epoch.checked_add(1) != Some(epoch)
        || (latest.epoch == 0) != latest.hash.is_none()
        || !valid_digest(plan_hash)
    {
        return Err(invalid(
            "Checkpoint publication must advance one generation",
        ));
    }
    let (completed_epochs, completed_updates, completed_train_rows_this_run) =
        policy.counters(epoch)?;
    fault("before-generation", epoch);
    let destination = root
        .join("generations")
        .join(format!("generation-{epoch:06}"));
    let stage = Stage::new(&destination)?;
    let mut files = BTreeMap::new();
    for name in &policy.required_files {
        let bytes = read_regular(&work.join(name), MAX_WEIGHT_BYTES)?;
        if let Some(parent) = stage.path.join(name).parent() {
            fs::create_dir_all(parent).map_err(|e| io_at("create generation parent", parent, e))?;
        }
        new_file(&stage.path.join(name), &bytes)?;
        files.insert(name.clone(), annotations::digest(&bytes));
    }
    fault("after-state", epoch);
    let checkpoint = Checkpoint {
        schema_version: 1,
        boundary: BOUNDARY.into(),
        plan_sha256: plan_hash.into(),
        previous_checkpoint_sha256: latest.hash.clone(),
        generation: epoch,
        completed_epochs_this_run: epoch,
        completed_epochs,
        completed_updates,
        completed_train_rows_this_run,
        pending_microbatches: 0,
        files,
    };
    validate_payload(&stage.path, completed_epochs)?;
    let bytes = json_bytes(&checkpoint)?;
    new_file(&stage.path.join("checkpoint.json"), &bytes)?;
    let path = publish(stage)?;
    fault("after-generation", epoch);
    Ok(Latest {
        epoch,
        hash: Some(annotations::digest(&bytes)),
        path,
        files: checkpoint.files,
    })
}

fn run(
    root: &Path,
    destination: &Path,
    plan: &Plan,
    verified: &VerifiedDataset,
    session: &ExecutionSession,
    original: Option<&Path>,
) -> Result<Value> {
    let mut last = journal(latest(root, plan, verified))?;
    let recovered_epochs = last.epoch;
    let stage = Stage::new(destination)?;
    let mut files = copy_snapshot(&root.join("input"), &stage.path, verified)?;
    if files
        .iter()
        .any(|(name, hash)| plan.input_files.get(name) != Some(hash))
    {
        return Err(invalid("Checkpoint input changed while being copied"));
    }
    if last.epoch > 0 || plan.progress.parent_run_id.is_some() {
        for name in ["model.safetensors", "optimizer.nstate"] {
            if name == "optimizer.nstate" && verified.settings.recipe == Recipe::Sgd {
                continue;
            }
            let hash = last
                .files
                .get(name)
                .ok_or_else(|| invalid("Checkpoint state inventory is incomplete"))?;
            copy_file(&last.path, &stage.path, name, hash)?;
        }
    }
    let loaded = checked_program(&stage.path)?;
    validate_io(&loaded, &stage.path)?;
    let started = Instant::now();
    let mut stdout = String::new();
    let mut training_elapsed_ms = 0.0;
    for epoch in last.epoch + 1..=plan.progress.epochs_this_run {
        let resumed = epoch > 1 || plan.progress.parent_run_id.is_some();
        // This private control file is expendable; only generations commit.
        fs::write(stage.path.join(CONTROL_FILE), control_bytes(1, resumed)?)
            .map_err(|e| io_at("write epoch control", &stage.path.join(CONTROL_FILE), e))?;
        validate_control(&stage.path, 1, resumed)?;
        session.synchronize().map_err(runtime_error)?;
        let start = Instant::now();
        stdout.push_str(
            &session
                .run(&loaded.source, &loaded.program, epoch_limits(plan)?)
                .map_err(runtime_error)?,
        );
        training_elapsed_ms += start.elapsed().as_secs_f64() * 1000.0;
        if stdout.len() > 1024 * 1024 {
            return Err(invalid("Checkpoint program output exceeds 1 MiB"));
        }
        journal(validate_live_plan(root, plan))?;
        if let Some(source) = original {
            validate_source(source, plan)?;
        }
        last = commit(root, &stage.path, plan, verified, &last, epoch)?;
    }
    // Also handles death after the last checkpoint but before run publication.
    fs::write(
        stage.path.join(CONTROL_FILE),
        control_bytes(
            plan.progress.epochs_this_run,
            plan.progress.parent_run_id.is_some(),
        )?,
    )
    .map_err(|e| io_at("write completed control", &stage.path.join(CONTROL_FILE), e))?;
    OpenOptions::new()
        .write(true)
        .open(stage.path.join(CONTROL_FILE))
        .and_then(|f| f.sync_all())
        .map_err(|e| {
            io_at(
                "synchronize completed control",
                &stage.path.join(CONTROL_FILE),
                e,
            )
        })?;
    let checkpoint_bytes = read_regular(&last.path.join("checkpoint.json"), MAX_FILE_BYTES)?;
    new_file(&stage.path.join("checkpoint.json"), &checkpoint_bytes)?;
    for name in [
        CONTROL_FILE,
        "model.safetensors",
        "optimizer.nstate",
        "checkpoint.json",
    ] {
        if name == "optimizer.nstate" && verified.settings.recipe == Recipe::Sgd {
            continue;
        }
        files.insert(
            name.into(),
            annotations::digest(&read_regular(&stage.path.join(name), MAX_WEIGHT_BYTES)?),
        );
    }
    let train_metrics = evaluate_split(
        &stage.path,
        &verified.manifest,
        &loaded,
        "train",
        plan.limits.execution(),
        session,
    )?;
    let validation_metrics = evaluate_split(
        &stage.path,
        &verified.manifest,
        &loaded,
        "validation",
        plan.limits.execution(),
        session,
    )?;
    let mut receipt = RunReceipt {
        schema_version: 5,
        workflow_version: VERSION.into(),
        neura_version: env!("CARGO_PKG_VERSION").into(),
        runtime_binary_sha256: plan.runtime_binary_sha256.clone(),
        device: plan.device.clone(),
        run_id: String::new(),
        files,
        generation_settings: verified.settings.clone(),
        program_edited: false,
        progress: Some(plan.progress.clone()),
        limits: plan.limits,
        inference_batch: EVALUATION_BATCH,
        train_metrics,
        validation_metrics,
        program_stdout: stdout,
    };
    journal(validate_live_plan(root, plan))?;
    journal(latest(root, plan, verified))?;
    if let Some(source) = original {
        validate_source(source, plan)?;
    }
    verify_run_hashes(&stage.path, &receipt)?;
    validate_progress(&stage.path, &receipt, verified)?;
    receipt.run_id = receipt_id(&receipt)?;
    new_file(&stage.path.join("run.json"), &json_bytes(&receipt)?)?;
    fault("before-run", last.epoch);
    let output = publish(stage)?;
    Ok(
        json!({"message_type":"text_checkpoint_trained", "path":output, "run_id":receipt.run_id,
        "checkpoint_dir":root, "recovered_epochs_this_run":recovered_epochs, "recovery_boundary":BOUNDARY,
        "progress":receipt.progress, "device":receipt.device, "train":receipt.train_metrics,
        "validation":receipt.validation_metrics, "optimizer_state_saved":receipt.files.contains_key("optimizer.nstate"),
        "program_edited":false, "device_override":plan.progress.device_override,
        "training_elapsed_ms":training_elapsed_ms, "elapsed_ms":started.elapsed().as_secs_f64()*1000.0,
        "training_timing_scope":"synchronized_epoch_executions_excluding_checkpoint_io", "test_evaluated":false}),
    )
}
