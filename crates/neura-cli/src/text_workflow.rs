//! A bounded text-classification workflow. The model is an ordinary editable
//! Neura program; Rust prepares data, verifies artifacts and computes metrics.
use neura_core::{CheckStatus, Diagnostic, LoadedProgram, ast::*};
use neura_data::{
    CsvDataset,
    annotations::{self, Annotation, Origin, ReviewStatus, SampleKind, Target},
    text::{self, PrepareConfig, TextManifest, TextSplit},
};
use neura_runtime::{DeviceInfo, DeviceRequest, ExecutionLimits, ExecutionSession, TensorData};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Component, Path, PathBuf},
    time::Instant,
};

#[path = "checkpoint_journal.rs"]
mod checkpoint_journal;

#[path = "custom_model.rs"]
mod custom_model;

pub fn execute_model(args: &[String]) -> io::Result<u8> {
    custom_model::execute(args)
}

const HELP: &str = "Neura: текстовая разметка → программа → модель\n\n  neura text prepare <labels.json> <new-prepared-dir> [--seed 42] [--validation-percent 20] [--test-percent 20] [--recipe adamw|sgd] [--init-seed 42] [--epochs 80] [--batch 32] [--accumulate 1] [--lr 0.03] [--json]\n  neura text train <prepared-dir> <new-run-dir> [--device cpu|auto|cuda|cuda:N] [--max-steps 10000000] [--max-total-elements 2000000000] [--max-matmul-work 100000000000] [--json]\n  neura text resume <run-dir> <new-run-dir> --epochs N [--device cpu|auto|cuda|cuda:N] [--max-steps N] [--max-total-elements N] [--max-matmul-work N] [--json]\n  neura text evaluate <run-dir> [--split validation|test] [--device cpu|auto|cuda|cuda:N] [--json]\n  neura text suggest <run-dir> <target-project.json> <new-proposals.jsonl> [--device cpu|auto|cuda|cuda:N] [--json]\n\nОбучение и predict выполняют обычный main.nr. Изменяйте программу в prepared-папке.\nTrain по умолчанию использует CPU; evaluate/suggest — сохранённое фактическое устройство. Явный --device переопределяет его и отражается в отчёте.\nTrain создаёт новый снимок; evaluate по умолчанию использует test. Предложения требуют проверки человеком.\n";
const MAX_FILE_BYTES: usize = 8 * 1024 * 1024;
const MAX_CODE_BYTES: usize = 4 * 1024 * 1024;
const MAX_WEIGHT_BYTES: usize = 64 * 1024 * 1024;
const EVALUATION_BATCH: usize = 64;
const VERSION: &str = "neura-text-v5";
const CONTROL_FILE: &str = "training-control.nstate";
const CHECKPOINT_HELP: &str = "\nВосстановление после сбоя (точный generated trainer, граница полной эпохи):\n  neura text train <prepared-dir> <new-run-dir> --checkpoint-dir <new-journal-dir> [обычные train options]\n  neura text resume <run-dir> <new-run-dir> --epochs N --checkpoint-dir <new-journal-dir> [обычные resume options]\n  neura text recover <journal-dir> <new-run-dir> [--device cpu|auto|cuda|cuda:N] [--json]\nJournal сохраняется и после ошибки; recover завершает исходное число эпох на сохранённом backend.\n";

struct Failure {
    diagnostic: Diagnostic,
    exit: u8,
}
type Result<T> = std::result::Result<T, Failure>;
fn problem(code: &str, message: impl Into<String>) -> Failure {
    Failure {
        diagnostic: Diagnostic::external(code, "load", message),
        exit: 1,
    }
}
fn cli(message: impl Into<String>) -> Failure {
    Failure {
        diagnostic: Diagnostic::external("NR-CLI-001", "cli", message),
        exit: 2,
    }
}
fn io_error(error: io::Error) -> Failure {
    problem("NR-TEXT-101", error.to_string())
}
fn io_at(operation: &str, path: &Path, error: io::Error) -> Failure {
    problem(
        "NR-TEXT-101",
        format!(
            "{operation} '{}': {error}; raw_os_error={:?}",
            path.display(),
            error.raw_os_error()
        ),
    )
}
fn rename_error(from: &Path, to: &Path, error: io::Error) -> Failure {
    problem(
        "NR-TEXT-101",
        format!(
            "publish without replacement '{}' -> '{}': {error}; raw_os_error={:?}",
            from.display(),
            to.display(),
            error.raw_os_error()
        ),
    )
}
fn data_error(error: impl std::fmt::Display) -> Failure {
    problem("NR-TEXT-102", error.to_string())
}
fn text_error(error: text::TextError) -> Failure {
    Failure {
        diagnostic: Diagnostic::external(&error.code, "load", error.message.clone()).with_values(
            json!({"kind":"valid_text_dataset"}),
            serde_json::to_value(error).expect("text error serializes"),
        ),
        exit: 1,
    }
}
fn runtime_error(diagnostic: Diagnostic) -> Failure {
    Failure {
        diagnostic,
        exit: 1,
    }
}
fn prepared_error(mut error: Failure, stage: &Path, prepared: &Path) -> Failure {
    if let Some(span) = error.diagnostic.primary_span.as_mut()
        && let Ok(relative) = Path::new(&span.path).strip_prefix(stage)
    {
        let original = prepared.join(relative);
        if read_regular(&original, 1024 * 1024)
            .is_ok_and(|bytes| annotations::digest(&bytes) == span.source_sha256)
        {
            span.path = original.to_string_lossy().into_owned();
        }
    }
    error
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TrainingSettings {
    schema_version: u32,
    generated_trainer_version: u32,
    recipe: Recipe,
    init_seed: i64,
    initialization_algorithm: String,
    epochs: usize,
    batch: usize,
    accumulation_steps: usize,
    lr: f32,
    generated_program_sha256: String,
    preparation_binary_sha256: String,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
enum Recipe {
    Adamw,
    Sgd,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RecordedLimits {
    max_steps: u64,
    max_total_elements: u64,
    max_matmul_work: u64,
}
impl RecordedLimits {
    fn execution(self) -> ExecutionLimits {
        ExecutionLimits {
            max_steps: self.max_steps,
            max_total_elements: self.max_total_elements,
            max_matmul_work: self.max_matmul_work,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Metrics {
    rows: usize,
    correct: usize,
    accuracy: f64,
    majority_correct: usize,
    majority_accuracy: f64,
    /// Actual class is the row, predicted class the column, in manifest order.
    confusion: Vec<Vec<usize>>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RunReceipt {
    schema_version: u32,
    workflow_version: String,
    neura_version: String,
    runtime_binary_sha256: String,
    device: DeviceInfo,
    run_id: String,
    files: BTreeMap<String, String>,
    /// Generator defaults, not an assertion about arbitrary user-edited code.
    generation_settings: TrainingSettings,
    program_edited: bool,
    #[serde(deserialize_with = "required_option")]
    progress: Option<TrainingProgress>,
    limits: RecordedLimits,
    inference_batch: usize,
    train_metrics: Metrics,
    validation_metrics: Metrics,
    /// Captured .nr output is data, never interleaved with wrapper JSON.
    program_stdout: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TrainingProgress {
    checkpoint_contract_version: u32,
    epochs_this_run: usize,
    completed_epochs: usize,
    #[serde(deserialize_with = "required_option")]
    parent_run_id: Option<String>,
    #[serde(deserialize_with = "required_option")]
    parent_receipt_sha256: Option<String>,
    #[serde(deserialize_with = "required_option")]
    parent_device: Option<DeviceInfo>,
    device_override: bool,
}
fn required_option<'de, D, T>(deserializer: D) -> std::result::Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TrainingControl {
    format: String,
    version: u32,
    payload: ControlTuple,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ControlTuple {
    kind: String,
    items: [ControlInt; 2],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ControlInt {
    kind: String,
    value: i64,
}
fn control_bytes(epochs: usize, resumed: bool) -> Result<Vec<u8>> {
    json_bytes(
        &json!({"format":"neura-state","version":1,"payload":{"kind":"tuple","items":[{"kind":"i64","value":epochs},{"kind":"i64","value":i64::from(resumed)}]}}),
    )
}
fn validate_control(directory: &Path, epochs: usize, resumed: bool) -> Result<()> {
    let control: TrainingControl = read_json(&directory.join(CONTROL_FILE))?;
    if control.format != "neura-state"
        || control.version != 1
        || control.payload.kind != "tuple"
        || control.payload.items.iter().any(|item| item.kind != "i64")
        || control.payload.items[0].value != epochs as i64
        || control.payload.items[1].value != i64::from(resumed)
    {
        return Err(problem(
            "NR-TEXT-113",
            "Training control does not match the recorded execution",
        ));
    }
    Ok(())
}

struct Options {
    positional: Vec<String>,
    values: HashMap<String, String>,
}
impl Options {
    fn parse(args: &[String], allowed: &[&str], count: usize) -> Result<Self> {
        let mut result = Self {
            positional: Vec::new(),
            values: HashMap::new(),
        };
        let mut input = args.iter();
        while let Some(arg) = input.next() {
            if arg == "--json" {
                continue;
            }
            if arg.starts_with('-') {
                if !allowed.contains(&arg.as_str()) {
                    return Err(cli(format!("Unknown option {arg}")));
                }
                let value = input
                    .next()
                    .ok_or_else(|| cli(format!("Expected value after {arg}")))?;
                if result.values.insert(arg.clone(), value.clone()).is_some() {
                    return Err(cli(format!("Repeated option {arg}")));
                }
            } else {
                result.positional.push(arg.clone());
            }
        }
        if result.positional.len() != count {
            return Err(cli(format!(
                "Expected {count} paths; see 'neura text --help'"
            )));
        }
        Ok(result)
    }
    fn number<T: std::str::FromStr>(&self, flag: &str, default: T) -> Result<T> {
        self.values.get(flag).map_or(Ok(default), |v| {
            v.parse()
                .map_err(|_| cli(format!("Invalid value for {flag}")))
        })
    }
}

fn read_regular(path: &Path, max: usize) -> Result<Vec<u8>> {
    let metadata = fs::symlink_metadata(path).map_err(|e| io_at("inspect file", path, e))?;
    if !metadata.is_file() || metadata.file_type().is_symlink() {
        return Err(problem(
            "NR-TEXT-103",
            format!(
                "Expected a regular file without a symlink: {}",
                path.display()
            ),
        ));
    }
    if metadata.len() > max as u64 {
        return Err(problem(
            "NR-TEXT-104",
            format!("File exceeds {max} bytes: {}", path.display()),
        ));
    }
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(|e| io_at("open for reading", path, e))?
        .take(max as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| io_at("read file", path, e))?;
    if bytes.len() > max {
        return Err(problem("NR-TEXT-104", "File grew beyond its byte limit"));
    }
    Ok(bytes)
}
fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    serde_json::from_slice(&read_regular(path, MAX_FILE_BYTES)?).map_err(data_error)
}
fn new_file(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| io_at("create new file", path, e))?;
    file.write_all(bytes)
        .and_then(|()| file.sync_all())
        .map_err(|e| io_at("write and synchronize file", path, e))
}
fn json_bytes(value: &impl Serialize) -> Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec_pretty(value).map_err(data_error)?;
    bytes.push(b'\n');
    if bytes.len() > MAX_FILE_BYTES {
        return Err(problem("NR-TEXT-104", "JSON artifact exceeds 8 MiB"));
    }
    Ok(bytes)
}
fn new_destination(path: &Path) -> Result<PathBuf> {
    let Some(Component::Normal(name)) = path.components().next_back() else {
        return Err(cli("Destination must name a new file or directory"));
    };
    let parent_path = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let parent = parent_path
        .canonicalize()
        .map_err(|e| io_at("resolve destination parent", parent_path, e))?;
    let destination = parent.join(name);
    match fs::symlink_metadata(&destination) {
        Ok(_) => Err(problem(
            "NR-TEXT-105",
            format!("Destination already exists: {}", destination.display()),
        )),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(destination),
        Err(e) => Err(io_at("inspect destination", &destination, e)),
    }
}

fn new_destination_outside(path: &Path, protected: &Path, message: &str) -> Result<PathBuf> {
    // new_destination resolves the existing parent first, including directory
    // symlinks and dot components. Compare physical paths, not caller spelling.
    let destination = new_destination(path)?;
    if destination.starts_with(protected) {
        return Err(problem("NR-TEXT-105", message));
    }
    Ok(destination)
}

pub(crate) fn validate_report_destination(path: &Path) -> std::result::Result<PathBuf, Diagnostic> {
    new_destination(path).map_err(|error| error.diagnostic)
}

pub(crate) fn write_new_json_report(
    path: &Path,
    value: &Value,
) -> std::result::Result<(), Diagnostic> {
    let write = || -> Result<()> {
        let stage = Stage::new(path)?;
        let staged = stage.path.join("report.json");
        new_file(&staged, &json_bytes(value)?)?;
        rename_new(&staged, &stage.destination)
            .map_err(|e| rename_error(&staged, &stage.destination, e))?;
        Ok(())
    };
    write().map_err(|error| error.diagnostic)
}

fn requested_session(options: &Options, default: DeviceRequest) -> Result<ExecutionSession> {
    let request = match options.values.get("--device") {
        Some(value) => DeviceRequest::parse(value).map_err(runtime_error)?,
        None => default,
    };
    ExecutionSession::new(request).map_err(runtime_error)
}

fn saved_device_request(info: &DeviceInfo) -> Result<DeviceRequest> {
    neura_runtime::validate_device_info(info).map_err(runtime_error)?;
    let selected = info.ordinal.map_or_else(
        || info.selected.clone(),
        |ordinal| format!("{}:{ordinal}", info.selected),
    );
    DeviceRequest::parse(&selected).map_err(runtime_error)
}

/// A complete staged directory is published with no replacement. Failed runs
/// remove only their private stage, never the requested destination or inputs.
struct Stage {
    path: PathBuf,
    destination: PathBuf,
    published: bool,
}
impl Stage {
    fn new(destination: &Path) -> Result<Self> {
        let destination = new_destination(destination)?;
        for _ in 0..32 {
            let mut bytes = [0u8; 16];
            getrandom::fill(&mut bytes).map_err(data_error)?;
            let suffix: String = bytes.iter().map(|v| format!("{v:02x}")).collect();
            let path = destination
                .parent()
                .unwrap()
                .join(format!(".neura-text-{}-{suffix}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => {
                    return Ok(Self {
                        path,
                        destination,
                        published: false,
                    });
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(io_at("create staging directory", &path, e)),
            }
        }
        Err(problem(
            "NR-TEXT-105",
            "Cannot reserve a private staging directory",
        ))
    }
    fn publish(mut self) -> Result<PathBuf> {
        rename_new(&self.path, &self.destination)
            .map_err(|e| rename_error(&self.path, &self.destination, e))?;
        self.published = true;
        Ok(self.destination.clone())
    }
}
fn remove_stage(path: &Path) {
    // Never follow links during best-effort cleanup of this process's stage.
    if let Ok(entries) = fs::read_dir(path) {
        for entry in entries.flatten() {
            let child = entry.path();
            if let Ok(meta) = fs::symlink_metadata(&child) {
                if meta.is_dir() && !meta.file_type().is_symlink() {
                    remove_stage(&child);
                } else {
                    let _ = fs::remove_file(child);
                }
            }
        }
    }
    let _ = fs::remove_dir(path);
}
impl Drop for Stage {
    fn drop(&mut self) {
        if !self.published
            && self
                .path
                .file_name()
                .is_some_and(|n| n.to_string_lossy().starts_with(".neura-text-"))
        {
            remove_stage(&self.path);
        }
    }
}
#[cfg(windows)]
fn rename_new(from: &Path, to: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn MoveFileExW(from: *const u16, to: *const u16, flags: u32) -> i32;
    }
    let from_wide: Vec<_> = from.as_os_str().encode_wide().chain(Some(0)).collect();
    let to_wide: Vec<_> = to.as_os_str().encode_wide().chain(Some(0)).collect();
    let mut delays = [5, 10, 20, 40, 80].into_iter();
    loop {
        // WRITE_THROUGH, without REPLACE_EXISTING: every attempt preserves
        // atomic no-replace publication, including a concurrent destination.
        if unsafe { MoveFileExW(from_wide.as_ptr(), to_wide.as_ptr(), 8) } != 0 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        // Windows can transiently deny directory rename while another reader
        // holds a child/parent handle. A closed-file standalone probe reproduced
        // ERROR_ACCESS_DENIED (5), then succeeded 5 ms later without any changes.
        // Bound total waiting to 155 ms; persistent permissions still fail.
        if !matches!(error.raw_os_error(), Some(5 | 32))
            || !matches!(fs::symlink_metadata(to), Err(e) if e.kind() == io::ErrorKind::NotFound)
        {
            return Err(error);
        }
        let Some(delay) = delays.next() else {
            return Err(error);
        };
        std::thread::sleep(std::time::Duration::from_millis(delay));
    }
}
#[cfg(target_os = "linux")]
fn rename_new(from: &Path, to: &Path) -> io::Result<()> {
    use std::{ffi::CString, os::unix::ffi::OsStrExt};
    unsafe extern "C" {
        fn renameat2(
            a: i32,
            from: *const std::ffi::c_char,
            b: i32,
            to: *const std::ffi::c_char,
            flags: u32,
        ) -> i32;
    }
    let from = CString::new(from.as_os_str().as_bytes())?;
    let to = CString::new(to.as_os_str().as_bytes())?;
    if unsafe { renameat2(-100, from.as_ptr(), -100, to.as_ptr(), 1) } == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}
#[cfg(not(any(windows, target_os = "linux")))]
fn rename_new(_from: &Path, _to: &Path) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "Atomic no-replace directory publication is currently supported on Windows and Linux",
    ))
}

fn validate_settings(settings: &TrainingSettings) -> Result<()> {
    if settings.schema_version != 4
        || settings.generated_trainer_version != 1
        || settings.init_seed < 0
        || settings.initialization_algorithm
            != match settings.recipe {
                Recipe::Adamw => neura_runtime::RANDN_ALGORITHM,
                Recipe::Sgd => "zeros-v1",
            }
        || !(1..=10_000).contains(&settings.epochs)
        || !(1..=2048).contains(&settings.batch)
        || !(1..=1024).contains(&settings.accumulation_steps)
        || !settings.lr.is_finite()
        || settings.lr <= 0.0
        || settings.lr > 10.0
        || !valid_digest(&settings.generated_program_sha256)
        || !valid_digest(&settings.preparation_binary_sha256)
    {
        return Err(problem(
            "NR-TEXT-106",
            "Invalid generator settings: version 4, trainer version 1, matching recipe/initialization algorithm, init seed >= 0, epochs 1..10000, batch 1..2048, accumulation_steps 1..1024, finite lr in (0,10]",
        ));
    }
    Ok(())
}
fn valid_digest(hash: &str) -> bool {
    hash.len() == 64
        && hash
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn binary_sha256() -> Result<String> {
    let path = std::env::current_exe().map_err(io_error)?;
    let file = File::open(path).map_err(io_error)?;
    const LIMIT: u64 = 128 * 1024 * 1024;
    if file.metadata().map_err(io_error)?.len() > LIMIT {
        return Err(problem(
            "NR-TEXT-104",
            "Runtime executable exceeds the 128 MiB fingerprint limit",
        ));
    }
    let mut reader = file.take(LIMIT + 1);
    let mut buffer = [0u8; 65536];
    let mut total = 0u64;
    let mut hash = Sha256::new();
    loop {
        let count = reader.read(&mut buffer).map_err(io_error)?;
        if count == 0 {
            break;
        }
        total += count as u64;
        if total > LIMIT {
            return Err(problem(
                "NR-TEXT-104",
                "Runtime executable changed beyond its fingerprint limit",
            ));
        }
        hash.update(&buffer[..count]);
    }
    Ok(format!("{:x}", hash.finalize()))
}
fn columns(prefix: &str, count: usize) -> Vec<String> {
    (0..count).map(|n| format!("{prefix}{n}")).collect()
}
fn generated_update(settings: &TrainingSettings, gradients: &str, spaces: usize) -> String {
    let indent = " ".repeat(spaces);
    match settings.recipe {
        Recipe::Adamw => format!(
            "{indent}let (next_p, next_optimizer) = adamw(p, {gradients}, optimizer, {:?})\n{indent}p = next_p\n{indent}optimizer = next_optimizer\n{indent}# neura-generated-update-v1\n",
            settings.lr,
        ),
        Recipe::Sgd => format!(
            "{indent}p = sgd(p, {gradients}, {:?})\n{indent}# neura-generated-update-v1\n",
            settings.lr
        ),
    }
}
fn generated_program(classes: usize, settings: &TrainingSettings) -> String {
    let x = columns("x", text::FEATURE_COUNT).join(",");
    let y = columns("y", classes).join(",");
    let parameter_type = format!("(Tensor[f32, 256, {classes}], Tensor[f32, {classes}])");
    let prototype = format!("(zeros(256, {classes}), zeros({classes}))");
    let (loss, initialize, state, save) = match settings.recipe {
        Recipe::Adamw => (
            "cross_entropy",
            format!(
                "fn initialize(resume: bool) -> ({parameter_type}, ({parameter_type}, {parameter_type}, i64)):\n    if resume:\n        let prototype = {prototype}\n        return load_state(\"optimizer.nstate\", (prototype, adamw_init(prototype)))\n    let p = (randn({}, 256, {classes}) * 0.05, zeros({classes}))\n    return (p, adamw_init(p))\n\n",
                settings.init_seed
            ),
            "    let initial = initialize(resume)\n    var p = initial[0]\n    var optimizer = initial[1]\n".to_owned(),
            "    save_state(\"optimizer.nstate\", (p, optimizer))\n".to_owned(),
        ),
        Recipe::Sgd => (
            "mse",
            format!("fn initialize(resume: bool) -> {parameter_type}:\n    if resume:\n        return load_tensors(\"model.safetensors\", {prototype})\n    return {prototype}\n\n"),
            "    var p = initialize(resume)\n".to_owned(),
            String::new(),
        ),
    };
    let prefix = format!(
        "# Editable Neura model. Dataset columns and class order are pinned in manifest.json.\n\
fn forward[B](p: (Tensor[f32, 256, {classes}], Tensor[f32, {classes}]), x: Tensor[f32, B, 256]) -> Tensor[f32, B, {classes}]:\n    return x @ p[0] + p[1]\n\n\
fn loss[B](p: (Tensor[f32, 256, {classes}], Tensor[f32, {classes}]), x: Tensor[f32, B, 256], y: Tensor[f32, B, {classes}]) -> Tensor[f32]:\n    return {loss}(forward(p, x), y)\n\n\
fn predict[B](x: Tensor[f32, B, 256]) -> Tensor[f32, B, {classes}]:\n    let p = load_tensors(\"model.safetensors\", (zeros(256, {classes}), zeros({classes})))\n    return forward(p, x)\n\n",
    );
    let entry = "\nfn main() -> unit:\n    let control = load_state(\"training-control.nstate\", (0, 0))\n    train_for(control[0], control[1] == 1)\n";
    if settings.accumulation_steps == 1 {
        let update = generated_update(settings, "gradients", 12);
        return format!(
            "{prefix}{initialize}fn train_for(epochs: i64, resume: bool) -> unit:\n    let training = csv_batches(\"train.csv\", \"{x}\", \"{y}\", {batch})\n{state}    for epoch in range(epochs):\n        for batch in training:\n            let (x, y) = batch\n            let (value, gradients) = value_and_grad(loss, p, x, y)\n{update}{save}    save_tensors(\"model.safetensors\", p)\n    print(\"training complete\")\n{entry}",
            batch = settings.batch,
        );
    }
    let update_mean = generated_update(settings, "grad_accum_mean(accumulator)", 12);
    let full_window_update = generated_update(settings, "grad_accum_mean(accumulator)", 16);
    let main = format!(
        "fn train_for(epochs: i64, resume: bool) -> unit:\n    let training = csv_batches(\"train.csv\", \"{x}\", \"{y}\", {batch})\n{state}    for epoch in range(epochs):\n        var accumulator = grad_accum_init(p)\n        var pending = 0\n        for batch in training:\n            let (x, y) = batch\n            let (value, gradients) = value_and_grad(loss, p, x, y)\n            accumulator = grad_accum_add(accumulator, gradients, dim(x, 0))\n            pending = pending + 1\n            if pending == {steps}:\n{full_window_update}                accumulator = grad_accum_init(p)\n                pending = 0\n        if pending > 0:\n{update_mean}{save}    save_tensors(\"model.safetensors\", p)\n    print(\"training complete\")\n",
        batch = settings.batch,
        steps = settings.accumulation_steps,
    );
    format!("{prefix}{initialize}{main}{entry}")
}

fn prepare(options: &Options) -> Result<Value> {
    let project_path = Path::new(&options.positional[0]);
    let (project, _) = annotations::load(project_path).map_err(data_error)?;
    let config = PrepareConfig {
        seed: options.number("--seed", 42u64)?,
        validation_percent: options.number("--validation-percent", 20u8)?,
        test_percent: options.number("--test-percent", 20u8)?,
    };
    let recipe = match options
        .values
        .get("--recipe")
        .map(String::as_str)
        .unwrap_or("adamw")
    {
        "adamw" => Recipe::Adamw,
        "sgd" => Recipe::Sgd,
        _ => return Err(cli("--recipe must be adamw or sgd")),
    };
    let mut settings = TrainingSettings {
        schema_version: 4,
        generated_trainer_version: 1,
        recipe,
        init_seed: options.number("--init-seed", 42i64)?,
        initialization_algorithm: match recipe {
            Recipe::Adamw => neura_runtime::RANDN_ALGORITHM,
            Recipe::Sgd => "zeros-v1",
        }
        .into(),
        epochs: options.number("--epochs", 80usize)?,
        batch: options.number("--batch", 32usize)?,
        accumulation_steps: options.number("--accumulate", 1usize)?,
        lr: options.number(
            "--lr",
            if recipe == Recipe::Adamw {
                0.03f32
            } else {
                0.3f32
            },
        )?,
        generated_program_sha256: "0".repeat(64),
        preparation_binary_sha256: binary_sha256()?,
    };
    validate_settings(&settings)?;
    let prepared = text::prepare(&project, config).map_err(text_error)?;
    let program = generated_program(prepared.manifest.classes.len(), &settings);
    settings.generated_program_sha256 = annotations::digest(program.as_bytes());
    let stage = Stage::new(Path::new(&options.positional[1]))?;
    for (name, bytes) in [
        ("train.csv", prepared.train_csv.as_bytes()),
        ("validation.csv", prepared.validation_csv.as_bytes()),
        ("test.csv", prepared.test_csv.as_bytes()),
        ("main.nr", program.as_bytes()),
    ] {
        new_file(&stage.path.join(name), bytes)?;
    }
    new_file(
        &stage.path.join("manifest.json"),
        &json_bytes(&prepared.manifest)?,
    )?;
    new_file(&stage.path.join("settings.json"), &json_bytes(&settings)?)?;
    new_file(
        &stage.path.join(CONTROL_FILE),
        &control_bytes(settings.epochs, false)?,
    )?;
    let readme = "# Подготовленный текстовый датасет\n\nmain.nr — обычная программа Neura: изменяйте forward/loss/main/predict.\nОбучение: neura text train <эта-папка> <новая-папка-запуска>\nОценка: neura text evaluate <папка-запуска>\n\nПри prepare можно задать --batch 8 --accumulate 4: до 32 строк на обновление при обработке по 8. Хвосты учитываются по реальному числу строк; последнее окно обновляется в конце каждой эпохи.\nCSV и manifest.json неизменяемы. Для новой разметки снова выполните prepare в новую папку.\nsettings.json хранит исходные настройки генератора; после ручного изменения .nr авторитетен сам код.\nПризнаки: 256 SHA256 word-hash buckets, частоты слов, L2, transform word-hash-l2-sha256-v1.\nРецепт adamw: линейный классификатор, cross-entropy, AdamW, randn(init_seed)*0.05; sgd: нулевые веса, MSE/SGD. Это baseline классификации на выбранном CPU/CUDA.\nНакопление уменьшает размер одновременного батча, но добавляет буфер среднего градиента и не уменьшает параметры/моменты. Для изменённой loss функция должна возвращать среднее по строкам; маски и переменная длина токенов требуют своего знаменателя.\nКласс выбирается argmax; оценки модели не являются вероятностями.\nValidation служит выбору изменений, test — отдельной финальной оценке. Не подбирайте модель по test.\nПродолжение завершённого неизменённого generated trainer: neura text resume <run-dir> <new-run-dir> --epochs 20 (дополнительные эпохи). training-control.nstate хранит число эпох этого запуска и режим fresh/resume. main.nr одинаков во всех частях; AdamW загружает optimizer.nstate, SGD — model.safetensors. Прогресс и lineage закреплены в run.json. Изменённые вручную программы обучаются, но автоматическое продолжение запрещено. Это checkpoint на границе завершённого запуска, без восстановления после аварии внутри эпохи.\nИсполняется только локальный код, выбранный вами. Work budgets не являются процессной песочницей.\n";
    new_file(&stage.path.join("README.md"), readme.as_bytes())?;
    let loaded = checked_program(&stage.path)?;
    validate_io(&loaded, &stage.path)?;
    let output = stage.publish()?;
    Ok(
        json!({"message_type":"text_prepared","path":output,"classes":prepared.manifest.classes,"counts":prepared.manifest.counts,"transform_version":text::TRANSFORM_VERSION,"generation_settings":settings}),
    )
}

struct VerifiedDataset {
    manifest: TextManifest,
    settings: TrainingSettings,
    hashes: BTreeMap<String, String>,
}
fn verify_dataset(directory: &Path) -> Result<VerifiedDataset> {
    let manifest: TextManifest = read_json(&directory.join("manifest.json"))?;
    text::validate_manifest(&manifest).map_err(text_error)?;
    let settings: TrainingSettings = read_json(&directory.join("settings.json"))?;
    validate_settings(&settings)?;
    if settings.preparation_binary_sha256 != binary_sha256()? {
        return Err(problem(
            "NR-TEXT-111",
            "Prepared features require the same Neura executable; prepare a new dataset for a different build",
        ));
    }
    let mut hashes = BTreeMap::new();
    for (name, expected, rows, split) in [
        (
            "train.csv",
            &manifest.files.train_sha256,
            manifest.counts.train_rows,
            TextSplit::Train,
        ),
        (
            "validation.csv",
            &manifest.files.validation_sha256,
            manifest.counts.validation_rows,
            TextSplit::Validation,
        ),
        (
            "test.csv",
            &manifest.files.test_sha256,
            manifest.counts.test_rows,
            TextSplit::Test,
        ),
    ] {
        let bytes = read_regular(&directory.join(name), MAX_FILE_BYTES)?;
        let hash = annotations::digest(&bytes);
        if &hash != expected {
            return Err(problem(
                "NR-TEXT-107",
                format!("Dataset fingerprint mismatch: {name}"),
            ));
        }
        let mut reader = dataset_reader(directory, &manifest, name)?;
        let mut actual = 0;
        let expected_rows: BTreeMap<usize, usize> = manifest
            .rows
            .iter()
            .filter(|r| r.split == split)
            .map(|r| (r.row_index, r.class_index))
            .collect();
        while let Some(batch) = reader.next_batch().map_err(data_error)? {
            for target in batch.targets.chunks_exact(manifest.classes.len()) {
                actual += 1;
                let class = expected_rows
                    .get(&actual)
                    .copied()
                    .ok_or_else(|| problem("NR-TEXT-107", "CSV row has no manifest provenance"))?;
                if target
                    .iter()
                    .enumerate()
                    .any(|(index, value)| *value != if index == class { 1.0 } else { 0.0 })
                {
                    return Err(problem(
                        "NR-TEXT-107",
                        format!("CSV one-hot target differs from manifest at {name} row {actual}"),
                    ));
                }
            }
        }
        if actual != rows {
            return Err(problem(
                "NR-TEXT-107",
                format!("CSV row count differs from manifest: {name}"),
            ));
        }
        hashes.insert(name.into(), hash);
    }
    for name in ["manifest.json", "settings.json"] {
        hashes.insert(
            name.into(),
            annotations::digest(&read_regular(&directory.join(name), MAX_FILE_BYTES)?),
        );
    }
    Ok(VerifiedDataset {
        manifest,
        settings,
        hashes,
    })
}
fn dataset_reader(directory: &Path, manifest: &TextManifest, name: &str) -> Result<CsvDataset> {
    CsvDataset::open(
        &directory.join(name),
        &columns("x", manifest.feature_count),
        &columns("y", manifest.classes.len()),
        EVALUATION_BATCH,
    )
    .map_err(data_error)
}
fn checked_program(directory: &Path) -> Result<LoadedProgram> {
    let loaded =
        neura_core::load(directory.join("main.nr")).map_err(|errors| {
            runtime_error(errors.into_iter().next().unwrap_or_else(|| {
                Diagnostic::external("NR-TEXT-108", "load", "Cannot load main.nr")
            }))
        })?;
    let checked = neura_core::check(&loaded.source, &loaded.program);
    if matches!(
        checked.status,
        CheckStatus::Invalid | CheckStatus::Unsupported
    ) {
        return Err(runtime_error(
            checked.diagnostics.into_iter().next().unwrap_or_else(|| {
                Diagnostic::external("NR-TEXT-108", "check", "Program cannot be checked")
            }),
        ));
    }
    if !loaded
        .program
        .functions
        .iter()
        .any(|f| f.name == "predict" && f.params.len() == 1)
    {
        return Err(problem(
            "NR-TEXT-108",
            "main.nr must declare fn predict(x: Tensor[...]) -> Tensor[...] with one tensor argument",
        ));
    }
    Ok(loaded)
}

fn code_files(root: &Path) -> Result<BTreeMap<String, Vec<u8>>> {
    fn visit(
        root: &Path,
        current: &Path,
        depth: usize,
        inspected: &mut usize,
        files: &mut BTreeMap<String, Vec<u8>>,
    ) -> Result<()> {
        if depth > 32 {
            return Err(problem("NR-TEXT-104", "Source directory depth exceeds 32"));
        }
        for entry in fs::read_dir(current).map_err(io_error)? {
            let entry = entry.map_err(io_error)?;
            *inspected += 1;
            if *inspected > 256 {
                return Err(problem(
                    "NR-TEXT-104",
                    "Source snapshot exceeds 256 filesystem entries",
                ));
            }
            let metadata = fs::symlink_metadata(entry.path()).map_err(io_error)?;
            if metadata.file_type().is_symlink() {
                return Err(problem(
                    "NR-TEXT-103",
                    "Source snapshots cannot include symbolic links",
                ));
            }
            if metadata.is_dir() {
                visit(root, &entry.path(), depth + 1, inspected, files)?;
            } else if entry.path().extension().is_some_and(|v| v == "nr") {
                if files.len() >= 64 {
                    return Err(problem(
                        "NR-TEXT-104",
                        "Source snapshot exceeds 64 Neura files",
                    ));
                }
                let relative = entry
                    .path()
                    .strip_prefix(root)
                    .map_err(data_error)?
                    .to_string_lossy()
                    .replace('\\', "/");
                let bytes = read_regular(&entry.path(), 1024 * 1024)?;
                if files.values().map(Vec::len).sum::<usize>() + bytes.len() > MAX_CODE_BYTES {
                    return Err(problem("NR-TEXT-104", "Neura sources exceed 4 MiB"));
                }
                files.insert(relative, bytes);
            }
        }
        Ok(())
    }
    let mut files = BTreeMap::new();
    visit(root, root, 0, &mut 0, &mut files)?;
    if !files.contains_key("main.nr") {
        return Err(problem("NR-TEXT-108", "Prepared directory has no main.nr"));
    }
    Ok(files)
}
fn copy_snapshot(
    source: &Path,
    stage: &Path,
    verified: &VerifiedDataset,
) -> Result<BTreeMap<String, String>> {
    let mut hashes = BTreeMap::new();
    for (name, expected) in &verified.hashes {
        let bytes = read_regular(&source.join(name), MAX_FILE_BYTES)?;
        if annotations::digest(&bytes) != *expected {
            return Err(problem(
                "NR-TEXT-107",
                "Dataset changed while being snapshotted",
            ));
        }
        new_file(&stage.join(name), &bytes)?;
        hashes.insert(name.clone(), expected.clone());
    }
    for (name, bytes) in code_files(source)? {
        let target = stage.join(&name);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).map_err(|e| io_at("create snapshot parent", parent, e))?;
        }
        new_file(&target, &bytes)?;
        hashes.insert(name, annotations::digest(&bytes));
    }
    Ok(hashes)
}

/// Restrict workflow I/O to the snapshotted training table and weight file.
/// This is a deliberately narrower workflow contract than general `neura run`.
fn validate_io(loaded: &LoadedProgram, root: &Path) -> Result<()> {
    fn calls<'a>(expr: &'a Expr, output: &mut Vec<(&'a str, &'a [Expr], neura_core::Span)>) {
        match &expr.kind {
            ExprKind::Call { callee, args } => {
                if let ExprKind::Name(name) = &callee.kind {
                    output.push((name, args, expr.span));
                }
                calls(callee, output);
                for arg in args {
                    calls(arg, output);
                }
            }
            ExprKind::Tuple(xs) | ExprKind::List(xs) => {
                for x in xs {
                    calls(x, output);
                }
            }
            ExprKind::Unary { operand, .. } => calls(operand, output),
            ExprKind::Binary { left, right, .. } => {
                calls(left, output);
                calls(right, output);
            }
            ExprKind::Index { value, index } => {
                calls(value, output);
                calls(index, output);
            }
            _ => {}
        }
    }
    fn statements<'a>(body: &'a [Stmt], output: &mut Vec<(&'a str, &'a [Expr], neura_core::Span)>) {
        for stmt in body {
            match &stmt.kind {
                StmtKind::Let { value, .. }
                | StmtKind::Assign { value, .. }
                | StmtKind::Expr(value) => calls(value, output),
                StmtKind::Return(Some(value)) => calls(value, output),
                StmtKind::If {
                    condition,
                    then_body,
                    else_body,
                } => {
                    calls(condition, output);
                    statements(then_body, output);
                    statements(else_body, output);
                }
                StmtKind::For { iter, body, .. } => {
                    calls(iter, output);
                    statements(body, output);
                }
                _ => {}
            }
        }
    }
    fn normalize(path: &Path) -> PathBuf {
        let mut result = PathBuf::new();
        for c in path.components() {
            match c {
                Component::CurDir => {}
                Component::ParentDir => {
                    result.pop();
                }
                _ => result.push(c.as_os_str()),
            }
        }
        result
    }
    let all: HashMap<_, _> = loaded
        .program
        .functions
        .iter()
        .map(|f| {
            let mut c = Vec::new();
            statements(&f.body, &mut c);
            (f.name.as_str(), c)
        })
        .collect();
    let mut inference = HashSet::new();
    let mut stack = vec!["predict"];
    while let Some(name) = stack.pop() {
        if !inference.insert(name) {
            continue;
        }
        if let Some(calls) = all.get(name) {
            for (callee, args, _) in calls {
                if all.contains_key(callee) {
                    stack.push(callee);
                }
                if *callee == "value_and_grad"
                    && let Some(Expr {
                        kind: ExprKind::Name(target),
                        ..
                    }) = args.first()
                {
                    stack.push(target.as_str());
                }
            }
        }
    }
    for (function, calls) in all {
        for (name, args, span) in calls {
            if ![
                "csv_batches",
                "data_batches",
                "save_tensors",
                "load_tensors",
                "save_state",
                "load_state",
            ]
            .contains(&name)
            {
                continue;
            }
            if inference.contains(function) && name != "load_tensors" {
                return Err(problem(
                    "NR-TEXT-109",
                    "predict and its helpers may load pinned weights, but cannot read tables or save files",
                ));
            }
            let Some(Expr {
                kind: ExprKind::Str(path),
                ..
            }) = args.first()
            else {
                return Err(problem(
                    "NR-TEXT-109",
                    "Workflow I/O needs a literal path to a pinned file",
                ));
            };
            let source = loaded.source.source_span(span).path;
            let requested = Path::new(path);
            let resolved = normalize(&Path::new(&source).parent().unwrap_or(root).join(requested));
            let allowed = root.join(if matches!(name, "csv_batches" | "data_batches") {
                "train.csv"
            } else if name == "load_state" && path == CONTROL_FILE {
                CONTROL_FILE
            } else if matches!(name, "save_state" | "load_state") {
                "optimizer.nstate"
            } else {
                "model.safetensors"
            });
            if requested.is_absolute() || resolved != allowed {
                return Err(problem(
                    "NR-TEXT-109",
                    format!(
                        "{name} may only access {} inside this snapshot",
                        allowed.file_name().unwrap().to_string_lossy()
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn argmax(scores: &[f32]) -> Result<usize> {
    if scores.is_empty() || scores.iter().any(|v| !v.is_finite()) {
        return Err(problem(
            "NR-TEXT-110",
            "predict must produce finite nonempty class scores",
        ));
    }
    let mut best = 0;
    for index in 1..scores.len() {
        if scores[index] > scores[best] {
            best = index;
        }
    }
    Ok(best)
}
fn predict(
    loaded: &LoadedProgram,
    input: Vec<f32>,
    rows: usize,
    classes: usize,
    limits: ExecutionLimits,
    session: &ExecutionSession,
) -> Result<TensorData> {
    let output = session
        .call_tensor_function(
            &loaded.source,
            &loaded.program,
            "predict",
            &TensorData {
                shape: vec![rows, text::FEATURE_COUNT],
                values: input,
            },
            limits,
        )
        .map_err(runtime_error)?;
    if output.shape != [rows, classes]
        || output.values.len() != rows * classes
        || output.values.iter().any(|v| !v.is_finite())
    {
        return Err(problem(
            "NR-TEXT-110",
            format!(
                "predict must return finite Tensor[f32, {rows}, {classes}], got {:?}",
                output.shape
            ),
        ));
    }
    Ok(output)
}
fn evaluate_split(
    directory: &Path,
    manifest: &TextManifest,
    loaded: &LoadedProgram,
    split: &str,
    limits: ExecutionLimits,
    session: &ExecutionSession,
) -> Result<Metrics> {
    let filename = match split {
        "train" => "train.csv",
        "validation" => "validation.csv",
        "test" => "test.csv",
        _ => return Err(cli("Split must be validation or test")),
    };
    let mut reader = dataset_reader(directory, manifest, filename)?;
    let classes = manifest.classes.len();
    let mut result = Metrics {
        rows: 0,
        correct: 0,
        accuracy: 0.0,
        majority_correct: 0,
        majority_accuracy: 0.0,
        confusion: vec![vec![0; classes]; classes],
    };
    while let Some(batch) = reader.next_batch().map_err(data_error)? {
        let scores = predict(loaded, batch.features, batch.rows, classes, limits, session)?;
        for (predicted, target) in scores
            .values
            .chunks_exact(classes)
            .zip(batch.targets.chunks_exact(classes))
        {
            let predicted = argmax(predicted)?;
            let actual = argmax(target)?;
            result.rows += 1;
            result.correct += usize::from(predicted == actual);
            result.majority_correct += usize::from(actual == manifest.majority_class_index);
            result.confusion[actual][predicted] += 1;
        }
    }
    if result.rows == 0 {
        return Err(problem("NR-TEXT-110", "Cannot evaluate an empty split"));
    }
    result.accuracy = result.correct as f64 / result.rows as f64;
    result.majority_accuracy = result.majority_correct as f64 / result.rows as f64;
    Ok(result)
}
fn training_limits(options: &Options, previous: Option<RecordedLimits>) -> Result<RecordedLimits> {
    let defaults = previous.unwrap_or(RecordedLimits {
        max_steps: 10_000_000,
        max_total_elements: 2_000_000_000,
        max_matmul_work: 100_000_000_000,
    });
    let limits = RecordedLimits {
        max_steps: options.number("--max-steps", defaults.max_steps)?,
        max_total_elements: options.number("--max-total-elements", defaults.max_total_elements)?,
        max_matmul_work: options.number("--max-matmul-work", defaults.max_matmul_work)?,
    };
    if limits.max_steps == 0 || limits.max_total_elements == 0 || limits.max_matmul_work == 0 {
        return Err(cli("Execution budgets must be positive finite integers"));
    }
    Ok(limits)
}
fn receipt_id(receipt: &RunReceipt) -> Result<String> {
    let mut value = serde_json::to_value(receipt).map_err(data_error)?;
    value.as_object_mut().unwrap().remove("run_id");
    Ok(annotations::digest(
        &serde_json::to_vec(&value).map_err(data_error)?,
    ))
}
fn exact_generated_code(directory: &Path, verified: &VerifiedDataset) -> Result<bool> {
    let code = code_files(directory)?;
    let expected = generated_program(verified.manifest.classes.len(), &verified.settings);
    Ok(code.len() == 1
        && code
            .get("main.nr")
            .is_some_and(|bytes| bytes == expected.as_bytes())
        && annotations::digest(expected.as_bytes()) == verified.settings.generated_program_sha256)
}

// A generated AdamW checkpoint has a fixed-depth tree. Deserialize that exact
// structure, rather than accepting or recursively expanding arbitrary trees.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StateEnvelope<T> {
    format: String,
    version: u32,
    payload: T,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StateTuple<T> {
    kind: String,
    items: T,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StateTensor {
    kind: String,
    shape: Vec<usize>,
    bits: String,
}
type ParameterPair = StateTuple<(StateTensor, StateTensor)>;
type AdamCheckpoint = StateEnvelope<
    StateTuple<(
        ParameterPair,
        StateTuple<(ParameterPair, ParameterPair, ControlInt)>,
    )>,
>;

fn validate_checkpoint(directory: &Path, verified: &VerifiedDataset, epochs: usize) -> Result<()> {
    if verified.settings.recipe == Recipe::Sgd {
        if directory
            .join("optimizer.nstate")
            .try_exists()
            .map_err(io_error)?
        {
            return Err(problem(
                "NR-TEXT-113",
                "Generated SGD checkpoints must not contain optimizer state",
            ));
        }
        return Ok(());
    }
    let classes = verified.manifest.classes.len();
    let elements = (text::FEATURE_COUNT + 1) * classes;
    let state_bytes = read_regular(&directory.join("optimizer.nstate"), elements * 8 * 3 + 8192)?;
    let checkpoint: AdamCheckpoint = serde_json::from_slice(&state_bytes).map_err(data_error)?;
    let invalid = || {
        problem(
            "NR-TEXT-113",
            "Generated AdamW checkpoint has inconsistent shapes, values, step or saved parameters",
        )
    };
    let parameters = &checkpoint.payload.items.0;
    let optimizer = &checkpoint.payload.items.1;
    if checkpoint.format != "neura-state"
        || checkpoint.version != 1
        || checkpoint.payload.kind != "tuple"
        || optimizer.kind != "tuple"
        || optimizer.items.2.kind != "i64"
    {
        return Err(invalid());
    }
    let expected_step = verified
        .manifest
        .counts
        .train_rows
        .div_ceil(verified.settings.batch)
        .div_ceil(verified.settings.accumulation_steps)
        .checked_mul(epochs)
        .ok_or_else(invalid)?;
    if optimizer.items.2.value != expected_step as i64 {
        return Err(invalid());
    }
    for (pair_index, pair) in [parameters, &optimizer.items.0, &optimizer.items.1]
        .iter()
        .enumerate()
    {
        if pair.kind != "tuple" {
            return Err(invalid());
        }
        for (tensor, shape) in [
            (&pair.items.0, vec![text::FEATURE_COUNT, classes]),
            (&pair.items.1, vec![classes]),
        ] {
            if tensor.kind != "tensor"
                || tensor.shape != shape
                || tensor.bits.len() != shape.iter().product::<usize>() * 8
                || !tensor
                    .bits
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
            {
                return Err(invalid());
            }
            for chunk in tensor.bits.as_bytes().as_chunks::<8>().0 {
                let bits =
                    u32::from_str_radix(std::str::from_utf8(chunk).map_err(|_| invalid())?, 16)
                        .map_err(|_| invalid())?;
                let value = f32::from_bits(bits);
                if !value.is_finite() || (pair_index == 2 && value < 0.0) {
                    return Err(invalid());
                }
            }
        }
    }
    let weights = read_regular(&directory.join("model.safetensors"), MAX_WEIGHT_BYTES)?;
    let header_length = weights
        .get(..8)
        .and_then(|bytes| <[u8; 8]>::try_from(bytes).ok())
        .map(u64::from_le_bytes)
        .and_then(|length| usize::try_from(length).ok())
        .filter(|length| *length <= 1024 * 1024)
        .ok_or_else(invalid)?;
    let data_start = 8usize.checked_add(header_length).ok_or_else(invalid)?;
    let header: Value = serde_json::from_slice(weights.get(8..data_start).ok_or_else(invalid)?)
        .map_err(|_| invalid())?;
    for (index, tensor) in [&parameters.items.0, &parameters.items.1]
        .iter()
        .enumerate()
    {
        let entry = &header[format!("tuple.{index}")];
        let offsets = entry["data_offsets"]
            .as_array()
            .filter(|values| values.len() == 2)
            .ok_or_else(invalid)?;
        let start = offsets[0]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .and_then(|v| v.checked_add(data_start))
            .ok_or_else(invalid)?;
        let end = offsets[1]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .and_then(|v| v.checked_add(data_start))
            .ok_or_else(invalid)?;
        let data = weights.get(start..end).ok_or_else(invalid)?;
        if entry["dtype"] != "F32"
            || entry["shape"] != json!(tensor.shape)
            || data.len() != tensor.bits.len() / 2
        {
            return Err(invalid());
        }
        for (bytes, hex) in data
            .as_chunks::<4>()
            .0
            .iter()
            .zip(tensor.bits.as_bytes().as_chunks::<8>().0)
        {
            let bits = u32::from_str_radix(std::str::from_utf8(hex).map_err(|_| invalid())?, 16)
                .map_err(|_| invalid())?;
            if *bytes != bits.to_le_bytes() {
                return Err(invalid());
            }
        }
    }
    Ok(())
}

fn validate_progress(
    directory: &Path,
    receipt: &RunReceipt,
    verified: &VerifiedDataset,
) -> Result<()> {
    let Some(progress) = &receipt.progress else {
        validate_control(directory, verified.settings.epochs, false)?;
        return Ok(());
    };
    let invalid = || {
        problem(
            "NR-TEXT-113",
            "Invalid or unsupported generated trainer progress",
        )
    };
    if receipt.program_edited
        || !exact_generated_code(directory, verified)?
        || progress.checkpoint_contract_version != 1
        || !(1..=10_000).contains(&progress.epochs_this_run)
        || !(1..=10_000).contains(&progress.completed_epochs)
        || progress.epochs_this_run > progress.completed_epochs
    {
        return Err(invalid());
    }
    let resumed = match (
        &progress.parent_run_id,
        &progress.parent_receipt_sha256,
        &progress.parent_device,
    ) {
        (None, None, None) => {
            if progress.epochs_this_run != verified.settings.epochs
                || progress.completed_epochs != progress.epochs_this_run
                || progress.device_override
            {
                return Err(invalid());
            }
            false
        }
        (Some(id), Some(hash), Some(device)) => {
            if !valid_digest(id)
                || !valid_digest(hash)
                || progress.epochs_this_run >= progress.completed_epochs
            {
                return Err(invalid());
            }
            neura_runtime::validate_device_info(device).map_err(runtime_error)?;
            if !progress.device_override
                && (device.selected != receipt.device.selected
                    || device.ordinal != receipt.device.ordinal)
            {
                return Err(invalid());
            }
            true
        }
        _ => return Err(invalid()),
    };
    validate_control(directory, progress.epochs_this_run, resumed)?;
    if verified.settings.recipe == Recipe::Adamw && !receipt.files.contains_key("optimizer.nstate")
    {
        return Err(invalid());
    }
    validate_checkpoint(directory, verified, progress.completed_epochs)
}
fn train(options: &Options) -> Result<Value> {
    if options.values.contains_key("--checkpoint-dir") {
        return checkpoint_journal::start(options, false);
    }
    execute_training(options, false)
}
fn resume(options: &Options) -> Result<Value> {
    if !options.values.contains_key("--epochs") {
        return Err(cli(
            "text resume requires --epochs N (additional complete epochs)",
        ));
    }
    if options.values.contains_key("--checkpoint-dir") {
        return checkpoint_journal::start(options, true);
    }
    execute_training(options, true)
}
fn execute_training(options: &Options, resumed: bool) -> Result<Value> {
    // Explicit selection (and fresh train's CPU default) is independent of
    // artifacts. Fail unavailable strict requests before reading input files.
    // Only an inherited resume selection needs the validated parent first.
    let early_session = if !resumed || options.values.contains_key("--device") {
        Some(requested_session(options, DeviceRequest::Cpu)?)
    } else {
        None
    };
    let source = Path::new(&options.positional[0])
        .canonicalize()
        .map_err(io_error)?;
    let (parent, verified, parent_receipt_hash) = if resumed {
        let (receipt, verified, _) = load_run(&source)?;
        if receipt.progress.is_none() || !exact_generated_code(&source, &verified)? {
            return Err(problem(
                "NR-TEXT-113",
                "Resume requires an unmodified versioned generated trainer with recorded progress",
            ));
        }
        let raw_receipt = read_regular(&source.join("run.json"), MAX_FILE_BYTES)?;
        let pinned_receipt: RunReceipt =
            serde_json::from_slice(&raw_receipt).map_err(data_error)?;
        if pinned_receipt.run_id != receipt.run_id || receipt_id(&pinned_receipt)? != receipt.run_id
        {
            return Err(problem(
                "NR-TEXT-107",
                "Parent receipt changed while being loaded",
            ));
        }
        let hash = annotations::digest(&raw_receipt);
        (Some(receipt), verified, Some(hash))
    } else {
        (None, verify_dataset(&source)?, None)
    };
    let limits = training_limits(options, parent.as_ref().map(|receipt| receipt.limits))?;
    let session = match early_session {
        Some(session) => session,
        None => requested_session(
            options,
            saved_device_request(&parent.as_ref().expect("resume has a parent").device)?,
        )?,
    };
    let epochs = if resumed {
        options.number("--epochs", 0usize)?
    } else {
        verified.settings.epochs
    };
    let previous_epochs = parent
        .as_ref()
        .and_then(|receipt| receipt.progress.as_ref())
        .map_or(0, |progress| progress.completed_epochs);
    let completed_epochs = previous_epochs.checked_add(epochs).filter(|total| *total <= 10_000)
        .filter(|_| (1..=10_000).contains(&epochs))
        .ok_or_else(|| problem("NR-TEXT-113", "Additional epochs must be in 1..10000 and total completed epochs cannot exceed 10000"))?;
    if !resumed {
        validate_control(&source, epochs, false)?;
    }
    let destination = new_destination_outside(
        Path::new(&options.positional[1]),
        &source,
        "Run destination must be outside the prepared dataset or parent run directory",
    )?;
    let stage = Stage::new(&destination)?;
    let mut files = copy_snapshot(&source, &stage.path, &verified)?;
    let input_files = files.clone();
    let control = control_bytes(epochs, resumed)?;
    new_file(&stage.path.join(CONTROL_FILE), &control)?;
    files.insert(CONTROL_FILE.into(), annotations::digest(&control));
    if let Some(receipt) = &parent {
        for name in ["model.safetensors", "optimizer.nstate"] {
            if name == "optimizer.nstate" && verified.settings.recipe == Recipe::Sgd {
                continue;
            }
            let bytes = read_regular(&source.join(name), MAX_WEIGHT_BYTES)?;
            if receipt.files.get(name) != Some(&annotations::digest(&bytes)) {
                return Err(problem(
                    "NR-TEXT-107",
                    "Parent checkpoint changed while being copied",
                ));
            }
            new_file(&stage.path.join(name), &bytes)?;
        }
    }
    let loaded = checked_program(&stage.path)
        .map_err(|error| prepared_error(error, &stage.path, &source))?;
    validate_io(&loaded, &stage.path)?;
    session.synchronize().map_err(runtime_error)?;
    let start = Instant::now();
    let stdout = session
        .run(&loaded.source, &loaded.program, limits.execution())
        .map_err(|diagnostic| prepared_error(runtime_error(diagnostic), &stage.path, &source))?;
    let training_elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let weights = read_regular(&stage.path.join("model.safetensors"), MAX_WEIGHT_BYTES)?;
    files.insert("model.safetensors".into(), annotations::digest(&weights));
    let state_path = stage.path.join("optimizer.nstate");
    if state_path.try_exists().map_err(io_error)? {
        files.insert(
            "optimizer.nstate".into(),
            annotations::digest(&read_regular(&state_path, MAX_WEIGHT_BYTES)?),
        );
    }
    let train_metrics = evaluate_split(
        &stage.path,
        &verified.manifest,
        &loaded,
        "train",
        limits.execution(),
        &session,
    )
    .map_err(|error| prepared_error(error, &stage.path, &source))?;
    let validation_metrics = evaluate_split(
        &stage.path,
        &verified.manifest,
        &loaded,
        "validation",
        limits.execution(),
        &session,
    )
    .map_err(|error| prepared_error(error, &stage.path, &source))?;
    for (name, hash) in &files {
        if annotations::digest(&read_regular(
            &stage.path.join(name),
            if matches!(name.as_str(), "model.safetensors" | "optimizer.nstate") {
                MAX_WEIGHT_BYTES
            } else {
                MAX_FILE_BYTES
            },
        )?) != *hash
        {
            return Err(problem("NR-TEXT-107", "Snapshot changed during execution"));
        }
    }
    let edited = files.get("main.nr") != Some(&verified.settings.generated_program_sha256);
    let progress = if exact_generated_code(&stage.path, &verified)? {
        Some(TrainingProgress {
            checkpoint_contract_version: 1,
            epochs_this_run: epochs,
            completed_epochs,
            parent_run_id: parent.as_ref().map(|receipt| receipt.run_id.clone()),
            parent_receipt_sha256: parent_receipt_hash.clone(),
            parent_device: parent.as_ref().map(|receipt| receipt.device.clone()),
            device_override: resumed && options.values.contains_key("--device"),
        })
    } else {
        None
    };
    let mut receipt = RunReceipt {
        schema_version: 5,
        workflow_version: VERSION.into(),
        neura_version: env!("CARGO_PKG_VERSION").into(),
        runtime_binary_sha256: binary_sha256()?,
        device: session.info().clone(),
        run_id: String::new(),
        files,
        generation_settings: verified.settings.clone(),
        program_edited: edited,
        progress,
        limits,
        inference_batch: EVALUATION_BATCH,
        train_metrics,
        validation_metrics,
        program_stdout: stdout,
    };
    validate_progress(&stage.path, &receipt, &verified)?;
    // A concurrent edit of any input invalidates publication, even if our
    // private snapshot already completed successfully.
    if let Some(parent) = &parent {
        verify_run_hashes(&source, parent)?;
        if Some(annotations::digest(&read_regular(
            &source.join("run.json"),
            MAX_FILE_BYTES,
        )?)) != parent_receipt_hash
        {
            return Err(problem(
                "NR-TEXT-107",
                "Parent receipt changed during resume",
            ));
        }
    } else {
        for (name, expected) in &input_files {
            if annotations::digest(&read_regular(&source.join(name), MAX_FILE_BYTES)?) != *expected
            {
                return Err(problem(
                    "NR-TEXT-107",
                    "Prepared input changed during training",
                ));
            }
        }
        if code_files(&source)? != code_files(&stage.path)? {
            return Err(problem(
                "NR-TEXT-107",
                "Prepared source inventory changed during training",
            ));
        }
        validate_control(&source, epochs, false)?;
    }
    receipt.run_id = receipt_id(&receipt)?;
    new_file(&stage.path.join("run.json"), &json_bytes(&receipt)?)?;
    let output = stage.publish()?;
    Ok(
        json!({"message_type":if resumed {"text_resumed"} else {"text_trained"},"path":output,"run_id":receipt.run_id,"train":receipt.train_metrics,"validation":receipt.validation_metrics,"classes":verified.manifest.classes,"program_edited":edited,"progress":receipt.progress,"optimizer_state_saved":receipt.files.contains_key("optimizer.nstate"),"elapsed_ms":start.elapsed().as_secs_f64()*1000.0,"training_elapsed_ms":training_elapsed_ms,"training_timing_scope":"synchronized_main_execution_excluding_device_initialization","device":receipt.device,"recorded_device":parent.as_ref().map(|receipt| &receipt.device),"device_override":resumed && options.values.contains_key("--device"),"test_evaluated":false}),
    )
}

fn verify_run_hashes(directory: &Path, receipt: &RunReceipt) -> Result<()> {
    for (name, expected) in &receipt.files {
        let bytes = read_regular(
            &directory.join(name),
            if matches!(name.as_str(), "model.safetensors" | "optimizer.nstate") {
                MAX_WEIGHT_BYTES
            } else {
                MAX_FILE_BYTES
            },
        )?;
        if annotations::digest(&bytes) != *expected {
            return Err(problem(
                "NR-TEXT-107",
                format!("Run artifact changed while predicting: {name}"),
            ));
        }
    }
    let sources = code_files(directory)?;
    if sources
        .iter()
        .any(|(name, bytes)| receipt.files.get(name) != Some(&annotations::digest(bytes)))
        || sources.len()
            != receipt
                .files
                .keys()
                .filter(|name| name.ends_with(".nr"))
                .count()
    {
        return Err(problem(
            "NR-TEXT-107",
            "Neura source inventory changed while predicting",
        ));
    }
    Ok(())
}

fn load_run(directory: &Path) -> Result<(RunReceipt, VerifiedDataset, LoadedProgram)> {
    let receipt: RunReceipt = read_json(&directory.join("run.json"))?;
    if receipt.runtime_binary_sha256 != binary_sha256()? {
        return Err(problem(
            "NR-TEXT-111",
            "Run requires its recorded Neura executable; use the original build or prepare and train a new dataset",
        ));
    }
    if receipt.schema_version != 5
        || receipt.workflow_version != VERSION
        || receipt.neura_version != env!("CARGO_PKG_VERSION")
        || !valid_digest(&receipt.run_id)
        || receipt_id(&receipt)? != receipt.run_id
        || receipt.inference_batch != EVALUATION_BATCH
    {
        return Err(problem(
            "NR-TEXT-111",
            "Unsupported, incompatible or modified run receipt",
        ));
    }
    validate_settings(&receipt.generation_settings)?;
    neura_runtime::validate_device_info(&receipt.device).map_err(runtime_error)?;
    if receipt.limits.max_steps == 0
        || receipt.limits.max_total_elements == 0
        || receipt.limits.max_matmul_work == 0
        || receipt.files.len() > 72
    {
        return Err(problem(
            "NR-TEXT-111",
            "Invalid run limits or snapshot inventory",
        ));
    }
    for name in [
        "manifest.json",
        "settings.json",
        "train.csv",
        "validation.csv",
        "test.csv",
        "main.nr",
        "model.safetensors",
        CONTROL_FILE,
    ] {
        if !receipt.files.contains_key(name) {
            return Err(problem(
                "NR-TEXT-111",
                format!("Run receipt is missing {name}"),
            ));
        }
    }
    for (name, expected) in &receipt.files {
        let path = Path::new(name);
        if path
            .components()
            .any(|c| !matches!(c, Component::Normal(_)))
            || !valid_digest(expected)
        {
            return Err(problem("NR-TEXT-111", "Unsafe run artifact path or digest"));
        }
        let actual = annotations::digest(&read_regular(
            &directory.join(path),
            if matches!(name.as_str(), "model.safetensors" | "optimizer.nstate") {
                MAX_WEIGHT_BYTES
            } else {
                MAX_FILE_BYTES
            },
        )?);
        if actual != *expected {
            return Err(problem(
                "NR-TEXT-107",
                format!("Run artifact fingerprint mismatch: {name}"),
            ));
        }
    }
    let code = code_files(directory)?;
    if code
        .iter()
        .any(|(name, bytes)| receipt.files.get(name) != Some(&annotations::digest(bytes)))
        || receipt
            .files
            .keys()
            .filter(|name| name.ends_with(".nr"))
            .count()
            != code.len()
    {
        return Err(problem(
            "NR-TEXT-107",
            "Neura code inventory differs from the saved run",
        ));
    }
    let verified = verify_dataset(directory)?;
    if serde_json::to_value(&verified.settings).map_err(data_error)?
        != serde_json::to_value(&receipt.generation_settings).map_err(data_error)?
    {
        return Err(problem(
            "NR-TEXT-111",
            "Run settings differ from the receipt",
        ));
    }
    let loaded = checked_program(directory)?;
    validate_io(&loaded, directory)?;
    validate_progress(directory, &receipt, &verified)?;
    Ok((receipt, verified, loaded))
}
fn evaluate(options: &Options) -> Result<Value> {
    let directory = Path::new(&options.positional[0])
        .canonicalize()
        .map_err(io_error)?;
    let (receipt, verified, loaded) = load_run(&directory)?;
    let session = requested_session(options, saved_device_request(&receipt.device)?)?;
    let split = options
        .values
        .get("--split")
        .map(String::as_str)
        .unwrap_or("test");
    if !["validation", "test"].contains(&split) {
        return Err(cli("--split must be validation or test"));
    }
    let metrics = evaluate_split(
        &directory,
        &verified.manifest,
        &loaded,
        split,
        receipt.limits.execution(),
        &session,
    )?;
    session.synchronize().map_err(runtime_error)?;
    verify_run_hashes(&directory, &receipt)?;
    Ok(
        json!({"message_type":"text_evaluated","path":directory,"run_id":receipt.run_id,"split":split,"classes":verified.manifest.classes,"majority_class":verified.manifest.classes[verified.manifest.majority_class_index],"metrics":metrics,"scores_are_probabilities":false,"device":session.info(),"recorded_device":receipt.device,"device_override":options.values.contains_key("--device")}),
    )
}
fn suggest(options: &Options) -> Result<Value> {
    let directory = Path::new(&options.positional[0])
        .canonicalize()
        .map_err(io_error)?;
    let destination = new_destination_outside(
        Path::new(&options.positional[2]),
        &directory,
        "Proposal destination must be outside the saved run directory",
    )?;
    let (receipt, verified, loaded) = load_run(&directory)?;
    let session = requested_session(options, saved_device_request(&receipt.device)?)?;
    let (target, _) = annotations::load(Path::new(&options.positional[1])).map_err(data_error)?;
    if !verified
        .manifest
        .classes
        .iter()
        .all(|c| target.classes.contains(c))
    {
        return Err(problem(
            "NR-TEXT-112",
            "Target project must declare every trained class; scores always use the saved training order",
        ));
    }
    let eligible: Vec<_> = target
        .samples
        .iter()
        .filter(|s| {
            s.kind == SampleKind::Text
                && !s.annotations.iter().any(|a| {
                    a.status == ReviewStatus::Accepted && matches!(a.target, Target::Class)
                })
                && text::features(s.text.as_deref().unwrap_or(""))
                    .iter()
                    .any(|v| *v != 0.0)
        })
        .collect();
    let mut lines = String::new();
    let mut proposed = 0;
    for samples in eligible.chunks(EVALUATION_BATCH) {
        let mut features = Vec::with_capacity(samples.len() * text::FEATURE_COUNT);
        for sample in samples {
            features.extend(text::features(sample.text.as_deref().unwrap_or("")));
        }
        let scores = predict(
            &loaded,
            features,
            samples.len(),
            verified.manifest.classes.len(),
            receipt.limits.execution(),
            &session,
        )?;
        for (sample, output) in samples
            .iter()
            .zip(scores.values.chunks_exact(verified.manifest.classes.len()))
        {
            let class = argmax(output)?;
            let id = format!(
                "text-{}",
                annotations::digest(
                    &serde_json::to_vec(&json!([receipt.run_id, sample.id, sample.sha256]))
                        .map_err(data_error)?
                )
            );
            // The deterministic ID also identifies a previous human decision or
            // display edit. Never recreate or overwrite that reviewed proposal.
            if sample.annotations.iter().any(|existing| existing.id == id) {
                continue;
            }
            let annotation = Annotation {
                id,
                label: verified.manifest.classes[class].clone(),
                status: ReviewStatus::Proposed,
                origin: Origin::Model,
                confidence: None,
                producer: Some(format!("neura-text@{}", receipt.run_id)),
                color: None,
                target: Target::Class,
            };
            let line = serde_json::to_string(&json!({"sample_id":sample.id,"source_sha256":sample.sha256,"annotation":annotation})).map_err(data_error)?;
            if line.len() + 1 > MAX_FILE_BYTES.saturating_sub(lines.len()) {
                return Err(problem("NR-TEXT-104", "Proposals exceed 8 MiB"));
            }
            lines.push_str(&line);
            lines.push('\n');
            proposed += 1;
        }
    }
    annotations::merge_proposals(&target, &lines).map_err(data_error)?;
    session.synchronize().map_err(runtime_error)?;
    verify_run_hashes(&directory, &receipt)?;
    let stage = Stage::new(&destination)?;
    let staged_file = stage.path.join("proposals.jsonl");
    new_file(&staged_file, lines.as_bytes())?;
    rename_new(&staged_file, &stage.destination).map_err(io_error)?;
    let output = stage.destination.clone();
    Ok(
        json!({"message_type":"text_suggested","path":output,"run_id":receipt.run_id,"proposed":proposed,"skipped":target.samples.len()-proposed,"scores_are_probabilities":false,"imported":false,"device":session.info(),"recorded_device":receipt.device,"device_override":options.values.contains_key("--device")}),
    )
}

fn dispatch(args: &[String]) -> Result<Value> {
    match args[0].as_str() {
        "prepare" => prepare(&Options::parse(
            &args[1..],
            &[
                "--seed",
                "--validation-percent",
                "--test-percent",
                "--epochs",
                "--batch",
                "--accumulate",
                "--lr",
                "--recipe",
                "--init-seed",
            ],
            2,
        )?),
        "train" => train(&Options::parse(
            &args[1..],
            &[
                "--max-steps",
                "--max-total-elements",
                "--max-matmul-work",
                "--device",
                "--checkpoint-dir",
            ],
            2,
        )?),
        "resume" => resume(&Options::parse(
            &args[1..],
            &[
                "--epochs",
                "--max-steps",
                "--max-total-elements",
                "--max-matmul-work",
                "--device",
                "--checkpoint-dir",
            ],
            2,
        )?),
        "recover" => checkpoint_journal::recover(&Options::parse(&args[1..], &["--device"], 2)?),
        "evaluate" => evaluate(&Options::parse(&args[1..], &["--split", "--device"], 1)?),
        "suggest" => suggest(&Options::parse(&args[1..], &["--device"], 3)?),
        name => Err(cli(format!(
            "Unknown text command {name}; see 'neura text --help'"
        ))),
    }
}
pub fn execute(args: &[String]) -> io::Result<u8> {
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        io::stdout().lock().write_all(HELP.as_bytes())?;
        io::stdout().lock().write_all(CHECKPOINT_HELP.as_bytes())?;
        return Ok(0);
    }
    let json_mode = args.iter().any(|a| a == "--json");
    match dispatch(args) {
        Ok(value) => {
            if json_mode {
                writeln!(io::stdout().lock(), "{value}")?;
            } else {
                let kind = value["message_type"].as_str().unwrap_or("");
                let path = value["path"].as_str().unwrap_or("");
                let message = match kind {
                    "text_prepared" => format!(
                        "Датасет подготовлен: {path}\nСтрок: {}. Классов: {}. Батч: {}, накопление: {}.\nИзменяйте main.nr, затем создайте новый запуск.",
                        value["counts"]["included_rows"],
                        value["classes"].as_array().map_or(0, Vec::len),
                        value["generation_settings"]["batch"],
                        value["generation_settings"]["accumulation_steps"]
                    ),
                    "text_trained" | "text_resumed" => format!(
                        "Модель обучена программой Neura: {path}\nTrain accuracy: {}. Validation accuracy: {}. Test пока не оценивался.",
                        value["train"]["accuracy"], value["validation"]["accuracy"]
                    ),
                    "text_evaluated" => format!(
                        "Оценка {}: accuracy {}, majority baseline {}\nRun: {path}",
                        value["split"],
                        value["metrics"]["accuracy"],
                        value["metrics"]["majority_accuracy"]
                    ),
                    "text_suggested" => format!(
                        "Предложений: {}. Файл: {path}\nПроверьте их в студии; target-проект не изменён. Оценки модели не являются вероятностями.",
                        value["proposed"]
                    ),
                    _ => value.to_string(),
                };
                writeln!(io::stdout().lock(), "{message}")?;
                if let Some(device) = value.get("device") {
                    let selected = device["selected"].as_str().unwrap_or("");
                    let suffix = device["ordinal"]
                        .as_u64()
                        .map_or(String::new(), |ordinal| format!(":{ordinal}"));
                    writeln!(io::stdout().lock(), "Устройство: {selected}{suffix}")?;
                    if let Some(reason) = device["fallback_reason"].as_str() {
                        writeln!(io::stdout().lock(), "Auto использует CPU: {reason}")?;
                    }
                }
            }
            Ok(0)
        }
        Err(error) => {
            crate::write_diagnostic(&error.diagnostic, json_mode, false)?;
            Ok(error.exit)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neura_core::Source;
    #[test]
    fn argmax_is_finite_and_ties_keep_training_class_order() {
        assert_eq!(argmax(&[-2.0, -1.0, -1.0]).ok(), Some(1));
        assert!(argmax(&[f32::NAN, 1.0]).is_err());
        assert!(argmax(&[]).is_err());
    }
    #[test]
    fn receipt_metric_f64_values_round_trip_without_changing_the_digest() {
        // 28/30 exercises a decimal that serde_json's fast float parser can
        // otherwise round one ULP differently from its serializer.
        let value = 28.0f64 / 30.0;
        let bytes = serde_json::to_vec(&value).unwrap();
        let decoded: f64 = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(value.to_bits(), decoded.to_bits());
    }
    #[test]
    fn generated_model_is_real_checked_neura_with_bounded_workflow_io() {
        let settings = TrainingSettings {
            schema_version: 4,
            generated_trainer_version: 1,
            recipe: Recipe::Adamw,
            init_seed: 42,
            initialization_algorithm: neura_runtime::RANDN_ALGORITHM.into(),
            epochs: 80,
            batch: 7,
            accumulation_steps: 1,
            lr: 0.3,
            generated_program_sha256: "0".repeat(64),
            preparation_binary_sha256: "0".repeat(64),
        };
        let root = std::env::current_dir().unwrap();
        let source = Source::new(
            root.join("main.nr").to_string_lossy(),
            generated_program(3, &settings),
        );
        let program = neura_core::parse(&source).unwrap();
        let checked = neura_core::check(&source, &program);
        assert!(
            !matches!(
                checked.status,
                CheckStatus::Invalid | CheckStatus::Unsupported
            ),
            "{:?}",
            checked.diagnostics
        );
        assert!(validate_io(&LoadedProgram { source, program }, &root).is_ok());
    }
    #[test]
    fn inference_cannot_save_weights_through_a_helper() {
        let root = std::env::current_dir().unwrap();
        let source = Source::new(
            root.join("main.nr").to_string_lossy(),
            "fn helper(x: Tensor[f32, 1]) -> Tensor[f32, 1]:\n    save_tensors(\"model.safetensors\", x)\n    return x\nfn predict(x: Tensor[f32, 1]) -> Tensor[f32, 1]:\n    return helper(x)\nfn main() -> unit:\n    print(0)\n",
        );
        let program = neura_core::parse(&source).unwrap();
        assert!(validate_io(&LoadedProgram { source, program }, &root).is_err());
    }
    #[test]
    fn state_io_is_pinned_and_cannot_be_hidden_in_prediction_helpers() {
        let root = std::env::current_dir().unwrap();
        for (call, allowed) in [
            ("save_state(\"optimizer.nstate\", (zeros(1), 0))", true),
            ("save_state(\"../outside.nstate\", (zeros(1), 0))", false),
            ("load_state(\"model.safetensors\", zeros(1))", false),
        ] {
            let source = Source::new(
                root.join("main.nr").to_string_lossy(),
                format!("fn main() -> unit:\n    {call}\n"),
            );
            let program = neura_core::parse(&source).unwrap();
            assert_eq!(
                validate_io(&LoadedProgram { source, program }, &root).is_ok(),
                allowed
            );
        }
        let source = Source::new(
            root.join("main.nr").to_string_lossy(),
            "fn helper(x: Tensor[f32, 1]) -> Tensor[f32, 1]:\n    return load_state(\"optimizer.nstate\", x)\nfn predict(x: Tensor[f32, 1]) -> Tensor[f32, 1]:\n    return helper(x)\nfn main() -> unit:\n    print(0)\n",
        );
        let program = neura_core::parse(&source).unwrap();
        assert!(validate_io(&LoadedProgram { source, program }, &root).is_err());
    }
    #[test]
    fn generator_settings_reject_nonfinite_and_unbounded_inputs() {
        let mut settings = TrainingSettings {
            schema_version: 4,
            generated_trainer_version: 1,
            recipe: Recipe::Adamw,
            init_seed: 42,
            initialization_algorithm: neura_runtime::RANDN_ALGORITHM.into(),
            epochs: 1,
            batch: 1,
            accumulation_steps: 1,
            lr: 0.1,
            generated_program_sha256: "0".repeat(64),
            preparation_binary_sha256: "0".repeat(64),
        };
        assert!(validate_settings(&settings).is_ok());
        settings.lr = f32::INFINITY;
        assert!(validate_settings(&settings).is_err());
        settings.lr = 0.1;
        settings.accumulation_steps = 0;
        assert!(validate_settings(&settings).is_err());
        settings.accumulation_steps = 1025;
        assert!(validate_settings(&settings).is_err());
        settings.accumulation_steps = 1;
        settings.batch = usize::MAX;
        assert!(validate_settings(&settings).is_err());
    }
    #[test]
    fn staged_publication_does_not_replace_a_concurrently_created_empty_directory() {
        let mut random = [0u8; 16];
        getrandom::fill(&mut random).unwrap();
        let name: String = random.iter().map(|v| format!("{v:02x}")).collect();
        let root = std::env::temp_dir().join(format!("neura-text-publish-{name}"));
        fs::create_dir(&root).unwrap();
        let destination = root.join("run");
        let stage = Stage::new(&destination).ok().unwrap();
        let stage_path = stage.path.clone();
        new_file(&stage.path.join("owned.txt"), b"complete stage")
            .ok()
            .unwrap();
        fs::create_dir(&destination).unwrap();
        assert!(stage.publish().is_err());
        assert!(destination.is_dir());
        assert_eq!(fs::read_dir(&destination).unwrap().count(), 0);
        assert!(!stage_path.exists());
        fs::remove_dir(&destination).unwrap();
        fs::remove_dir(root).unwrap();
    }
    #[cfg(windows)]
    fn rename_fixture() -> (PathBuf, PathBuf, PathBuf, File) {
        use std::os::windows::fs::OpenOptionsExt;
        let mut random = [0u8; 16];
        getrandom::fill(&mut random).unwrap();
        let suffix: String = random.iter().map(|v| format!("{v:02x}")).collect();
        let root = std::env::temp_dir().join(format!("neura-rename-sharing-{suffix}"));
        fs::create_dir(&root).unwrap();
        let source = root.join("source");
        let destination = root.join("destination");
        fs::create_dir(&source).unwrap();
        new_file(&source.join("owned.txt"), b"complete source")
            .ok()
            .unwrap();
        let handle = OpenOptions::new()
            .read(true)
            .share_mode(3) // FILE_SHARE_READ | FILE_SHARE_WRITE; no DELETE.
            .custom_flags(0x02000000) // FILE_FLAG_BACKUP_SEMANTICS for directory.
            .open(&source)
            .unwrap();
        (root, source, destination, handle)
    }
    #[test]
    #[cfg(windows)]
    fn directory_publication_waits_for_a_short_lived_windows_reader() {
        let (root, source, destination, handle) = rename_fixture();
        let reader = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(10));
            drop(handle);
        });
        let result = rename_new(&source, &destination);
        reader.join().unwrap();
        result.unwrap();
        assert!(!source.exists());
        assert_eq!(
            fs::read(destination.join("owned.txt")).unwrap(),
            b"complete source"
        );
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    #[cfg(windows)]
    fn persistent_windows_sharing_failure_returns_without_publishing_or_losing_source() {
        let (root, source, destination, handle) = rename_fixture();
        let error = rename_new(&source, &destination).unwrap_err();
        assert!(matches!(error.raw_os_error(), Some(5 | 32)));
        assert!(!destination.exists());
        assert_eq!(
            fs::read(source.join("owned.txt")).unwrap(),
            b"complete source"
        );
        let diagnostic = rename_error(&source, &destination, error).diagnostic;
        assert_eq!(diagnostic.code, "NR-TEXT-101");
        assert!(diagnostic.message.contains("publish without replacement"));
        assert!(
            diagnostic
                .message
                .contains(source.to_string_lossy().as_ref())
        );
        assert!(
            diagnostic
                .message
                .contains(destination.to_string_lossy().as_ref())
        );
        assert!(diagnostic.message.contains("raw_os_error=Some("));
        drop(handle);
        rename_new(&source, &destination).unwrap();
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn failed_snapshot_points_to_prepared_code_only_when_its_bytes_still_match() {
        let mut random = [0u8; 16];
        getrandom::fill(&mut random).unwrap();
        let suffix: String = random.iter().map(|v| format!("{v:02x}")).collect();
        let root = std::env::temp_dir().join(format!("neura-text-span-{suffix}"));
        fs::create_dir(&root).unwrap();
        let original = root.join("main.nr");
        let stage = root.join("private-stage");
        let code = "fn main() -> unit:\n    print(0)\n";
        new_file(&original, code.as_bytes()).ok().unwrap();
        let source = Source::new(stage.join("main.nr").to_string_lossy(), code);
        let diagnostic = Diagnostic::error(
            &source,
            neura_core::Span::new(3, 7),
            "NR-TYPE-001",
            "check",
            "example failure",
        );
        let old_span = diagnostic.primary_span.clone().unwrap();
        let mapped = prepared_error(runtime_error(diagnostic.clone()), &stage, &root);
        let mapped_span = mapped.diagnostic.primary_span.as_ref().unwrap();
        assert_eq!(Path::new(&mapped_span.path), original);
        assert_eq!(mapped_span.source_sha256, old_span.source_sha256);
        assert_eq!((mapped_span.byte_start, mapped_span.byte_end), (3, 7));
        fs::write(&original, b"changed after snapshot\n").unwrap();
        let stale = prepared_error(runtime_error(diagnostic), &stage, &root);
        assert_eq!(
            stale.diagnostic.primary_span.as_ref().unwrap().path,
            old_span.path
        );
        fs::remove_file(original).unwrap();
        fs::remove_dir(root).unwrap();
    }
}
