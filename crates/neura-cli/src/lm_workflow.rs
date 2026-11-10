//! A bounded, inspectable byte-language-model workflow. Every model operation,
//! gradient and optimizer update executes ordinary Neura source. The host owns
//! document boundaries, deterministic sampling, immutable journals and reports.
use neura_core::{Diagnostic, LoadedProgram};
use neura_runtime::{DeviceInfo, DeviceRequest, ExecutionLimits, ExecutionSession, TensorData};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const HELP: &str = "Neura: a bounded byte Transformer workflow\n\n  neura lm new <new-project> [--corpus documents.jsonl] [--width 8] [--context 16] [--blocks 1] [--heads 1] [--accumulate 2] [--seed 42] [--lr 0.01] [--warmup 4] [--json]\n  neura lm plan <project> [--device cpu|cuda|cuda:N] [--json]\n  neura lm train <project> <new-run> [--steps 20] [--device cpu|cuda|cuda:N] [--json]\n  neura lm resume <run> <new-run> --steps N [--json]\n  neura lm recover <interrupted-run> <new-run> [--json]\n  neura lm evaluate <run> [--split validation|test] [--json]\n  neura lm generate <run> --prompt TEXT [--tokens 64] [--temperature 0.8] [--seed 42] [--json]\n\nCorpus: UTF-8 JSONL, one {\"split\":\"train|validation|test\",\"text\":\"...\"} document per line.\nAll three splits must be nonempty. Duplicate documents are rejected before windowing.\nTraining defaults to CPU; explicit CUDA never falls back. Resume preserves the device.\nEach completed optimizer update is an immutable, checksum-verified generation.\nRecover tries older complete generations if the newest is damaged.\nThis is a small-model reference workflow; no mixed precision, KV cache or distributed training.\n";
const FORMAT: &str = "neura-lm-v1.byte256.pad256.window-v1.splitmix64-v1";
const MAX_CORPUS: usize = 2 * 1024 * 1024;
const MAX_SOURCE: usize = 1024 * 1024;
const MAX_CHECKPOINT_MANIFEST: usize = 8 * 1024 * 1024;
const MAX_DOCS: usize = 10_000;
const MAX_UPDATES: u64 = 100_000;
static NEXT: AtomicU64 = AtomicU64::new(0);
type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    format: String,
    width: usize,
    context: usize,
    blocks: usize,
    #[serde(default = "one_head")]
    heads: usize,
    accumulate: usize,
    seed: u64,
    learning_rate: f32,
    warmup: u64,
}
fn one_head() -> usize {
    1
}

impl Default for Config {
    fn default() -> Self {
        Self {
            format: FORMAT.into(),
            width: 8,
            context: 16,
            blocks: 1,
            heads: 1,
            accumulate: 2,
            seed: 42,
            learning_rate: 0.01,
            warmup: 4,
        }
    }
}

impl Config {
    fn validate(&self) -> Result<()> {
        if self.format != FORMAT
            || !(2..=64).contains(&self.width)
            || !(2..=128).contains(&self.context)
            || !(1..=4).contains(&self.blocks)
            || self.heads == 0
            || self.heads > self.width
            || !self.width.is_multiple_of(self.heads)
            || !(1..=32).contains(&self.accumulate)
            || self.seed > (i64::MAX - 32) as u64
            || !self.learning_rate.is_finite()
            || !(0.0..=1.0).contains(&self.learning_rate)
            || self.learning_rate == 0.0
            || self.warmup > MAX_UPDATES
        {
            return Err("Invalid LM config: width 2..64, context 2..128, blocks 1..4, heads must divide width, accumulate 1..32, seed <= i64::MAX-32, finite lr in (0,1], warmup <= 100000".into());
        }
        if self.lr(1) <= 0.0 || self.lr(MAX_UPDATES) <= 0.0 {
            return Err("Learning rate underflows f32 within the supported scheduler range".into());
        }
        Ok(())
    }
    fn parameters(&self) -> u64 {
        let w = self.width as u64;
        (513 + self.context as u64) * w + self.blocks as u64 * (8 * w * w + 3 * w) + 256
    }
    fn lr(&self, next: u64) -> f32 {
        if self.warmup == 0 {
            return self.learning_rate;
        }
        let ratio = next as f64 / self.warmup as f64;
        self.learning_rate * ratio.min(1.0 / ratio.sqrt()) as f32
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Document {
    split: String,
    text: String,
}

#[derive(Clone)]
struct Window {
    ids: Vec<i64>,
    labels: Vec<i64>,
    valid: usize,
}

struct Project {
    config: Config,
    documents: Vec<Document>,
    source: String,
    identity: String,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Run {
    format: String,
    identity: String,
    device: DeviceInfo,
    target_updates: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Generation {
    format: String,
    identity: String,
    step: u64,
    epoch: u64,
    cursor: usize,
    seed: u64,
    checkpoint_sha256: String,
}

struct Options {
    paths: Vec<PathBuf>,
    json: bool,
    device: Option<String>,
    steps: Option<u64>,
    corpus: Option<PathBuf>,
    config: Config,
    prompt: Option<String>,
    tokens: usize,
    temperature: f64,
    seed: u64,
    split: String,
}

fn parse(command: &str, args: &[String]) -> Result<Options> {
    let mut o = Options {
        paths: vec![],
        json: false,
        device: None,
        steps: None,
        corpus: None,
        config: Config::default(),
        prompt: None,
        tokens: 64,
        temperature: 0.8,
        seed: 42,
        split: "test".into(),
    };
    let mut seen = HashSet::new();
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        if !arg.starts_with('-') {
            o.paths.push(PathBuf::from(arg));
            continue;
        }
        if !seen.insert(arg.clone()) {
            return Err(format!("Repeated option {arg}"));
        }
        if arg == "--json" {
            o.json = true;
            continue;
        }
        let allowed = match command {
            "new" => matches!(
                arg.as_str(),
                "--corpus"
                    | "--width"
                    | "--context"
                    | "--blocks"
                    | "--heads"
                    | "--accumulate"
                    | "--seed"
                    | "--lr"
                    | "--warmup"
            ),
            "plan" => arg == "--device",
            "train" => matches!(arg.as_str(), "--steps" | "--device"),
            "resume" => arg == "--steps",
            "evaluate" => arg == "--split",
            "generate" => matches!(
                arg.as_str(),
                "--prompt" | "--tokens" | "--temperature" | "--seed"
            ),
            _ => false,
        };
        if !allowed {
            return Err(format!("Unexpected {command} option {arg}"));
        }
        let value = it.next().ok_or_else(|| format!("{arg} requires a value"))?;
        let invalid = || format!("Invalid {arg}: {value}");
        match arg.as_str() {
            "--corpus" => o.corpus = Some(PathBuf::from(value)),
            "--device" => {
                let r = DeviceRequest::parse(value).map_err(|d| d.message.clone())?;
                if r == DeviceRequest::Auto {
                    return Err(
                        "LM requires an explicit cpu or cuda device; auto is not reproducible"
                            .into(),
                    );
                }
                o.device = Some(value.clone());
            }
            "--width" => o.config.width = value.parse().map_err(|_| invalid())?,
            "--context" => o.config.context = value.parse().map_err(|_| invalid())?,
            "--blocks" => o.config.blocks = value.parse().map_err(|_| invalid())?,
            "--heads" => o.config.heads = value.parse().map_err(|_| invalid())?,
            "--accumulate" => o.config.accumulate = value.parse().map_err(|_| invalid())?,
            "--warmup" => o.config.warmup = value.parse().map_err(|_| invalid())?,
            "--lr" => o.config.learning_rate = value.parse().map_err(|_| invalid())?,
            "--steps" => o.steps = Some(value.parse().map_err(|_| invalid())?),
            "--prompt" => o.prompt = Some(value.clone()),
            "--tokens" => o.tokens = value.parse().map_err(|_| invalid())?,
            "--temperature" => o.temperature = value.parse().map_err(|_| invalid())?,
            "--seed" => {
                o.seed = value.parse().map_err(|_| invalid())?;
                o.config.seed = o.seed;
            }
            "--split" => o.split = value.clone(),
            _ => unreachable!(),
        }
    }
    let paths = if matches!(command, "train" | "resume" | "recover") {
        2
    } else {
        1
    };
    if o.paths.len() != paths {
        return Err(format!(
            "{command} requires {paths} path argument(s); use neura lm --help"
        ));
    }
    o.config.validate()?;
    if o.steps.is_some_and(|n| n > MAX_UPDATES) {
        return Err("--steps must be at most 100000".into());
    }
    if command == "resume" && o.steps.is_none() {
        return Err("resume requires --steps N (additional optimizer updates)".into());
    }
    if !matches!(o.split.as_str(), "validation" | "test") {
        return Err("--split must be validation or test".into());
    }
    if o.tokens > 4096 || !o.temperature.is_finite() || !(0.0..=100.0).contains(&o.temperature) {
        return Err(
            "--tokens must be <= 4096 and temperature finite in 0..100 (0 = greedy)".into(),
        );
    }
    if command == "generate"
        && o.prompt
            .as_ref()
            .is_none_or(|s| s.is_empty() || s.len() > 65536)
    {
        return Err("generate requires a nonempty --prompt of at most 65536 UTF-8 bytes".into());
    }
    Ok(o)
}

pub fn execute(args: &[String]) -> io::Result<u8> {
    if args.is_empty() || args == ["--help"] || args == ["-h"] {
        io::stdout().lock().write_all(HELP.as_bytes())?;
        return Ok(0);
    }
    let json_mode = args.iter().any(|s| s == "--json");
    let result = (|| {
        let command = args[0].as_str();
        if !matches!(
            command,
            "new" | "plan" | "train" | "resume" | "recover" | "evaluate" | "generate"
        ) {
            return Err(format!("Unknown LM command {command}"));
        }
        let options = parse(command, &args[1..])?;
        match command {
            "new" => create(&options),
            "plan" => plan(&options),
            "train" | "resume" | "recover" => train(command, &options),
            "evaluate" => evaluate(&options),
            "generate" => generate(&options),
            _ => unreachable!(),
        }
    })();
    match result {
        Ok(value) => {
            if json_mode {
                writeln!(io::stdout().lock(), "{}", serde_json::to_string(&value)?)?;
            } else {
                writeln!(
                    io::stdout().lock(),
                    "{}",
                    serde_json::to_string_pretty(&value)?
                )?;
            }
            Ok(0)
        }
        Err(message) => {
            let d = Diagnostic::external("NR-LM-001", "lm", message);
            if json_mode {
                writeln!(io::stderr().lock(), "{}", serde_json::to_string(&d)?)?;
            } else {
                writeln!(io::stderr().lock(), "{}", d.render())?;
            }
            Ok(1)
        }
    }
}

fn bounded(path: &Path, max: usize) -> Result<Vec<u8>> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !file.metadata().map_err(|e| e.to_string())?.is_file() {
        return Err(format!("{} must be a regular file", path.display()));
    }
    let mut bytes = vec![];
    file.take(max as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() > max {
        return Err(format!("{} exceeds the {max} byte limit", path.display()));
    }
    Ok(bytes)
}
fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn json_read<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    serde_json::from_slice(&bounded(path, MAX_SOURCE)?)
        .map_err(|e| format!("{}: {e}", path.display()))
}
fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    file.write_all(bytes)
        .and_then(|_| file.sync_all())
        .map_err(|e| e.to_string())
}
fn write_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    write_new(
        path,
        &serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?,
    )
}
fn corpus(bytes: &[u8]) -> Result<Vec<Document>> {
    let text = std::str::from_utf8(bytes).map_err(|e| e.to_string())?;
    let mut docs = vec![];
    let mut seen = HashSet::new();
    let mut splits = [0; 3];
    for (line, value) in text.lines().enumerate() {
        if value.trim().is_empty() {
            continue;
        }
        if docs.len() >= MAX_DOCS {
            return Err("Corpus exceeds 10000 documents".into());
        }
        let mut doc: Document =
            serde_json::from_str(value).map_err(|e| format!("Corpus line {}: {e}", line + 1))?;
        doc.text = doc.text.replace("\r\n", "\n").trim().to_owned();
        let index = match doc.split.as_str() {
            "train" => 0,
            "validation" => 1,
            "test" => 2,
            _ => return Err(format!("Unknown split on line {}", line + 1)),
        };
        if doc.text.len() < 2 {
            return Err(format!(
                "Document {} needs at least two UTF-8 bytes",
                line + 1
            ));
        }
        if !seen.insert(hash(doc.text.as_bytes())) {
            return Err(format!(
                "Duplicate normalized document on line {}; remove duplicates across and within splits",
                line + 1
            ));
        }
        splits[index] += 1;
        docs.push(doc);
    }
    if splits.contains(&0) {
        return Err(
            "Corpus requires separate nonempty train, validation and test document splits".into(),
        );
    }
    Ok(docs)
}
fn project(path: &Path) -> Result<Project> {
    let config_bytes = bounded(&path.join("config.json"), MAX_SOURCE)?;
    let config: Config = serde_json::from_slice(&config_bytes).map_err(|e| e.to_string())?;
    config.validate()?;
    let data = bounded(&path.join("documents.jsonl"), MAX_CORPUS)?;
    let source = String::from_utf8(bounded(&path.join("model.nr"), MAX_SOURCE)?)
        .map_err(|e| e.to_string())?;
    let parsed = neura_core::parse(&neura_core::Source::new(
        path.join("model.nr").to_string_lossy(),
        source.clone(),
    ))
    .map_err(|diagnostics| {
        diagnostics
            .into_iter()
            .map(|diagnostic| diagnostic.render())
            .collect::<Vec<_>>()
            .join("\n")
    })?;
    if !parsed.imports.is_empty() {
        return Err("LM model.nr must be self-contained: imports are not supported by the LM snapshot workflow; place model functions and type aliases in model.nr".into());
    }
    let identity = hash(
        format!(
            "{FORMAT}\n{}\n{}\n{}",
            hash(&config_bytes),
            hash(&data),
            hash(source.as_bytes())
        )
        .as_bytes(),
    );
    let documents = corpus(&data)?;
    let window_count = documents
        .iter()
        .map(|d| (d.text.len() - 1).div_ceil(config.context))
        .sum::<usize>();
    if window_count > 65_536 {
        return Err("Corpus exceeds 65536 windows; reduce data or increase context".into());
    }
    Ok(Project {
        config,
        documents,
        source,
        identity,
    })
}
fn windows(p: &Project, split: &str) -> Vec<Window> {
    let mut result = vec![];
    for doc in p.documents.iter().filter(|d| d.split == split) {
        let bytes = doc.text.as_bytes();
        for start in (0..bytes.len() - 1).step_by(p.config.context) {
            let valid = p.config.context.min(bytes.len() - start - 1);
            let mut ids = vec![256; p.config.context];
            let mut labels = vec![-1; p.config.context];
            for i in 0..valid {
                ids[i] = i64::from(bytes[start + i]);
                labels[i] = i64::from(bytes[start + i + 1]);
            }
            result.push(Window { ids, labels, valid });
        }
    }
    result
}

fn create(o: &Options) -> Result<Value> {
    let bytes = if let Some(path) = &o.corpus {
        bounded(path, MAX_CORPUS)?
    } else {
        concat!("{\"split\":\"train\",\"text\":\"Neura learns to predict the next byte. Small examples make errors visible.\"}\n",
            "{\"split\":\"validation\",\"text\":\"A separate validation document measures predictions on unseen text.\"}\n",
            "{\"split\":\"test\",\"text\":\"This held-out test document is reserved for final evaluation. Привет!\"}\n").as_bytes().to_vec()
    };
    corpus(&bytes)?;
    fs::create_dir(&o.paths[0]).map_err(|e| format!("New project must not exist: {e}"))?;
    write_json(&o.paths[0].join("config.json"), &o.config)?;
    write_new(&o.paths[0].join("documents.jsonl"), &bytes)?;
    write_new(
        &o.paths[0].join("model.nr"),
        model_source(&o.config).as_bytes(),
    )?;
    write_new(&o.paths[0].join("README.md"), b"# Neura byte language model\n\nEdit documents.jsonl before training. Assign whole independent documents to train, validation and test. The starter documents only exercise the workflow; they do not demonstrate useful language quality.\n\nRun `neura lm plan .`, then `neura lm train . ../run --steps 20`, `neura lm evaluate ../run --split validation`, and `neura lm generate ../run --prompt Neura`.\n\nconfig.json and model.nr jointly define the architecture: changing dimensions requires updating both. All operations, automatic gradients and AdamW updates execute ordinary Neura source.\n")?;
    Ok(
        json!({"status":"created","project":o.paths[0],"parameters":o.config.parameters(),"starter_corpus_is_quality_benchmark":false}),
    )
}

fn model_source(c: &Config) -> String {
    let (w, t, f) = (c.width, c.context, c.width * 2);
    let mut s = format!(
        "# Editable byte Transformer with configurable attention heads. Padding is input-only ID 256.\ntype Attention = ((\"query\", Tensor[f32, {w}, {w}]), (\"key\", Tensor[f32, {w}, {w}]), (\"value\", Tensor[f32, {w}, {w}]), (\"output\", Tensor[f32, {w}, {w}]))\ntype Feedforward = ((\"up_weight\", Tensor[f32, {w}, {f}]), (\"up_bias\", Tensor[f32, {f}]), (\"down_weight\", Tensor[f32, {f}, {w}]), (\"down_bias\", Tensor[f32, {w}]))\ntype Block = ((\"attention\", Attention), (\"feedforward\", Feedforward))\ntype Params = ((\"token_embedding\", Tensor[f32, 257, {w}]), (\"position_embedding\", Tensor[f32, {t}, {w}]), "
    );
    for b in 0..c.blocks {
        s.push_str(&format!("(\"block{b}\", Block), "));
    }
    s.push_str(&format!("(\"head\", ((\"weight\", Tensor[f32, {w}, 256]), (\"bias\", Tensor[f32, 256]))))\n\nfn initialize(seed: i64) -> Params:\n    return ((\"token_embedding\", randn(seed, 257, {w}) * 0.1), (\"position_embedding\", randn(seed + 1, {t}, {w}) * 0.05),\n"));
    for b in 0..c.blocks {
        let a = 2 + b * 6;
        s.push_str(&format!("        (\"block{b}\", ((\"attention\", ((\"query\", randn(seed + {a}, {w}, {w}) * 0.1), (\"key\", randn(seed + {}, {w}, {w}) * 0.1), (\"value\", randn(seed + {}, {w}, {w}) * 0.1), (\"output\", randn(seed + {}, {w}, {w}) * 0.1))), (\"feedforward\", ((\"up_weight\", randn(seed + {}, {w}, {f}) * 0.1), (\"up_bias\", zeros({f})), (\"down_weight\", randn(seed + {}, {f}, {w}) * 0.1), (\"down_bias\", zeros({w})))))),\n", a+1,a+2,a+3,a+4,a+5));
    }
    s.push_str(&format!("        (\"head\", ((\"weight\", randn(seed + {}, {w}, 256) * 0.1), (\"bias\", zeros(256)))))\n\nfn forward(p: Params, ids: Tensor[i64, 1, {t}]) -> Tensor[f32, 1, {t}, 256]:\n    let h0 = embedding(p.token_embedding, ids) + p.position_embedding\n",2+c.blocks*6));
    for b in 0..c.blocks {
        let (heads, d) = (c.heads, w / c.heads);
        s.push_str(&format!("    let n{b} = layer_norm(h{b})\n    let q{b} = transpose(reshape(n{b} @ p.block{b}.attention.query, 1, {t}, {heads}, {d}), 1, 2)\n    let k{b} = transpose(reshape(n{b} @ p.block{b}.attention.key, 1, {t}, {heads}, {d}), 1, 2)\n    let v{b} = transpose(reshape(n{b} @ p.block{b}.attention.value, 1, {t}, {heads}, {d}), 1, 2)\n    let attended{b} = reshape(transpose(causal_attention(q{b}, k{b}, v{b}), 1, 2), 1, {t}, {w})\n    let r{b} = h{b} + attended{b} @ p.block{b}.attention.output\n    let f{b} = relu(layer_norm(r{b}) @ p.block{b}.feedforward.up_weight + p.block{b}.feedforward.up_bias)\n    let h{} = r{b} + f{b} @ p.block{b}.feedforward.down_weight + p.block{b}.feedforward.down_bias\n",b+1));
    }
    s.push_str(&format!("    return layer_norm(h{}) @ p.head.weight + p.head.bias\n\nfn loss(p: Params, ids: Tensor[i64, 1, {t}], labels: Tensor[i64, 1, {t}]) -> Tensor[f32]:\n    return cross_entropy(forward(p, ids), labels, -1)\n",c.blocks));
    s
}

struct Scratch {
    directory: PathBuf,
}
impl Scratch {
    fn new() -> Result<Self> {
        for _ in 0..64 {
            let directory = std::env::temp_dir().join(format!(
                "neura-lm-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&directory) {
                Ok(()) => return Ok(Self { directory }),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e.to_string()),
            }
        }
        Err("Cannot reserve LM scratch directory".into())
    }
    fn load(&self, source: &str) -> Result<LoadedProgram> {
        let path = self.directory.join("worker.nr");
        fs::write(&path, source).map_err(|e| e.to_string())?;
        let loaded = neura_core::load(&path).map_err(|ds| {
            ds.into_iter()
                .map(|d| d.render())
                .collect::<Vec<_>>()
                .join("\n")
        })?;
        let checked = neura_core::check(&loaded.source, &loaded.program);
        if !checked.diagnostics.is_empty() {
            return Err(checked
                .diagnostics
                .into_iter()
                .map(|d| d.render())
                .collect::<Vec<_>>()
                .join("\n"));
        }
        Ok(loaded)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_file(self.directory.join("worker.nr"));
        let _ = fs::remove_dir(&self.directory);
    }
}
fn limits() -> ExecutionLimits {
    ExecutionLimits {
        max_steps: 10_000_000,
        max_total_elements: 2_000_000_000,
        max_matmul_work: 100_000_000_000,
    }
}
fn quoted(path: &Path) -> Result<String> {
    serde_json::to_string(
        &path
            .canonicalize()
            .map_err(|e| format!("{}: {e}", path.display()))?
            .to_string_lossy()
            .replace('\\', "/"),
    )
    .map_err(|e| e.to_string())
}
fn output_path(path: &Path) -> Result<String> {
    let parent = path
        .parent()
        .ok_or("Output path has no parent")?
        .canonicalize()
        .map_err(|e| e.to_string())?;
    serde_json::to_string(
        &parent
            .join(path.file_name().ok_or("Output has no filename")?)
            .to_string_lossy()
            .replace('\\', "/"),
    )
    .map_err(|e| e.to_string())
}
fn run_program(session: &ExecutionSession, scratch: &Scratch, source: &str) -> Result<()> {
    let loaded = scratch.load(source)?;
    let mut observer = |event: &neura_runtime::RuntimeEvent| {
        let value = match event {
            neura_runtime::RuntimeEvent::Metric { name, value, step } => {
                json!({"message_type":"metric","name":name,"value":value,"step":step})
            }
            neura_runtime::RuntimeEvent::Print { text } => {
                json!({"message_type":"program_output","text":text})
            }
        };
        writeln!(io::stderr().lock(), "{value}").map_err(|e| e.to_string())
    };
    session
        .run_with_observer(&loaded.source, &loaded.program, limits(), &mut observer)
        .map_err(|d| d.render())?;
    Ok(())
}
fn template(p: &Project) -> String {
    format!(
        "({}, initial, adamw_init(initial), 0, 0, {}, 0)",
        serde_json::to_string(&p.identity).unwrap(),
        p.config.seed
    )
}
fn restore(p: &Project, path: &Path) -> Result<String> {
    Ok(format!(
        "    let initial = initialize({})\n    let state = load_checkpoint({}, {})\n    assert(state[0] == {})\n    assert(state[2][2] == state[3])\n",
        p.config.seed,
        quoted(path)?,
        template(p),
        serde_json::to_string(&p.identity).unwrap()
    ))
}
fn gen_dir(run: &Path, step: u64) -> PathBuf {
    run.join("generations").join(format!("{step:010}"))
}

fn check_model(p: &Project, scratch: &Scratch) -> Result<()> {
    scratch.load(&format!("{}\nfn main() -> unit:\n    let p = initialize({})\n    let ids = tensor_i64([{:?}])\n    let output = forward(p, ids)\n    let value = value_and_grad(loss, p, ids, ids)\n",p.source,p.config.seed,vec![0;p.config.context]))?;
    Ok(())
}

fn plan(o: &Options) -> Result<Value> {
    let p = project(&o.paths[0])?;
    let scratch = Scratch::new()?;
    check_model(&p, &scratch)?;
    let request = o.device.as_deref().unwrap_or("cpu");
    let unsupported = request.starts_with("cuda") && !neura_runtime::CUDA_COMPILED;
    let params = p.config.parameters();
    let generated = p.source == model_source(&p.config);
    Ok(
        json!({"status":"planned","identity":p.identity,"requested_device":request,
        "cuda_compiled":neura_runtime::CUDA_COMPILED,"device_supported_by_build":!unsupported,
        "hardware_probed":false,"code_executed":false,"architecture_parameter_estimate":params,
        "estimate_scope":"generated architecture; edited initialize/forward may change actual allocation","generated_source_matches":generated,
        "f32_weight_bytes":4*params,"adamw_moment_bytes":8*params,"gradient_bytes":4*params,
        "accumulator_bytes":4*params,"known_tensor_storage_lower_bound_bytes":if generated {Some(20*params)}else{None},
        "activation_and_temporary_peak_bytes":Value::Null,"memory_fit_verified":false,
        "checkpoint_tensor_limit_bytes":8u64*1024*1024*1024,"checkpoint_manifest_limit_bytes":MAX_CHECKPOINT_MANIFEST,
        "per_tensor_element_limit":4_194_304,"corpus_byte_limit":MAX_CORPUS,"window_count_limit":65_536,
        "context":p.config.context,"heads":p.config.heads,"blocks":p.config.blocks,"microbatch":1,"accumulate":p.config.accumulate,
        "documents": {"train":p.documents.iter().filter(|d|d.split=="train").count(),"validation":p.documents.iter().filter(|d|d.split=="validation").count(),"test":p.documents.iter().filter(|d|d.split=="test").count()},
        "windows":{"train":windows(&p,"train").len(),"validation":windows(&p,"validation").len(),"test":windows(&p,"test").len()},
        "execution_budget_per_update":{"max_steps":limits().max_steps,"cumulative_tensor_elements":limits().max_total_elements,"cumulative_matmul_work":limits().max_matmul_work},
        "limitations":["f32 reference execution","fresh interpreter and checkpoint load per update/prediction","no GPU performance claim","no live-memory guarantee","no near-duplicate detection"]}),
    )
}

fn read_run(path: &Path, p: &Project) -> Result<Run> {
    let r: Run = json_read(&path.join("run.json"))?;
    if r.format != FORMAT || r.identity != p.identity || r.target_updates > MAX_UPDATES {
        return Err("Run source/config/corpus identity mismatch or invalid run format".into());
    }
    neura_runtime::validate_device_info(&r.device).map_err(|d| d.message.clone())?;
    Ok(r)
}
fn device_string(info: &DeviceInfo) -> String {
    info.ordinal.map_or_else(
        || info.selected.clone(),
        |n| format!("{}:{n}", info.selected),
    )
}

fn validate_generation(
    p: &Project,
    run: &Path,
    g: &Generation,
    session: &ExecutionSession,
    scratch: &Scratch,
) -> Result<()> {
    let count = windows(p, "train").len();
    if g.format != FORMAT
        || g.identity != p.identity
        || g.seed != p.config.seed
        || g.step > MAX_UPDATES
        || g.epoch > MAX_UPDATES * 32
        || g.cursor >= count
    {
        return Err("Checkpoint generation identity/cursor/seed is invalid".into());
    }
    let checkpoint = gen_dir(run, g.step).join("checkpoint.nckpt");
    if hash(&bounded(&checkpoint, MAX_CHECKPOINT_MANIFEST)?) != g.checkpoint_sha256 {
        return Err("Checkpoint manifest checksum mismatch".into());
    }
    let source = format!(
        "{}\nfn main() -> unit:\n{}    assert(state[3] == {})\n    assert(state[4] == {})\n    assert(state[5] == {})\n    assert(state[6] == {})\n    assert_finite(state[1])\n",
        p.source,
        restore(p, &checkpoint)?,
        g.step,
        g.epoch,
        g.seed,
        g.cursor
    );
    run_program(session, scratch, &source)
}

fn latest(
    p: &Project,
    run: &Path,
    session: &ExecutionSession,
    scratch: &Scratch,
    recover: bool,
) -> Result<(Generation, Vec<String>)> {
    let mut entries = vec![];
    let mut errors = vec![];
    for entry in fs::read_dir(run.join("generations")).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        if !entry.file_type().map_err(|e| e.to_string())?.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        if name.len() == 10 && name.bytes().all(|b| b.is_ascii_digit()) {
            if entry.path().join("generation.json").is_file() {
                entries.push((
                    name.parse::<u64>().map_err(|e| e.to_string())?,
                    entry.path(),
                ));
            } else {
                errors.push(format!("step {name}: unpublished/incomplete generation"));
            }
        }
    }
    entries.sort_by_key(|entry| std::cmp::Reverse(entry.0));
    for (step, directory) in entries {
        let candidate = (|| {
            let g: Generation = json_read(&directory.join("generation.json"))?;
            if g.step != step {
                return Err("Generation directory/step mismatch".into());
            }
            validate_generation(p, run, &g, session, scratch)?;
            Ok(g)
        })();
        match candidate {
            Ok(g) => return Ok((g, errors)),
            Err(e) if !recover => return Err(e),
            Err(e) => errors.push(format!("step {step}: {e}")),
        }
    }
    Err(format!(
        "No complete valid checkpoint generation. {}",
        errors.join("; ")
    ))
}

fn copy_tree(source: &Path, dest: &Path) -> Result<()> {
    copy_checkpoint_tree(source, dest, 0, &mut 0)
}
fn copy_checkpoint_tree(source: &Path, dest: &Path, depth: usize, bytes: &mut u64) -> Result<()> {
    if depth > 1 {
        return Err("Unexpected nested checkpoint directory".into());
    }
    if fs::symlink_metadata(source)
        .map_err(|e| e.to_string())?
        .file_type()
        .is_symlink()
    {
        return Err("Checkpoint directories cannot be symlinks".into());
    }
    fs::create_dir(dest).map_err(|e| e.to_string())?;
    for entry in fs::read_dir(source).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let kind = entry.file_type().map_err(|e| e.to_string())?;
        if kind.is_symlink() {
            return Err("Checkpoint directories cannot contain symlinks".into());
        }
        let to = dest.join(entry.file_name());
        if kind.is_dir() {
            if depth != 0 || entry.file_name() != ".checkpoint.nckpt.blobs" {
                return Err("Unexpected checkpoint directory".into());
            }
            copy_checkpoint_tree(&entry.path(), &to, depth + 1, bytes)?;
        } else if kind.is_file() {
            let name = entry.file_name().to_string_lossy().to_string();
            if depth == 0 && !matches!(name.as_str(), "checkpoint.nckpt" | "generation.json") {
                return Err("Unexpected checkpoint generation file".into());
            }
            let size = entry.metadata().map_err(|e| e.to_string())?.len();
            if size > MAX_CHECKPOINT_MANIFEST as u64 {
                return Err("Checkpoint file exceeds the copying limit".into());
            }
            *bytes = bytes
                .checked_add(size)
                .ok_or("Checkpoint byte count overflow")?;
            if *bytes > 8 * 1024 * 1024 * 1024 + MAX_CHECKPOINT_MANIFEST as u64 {
                return Err("Checkpoint exceeds 8 GiB tensor + manifest limit".into());
            }
            let copied = fs::copy(entry.path(), to).map_err(|e| e.to_string())?;
            if copied != size {
                return Err("Checkpoint changed during snapshot copy".into());
            }
        } else {
            return Err("Checkpoint contains non-regular entry".into());
        }
    }
    Ok(())
}
fn snapshot(source: &Path, dest: &Path, r: &Run) -> Result<()> {
    fs::create_dir(dest).map_err(|e| format!("Run destination must not exist: {e}"))?;
    for name in ["config.json", "documents.jsonl", "model.nr"] {
        write_new(
            &dest.join(name),
            &bounded(
                &source.join(name),
                if name == "documents.jsonl" {
                    MAX_CORPUS
                } else {
                    MAX_SOURCE
                },
            )?,
        )?;
    }
    fs::create_dir(dest.join("generations")).map_err(|e| e.to_string())?;
    write_json(&dest.join("run.json"), r)
}

fn random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut n = *state;
    n = (n ^ (n >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    n = (n ^ (n >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    n ^ (n >> 31)
}
fn permutation(count: usize, seed: u64, epoch: u64) -> Vec<usize> {
    let mut order = (0..count).collect::<Vec<_>>();
    let mut state = seed.wrapping_add(epoch.wrapping_mul(0xD134_2543_DE82_EF95));
    for i in (1..count).rev() {
        let j = (random(&mut state) % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
    order
}
fn publish_generation(p: &Project, path: &Path, g: &mut Generation) -> Result<()> {
    g.checkpoint_sha256 = hash(&bounded(
        &path.join("checkpoint.nckpt"),
        MAX_CHECKPOINT_MANIFEST,
    )?);
    // The runtime syncs the newly written checkpoint/shards before returning;
    // publication marks a complete generation for process-interruption recovery.
    write_json(&path.join("generation.pending"), g)?;
    fs::rename(
        path.join("generation.pending"),
        path.join("generation.json"),
    )
    .map_err(|e| e.to_string())?;
    if g.identity != p.identity {
        return Err("Internal LM identity mismatch".into());
    }
    Ok(())
}

fn train(command: &str, o: &Options) -> Result<Value> {
    let p = project(&o.paths[0])?;
    let scratch = Scratch::new()?;
    check_model(&p, &scratch)?;
    let previous = if command == "train" {
        None
    } else {
        Some(read_run(&o.paths[0], &p)?)
    };
    let requested = previous
        .as_ref()
        .map(|r| device_string(&r.device))
        .unwrap_or_else(|| o.device.clone().unwrap_or_else(|| "cpu".into()));
    let session =
        ExecutionSession::new(DeviceRequest::parse(&requested).map_err(|d| d.message.clone())?)
            .map_err(|d| d.message.clone())?;
    let (prior, skipped) = if previous.is_some() {
        let (g, skipped) = latest(&p, &o.paths[0], &session, &scratch, command == "recover")?;
        (Some(g), skipped)
    } else {
        (None, vec![])
    };
    let start = prior.as_ref().map_or(0, |g| g.step);
    let target = if command == "recover" {
        previous.as_ref().unwrap().target_updates
    } else {
        start
            .checked_add(o.steps.unwrap_or(20))
            .ok_or("Update count overflow")?
    };
    if target > MAX_UPDATES || target < start {
        return Err("Target optimizer update must be <= 100000 and >= checkpoint step".into());
    }
    let run = Run {
        format: FORMAT.into(),
        identity: p.identity.clone(),
        device: session.info().clone(),
        target_updates: target,
    };
    snapshot(&o.paths[0], &o.paths[1], &run)?;
    // Re-read the snapshot so a concurrently edited source is detected before executing it.
    if project(&o.paths[1])?.identity != p.identity {
        return Err("Project changed while creating the run snapshot".into());
    }
    let mut generation = if let Some(g) = prior {
        copy_tree(&gen_dir(&o.paths[0], g.step), &gen_dir(&o.paths[1], g.step))?;
        validate_generation(&p, &o.paths[1], &g, &session, &scratch)?;
        g
    } else {
        let path = gen_dir(&o.paths[1], 0);
        fs::create_dir(&path).map_err(|e| e.to_string())?;
        let source = format!(
            "{}\nfn main() -> unit:\n    let initial = initialize({})\n    assert_finite(initial)\n    save_checkpoint({}, {})\n",
            p.source,
            p.config.seed,
            output_path(&path.join("checkpoint.nckpt"))?,
            template(&p)
        );
        run_program(&session, &scratch, &source)?;
        let mut g = Generation {
            format: FORMAT.into(),
            identity: p.identity.clone(),
            step: 0,
            epoch: 0,
            cursor: 0,
            seed: p.config.seed,
            checkpoint_sha256: String::new(),
        };
        publish_generation(&p, &path, &mut g)?;
        g
    };
    let data = windows(&p, "train");
    while generation.step < target {
        let next = generation.step + 1;
        let dest = gen_dir(&o.paths[1], next);
        fs::create_dir(&dest).map_err(|e| e.to_string())?;
        let checkpoint = gen_dir(&o.paths[1], generation.step).join("checkpoint.nckpt");
        let mut source = format!(
            "{}\nfn main() -> unit:\n{}    let p = state[1]\n    var accumulation = grad_accum_init(p)\n",
            p.source,
            restore(&p, &checkpoint)?
        );
        let mut epoch = generation.epoch;
        let mut cursor = generation.cursor;
        let mut tokens = 0;
        for i in 0..p.config.accumulate {
            let order = permutation(data.len(), generation.seed, epoch);
            let window = &data[order[cursor]];
            source.push_str(&format!("    let ids{i} = tensor_i64([{:?}])\n    let labels{i} = tensor_i64([{:?}])\n    let (loss{i}, gradient{i}) = value_and_grad(loss, p, ids{i}, labels{i})\n    accumulation = grad_accum_add(accumulation, gradient{i}, count_valid(labels{i}, -1))\n    emit_metric(\"microbatch_loss_before_update\", item(loss{i}), {next})\n",window.ids,window.labels));
            tokens += window.valid;
            cursor += 1;
            if cursor == data.len() {
                cursor = 0;
                epoch += 1;
            }
        }
        let lr = p.config.lr(next);
        source.push_str(&format!("    let gradients = clip_grad_norm(grad_accum_mean(accumulation), 1.0)\n    let (updated, optimizer) = adamw(p, gradients, state[2], {lr:?}, 0.9, 0.999, 0.00000001, 0.01)\n    assert(optimizer[2] == {next})\n    assert_finite(updated)\n    save_checkpoint({}, (state[0], updated, optimizer, {next}, {epoch}, {}, {cursor}))\n",output_path(&dest.join("checkpoint.nckpt"))?,generation.seed));
        run_program(&session, &scratch, &source)?;
        generation = Generation {
            format: FORMAT.into(),
            identity: p.identity.clone(),
            step: next,
            epoch,
            cursor,
            seed: generation.seed,
            checkpoint_sha256: String::new(),
        };
        injected_fault("before_publish", next)?;
        publish_generation(&p, &dest, &mut generation)?;
        injected_fault("after_publish", next)?;
        writeln!(io::stderr().lock(),"{}",json!({"message_type":"lm_update","step":next,"learning_rate":lr,"valid_tokens":tokens,"epoch":epoch,"cursor":cursor})).map_err(|e|e.to_string())?;
    }
    Ok(
        json!({"status":"complete","run":o.paths[1],"step":generation.step,"target_updates":target,"resumed_from_step":start,"updates_executed":target-start,"recovery_skipped_generations":skipped,"device":session.info(),"identity":p.identity,"checkpoint":gen_dir(&o.paths[1],generation.step).join("checkpoint.nckpt")}),
    )
}

fn injected_fault(boundary: &str, step: u64) -> Result<()> {
    // Explicit opt-in fault injection exercises persisted generations in a new
    // process. It never changes the checkpoint format or training mathematics.
    if std::env::var("NEURA_LM_TEST_FAULT").ok().as_deref()
        == Some(format!("{boundary}:{step}").as_str())
    {
        return Err(format!(
            "Injected LM interruption {boundary} at step {step}"
        ));
    }
    Ok(())
}

fn prediction(
    p: &Project,
    checkpoint: &Path,
    ids: &[i64],
    session: &ExecutionSession,
    scratch: &Scratch,
) -> Result<Vec<f32>> {
    let source = format!(
        "{}\nfn predict(input: Tensor[f32, 1]) -> Tensor[f32, 1, {}, 256]:\n{}    return forward(state[1], tensor_i64([{:?}]))\n",
        p.source,
        p.config.context,
        restore(p, checkpoint)?,
        ids
    );
    let loaded = scratch.load(&source)?;
    let result = session
        .call_tensor_function(
            &loaded.source,
            &loaded.program,
            "predict",
            &TensorData {
                shape: vec![1],
                values: vec![0.0],
            },
            limits(),
        )
        .map_err(|d| d.render())?;
    if result.shape != [1, p.config.context, 256] || result.values.iter().any(|v| !v.is_finite()) {
        return Err("Model returned invalid/non-finite logits".into());
    }
    Ok(result.values)
}
fn nll(logits: &[f32], label: usize) -> f64 {
    let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum = logits
        .iter()
        .map(|&x| (f64::from(x) - maximum).exp())
        .sum::<f64>();
    (maximum - f64::from(logits[label])) + sum.ln()
}
fn evaluation_context(
    path: &Path,
) -> Result<(Project, Run, ExecutionSession, Scratch, Generation)> {
    let p = project(path)?;
    let r = read_run(path, &p)?;
    let session = ExecutionSession::new(
        DeviceRequest::parse(&device_string(&r.device)).map_err(|d| d.message.clone())?,
    )
    .map_err(|d| d.message.clone())?;
    let scratch = Scratch::new()?;
    let (g, _) = latest(&p, path, &session, &scratch, false)?;
    Ok((p, r, session, scratch, g))
}
fn evaluate(o: &Options) -> Result<Value> {
    let (p, _, session, scratch, g) = evaluation_context(&o.paths[0])?;
    let checkpoint = gen_dir(&o.paths[0], g.step).join("checkpoint.nckpt");
    let data = windows(&p, &o.split);
    let mut total = 0.0f64;
    let mut compensation = 0.0f64;
    let mut tokens = 0u64;
    for window in &data {
        let logits = prediction(&p, &checkpoint, &window.ids, &session, &scratch)?;
        for i in 0..window.valid {
            let value =
                nll(&logits[i * 256..(i + 1) * 256], window.labels[i] as usize) - compensation;
            let next = total + value;
            compensation = (next - total) - value;
            total = next;
            tokens += 1;
        }
    }
    let mean = total / tokens as f64;
    let ppl = mean.exp();
    Ok(
        json!({"status":"evaluated","split":o.split,"step":g.step,"identity":p.identity,"tokens":tokens,"windows":data.len(),"negative_log_likelihood_sum":total,"mean_token_nll":mean,"perplexity":if ppl.is_finite() { Some(ppl) } else { None },"perplexity_overflow":!ppl.is_finite(),"uniform_byte_baseline_nll":256.0f64.ln(),"uniform_byte_baseline_perplexity":256,"padding_excluded":true,"document_boundaries_preserved":true,"device":session.info()}),
    )
}
fn sample(logits: &[f32], temperature: f64, state: &mut u64) -> usize {
    if temperature == 0.0 {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .unwrap()
            .0;
    }
    let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let probabilities = logits
        .iter()
        .map(|&x| ((f64::from(x) - maximum) / temperature).exp())
        .collect::<Vec<_>>();
    let total = probabilities.iter().sum::<f64>();
    let mut target = ((random(state) >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0) * total;
    for (i, p) in probabilities.iter().enumerate() {
        target -= p;
        if target < 0.0 {
            return i;
        }
    }
    logits.len() - 1
}
fn generate(o: &Options) -> Result<Value> {
    let (p, _, session, scratch, g) = evaluation_context(&o.paths[0])?;
    let checkpoint = gen_dir(&o.paths[0], g.step).join("checkpoint.nckpt");
    let prompt = o.prompt.as_ref().unwrap();
    let mut bytes = prompt.as_bytes().to_vec();
    let mut rng = o.seed;
    for _ in 0..o.tokens {
        let count = p.config.context.min(bytes.len());
        let mut ids = vec![256; p.config.context];
        for (out, b) in ids.iter_mut().zip(&bytes[bytes.len() - count..]) {
            *out = i64::from(*b);
        }
        let logits = prediction(&p, &checkpoint, &ids, &session, &scratch)?;
        bytes.push(sample(
            &logits[(count - 1) * 256..count * 256],
            o.temperature,
            &mut rng,
        ) as u8);
    }
    // Byte models may generate invalid or incomplete UTF-8. Preserve the exact
    // IDs and decode the complete stream once, replacing invalid subsequences.
    let generated = &bytes[prompt.len()..];
    let valid = std::str::from_utf8(&bytes).is_ok();
    Ok(
        json!({"status":"generated","step":g.step,"identity":p.identity,"seed":o.seed,"temperature":o.temperature,"generated_bytes":generated,"generated_byte_count":generated.len(),"text":String::from_utf8_lossy(&bytes),"utf8_valid":valid,"decoding":"whole-stream UTF-8, invalid/incomplete sequences replaced with U+FFFD; exact bytes retained","device":session.info()}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn corpus_rejects_document_leakage_before_windowing() {
        let duplicate=b"{\"split\":\"train\",\"text\":\"same\"}\n{\"split\":\"validation\",\"text\":\" same \"}\n{\"split\":\"test\",\"text\":\"other\"}";
        assert!(corpus(duplicate).unwrap_err().contains("Duplicate"));
    }
    #[test]
    fn nll_is_stable_and_token_weighted() {
        let logits = vec![0.0; 256];
        assert!((nll(&logits, 42) - 256.0f64.ln()).abs() < 1e-14);
        let extreme = [1e30, 1e30];
        assert!((nll(&extreme, 0) - 2.0f64.ln()).abs() < 1e-12);
    }
    #[test]
    fn sampler_and_scheduler_are_resume_independent() {
        let order = permutation(53, 42, 9);
        let mut sorted = order.clone();
        sorted.sort();
        assert_eq!(sorted, (0..53).collect::<Vec<_>>());
        assert_eq!(order, permutation(53, 42, 9));
        let c = Config::default();
        assert!(c.lr(1) < c.lr(4));
        assert!(c.lr(8) < c.lr(4));
        let mut a = 42;
        let mut b = 42;
        for _ in 0..100 {
            assert_eq!(
                sample(&[1.0, 2.0, 3.0], 0.8, &mut a),
                sample(&[1.0, 2.0, 3.0], 0.8, &mut b)
            );
        }
    }
    #[test]
    fn generated_parameter_count_includes_input_padding_but_not_output_padding() {
        let mut c = Config {
            context: 8,
            ..Config::default()
        };
        assert_eq!(c.parameters(), 4960);
        c.blocks = 2;
        assert_eq!(c.parameters(), 5496);
    }
    #[test]
    fn scheduler_underflow_is_rejected_before_creating_a_run() {
        let c = Config {
            learning_rate: f32::from_bits(1),
            ..Config::default()
        };
        assert!(c.validate().unwrap_err().contains("underflows"));
    }
}
