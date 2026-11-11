//! A bounded, inspectable language-model workflow. Every model operation,
//! gradient and optimizer update executes ordinary Neura source. The host owns
//! document boundaries, deterministic sampling, immutable journals and reports.
use neura_core::{Diagnostic, LoadedProgram};
use neura_data::tokenizer::ByteBpe;
use neura_runtime::{
    DeviceInfo, DeviceRequest, ExecutionLimits, ExecutionOptions, ExecutionSession, IntTensorData,
    PreparedProgram, ResidentInput, ResidentValue,
};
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

const HELP: &str = "Neura: a bounded resident Transformer workflow\n\n  neura lm new <new-project> [--corpus documents.jsonl] [--vocab 512] [--width 8] [--context 16] [--blocks 1] [--heads 1] [--accumulate 2] [--seed 42] [--lr 0.01] [--warmup 4] [--json]\n  neura lm plan <project> [--device cpu|cuda|cuda:N] [--json]\n  neura lm train <project> <new-run> [--steps 20] [--device cpu|cuda|cuda:N] [--json]\n  neura lm resume <run> <new-run> --steps N [--json]\n  neura lm recover <interrupted-run> <new-run> [--json]\n  neura lm evaluate <run> [--split validation|test] [--batch-size 4] [--json]\n  neura lm generate <run> --prompt TEXT [--tokens 64] [--temperature 0.8] [--seed 42] [--cache on|off] [--json]\n\nCorpus: UTF-8 JSONL, one {\"split\":\"train|validation|test\",\"text\":\"...\"} document per line.\nAll three splits must be nonempty. Duplicate documents and group_id leakage are rejected.\nCorpus is indexed from disk (64 MiB limit); --vocab trains byte BPE on the training split only.\nWithout --vocab, the byte tokenizer remains compatible with existing projects.\nTraining defaults to CPU; explicit CUDA never falls back. Resume preserves the device.\nEach completed optimizer update is an immutable, checksum-verified generation.\nRecover tries older complete generations if the newest is damaged.\nGenerated models support batched evaluation and a KV cache; edited models use their own forward.\nState remains resident between updates; inference loads weights once.\nThis is a small-model reference workflow; no mixed precision or distributed training.\n";
const FORMAT: &str = "neura-lm-v1.byte256.pad256.window-v1.splitmix64-v1";
const BPE_FORMAT: &str = "neura-lm-v2.byte-bpe.window-v1.splitmix64-v1";
const MAX_CORPUS: usize = 64 * 1024 * 1024;
const MAX_SOURCE: usize = 1024 * 1024;
const MAX_CHECKPOINT_MANIFEST: usize = 8 * 1024 * 1024;
const MAX_UPDATES: u64 = 100_000;
static NEXT: AtomicU64 = AtomicU64::new(0);
type Result<T> = std::result::Result<T, String>;
mod data;
mod inference;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    format: String,
    width: usize,
    context: usize,
    blocks: usize,
    #[serde(default = "one_head")]
    heads: usize,
    #[serde(
        default = "byte_vocabulary",
        skip_serializing_if = "is_byte_vocabulary"
    )]
    vocab_size: usize,
    accumulate: usize,
    seed: u64,
    learning_rate: f32,
    warmup: u64,
}
fn one_head() -> usize {
    1
}
fn byte_vocabulary() -> usize {
    256
}
fn is_byte_vocabulary(value: &usize) -> bool {
    *value == 256
}

impl Default for Config {
    fn default() -> Self {
        Self {
            format: FORMAT.into(),
            width: 8,
            context: 16,
            blocks: 1,
            heads: 1,
            vocab_size: 256,
            accumulate: 2,
            seed: 42,
            learning_rate: 0.01,
            warmup: 4,
        }
    }
}

impl Config {
    fn validate(&self) -> Result<()> {
        if !matches!(self.format.as_str(), FORMAT | BPE_FORMAT)
            || !(256..=4096).contains(&self.vocab_size)
            || (self.format == FORMAT && self.vocab_size != 256)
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
        let v = self.vocab_size as u64;
        (2 * v + 1 + self.context as u64) * w + self.blocks as u64 * (8 * w * w + 3 * w) + v
    }
    fn lr(&self, next: u64) -> f32 {
        if self.warmup == 0 {
            return self.learning_rate;
        }
        let ratio = next as f64 / self.warmup as f64;
        self.learning_rate * ratio.min(1.0 / ratio.sqrt()) as f32
    }
}

#[derive(Clone)]
struct Window {
    ids: Vec<i64>,
    labels: Vec<i64>,
    valid: usize,
}

struct Project {
    config: Config,
    corpus: data::Corpus,
    tokenizer: ByteBpe,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    weights_sha256: Option<String>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TokenizerRecord {
    format: String,
    tokenizer: ByteBpe,
    training_split_sha256: String,
    training_sample_bytes: usize,
    training_sample_documents: usize,
    #[serde(default)]
    training_sample_truncated_documents: usize,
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
    batch_size: usize,
    cache: bool,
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
        batch_size: 4,
        cache: true,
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
                    | "--vocab"
            ),
            "plan" => arg == "--device",
            "train" => matches!(arg.as_str(), "--steps" | "--device"),
            "resume" => arg == "--steps",
            "evaluate" => matches!(arg.as_str(), "--split" | "--batch-size"),
            "generate" => matches!(
                arg.as_str(),
                "--prompt" | "--tokens" | "--temperature" | "--seed" | "--cache"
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
            "--vocab" => {
                o.config.vocab_size = value.parse().map_err(|_| invalid())?;
                o.config.format = BPE_FORMAT.into();
            }
            "--batch-size" => o.batch_size = value.parse().map_err(|_| invalid())?,
            "--cache" => {
                o.cache = match value.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err("--cache must be on or off".into()),
                }
            }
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
    if !(1..=32).contains(&o.batch_size) {
        return Err("--batch-size must be in 1..32".into());
    }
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
fn project(path: &Path) -> Result<Project> {
    let config_bytes = bounded(&path.join("config.json"), MAX_SOURCE)?;
    let config: Config = serde_json::from_slice(&config_bytes).map_err(|e| e.to_string())?;
    config.validate()?;
    let tokenizer_bytes = if config.format == BPE_FORMAT {
        Some(bounded(&path.join("tokenizer.json"), MAX_SOURCE)?)
    } else {
        None
    };
    let record: Option<TokenizerRecord> = tokenizer_bytes
        .as_ref()
        .map(|bytes| serde_json::from_slice(bytes).map_err(|e| e.to_string()))
        .transpose()?;
    if record.as_ref().is_some_and(|r| {
        r.format != "neura.lm.tokenizer.v1" || r.tokenizer.vocab_size() != config.vocab_size
    }) {
        return Err("Tokenizer format/vocabulary differs from model config".into());
    }
    let tokenizer = record
        .as_ref()
        .map_or_else(ByteBpe::byte_only, |r| r.tokenizer.clone());
    let corpus = data::Corpus::scan(&path.join("documents.jsonl"), &tokenizer)?;
    if let Some(record) = &record
        && record.training_split_sha256 != corpus.training_fingerprint()
    {
        return Err("Training documents changed after BPE training; create a new project/tokenizer from the revised training split".into());
    }
    let source = String::from_utf8(bounded(&path.join("model.nr"), MAX_SOURCE)?)
        .map_err(|e| e.to_string())?;
    let parsed = neura_core::parse(&neura_core::Source::new(
        path.join("model.nr").to_string_lossy(),
        source.clone(),
    ))
    .map_err(|ds| {
        ds.into_iter()
            .map(|d| d.render())
            .collect::<Vec<_>>()
            .join("\n")
    })?;
    if !parsed.imports.is_empty() {
        return Err("LM model.nr must be self-contained: imports are not supported by the LM snapshot workflow; place model functions and type aliases in model.nr".into());
    }
    let mut identity = format!(
        "{}\n{}\n{}\n{}",
        config.format,
        hash(&config_bytes),
        corpus.raw_sha256,
        hash(source.as_bytes())
    );
    if let Some(bytes) = &tokenizer_bytes {
        identity.push_str(&format!("\n{}", hash(bytes)));
    }
    let identity = hash(identity.as_bytes());
    let count: usize = ["train", "validation", "test"]
        .iter()
        .map(|split| corpus.window_count(config.context, split))
        .collect::<Result<Vec<_>>>()?
        .iter()
        .sum();
    if count > 1_000_000 {
        return Err("Corpus exceeds one million windows; reduce data or increase context".into());
    }
    Ok(Project {
        config,
        corpus,
        tokenizer,
        source,
        identity,
    })
}

fn windows<'a>(p: &'a Project, split: &str) -> Result<data::WindowSet<'a>> {
    p.corpus
        .windows(p.config.context, split, p.config.vocab_size as i64)
}

fn bpe_sample_limit(vocab: usize) -> usize {
    // The reference trainer scans and replaces at most the original sample
    // length per merge. Bound the sample to fit even without compression;
    // increasing the corpus size must not make `new --vocab` exhaust its budget.
    let passes = 1 + 2 * (vocab - neura_data::tokenizer::BASE_VOCAB_SIZE);
    neura_data::tokenizer::MAX_TRAIN_BYTES.min(neura_data::tokenizer::MAX_TRAIN_WORK / passes)
}

fn create(o: &Options) -> Result<Value> {
    let scratch = Scratch::new()?;
    let input = if let Some(path) = &o.corpus {
        path.clone()
    } else {
        let path = scratch.directory.join("worker.nr");
        fs::write(&path, concat!("{\"split\":\"train\",\"text\":\"Neura learns to predict the next byte. Small examples make errors visible.\"}\n",
            "{\"split\":\"validation\",\"text\":\"A separate validation document measures predictions on unseen text.\"}\n",
            "{\"split\":\"test\",\"text\":\"This held-out test document is reserved for final evaluation. Привет!\"}\n")).map_err(|e| e.to_string())?;
        path
    };
    let corpus = data::Corpus::scan(&input, &ByteBpe::byte_only())?;
    let mut config = o.config.clone();
    let record = if config.format == BPE_FORMAT {
        let sample = corpus.training_sample(bpe_sample_limit(config.vocab_size), 10_000)?;
        let documents: Vec<&[u8]> = sample.documents.iter().map(Vec::as_slice).collect();
        let tokenizer = ByteBpe::train(&documents, config.vocab_size).map_err(|e| e.to_string())?;
        config.vocab_size = tokenizer.vocab_size();
        data::Corpus::scan(&input, &tokenizer)?;
        Some(TokenizerRecord {
            format: "neura.lm.tokenizer.v1".into(),
            tokenizer,
            training_split_sha256: corpus.training_fingerprint(),
            training_sample_bytes: sample.byte_count,
            training_sample_documents: sample.document_count,
            training_sample_truncated_documents: sample.truncated_documents,
        })
    } else {
        None
    };
    fs::create_dir(&o.paths[0]).map_err(|e| format!("New project must not exist: {e}"))?;
    write_json(&o.paths[0].join("config.json"), &config)?;
    copy_corpus(&input, &o.paths[0].join("documents.jsonl"))?;
    if let Some(record) = &record {
        write_json(&o.paths[0].join("tokenizer.json"), record)?;
    }
    write_new(
        &o.paths[0].join("model.nr"),
        model_source(&config).as_bytes(),
    )?;
    write_new(&o.paths[0].join("README.md"), b"# Neura language model\n\nUse separate independent train, validation and test documents. Optional group_id keeps documents from one source in a single split. The starter corpus checks the workflow only.\n\nRun `neura lm plan .`, `neura lm train . ../run --steps 20`, `neura lm evaluate ../run --split validation --batch-size 4`, `neura lm generate ../run --prompt Neura --cache on`.\n\nBPE tokenizer.json is trained only on a bounded sample of train documents. If training documents change, create a new BPE project so provenance remains valid.\n")?;
    if project(&o.paths[0])?.corpus.raw_sha256 != corpus.raw_sha256 {
        return Err("Corpus changed while creating project".into());
    }
    Ok(
        json!({"status":"created","project":o.paths[0],"parameters":config.parameters(),"vocab_size":config.vocab_size,
        "tokenizer":if record.is_some(){"byte_bpe"}else{"bytes"},"starter_corpus_is_quality_benchmark":false}),
    )
}

fn copy_corpus(source: &Path, destination: &Path) -> Result<()> {
    let mut input = File::open(source)
        .map_err(|e| e.to_string())?
        .take(MAX_CORPUS as u64 + 1);
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(destination)
        .map_err(|e| e.to_string())?;
    let copied = io::copy(&mut input, &mut output).map_err(|e| e.to_string())?;
    if copied > MAX_CORPUS as u64 {
        return Err("Corpus exceeds 64 MiB".into());
    }
    output.sync_all().map_err(|e| e.to_string())
}

fn model_source(c: &Config) -> String {
    let (w, t, f) = (c.width, c.context, c.width * 2);
    let (v, input) = (c.vocab_size, c.vocab_size + 1);
    let mut s = format!(
        "# Editable byte Transformer with configurable attention heads. Padding is input-only ID {v}.\ntype Attention = ((\"query\", Tensor[f32, {w}, {w}]), (\"key\", Tensor[f32, {w}, {w}]), (\"value\", Tensor[f32, {w}, {w}]), (\"output\", Tensor[f32, {w}, {w}]))\ntype Feedforward = ((\"up_weight\", Tensor[f32, {w}, {f}]), (\"up_bias\", Tensor[f32, {f}]), (\"down_weight\", Tensor[f32, {f}, {w}]), (\"down_bias\", Tensor[f32, {w}]))\ntype Block = ((\"attention\", Attention), (\"feedforward\", Feedforward))\ntype Params = ((\"token_embedding\", Tensor[f32, {input}, {w}]), (\"position_embedding\", Tensor[f32, {t}, {w}]), "
    );
    for b in 0..c.blocks {
        s.push_str(&format!("(\"block{b}\", Block), "));
    }
    s.push_str(&format!("(\"head\", ((\"weight\", Tensor[f32, {w}, {v}]), (\"bias\", Tensor[f32, {v}]))))\n\nfn initialize(seed: i64) -> Params:\n    return ((\"token_embedding\", randn(seed, {input}, {w}) * 0.1), (\"position_embedding\", randn(seed + 1, {t}, {w}) * 0.05),\n"));
    for b in 0..c.blocks {
        let a = 2 + b * 6;
        s.push_str(&format!("        (\"block{b}\", ((\"attention\", ((\"query\", randn(seed + {a}, {w}, {w}) * 0.1), (\"key\", randn(seed + {}, {w}, {w}) * 0.1), (\"value\", randn(seed + {}, {w}, {w}) * 0.1), (\"output\", randn(seed + {}, {w}, {w}) * 0.1))), (\"feedforward\", ((\"up_weight\", randn(seed + {}, {w}, {f}) * 0.1), (\"up_bias\", zeros({f})), (\"down_weight\", randn(seed + {}, {f}, {w}) * 0.1), (\"down_bias\", zeros({w})))))),\n", a+1,a+2,a+3,a+4,a+5));
    }
    s.push_str(&format!("        (\"head\", ((\"weight\", randn(seed + {}, {w}, {v}) * 0.1), (\"bias\", zeros({v})))))\n\nfn forward(p: Params, ids: Tensor[i64, 1, {t}]) -> Tensor[f32, 1, {t}, {v}]:\n    let h0 = embedding(p.token_embedding, ids) + p.position_embedding\n",2+c.blocks*6));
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
        "corpus_tokens":{"train":p.corpus.token_count("train"),"validation":p.corpus.token_count("validation"),"test":p.corpus.token_count("test")},
        "accumulator_bytes":4*params,"known_tensor_storage_lower_bound_bytes":if generated {Some(20*params)}else{None},
        "activation_and_temporary_peak_bytes":Value::Null,"memory_fit_verified":false,
        "checkpoint_tensor_limit_bytes":8u64*1024*1024*1024,"checkpoint_manifest_limit_bytes":MAX_CHECKPOINT_MANIFEST,
        "per_tensor_element_limit":4_194_304,"corpus_byte_limit":MAX_CORPUS,"window_count_limit":1_000_000,
        "context":p.config.context,"heads":p.config.heads,"blocks":p.config.blocks,"microbatch":1,"accumulate":p.config.accumulate,
        "documents": {"train":p.corpus.documents("train"),"validation":p.corpus.documents("validation"),"test":p.corpus.documents("test")},
        "windows":{"train":windows(&p,"train")?.len(),"validation":windows(&p,"validation")?.len(),"test":windows(&p,"test")?.len()},
        "vocab_size":p.config.vocab_size,"tokenizer":if p.config.format==BPE_FORMAT {"byte_bpe"}else{"bytes"},
        "resident_training":true,"kv_cache_supported":generated,"streaming_corpus":true,
        "execution_budget_per_update":{"max_steps":limits().max_steps,"cumulative_tensor_elements":limits().max_total_elements,"cumulative_matmul_work":limits().max_matmul_work},
        "limitations":["f32 reference execution","no GPU performance claim","no live-memory guarantee","no near-duplicate detection","KV cache rebuilds on sliding absolute-position context"]}),
    )
}

fn read_run(path: &Path, p: &Project) -> Result<Run> {
    let r: Run = json_read(&path.join("run.json"))?;
    if r.format != p.config.format || r.identity != p.identity || r.target_updates > MAX_UPDATES {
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
    inference_only: bool,
) -> Result<()> {
    let count = windows(p, "train")?.len();
    if g.format != p.config.format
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
    if let Some(expected) = &g.weights_sha256 {
        let path = gen_dir(run, g.step).join("weights.nckpt");
        if hash(&bounded(&path, MAX_CHECKPOINT_MANIFEST)?) != *expected {
            return Err("Inference weight manifest checksum mismatch".into());
        }
        if inference_only {
            return Ok(());
        }
    }
    let mut source = format!(
        "{}\nfn main() -> unit:\n{}    assert(state[3] == {})\n    assert(state[4] == {})\n    assert(state[5] == {})\n    assert(state[6] == {})\n    assert_finite(state[1])\n",
        p.source,
        restore(p, &checkpoint)?,
        g.step,
        g.epoch,
        g.seed,
        g.cursor
    );
    // A complete training generation includes its derived inference export.
    // Verify blob payloads too: recovering an intact optimizer state alongside
    // a broken weight export must not publish an unusable "complete" run.
    if g.weights_sha256.is_some() {
        source.push_str(&format!("    let inference_weights = load_checkpoint({}, initial)\n    assert_finite(inference_weights)\n",
            quoted(&gen_dir(run, g.step).join("weights.nckpt"))?));
    }
    run_program(session, scratch, &source)
}

fn latest(
    p: &Project,
    run: &Path,
    session: &ExecutionSession,
    scratch: &Scratch,
    recover: bool,
    inference_only: bool,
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
            validate_generation(p, run, &g, session, scratch, inference_only)?;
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
            if depth != 0
                || !matches!(
                    entry.file_name().to_string_lossy().as_ref(),
                    ".checkpoint.nckpt.blobs" | ".weights.nckpt.blobs"
                )
            {
                return Err("Unexpected checkpoint directory".into());
            }
            copy_checkpoint_tree(&entry.path(), &to, depth + 1, bytes)?;
        } else if kind.is_file() {
            let name = entry.file_name().to_string_lossy().to_string();
            if depth == 0
                && !matches!(
                    name.as_str(),
                    "checkpoint.nckpt" | "weights.nckpt" | "generation.json"
                )
            {
                return Err("Unexpected checkpoint generation file".into());
            }
            let size = entry.metadata().map_err(|e| e.to_string())?.len();
            if size > MAX_CHECKPOINT_MANIFEST as u64 {
                return Err("Checkpoint file exceeds the copying limit".into());
            }
            *bytes = bytes
                .checked_add(size)
                .ok_or("Checkpoint byte count overflow")?;
            if *bytes > 16 * 1024 * 1024 * 1024 + 2 * MAX_CHECKPOINT_MANIFEST as u64 {
                return Err(
                    "Checkpoint and inference weights exceed 16 GiB + two manifests".into(),
                );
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
    for name in ["config.json", "model.nr"] {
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
    copy_corpus(
        &source.join("documents.jsonl"),
        &dest.join("documents.jsonl"),
    )?;
    if r.format == BPE_FORMAT {
        write_new(
            &dest.join("tokenizer.json"),
            &bounded(&source.join("tokenizer.json"), MAX_SOURCE)?,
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
    g.weights_sha256 = Some(hash(&bounded(
        &path.join("weights.nckpt"),
        MAX_CHECKPOINT_MANIFEST,
    )?));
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

fn execution_options() -> ExecutionOptions {
    ExecutionOptions {
        limits: limits(),
        ..ExecutionOptions::default()
    }
}

fn resident_source(p: &Project) -> String {
    let (t, a, v) = (p.config.context, p.config.accumulate, p.config.vocab_size);
    let mut source = format!(
        "{}\ntype ResidentLmState = (str, Params, (Params, Params, i64), i64, i64, i64, i64)\n\nfn lm_initial() -> ResidentLmState:\n    let initial = initialize({})\n    return {}\n\nfn lm_restore(path: str) -> ResidentLmState:\n    let initial = initialize({})\n    let state = load_checkpoint(path, {})\n    assert(state[0] == {})\n    assert(state[2][2] == state[3])\n    return state\n\nfn lm_weights(path: str) -> Params:\n    return load_checkpoint(path, initialize({}))\n\nfn lm_store(state: ResidentLmState, path: str, weights: str) -> unit:\n    save_checkpoint(path, state)\n    save_checkpoint(weights, state[1])\n\nfn lm_forward(p: Params, ids: Tensor[i64, 1, {t}]) -> Tensor[f32, 1, {t}, {v}]:\n    return forward(p, ids)\n\nfn lm_update(state: ResidentLmState, ids: Tensor[i64, {a}, {t}], labels: Tensor[i64, {a}, {t}], lr: f32, next: i64, epoch: i64, cursor: i64) -> ResidentLmState:\n    assert(next == state[3] + 1)\n    let p = state[1]\n    var accumulation = grad_accum_init(p)\n",
        p.source,
        p.config.seed,
        template(p),
        p.config.seed,
        template(p),
        serde_json::to_string(&p.identity).unwrap(),
        p.config.seed
    );
    for i in 0..a {
        source.push_str(&format!("    let ids{i} = narrow(ids, 0, {i}, 1)\n    let labels{i} = narrow(labels, 0, {i}, 1)\n    let (loss{i}, gradient{i}) = value_and_grad(loss, p, ids{i}, labels{i})\n    accumulation = grad_accum_add(accumulation, gradient{i}, count_valid(labels{i}, -1))\n    emit_metric(\"microbatch_loss_before_update\", item(loss{i}), next)\n"));
    }
    source.push_str("    let gradients = clip_grad_norm(grad_accum_mean(accumulation), 1.0)\n    let (updated, optimizer) = adamw(p, gradients, state[2], lr, 0.9, 0.999, 0.00000001, 0.01)\n    assert(optimizer[2] == next)\n    assert_finite(updated)\n    return (state[0], updated, optimizer, next, epoch, state[5], cursor)\n");
    if p.source == model_source(&p.config) {
        source.push_str(&inference::generated_source(&p.config));
    }
    source
}

fn prepare_resident(
    p: &Project,
    session: &ExecutionSession,
    scratch: &Scratch,
) -> Result<PreparedProgram> {
    let loaded = scratch.load(&resident_source(p))?;
    session
        .prepare(&loaded.source, &loaded.program)
        .map_err(|d| d.render())
}

fn call_resident(
    session: &ExecutionSession,
    prepared: &PreparedProgram,
    name: &str,
    args: &[ResidentInput<'_>],
) -> Result<ResidentValue> {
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
        .call_prepared(
            prepared,
            name,
            args,
            execution_options(),
            Some(&mut observer),
        )
        .map_err(|d| d.render())
}

fn native_path(path: &Path) -> Result<String> {
    let parent = path
        .parent()
        .ok_or("Path requires a parent")?
        .canonicalize()
        .map_err(|e| e.to_string())?;
    Ok(parent
        .join(path.file_name().ok_or("Path requires a filename")?)
        .to_string_lossy()
        .into_owned())
}

fn store_resident(
    session: &ExecutionSession,
    prepared: &PreparedProgram,
    state: &ResidentValue,
    directory: &Path,
) -> Result<()> {
    let checkpoint = native_path(&directory.join("checkpoint.nckpt"))?;
    let weights = native_path(&directory.join("weights.nckpt"))?;
    call_resident(
        session,
        prepared,
        "lm_store",
        &[
            ResidentInput::Value(state),
            ResidentInput::Str(&checkpoint),
            ResidentInput::Str(&weights),
        ],
    )?;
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
    let prepared = prepare_resident(&p, &session, &scratch)?;
    let (prior, skipped) = if previous.is_some() {
        let (g, skipped) = latest(
            &p,
            &o.paths[0],
            &session,
            &scratch,
            command == "recover",
            false,
        )?;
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
        format: p.config.format.clone(),
        identity: p.identity.clone(),
        device: session.info().clone(),
        target_updates: target,
    };
    snapshot(&o.paths[0], &o.paths[1], &run)?;
    let snapshot_project = project(&o.paths[1])?;
    if snapshot_project.identity != p.identity {
        return Err("Project changed while creating the run snapshot".into());
    }
    // Read windows from the pinned snapshot, not the editable source directory.
    let p = snapshot_project;
    let mut state;
    let mut generation = if let Some(g) = prior {
        copy_tree(&gen_dir(&o.paths[0], g.step), &gen_dir(&o.paths[1], g.step))?;
        validate_generation(&p, &o.paths[1], &g, &session, &scratch, false)?;
        let checkpoint = native_path(&gen_dir(&o.paths[1], g.step).join("checkpoint.nckpt"))?;
        state = call_resident(
            &session,
            &prepared,
            "lm_restore",
            &[ResidentInput::Str(&checkpoint)],
        )?;
        g
    } else {
        let path = gen_dir(&o.paths[1], 0);
        fs::create_dir(&path).map_err(|e| e.to_string())?;
        state = call_resident(&session, &prepared, "lm_initial", &[])?;
        store_resident(&session, &prepared, &state, &path)?;
        let mut g = Generation {
            format: p.config.format.clone(),
            identity: p.identity.clone(),
            step: 0,
            epoch: 0,
            cursor: 0,
            seed: p.config.seed,
            checkpoint_sha256: String::new(),
            weights_sha256: None,
        };
        publish_generation(&p, &path, &mut g)?;
        g
    };
    let mut data = windows(&p, "train")?;
    let mut order = permutation(data.len(), generation.seed, generation.epoch);
    while generation.step < target {
        let next = generation.step + 1;
        let dest = gen_dir(&o.paths[1], next);
        fs::create_dir(&dest).map_err(|e| e.to_string())?;
        let (mut epoch, mut cursor, mut tokens) = (generation.epoch, generation.cursor, 0);
        let mut ids = IntTensorData {
            shape: vec![p.config.accumulate, p.config.context],
            values: Vec::new(),
        };
        let mut labels = IntTensorData {
            shape: ids.shape.clone(),
            values: Vec::new(),
        };
        for _ in 0..p.config.accumulate {
            let window = data.get(order[cursor])?;
            ids.values.extend(window.ids);
            labels.values.extend(window.labels);
            tokens += window.valid;
            cursor += 1;
            if cursor == data.len() {
                cursor = 0;
                epoch += 1;
                order = permutation(data.len(), generation.seed, epoch);
            }
        }
        let lr = p.config.lr(next);
        let updated = call_resident(
            &session,
            &prepared,
            "lm_update",
            &[
                ResidentInput::Value(&state),
                ResidentInput::I64Tensor(&ids),
                ResidentInput::I64Tensor(&labels),
                ResidentInput::Float(lr),
                ResidentInput::Int(next as i64),
                ResidentInput::Int(epoch as i64),
                ResidentInput::Int(cursor as i64),
            ],
        )?;
        store_resident(&session, &prepared, &updated, &dest)?;
        generation = Generation {
            format: p.config.format.clone(),
            identity: p.identity.clone(),
            step: next,
            epoch,
            cursor,
            seed: generation.seed,
            checkpoint_sha256: String::new(),
            weights_sha256: None,
        };
        injected_fault("before_publish", next)?;
        publish_generation(&p, &dest, &mut generation)?;
        injected_fault("after_publish", next)?;
        state = updated;
        writeln!(io::stderr().lock(), "{}", json!({"message_type":"lm_update","step":next,"learning_rate":lr,"valid_tokens":tokens,"epoch":epoch,"cursor":cursor})).map_err(|e| e.to_string())?;
    }
    Ok(
        json!({"status":"complete","run":o.paths[1],"step":generation.step,"target_updates":target,"resumed_from_step":start,
        "updates_executed":target-start,"recovery_skipped_generations":skipped,"device":session.info(),"identity":p.identity,
        "checkpoint":gen_dir(&o.paths[1],generation.step).join("checkpoint.nckpt"),"resident_training":true,
        "checkpoint_loads_in_update_loop":0,"training_program_preparations":1}),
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

enum InferenceEngine<'a> {
    Generated(inference::Predictor<'a>),
    Edited {
        session: &'a ExecutionSession,
        program: PreparedProgram,
        weights: ResidentValue,
        context: usize,
        vocab: usize,
        stats: inference::InferenceStats,
    },
}
impl<'a> InferenceEngine<'a> {
    fn load(
        p: &Project,
        run: &Path,
        g: &Generation,
        session: &'a ExecutionSession,
        scratch: &Scratch,
    ) -> Result<Self> {
        let program = prepare_resident(p, session, scratch)?;
        let dir = gen_dir(run, g.step);
        let weights = if g.weights_sha256.is_some() {
            call_resident(
                session,
                &program,
                "lm_weights",
                &[ResidentInput::Str(&native_path(
                    &dir.join("weights.nckpt"),
                )?)],
            )?
        } else {
            call_resident(
                session,
                &program,
                "lm_restore",
                &[ResidentInput::Str(&native_path(
                    &dir.join("checkpoint.nckpt"),
                )?)],
            )?
            .get(1)
            .ok_or("Saved state has no model weights")?
        };
        if p.source == model_source(&p.config) {
            Ok(Self::Generated(inference::Predictor::new(
                session, program, weights, &p.config,
            )))
        } else {
            Ok(Self::Edited {
                session,
                program,
                weights,
                context: p.config.context,
                vocab: p.config.vocab_size,
                stats: inference::InferenceStats::default(),
            })
        }
    }
    fn optimized(&self) -> bool {
        matches!(self, Self::Generated(_))
    }
    fn batch(&mut self, rows: &[Vec<i64>]) -> Result<Vec<f32>> {
        match self {
            Self::Generated(predictor) => predictor.predict_batch(rows),
            Self::Edited {
                session,
                program,
                weights,
                context,
                vocab,
                stats,
            } => {
                if rows.len() != 1 || rows[0].len() != *context {
                    return Err("Edited models require one full context per evaluation call".into());
                }
                let input = IntTensorData {
                    shape: vec![1, *context],
                    values: rows[0].clone(),
                };
                let value = call_resident(
                    session,
                    program,
                    "lm_forward",
                    &[
                        ResidentInput::Value(weights),
                        ResidentInput::I64Tensor(&input),
                    ],
                )?;
                if value.tensor_shape() != Some([1, *context, *vocab].as_slice()) {
                    return Err("Edited model returned invalid logit shape".into());
                }
                let output = session
                    .export_f32(&value, execution_options())
                    .map_err(|d| d.render())?;
                stats.uncached_calls += 1;
                stats.exported_logit_elements += output.values.len() as u64;
                Ok(output.values)
            }
        }
    }
    fn next(&mut self, tokens: &[i64], cache: bool) -> Result<Vec<f32>> {
        if let Self::Generated(predictor) = self {
            return predictor.next_logits(tokens, cache);
        }
        let Self::Edited { context, vocab, .. } = self else {
            unreachable!()
        };
        let vocab = *vocab;
        let mut ids = vec![vocab as i64; *context];
        ids[..tokens.len()].copy_from_slice(tokens);
        let output = self.batch(&[ids])?;
        Ok(output[(tokens.len() - 1) * vocab..tokens.len() * vocab].to_vec())
    }
    fn stats(&self) -> &inference::InferenceStats {
        match self {
            Self::Generated(predictor) => predictor.stats(),
            Self::Edited { stats, .. } => stats,
        }
    }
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
    let (g, _) = latest(&p, path, &session, &scratch, false, true)?;
    Ok((p, r, session, scratch, g))
}
fn evaluate(o: &Options) -> Result<Value> {
    let (p, _, session, scratch, g) = evaluation_context(&o.paths[0])?;
    let mut engine = InferenceEngine::load(&p, &o.paths[0], &g, &session, &scratch)?;
    let batch_size = if engine.optimized() { o.batch_size } else { 1 };
    let mut data = windows(&p, &o.split)?;
    let vocab = p.config.vocab_size;
    let mut total = 0.0f64;
    let mut compensation = 0.0f64;
    let mut tokens = 0u64;
    for start in (0..data.len()).step_by(batch_size) {
        let batch = (start..(start + batch_size).min(data.len()))
            .map(|i| data.get(i))
            .collect::<Result<Vec<_>>>()?;
        let rows = batch.iter().map(|w| w.ids.clone()).collect::<Vec<_>>();
        let logits = engine.batch(&rows)?;
        for (row, window) in batch.iter().enumerate() {
            for i in 0..window.valid {
                let offset = (row * p.config.context + i) * vocab;
                let value =
                    nll(&logits[offset..offset + vocab], window.labels[i] as usize) - compensation;
                let next = total + value;
                compensation = (next - total) - value;
                total = next;
                tokens += 1;
            }
        }
    }
    let mean = total / tokens as f64;
    let ppl = mean.exp();
    Ok(
        json!({"status":"evaluated","split":o.split,"step":g.step,"identity":p.identity,"tokens":tokens,"windows":data.len(),"negative_log_likelihood_sum":total,"mean_token_nll":mean,"perplexity":if ppl.is_finite() { Some(ppl) } else { None },"perplexity_overflow":!ppl.is_finite(),"uniform_token_baseline_nll":(vocab as f64).ln(),"uniform_token_baseline_perplexity":vocab,"uniform_byte_baseline_nll":if p.config.format==FORMAT { Some(256.0f64.ln()) } else { None },"uniform_byte_baseline_perplexity":if p.config.format==FORMAT { Some(256) } else { None },"vocab_size":vocab,"tokenizer":if p.config.format==FORMAT { "byte" } else { "byte_bpe" },"padding_excluded":true,"document_boundaries_preserved":true,"batch_size":batch_size,"weights_only_load":g.weights_sha256.is_some(),"inference":engine.stats(),"device":session.info()}),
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
    let mut engine = InferenceEngine::load(&p, &o.paths[0], &g, &session, &scratch)?;
    let prompt = o.prompt.as_ref().unwrap();
    let mut ids = p
        .tokenizer
        .encode(prompt.as_bytes())
        .map_err(|e| e.to_string())?
        .into_iter()
        .map(i64::from)
        .collect::<Vec<_>>();
    let prompt_tokens = ids.len();
    let mut rng = o.seed;
    for _ in 0..o.tokens {
        let start = ids.len().saturating_sub(p.config.context);
        let logits = engine.next(&ids[start..], o.cache)?;
        ids.push(sample(&logits, o.temperature, &mut rng) as i64);
    }
    // Byte models may generate invalid or incomplete UTF-8. Preserve the exact
    // IDs and decode the complete stream once, replacing invalid subsequences.
    let generated_tokens = ids[prompt_tokens..]
        .iter()
        .map(|&id| id as u32)
        .collect::<Vec<_>>();
    let generated = p
        .tokenizer
        .decode(&generated_tokens)
        .map_err(|e| e.to_string())?;
    let mut bytes = prompt.as_bytes().to_vec();
    bytes.extend_from_slice(&generated);
    let valid = std::str::from_utf8(&bytes).is_ok();
    Ok(
        json!({"status":"generated","step":g.step,"identity":p.identity,"seed":o.seed,"temperature":o.temperature,"generated_tokens":generated_tokens,"generated_token_count":generated_tokens.len(),"generated_bytes":generated,"generated_byte_count":generated.len(),"text":String::from_utf8_lossy(&bytes),"utf8_valid":valid,"decoding":"whole-stream UTF-8, invalid/incomplete sequences replaced with U+FFFD; exact bytes retained","vocab_size":p.config.vocab_size,"tokenizer":if p.config.format==FORMAT { "byte" } else { "byte_bpe" },"cache_enabled":o.cache && engine.optimized(),"weights_only_load":g.weights_sha256.is_some(),"inference":engine.stats(),"device":session.info()}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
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
