//! A bounded, inspectable language-model workflow. Every model operation,
//! gradient and optimizer update executes ordinary Neura source. The host owns
//! document boundaries, deterministic sampling, immutable journals and reports.
use neura_core::{Diagnostic, LoadedProgram};
use neura_data::tokenizer::ByteBpe;
#[cfg(test)]
use neura_runtime::ExecutionLimits;
use neura_runtime::{
    DeviceInfo, DeviceRequest, ExecutionOptions, ExecutionSession, IntTensorData,
    PreparedProgram as RuntimePreparedProgram, ResidentInput, ResidentValue,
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

const HELP: &str = "Neura: a bounded resident Transformer workflow\n\n  neura lm new <new-project> [--corpus documents.jsonl] [--vocab 512] [--width 8] [--context 16] [--blocks 1] [--heads 1] [--accumulate 2] [--seed 42] [--lr 0.01] [--warmup 4] [--json]\n  neura lm plan <project> [--device cpu|cuda:N|wgpu-hybrid:N|portable-cpu|wgpu-resident:N] [--json]\n  neura lm train <project> <new-run> [--steps 20] [--device cpu|cuda:N|wgpu-hybrid:N|portable-cpu|wgpu-resident:N] [--checkpoint-every 1] [--keep-last K] [--json]\n  neura lm resume <run> <new-run> --steps N [--device DEVICE] [--checkpoint-every N] [--keep-last K] [--json]\n  neura lm recover <interrupted-run> <new-run> [--device DEVICE] [--checkpoint-every N] [--keep-last K] [--json]\n  neura lm evaluate <run> [--split validation|test] [--batch-size 4] [--device DEVICE] [--json]\n  neura lm generate <run> --prompt TEXT [--tokens 64] [--temperature 0.8] [--seed 42] [--cache on|off] [--device DEVICE] [--json]\n\nCorpus: UTF-8 JSONL, one {\"split\":\"train|validation|test\",\"text\":\"...\"} document per line.\nAll three splits must be nonempty. Duplicate documents and group_id leakage are rejected.\nCorpus is indexed from disk; the default 64 MiB cap can be raised with --corpus-profile scalable or --max-corpus-mib. --vocab 256..65536 trains byte BPE on the training split only.\nWithout --vocab, the byte tokenizer remains compatible with existing projects.\nTraining defaults to CPU; explicit devices never fall back. WGPU hybrid executes matrix products on GPU and keeps tensor storage, other operations and optimizer on CPU. Portable-cpu runs the portable engine on CPU; wgpu-resident keeps supported F32 tensor operations, gradients and optimizer on the selected GPU. Resume defaults to the saved device; --device explicitly migrates into a new run.\nSaved generations are immutable and checksum-verified; --checkpoint-every defaults to 1.\n--keep-last K is opt-in and retains at least two complete generations in the new run.\nRecover tries older complete generations if the newest is damaged.\nGenerated models support batched evaluation and a KV cache; edited models use their own forward.\nState remains resident between updates; inference loads weights once.\nThis is a bounded reference workflow; no distributed training or quality guarantee.\n";
const FORMAT: &str = "neura-lm-v1.byte256.pad256.window-v1.splitmix64-v1";
const EXTENDED_HELP: &str = "\nArchitecture/precision: lm new <project> --architecture rope --context 512 [--precision f32|bf16-rounded]\n  RoPE requires even width/heads. Default RoPE context up to 2048; explicit profiles allow longer contexts within storage and work budgets.\n  --architecture modern enables RMSNorm, SwiGLU and RoPE; add --kv-heads N --ffn-width N --tie-embeddings on|off. --native-gqa on keeps K/V compact inside portable attention.\n  --loss-chunk-size N (1..65536) uses vocabulary chunks for f32 training loss on portable backends; Candle uses a dense compatibility fallback. Evaluation still emits dense logits.\n  --corpus-profile scalable selects 8 GiB, 1 million documents, 100 million windows and stateless shuffle.\n  Override --max-corpus-mib, --max-documents, --max-windows and --shuffle fisher-yates|stateless.\n  --resource-profile scalable sets larger explicit execution limits and an 8192 MiB memory budget.\n  Override --max-tensor-elements, --max-total-elements, --max-matmul-work, --max-steps or --memory-budget-mib.\n  Width 2..16384, blocks 1..128, heads 1..128, rotary context up to 65536; valid shapes, dense evaluation logits, checkpoint and declared memory limits still apply.\n  Scalable attention beyond the score-tensor limit requires portable-cpu or wgpu-resident:N. Device memory fit is not verified by lm plan.\n  Portable backends currently support F32 only. Candle supports bf16-rounded, which rounds projection operands and results while public tensors and optimizer storage stay f32; backward uses dtype-cast surrogate gradients.\n\n  neura lm adapt <base-run> <new-project> [--rank 4] [--alpha 8] [--corpus documents.jsonl] [--device DEVICE]\n  neura lm merge <adapter-run> <new-run> [--device DEVICE]\n  Adapt trains only Q/V low-rank matrices; the base remains frozen and checksum-pinned.\n  Merge exports standalone f32 weights with a fresh optimizer at step 0.\n";
const BPE_FORMAT: &str = "neura-lm-v2.byte-bpe.window-v1.splitmix64-v1";
const MAX_SOURCE: usize = 1024 * 1024;
const MAX_TOKENIZER_RECORD: usize = 16 * 1024 * 1024;
const MAX_CHECKPOINT_MANIFEST: usize = 64 * 1024 * 1024;
const MAX_UPDATES: u64 = 100_000;
static NEXT: AtomicU64 = AtomicU64::new(0);
type Result<T> = std::result::Result<T, String>;
mod adapters;
mod architecture;
mod data;
mod inference;
mod resources;
mod retention;
mod sampling;

struct PreparedProgram {
    program: RuntimePreparedProgram,
    options: ExecutionOptions,
}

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
    #[serde(
        default,
        skip_serializing_if = "architecture::Architecture::is_default"
    )]
    architecture: architecture::Architecture,
    #[serde(default, skip_serializing_if = "architecture::Precision::is_default")]
    precision: architecture::Precision,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    adapter: Option<adapters::AdapterConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    kv_heads: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ffn_width: Option<usize>,
    #[serde(default, skip_serializing_if = "is_false")]
    tie_embeddings: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    native_gqa: bool,
    #[serde(default, skip_serializing_if = "is_zero")]
    loss_chunk_size: usize,
    #[serde(default, skip_serializing_if = "data::CorpusLimits::is_default")]
    corpus_limits: data::CorpusLimits,
    #[serde(default, skip_serializing_if = "sampling::Shuffle::is_default")]
    shuffle: sampling::Shuffle,
    #[serde(
        default,
        skip_serializing_if = "resources::ResourceProfile::is_default"
    )]
    resources: resources::ResourceProfile,
}
fn is_zero(value: &usize) -> bool {
    *value == 0
}
fn is_false(value: &bool) -> bool {
    !*value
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
            architecture: architecture::Architecture::default(),
            precision: architecture::Precision::default(),
            adapter: None,
            kv_heads: None,
            ffn_width: None,
            tie_embeddings: false,
            native_gqa: false,
            loss_chunk_size: 0,
            corpus_limits: data::CorpusLimits::default(),
            shuffle: sampling::Shuffle::default(),
            resources: resources::ResourceProfile::default(),
        }
    }
}

impl Config {
    fn validate(&self) -> Result<()> {
        if !matches!(self.format.as_str(), FORMAT | BPE_FORMAT)
            || !(256..=neura_data::tokenizer::MAX_VOCAB_SIZE).contains(&self.vocab_size)
            || (self.format == FORMAT && self.vocab_size != 256)
            || !(2..=16_384).contains(&self.width)
            || !(1..=128).contains(&self.blocks)
            || self.heads == 0
            || self.heads > 128
            || self.heads > self.width
            || !self.width.is_multiple_of(self.heads)
            || !(1..=32).contains(&self.accumulate)
            || self.seed > (i64::MAX - 32usize.max(7 * self.blocks + 2) as i64) as u64
            || !self.learning_rate.is_finite()
            || !(0.0..=1.0).contains(&self.learning_rate)
            || self.learning_rate == 0.0
            || self.warmup > MAX_UPDATES
        {
            return Err("Invalid LM config: width 2..16384, context depends on architecture, blocks 1..128, heads 1..128 must divide width, accumulate 1..32, seed must leave room for per-layer initialization, finite lr in (0,1], warmup <= 100000".into());
        }
        if self.lr(1) <= 0.0 || self.lr(MAX_UPDATES) <= 0.0 {
            return Err("Learning rate underflows f32 within the supported scheduler range".into());
        }
        if self.loss_chunk_size > 65_536 {
            return Err("loss_chunk_size must be 0 (disabled) or 1..65536".into());
        }
        if self.loss_chunk_size != 0 && self.precision != architecture::Precision::F32 {
            return Err("Chunked linear cross-entropy requires f32 precision; bf16-rounded projection semantics are not supported".into());
        }
        self.resources.validate()?;
        self.corpus_limits.validate()?;
        architecture::validate(self)?;
        adapters::validate(self)?;
        resources::validate_model(self)?;
        Ok(())
    }
    fn parameters(&self) -> u64 {
        let w = self.width as u64;
        let v = self.vocab_size as u64;
        if self.architecture == architecture::Architecture::Modern {
            let k = (architecture::kv_heads(self) * (self.width / self.heads)) as u64;
            let f = architecture::feedforward_width(self) as u64;
            let base =
                (v + 1) * w + self.blocks as u64 * (2 * w * w + 2 * w * k + 3 * w * f + 2 * w) + w;
            let head = if self.tie_embeddings { 0 } else { w * v };
            let adapters = self
                .adapter
                .as_ref()
                .map_or(0, |a| self.blocks as u64 * a.rank as u64 * (3 * w + k));
            return base + head + adapters;
        }
        let positions = if self.architecture == architecture::Architecture::LearnedAbsolute {
            self.context as u64
        } else {
            0
        };
        let adapters = self
            .adapter
            .as_ref()
            .map_or(0, |a| 4 * self.blocks as u64 * w * a.rank as u64);
        (2 * v + 1 + positions) * w + self.blocks as u64 * (8 * w * w + 3 * w) + v + adapters
    }
    fn execution_options(&self) -> ExecutionOptions {
        self.resources.options()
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
    directory: PathBuf,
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
    #[serde(default = "every_update", skip_serializing_if = "is_every_update")]
    checkpoint_every: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    keep_last: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    parent: Option<RunParent>,
}

fn every_update() -> u64 {
    1
}
fn is_every_update(value: &u64) -> bool {
    *value == 1
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RunParent {
    #[serde(default = "resume_operation")]
    operation: String,
    identity: String,
    step: u64,
    checkpoint_sha256: String,
    device: DeviceInfo,
    device_changed: bool,
}
fn resume_operation() -> String {
    "resume".into()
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    active_corpus_train_sha256: Option<String>,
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
    checkpoint_every: Option<u64>,
    keep_last: Option<usize>,
    rank: usize,
    alpha: f32,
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
        checkpoint_every: None,
        keep_last: None,
        rank: 4,
        alpha: 8.0,
    };
    let mut seen = HashSet::new();
    let mut resource_preset = None;
    let mut corpus_preset = None;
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
                    | "--architecture"
                    | "--precision"
                    | "--kv-heads"
                    | "--ffn-width"
                    | "--tie-embeddings"
                    | "--native-gqa"
                    | "--loss-chunk-size"
                    | "--corpus-profile"
                    | "--max-corpus-mib"
                    | "--max-documents"
                    | "--max-windows"
                    | "--shuffle"
                    | "--resource-profile"
                    | "--max-tensor-elements"
                    | "--max-total-elements"
                    | "--max-matmul-work"
                    | "--max-steps"
                    | "--memory-budget-mib"
            ),
            "adapt" => matches!(arg.as_str(), "--rank" | "--alpha" | "--corpus" | "--device"),
            "merge" => arg == "--device",
            "plan" => arg == "--device",
            "train" | "resume" => matches!(
                arg.as_str(),
                "--steps" | "--device" | "--checkpoint-every" | "--keep-last"
            ),
            "recover" => matches!(
                arg.as_str(),
                "--device" | "--checkpoint-every" | "--keep-last"
            ),
            "evaluate" => matches!(arg.as_str(), "--split" | "--batch-size" | "--device"),
            "generate" => matches!(
                arg.as_str(),
                "--prompt" | "--tokens" | "--temperature" | "--seed" | "--cache" | "--device"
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
            "--architecture" => {
                o.config.architecture = match value.as_str() {
                    "learned-absolute" | "learned_absolute" => {
                        architecture::Architecture::LearnedAbsolute
                    }
                    "rope" => architecture::Architecture::Rope,
                    "modern" => architecture::Architecture::Modern,
                    _ => {
                        return Err(
                            "--architecture must be learned-absolute, rope or modern".into()
                        );
                    }
                }
            }
            "--precision" => {
                o.config.precision = match value.as_str() {
                    "f32" => architecture::Precision::F32,
                    "bf16-rounded" | "bf16_rounded" => architecture::Precision::Bf16Rounded,
                    _ => return Err("--precision must be f32 or bf16-rounded".into()),
                }
            }
            "--kv-heads" => o.config.kv_heads = Some(value.parse().map_err(|_| invalid())?),
            "--ffn-width" => o.config.ffn_width = Some(value.parse().map_err(|_| invalid())?),
            "--tie-embeddings" => {
                o.config.tie_embeddings = match value.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err("--tie-embeddings must be on or off".into()),
                }
            }
            "--loss-chunk-size" => {
                o.config.loss_chunk_size = value.parse().map_err(|_| invalid())?;
                if o.config.loss_chunk_size == 0 {
                    return Err(
                        "--loss-chunk-size must be in 1..65536; omit it to keep dense loss".into(),
                    );
                }
            }
            "--native-gqa" => {
                o.config.native_gqa = match value.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err("--native-gqa must be on or off".into()),
                }
            }
            "--corpus-profile" => {
                corpus_preset = Some(match value.as_str() {
                    "default" => data::CorpusLimits::default(),
                    "scalable" => data::CorpusLimits::scalable(),
                    _ => return Err("--corpus-profile must be default or scalable".into()),
                });
            }
            "--max-corpus-mib" => {
                o.config.corpus_limits.max_bytes = value
                    .parse::<u64>()
                    .ok()
                    .and_then(|mib| mib.checked_mul(1024 * 1024))
                    .ok_or_else(invalid)?;
            }
            "--max-documents" => {
                o.config.corpus_limits.max_documents = value.parse().map_err(|_| invalid())?;
            }
            "--max-windows" => {
                o.config.corpus_limits.max_windows = value.parse().map_err(|_| invalid())?;
            }
            "--shuffle" => {
                o.config.shuffle = match value.as_str() {
                    "fisher-yates" => sampling::Shuffle::FisherYates,
                    "stateless" => sampling::Shuffle::StatelessV1,
                    _ => return Err("--shuffle must be fisher-yates or stateless".into()),
                };
            }
            "--resource-profile" => {
                resource_preset = Some(match value.as_str() {
                    "default" => resources::ResourceProfile::default(),
                    "scalable" => resources::ResourceProfile::scalable(),
                    _ => return Err("--resource-profile must be default or scalable".into()),
                })
            }
            "--max-tensor-elements" => {
                o.config.resources.max_tensor_elements = value.parse().map_err(|_| invalid())?
            }
            "--max-total-elements" => {
                o.config.resources.max_total_elements = value.parse().map_err(|_| invalid())?
            }
            "--max-matmul-work" => {
                o.config.resources.max_matmul_work = value.parse().map_err(|_| invalid())?
            }
            "--max-steps" => o.config.resources.max_steps = value.parse().map_err(|_| invalid())?,
            "--memory-budget-mib" => {
                o.config.resources.memory_budget_mib = Some(value.parse().map_err(|_| invalid())?)
            }
            "--rank" => o.rank = value.parse().map_err(|_| invalid())?,
            "--alpha" => o.alpha = value.parse().map_err(|_| invalid())?,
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
            "--checkpoint-every" => {
                o.checkpoint_every = Some(value.parse().map_err(|_| invalid())?)
            }
            "--keep-last" => o.keep_last = Some(value.parse().map_err(|_| invalid())?),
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
    let paths = if matches!(command, "train" | "resume" | "recover" | "adapt" | "merge") {
        2
    } else {
        1
    };
    if o.paths.len() != paths {
        return Err(format!(
            "{command} requires {paths} path argument(s); use neura lm --help"
        ));
    }
    if let Some(preset) = resource_preset {
        if !seen.contains("--max-tensor-elements") {
            o.config.resources.max_tensor_elements = preset.max_tensor_elements;
        }
        if !seen.contains("--max-total-elements") {
            o.config.resources.max_total_elements = preset.max_total_elements;
        }
        if !seen.contains("--max-matmul-work") {
            o.config.resources.max_matmul_work = preset.max_matmul_work;
        }
        if !seen.contains("--max-steps") {
            o.config.resources.max_steps = preset.max_steps;
        }
        if !seen.contains("--memory-budget-mib") {
            o.config.resources.memory_budget_mib = preset.memory_budget_mib;
        }
    }
    if let Some(preset) = corpus_preset {
        if !preset.is_default() && !seen.contains("--shuffle") {
            o.config.shuffle = sampling::Shuffle::StatelessV1;
        }
        if !seen.contains("--max-corpus-mib") {
            o.config.corpus_limits.max_bytes = preset.max_bytes;
        }
        if !seen.contains("--max-documents") {
            o.config.corpus_limits.max_documents = preset.max_documents;
        }
        if !seen.contains("--max-windows") {
            o.config.corpus_limits.max_windows = preset.max_windows;
        }
    }
    o.config.validate()?;
    if !(1..=32).contains(&o.batch_size) {
        return Err("--batch-size must be in 1..32".into());
    }
    if o.steps.is_some_and(|n| n > MAX_UPDATES) {
        return Err("--steps must be at most 100000".into());
    }
    validate_checkpoint_policy(o.checkpoint_every.unwrap_or(1), o.keep_last)?;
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
        io::stdout().lock().write_all(EXTENDED_HELP.as_bytes())?;
        return Ok(0);
    }
    let json_mode = args.iter().any(|s| s == "--json");
    let result = (|| {
        let command = args[0].as_str();
        if !matches!(
            command,
            "new"
                | "plan"
                | "train"
                | "resume"
                | "recover"
                | "evaluate"
                | "generate"
                | "adapt"
                | "merge"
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
            "adapt" => adapters::create(&options),
            "merge" => adapters::merge(&options),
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
            let d = match message.strip_prefix("NR-BF16-001: ") {
                Some(message) => Diagnostic::external("NR-BF16-001", "lm", message),
                None => Diagnostic::external("NR-LM-001", "lm", message),
            };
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
    adapters::validate_project(path, &config)?;
    let tokenizer_bytes = if config.format == BPE_FORMAT {
        Some(bounded(&path.join("tokenizer.json"), MAX_TOKENIZER_RECORD)?)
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
    let corpus = data::Corpus::scan_with_limits(
        &path.join("documents.jsonl"),
        &tokenizer,
        config.corpus_limits,
    )?;
    if let Some(record) = &record
        && record
            .active_corpus_train_sha256
            .as_ref()
            .unwrap_or(&record.training_split_sha256)
            != &corpus.training_fingerprint()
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
    validate_corpus_windows(&corpus, &config)?;
    Ok(Project {
        directory: path.canonicalize().map_err(|e| e.to_string())?,
        config,
        corpus,
        tokenizer,
        source,
        identity,
    })
}

fn validate_corpus_windows(corpus: &data::Corpus, config: &Config) -> Result<()> {
    config
        .shuffle
        .validate_count(corpus.window_count(config.context, "train")?)?;
    let count: usize = ["train", "validation", "test"]
        .iter()
        .map(|split| corpus.window_count(config.context, split))
        .collect::<Result<Vec<_>>>()?
        .iter()
        .sum();
    if count > config.corpus_limits.max_windows {
        return Err(format!(
            "Corpus exceeds the {}-window profile; reduce data, increase context or explicitly raise --max-windows",
            config.corpus_limits.max_windows
        ));
    }
    Ok(())
}

fn windows<'a>(p: &'a Project, split: &str) -> Result<data::WindowSet<'a>> {
    p.corpus
        .windows(p.config.context, split, p.config.vocab_size as i64)
}

fn bpe_sample_limit(vocab: usize) -> usize {
    if vocab > 4096 {
        return neura_data::tokenizer::MAX_TRAIN_BYTES;
    }
    // Preserve historical sampling/provenance for existing small-vocabulary
    // workflows, even though the incremental trainer no longer rescans every
    // merge. Larger vocabularies use the new bounded training sample above.
    let passes = 1 + 2 * (vocab - neura_data::tokenizer::BASE_VOCAB_SIZE);
    (2 * 1024 * 1024).min(256 * 1024 * 1024 / passes)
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
    let corpus =
        data::Corpus::scan_with_limits(&input, &ByteBpe::byte_only(), o.config.corpus_limits)?;
    let mut config = o.config.clone();
    let record = if config.format == BPE_FORMAT {
        let document_limit = if config.vocab_size <= 4096 {
            10_000
        } else {
            neura_data::tokenizer::MAX_TRAIN_DOCUMENTS
        };
        let sample = corpus.training_sample(bpe_sample_limit(config.vocab_size), document_limit)?;
        let documents: Vec<&[u8]> = sample.documents.iter().map(Vec::as_slice).collect();
        let tokenizer = ByteBpe::train(&documents, config.vocab_size).map_err(|e| e.to_string())?;
        config.vocab_size = tokenizer.vocab_size();
        let encoded = data::Corpus::scan_with_limits(&input, &tokenizer, config.corpus_limits)?;
        validate_corpus_windows(&encoded, &config)?;
        Some(TokenizerRecord {
            format: "neura.lm.tokenizer.v1".into(),
            tokenizer,
            training_split_sha256: corpus.training_fingerprint(),
            training_sample_bytes: sample.byte_count,
            training_sample_documents: sample.document_count,
            training_sample_truncated_documents: sample.truncated_documents,
            active_corpus_train_sha256: None,
        })
    } else {
        validate_corpus_windows(&corpus, &config)?;
        None
    };
    let generated = preflight_generated_source(&config, &Scratch::new()?)?;
    fs::create_dir(&o.paths[0]).map_err(|e| format!("New project must not exist: {e}"))?;
    write_json(&o.paths[0].join("config.json"), &config)?;
    copy_corpus(
        &input,
        &o.paths[0].join("documents.jsonl"),
        config.corpus_limits,
    )?;
    if let Some(record) = &record {
        write_json(&o.paths[0].join("tokenizer.json"), record)?;
    }
    write_new(&o.paths[0].join("model.nr"), generated.as_bytes())?;
    write_new(&o.paths[0].join("README.md"), b"# Neura language model\n\nUse separate independent train, validation and test documents. Optional group_id keeps documents from one source in a single split. The starter corpus checks the workflow only.\n\nRun `neura lm plan .`, `neura lm train . ../run --steps 20`, `neura lm evaluate ../run --split validation --batch-size 4`, `neura lm generate ../run --prompt Neura --cache on`.\n\nBPE tokenizer.json is trained only on a bounded sample of train documents. If training documents change, create a new BPE project so provenance remains valid.\n")?;
    if project(&o.paths[0])?.corpus.raw_sha256 != corpus.raw_sha256 {
        return Err("Corpus changed while creating project".into());
    }
    Ok(
        json!({"status":"created","project":o.paths[0],"parameters":config.parameters(),"vocab_size":config.vocab_size,
        "tokenizer":if record.is_some(){"byte_bpe"}else{"bytes"},"starter_corpus_is_quality_benchmark":false}),
    )
}

fn copy_corpus(source: &Path, destination: &Path, limits: data::CorpusLimits) -> Result<()> {
    limits.validate()?;
    let input = File::open(source).map_err(|e| e.to_string())?;
    let metadata = input.metadata().map_err(|e| e.to_string())?;
    if !metadata.is_file() || metadata.len() > limits.max_bytes {
        return Err(format!(
            "Corpus must be a regular file within the {}-byte profile",
            limits.max_bytes
        ));
    }
    let mut input = input.take(limits.max_bytes + 1);
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(destination)
        .map_err(|e| e.to_string())?;
    let copied = io::copy(&mut input, &mut output).map_err(|e| e.to_string())?;
    if copied > limits.max_bytes {
        return Err(format!(
            "Corpus exceeds the {}-byte profile",
            limits.max_bytes
        ));
    }
    output.sync_all().map_err(|e| e.to_string())
}

fn preflight_generated_source(config: &Config, scratch: &Scratch) -> Result<String> {
    config.validate()?;
    let generated = model_source(config);
    if generated.len() > MAX_SOURCE {
        return Err(format!(
            "Generated model source exceeds the {MAX_SOURCE}-byte source limit; reduce layers/heads"
        ));
    }
    scratch.load(&generated)?;
    Ok(generated)
}

fn model_source(c: &Config) -> String {
    if c.adapter.is_some() {
        return adapters::model_source(c);
    }
    if !c.architecture.is_default() || !c.precision.is_default() {
        return architecture::model_source(c);
    }
    let (w, t, f) = (c.width, c.context, c.width * 2);
    let (v, input) = (c.vocab_size, c.vocab_size + 1);
    let (entry, output_width) = if c.loss_chunk_size == 0 {
        ("forward", v)
    } else {
        ("encode_hidden", w)
    };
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
    s.push_str(&format!("        (\"head\", ((\"weight\", randn(seed + {}, {w}, {v}) * 0.1), (\"bias\", zeros({v})))))\n\nfn {entry}(p: Params, ids: Tensor[i64, 1, {t}]) -> Tensor[f32, 1, {t}, {output_width}]:\n    let h0 = embedding(p.token_embedding, ids) + p.position_embedding\n",2+c.blocks*6));
    for b in 0..c.blocks {
        let (heads, d) = (c.heads, w / c.heads);
        s.push_str(&format!("    let n{b} = layer_norm(h{b})\n    let q{b} = transpose(reshape(n{b} @ p.block{b}.attention.query, 1, {t}, {heads}, {d}), 1, 2)\n    let k{b} = transpose(reshape(n{b} @ p.block{b}.attention.key, 1, {t}, {heads}, {d}), 1, 2)\n    let v{b} = transpose(reshape(n{b} @ p.block{b}.attention.value, 1, {t}, {heads}, {d}), 1, 2)\n    let attended{b} = reshape(transpose(causal_attention(q{b}, k{b}, v{b}), 1, 2), 1, {t}, {w})\n    let r{b} = h{b} + attended{b} @ p.block{b}.attention.output\n    let f{b} = relu(layer_norm(r{b}) @ p.block{b}.feedforward.up_weight + p.block{b}.feedforward.up_bias)\n    let h{} = r{b} + f{b} @ p.block{b}.feedforward.down_weight + p.block{b}.feedforward.down_bias\n",b+1));
    }
    if c.loss_chunk_size != 0 {
        s.push_str(&format!("    return layer_norm(h{})\n", c.blocks));
        s.push_str(&architecture::chunked_projection_source(
            c,
            "p.head.weight",
            Some("p.head.bias"),
        ));
        return s;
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
        // This private directory owns these exact files. Pending cache files
        // are exclusively owned/removed by cache::Writer; never glob or recurse
        // through arbitrary entries if a failed operation left anything else.
        let Some(metadata) = scratch_metadata(&self.directory) else {
            return;
        };
        if !metadata.is_dir() {
            return;
        }
        for name in ["worker.nr", ".worker.nr.neura-token-cache"] {
            let path = self.directory.join(name);
            if scratch_metadata(&path).is_some_and(|metadata| metadata.is_file()) {
                let _ = fs::remove_file(path);
            }
        }
        let _ = fs::remove_dir(&self.directory);
    }
}
fn scratch_metadata(path: &Path) -> Option<fs::Metadata> {
    let metadata = fs::symlink_metadata(path).ok()?;
    if metadata.file_type().is_symlink() {
        return None;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if metadata.file_attributes() & 0x400 != 0 {
            return None;
        }
    }
    Some(metadata)
}
#[cfg(test)]
fn limits() -> ExecutionLimits {
    ExecutionLimits {
        max_steps: 10_000_000,
        max_total_elements: 2_000_000_000,
        max_matmul_work: 100_000_000_000,
    }
}
fn template(p: &Project) -> String {
    if p.config.adapter.is_some() {
        return adapters::template(p);
    }
    format!(
        "({}, initial, adamw_init(initial), 0, 0, {}, 0)",
        serde_json::to_string(&p.identity).unwrap(),
        p.config.seed
    )
}
fn gen_dir(run: &Path, step: u64) -> PathBuf {
    run.join("generations").join(format!("{step:010}"))
}

fn check_model(p: &Project, scratch: &Scratch) -> Result<()> {
    if p.config.adapter.is_some() {
        return adapters::check_model(p, scratch);
    }
    scratch.load(&format!("{}\nfn main() -> unit:\n    let p = initialize({})\n    let ids = tensor_i64([{:?}])\n    let output = forward(p, ids)\n    let value = value_and_grad(loss, p, ids, ids)\n",p.source,p.config.seed,vec![0;p.config.context]))?;
    Ok(())
}

fn plan(o: &Options) -> Result<Value> {
    let p = project(&o.paths[0])?;
    let scratch = Scratch::new()?;
    check_model(&p, &scratch)?;
    let request = o.device.as_deref().unwrap_or("cpu");
    let unsupported = (request.starts_with("cuda") && !neura_runtime::CUDA_COMPILED)
        || (request.starts_with("wgpu") && !neura_runtime::WGPU_COMPILED);
    let params = p.config.parameters();
    let trainable = adapters::trainable_parameters(&p.config);
    let generated = p.source == model_source(&p.config);
    let mut report = json!({"status":"planned","identity":p.identity,"requested_device":request,
        "cuda_compiled":neura_runtime::CUDA_COMPILED,"device_supported_by_build":!unsupported,
        "hardware_probed":false,"code_executed":false,"architecture_parameter_estimate":params,
        "estimate_scope":"generated architecture; edited initialize/forward may change actual allocation","generated_source_matches":generated,
        "f32_weight_bytes":4*params,"adamw_moment_bytes":8*trainable,"gradient_bytes":4*trainable,
        "corpus_tokens":{"train":p.corpus.token_count("train"),"validation":p.corpus.token_count("validation"),"test":p.corpus.token_count("test")},
        "accumulator_bytes":4*trainable,"known_tensor_storage_lower_bound_bytes":if generated {Some(4*params+16*trainable)}else{None},
        "activation_and_temporary_peak_bytes":Value::Null,"memory_fit_verified":false,
        "checkpoint_tensor_limit_bytes":if request == "portable-cpu" || request.starts_with("wgpu-resident") {resources::portable_checkpoint_cap(&p.config)} else {8u64*1024*1024*1024},"checkpoint_manifest_limit_bytes":if request == "portable-cpu" || request.starts_with("wgpu-resident") {resources::checkpoint_manifest_cap(&p.config)} else {8*1024*1024},
        "per_tensor_element_limit":p.config.resources.max_tensor_elements,"corpus_byte_limit":p.config.corpus_limits.max_bytes,"document_count_limit":p.config.corpus_limits.max_documents,"window_count_limit":p.config.corpus_limits.max_windows,
        "context":p.config.context,"heads":p.config.heads,"blocks":p.config.blocks,"microbatch":1,"accumulate":p.config.accumulate,
        "documents": {"train":p.corpus.documents("train"),"validation":p.corpus.documents("validation"),"test":p.corpus.documents("test")},
        "windows":{"train":windows(&p,"train")?.len(),"validation":windows(&p,"validation")?.len(),"test":windows(&p,"test")?.len()},
        "vocab_size":p.config.vocab_size,"tokenizer":if p.config.format==BPE_FORMAT {"byte_bpe"}else{"bytes"},
        "resident_training":true,"kv_cache_supported":generated,"streaming_corpus":true,
        "execution_budget_per_update":{"max_steps":p.config.resources.max_steps,"cumulative_tensor_elements":p.config.resources.max_total_elements,"cumulative_matmul_work":p.config.resources.max_matmul_work},
        "limitations":["f32 storage and accumulation","no GPU performance claim","no live-memory guarantee","no near-duplicate detection","KV cache rebuilds on sliding bounded-window context"]});
    report["trainable_parameters"] = json!(trainable);
    report["frozen_parameters"] = json!(params - trainable);
    report["architecture"] = json!(p.config.architecture);
    report["kv_heads"] = json!(architecture::kv_heads(&p.config));
    report["feedforward_width"] = json!(architecture::feedforward_width(&p.config));
    report["tied_embeddings"] = json!(p.config.tie_embeddings);
    report["native_grouped_attention_requested"] = json!(p.config.native_gqa);
    let portable_loss = request == "portable-cpu" || request.starts_with("wgpu-resident");
    report["loss_chunk_size"] = json!(p.config.loss_chunk_size);
    report["chunked_loss_execution"] =
        json!(generated && p.config.loss_chunk_size != 0 && portable_loss);
    report["training_loss_logit_elements"] = json!(if portable_loss {
        resources::training_logit_elements(&p.config)
    } else {
        resources::dense_logit_elements(&p.config)
    });
    report["chunked_loss_scratch_lower_bound_bytes"] = json!(if generated
        && p.config.loss_chunk_size != 0
        && portable_loss
    {
        Some(resources::chunked_loss_scratch_bytes(&p.config))
    } else {
        None
    });
    report["dense_evaluation_logit_elements_per_window"] =
        json!(resources::dense_logit_elements(&p.config));
    report["dense_evaluation_within_tensor_budget"] =
        json!(resources::validate_dense_evaluation(&p.config).is_ok());
    report["training_loss_within_backend_tensor_budget"] =
        json!(resources::validate_training_backend(&p.config, portable_loss).is_ok());
    report["loss_memory_scope"] = json!(
        "portable chunked loss bounds transient projection storage; weights, gradients, optimizer state and dense evaluation remain full sized"
    );
    report["compact_kv_attention_execution"] = json!(
        generated
            && p.config.native_gqa
            && (request == "portable-cpu" || request.starts_with("wgpu-resident"))
    );
    report["corpus_limits"] = json!(p.config.corpus_limits);
    report["shuffle"] = json!(p.config.shuffle);
    report["resource_profile"] = json!(p.config.resources);
    report["streaming_attention_required"] =
        json!(architecture::requires_streaming_attention(&p.config));
    report["checkpoint_payload_estimate_bytes"] =
        json!(resources::checkpoint_payload_bytes(&p.config));
    report["portable_checkpoint_required"] =
        json!(resources::checkpoint_payload_bytes(&p.config) > 8 * 1024 * 1024 * 1024);
    report["kv_cache_bytes_at_full_context"] = json!(
        2u64 * 4
            * p.config.blocks as u64
            * architecture::kv_heads(&p.config) as u64
            * p.config.context as u64
            * (p.config.width / p.config.heads) as u64
    );
    report["precision"] = json!(p.config.precision);
    report["adapter"] = json!(p.config.adapter);
    report["data_cache"] = p.corpus.cache_report();
    report["wgpu_compiled"] = json!(neura_runtime::WGPU_COMPILED);
    report["available_backends"] = json!(neura_runtime::available_backends());
    Ok(report)
}

fn session_report(mut report: Value, session: &ExecutionSession) -> Result<Value> {
    report["capabilities"] =
        serde_json::to_value(session.capabilities()).map_err(|e| e.to_string())?;
    report["backend_stats"] =
        serde_json::to_value(session.backend_stats()).map_err(|e| e.to_string())?;
    if let Some(stats) = session.portable_stats() {
        report["portable_stats"] = json!(stats);
    }
    Ok(report)
}

fn read_run(path: &Path, p: &Project) -> Result<Run> {
    let r: Run = json_read(&path.join("run.json"))?;
    if r.format != p.config.format || r.identity != p.identity || r.target_updates > MAX_UPDATES {
        return Err("Run source/config/corpus identity mismatch or invalid run format".into());
    }
    neura_runtime::validate_device_info(&r.device).map_err(|d| d.message.clone())?;
    validate_checkpoint_policy(r.checkpoint_every, r.keep_last)?;
    if let Some(parent) = &r.parent {
        neura_runtime::validate_device_info(&parent.device).map_err(|d| d.message.clone())?;
        let provenance_valid = match parent.operation.as_str() {
            "resume" | "recover" => {
                parent.identity == r.identity && parent.step <= r.target_updates
            }
            "merge" => {
                r.target_updates == 0 && parent.step <= MAX_UPDATES && p.config.adapter.is_none()
            }
            _ => false,
        };
        if !provenance_valid
            || parent.identity.len() != 64
            || !parent.identity.bytes().all(|b| b.is_ascii_hexdigit())
            || parent.checkpoint_sha256.len() != 64
            || !parent
                .checkpoint_sha256
                .bytes()
                .all(|b| b.is_ascii_hexdigit())
            || parent.device_changed != (device_string(&parent.device) != device_string(&r.device))
        {
            return Err("Run parent provenance is inconsistent".into());
        }
    }
    Ok(r)
}
fn validate_checkpoint_policy(every: u64, keep: Option<usize>) -> Result<()> {
    if !(1..=MAX_UPDATES).contains(&every) {
        return Err("--checkpoint-every must be in 1..100000".into());
    }
    if keep.is_some_and(|n| !(2..=100_001).contains(&n)) {
        return Err(
            "--keep-last must be in 2..100001; at least two recovery generations are retained"
                .into(),
        );
    }
    Ok(())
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
    adapters::validate_checkpoint(p, &checkpoint, false)?;
    if let Some(expected) = &g.weights_sha256 {
        let path = gen_dir(run, g.step).join("weights.nckpt");
        if hash(&bounded(&path, MAX_CHECKPOINT_MANIFEST)?) != *expected {
            return Err("Inference weight manifest checksum mismatch".into());
        }
        adapters::validate_checkpoint(p, &path, true)?;
        if inference_only {
            return Ok(());
        }
    }
    let prepared = prepare_resident(p, session, scratch)?;
    let state = call_resident(
        session,
        &prepared,
        "lm_restore",
        &[ResidentInput::Str(&native_path(&checkpoint)?)],
    )?;
    call_resident(
        session,
        &prepared,
        "lm_validate_generation",
        &[
            ResidentInput::Value(&state),
            ResidentInput::Int(g.step as i64),
            ResidentInput::Int(g.epoch as i64),
            ResidentInput::Int(g.seed as i64),
            ResidentInput::Int(g.cursor as i64),
        ],
    )?;
    drop(state);
    // A complete generation includes a checksum-verified inference export.
    if g.weights_sha256.is_some() {
        call_resident(
            session,
            &prepared,
            "lm_weights",
            &[ResidentInput::Str(&native_path(
                &gen_dir(run, g.step).join("weights.nckpt"),
            )?)],
        )?;
    }
    Ok(())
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

struct CheckpointCopyBudget {
    bytes: u64,
    files: usize,
    max_bytes: u64,
    max_files: usize,
}
impl CheckpointCopyBudget {
    fn new(config: &Config) -> Self {
        Self {
            bytes: 0,
            files: 0,
            max_bytes: 2 * resources::portable_checkpoint_cap(config)
                + 2 * resources::checkpoint_manifest_cap(config) as u64
                + MAX_SOURCE as u64,
            max_files: resources::checkpoint_file_cap(config),
        }
    }
}
fn copy_tree(source: &Path, dest: &Path, config: &Config) -> Result<()> {
    copy_checkpoint_tree(source, dest, 0, &mut CheckpointCopyBudget::new(config))
}
fn copy_checkpoint_tree(
    source: &Path,
    dest: &Path,
    depth: usize,
    budget: &mut CheckpointCopyBudget,
) -> Result<()> {
    if depth > 1 {
        return Err("Unexpected nested checkpoint directory".into());
    }
    if !scratch_metadata(source).is_some_and(|m| m.is_dir()) {
        return Err(
            "Checkpoint directories must be regular and cannot be symlinks or reparse points"
                .into(),
        );
    }
    fs::create_dir(dest).map_err(|e| e.to_string())?;
    for entry in fs::read_dir(source).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let kind = scratch_metadata(&entry.path())
            .ok_or("Checkpoint entries cannot be symlinks or reparse points")?;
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
            copy_checkpoint_tree(&entry.path(), &to, depth + 1, budget)?;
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
            if depth == 1
                && !name.strip_suffix(".bin").is_some_and(|digest| {
                    digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit())
                })
            {
                return Err("Unexpected checkpoint tensor-shard filename".into());
            }
            let size = kind.len();
            let file_limit = if depth == 1 {
                4 * 1024 * 1024
            } else if name == "generation.json" {
                MAX_SOURCE
            } else {
                MAX_CHECKPOINT_MANIFEST
            };
            if size > file_limit as u64 {
                return Err("Checkpoint file exceeds the copying limit".into());
            }
            budget.bytes = budget
                .bytes
                .checked_add(size)
                .ok_or("Checkpoint byte count overflow")?;
            budget.files += 1;
            if budget.bytes > budget.max_bytes || budget.files > budget.max_files {
                return Err(
                    "Checkpoint snapshot exceeds the configured byte or file-count budget".into(),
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
fn snapshot(source: &Path, dest: &Path, r: &Run, config: &Config) -> Result<()> {
    fs::create_dir(dest).map_err(|e| format!("Run destination must not exist: {e}"))?;
    for name in ["config.json", "model.nr"] {
        write_new(&dest.join(name), &bounded(&source.join(name), MAX_SOURCE)?)?;
    }
    copy_corpus(
        &source.join("documents.jsonl"),
        &dest.join("documents.jsonl"),
        config.corpus_limits,
    )?;
    if r.format == BPE_FORMAT {
        write_new(
            &dest.join("tokenizer.json"),
            &bounded(&source.join("tokenizer.json"), MAX_TOKENIZER_RECORD)?,
        )?;
    }
    if source.join("base.nckpt").exists() {
        write_new(
            &dest.join("base.nckpt"),
            &bounded(&source.join("base.nckpt"), MAX_CHECKPOINT_MANIFEST)?,
        )?;
        copy_checkpoint_tree(
            &source.join(".base.nckpt.blobs"),
            &dest.join(".base.nckpt.blobs"),
            1,
            &mut CheckpointCopyBudget::new(config),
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
#[cfg(test)]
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

#[cfg(test)]
fn execution_options() -> ExecutionOptions {
    ExecutionOptions {
        limits: limits(),
        ..ExecutionOptions::default()
    }
}

fn configured_session(config: &Config, requested: &str) -> Result<ExecutionSession> {
    let request = DeviceRequest::parse(requested).map_err(|d| d.message.clone())?;
    let session = match config.resources.memory_budget_mib {
        Some(mib) => ExecutionSession::new_with_memory_limit(request, mib * 1024 * 1024),
        None => ExecutionSession::new(request),
    };
    session.map_err(|d| d.message.clone())
}

fn require_precision(config: &Config, session: &ExecutionSession) -> Result<()> {
    if resources::checkpoint_payload_bytes(config) > 8 * 1024 * 1024 * 1024
        && session.portable_stats().is_none()
    {
        return Err("Training state exceeds the 8 GiB Candle checkpoint limit; this model requires portable-cpu or wgpu-resident and an explicit memory budget".into());
    }
    if architecture::requires_streaming_attention(config)
        && !matches!(
            session.info().selected.as_str(),
            "portable-cpu" | "wgpu-resident"
        )
    {
        return Err("This context needs streaming attention; use portable-cpu or wgpu-resident, or reduce context/heads".into());
    }
    if config.precision == architecture::Precision::Bf16Rounded {
        session
            .require_bf16_matmul()
            .map_err(|diagnostic| format!("{}: {}", diagnostic.code, diagnostic.message))?;
    }
    Ok(())
}

fn validation_source(p: &Project) -> String {
    let identity = serde_json::to_string(&p.identity).unwrap();
    let mut source = format!(
        "\nfn lm_accept_restore(state: ResidentLmState) -> ResidentLmState:\n    assert(state[0] == {identity})\n    assert(state[2][2] == state[3])\n    assert_finite(state[1])\n    return state\n\nfn lm_accept_weights(p: Params) -> Params:\n    assert_finite(p)\n    return p\n\nfn lm_validate_generation(state: ResidentLmState, step: i64, epoch: i64, seed: i64, cursor: i64) -> unit:\n    assert(state[3] == step)\n    assert(state[4] == epoch)\n    assert(state[5] == seed)\n    assert(state[6] == cursor)\n    assert_finite(state[1])\n"
    );
    if p.config.adapter.is_some() {
        source.push_str(&format!("\nfn lm_initial_from_base(base: BaseParams) -> ResidentLmState:\n    assert_finite(base)\n    let initial = ((\"base\", base), (\"adapter\", initialize_adapter({})))\n    return {}\n",p.config.seed,template(p)));
    }
    source
}

fn resident_source(p: &Project) -> Result<String> {
    if p.config.adapter.is_some() {
        return adapters::resident_source(p);
    }
    let (t, a, v) = (p.config.context, p.config.accumulate, p.config.vocab_size);
    let mut source = format!(
        "{}\ntype ResidentLmState = (str, Params, (Params, Params, i64), i64, i64, i64, i64)\n\nfn lm_initial() -> ResidentLmState:\n    let initial = initialize({})\n    return {}\n\nfn lm_restore(path: str) -> ResidentLmState:\n    let initial = initialize({})\n    let state = load_checkpoint(path, {})\n    assert(state[0] == {})\n    assert(state[2][2] == state[3])\n    return state\n\nfn lm_weights(path: str) -> Params:\n    return load_checkpoint(path, initialize({}))\n\nfn lm_store(state: ResidentLmState, path: str, weights: str) -> unit:\n    save_checkpoint(path, state)\n    save_checkpoint(weights, state[1])\n\nfn lm_forward(p: Params, ids: Tensor[i64, 1, {t}]) -> Tensor[f32, 1, {t}, {v}]:\n    return forward(p, ids)\n\nfn lm_accumulate(accumulation: (Params, i64), p: Params, ids: Tensor[i64, 1, {t}], labels: Tensor[i64, 1, {t}], next: i64) -> (Params, i64):\n    let (value, gradient) = value_and_grad(loss, p, ids, labels)\n    let result = grad_accum_add(accumulation, gradient, count_valid(labels, -1))\n    emit_metric(\"microbatch_loss_before_update\", item(value), next)\n    return result\n\nfn lm_update(state: ResidentLmState, ids: Tensor[i64, {a}, {t}], labels: Tensor[i64, {a}, {t}], lr: f32, next: i64, epoch: i64, cursor: i64) -> ResidentLmState:\n    assert(next == state[3] + 1)\n    let p = state[1]\n    var accumulation = grad_accum_init(p)\n",
        p.source,
        p.config.seed,
        template(p),
        p.config.seed,
        template(p),
        serde_json::to_string(&p.identity).unwrap(),
        p.config.seed
    );
    for i in 0..a {
        source.push_str(&format!("    accumulation = lm_accumulate(accumulation, p, narrow(ids, 0, {i}, 1), narrow(labels, 0, {i}, 1), next)\n"));
    }
    source.push_str("    let gradients = clip_grad_norm(grad_accum_mean(accumulation), 1.0)\n    let (updated, optimizer) = adamw(p, gradients, state[2], lr, 0.9, 0.999, 0.00000001, 0.01)\n    assert(optimizer[2] == next)\n    assert_finite(updated)\n    return (state[0], updated, optimizer, next, epoch, state[5], cursor)\n");
    if p.source == model_source(&p.config) {
        source.push_str(&inference::generated_source(&p.config));
    }
    source.push_str(&format!("\nfn lm_export_weights(p: Params, path: str) -> unit:\n    save_checkpoint(path, p)\n\nfn lm_from_weights(p: Params) -> ResidentLmState:\n    return ({}, p, adamw_init(p), 0, 0, {}, 0)\n",serde_json::to_string(&p.identity).unwrap(),p.config.seed));
    source.push_str(&validation_source(p));
    Ok(source)
}

fn prepare_resident(
    p: &Project,
    session: &ExecutionSession,
    scratch: &Scratch,
) -> Result<PreparedProgram> {
    let loaded = scratch.load(&resident_source(p)?)?;
    let program = session
        .prepare(&loaded.source, &loaded.program)
        .map_err(|d| d.render())?;
    Ok(PreparedProgram {
        program,
        options: p.config.execution_options(),
    })
}

fn call_resident(
    session: &ExecutionSession,
    prepared: &PreparedProgram,
    name: &str,
    args: &[ResidentInput<'_>],
) -> Result<ResidentValue> {
    if session.portable_stats().is_some()
        && let [ResidentInput::Str(path)] = args
    {
        let accept = match name {
            "lm_restore" => Some("lm_accept_restore"),
            "lm_weights" => Some("lm_accept_weights"),
            "lm_initial" => Some("lm_initial_from_base"),
            _ => None,
        };
        if let Some(function) = accept {
            return session
                .load_checkpoint_prepared(&prepared.program, function, path, prepared.options)
                .map_err(|d| d.render());
        }
    }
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
            &prepared.program,
            name,
            args,
            prepared.options,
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
    let requested = o.device.clone().unwrap_or_else(|| {
        previous
            .as_ref()
            .map(|r| device_string(&r.device))
            .unwrap_or_else(|| "cpu".into())
    });
    let session = configured_session(&p.config, &requested)?;
    require_precision(&p.config, &session)?;
    resources::validate_training_backend(&p.config, session.portable_stats().is_some())?;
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
        checkpoint_every: o
            .checkpoint_every
            .unwrap_or_else(|| previous.as_ref().map_or(1, |r| r.checkpoint_every)),
        keep_last: o
            .keep_last
            .or_else(|| previous.as_ref().and_then(|r| r.keep_last)),
        parent: previous
            .as_ref()
            .zip(prior.as_ref())
            .map(|(r, g)| RunParent {
                operation: command.into(),
                identity: r.identity.clone(),
                step: g.step,
                checkpoint_sha256: g.checkpoint_sha256.clone(),
                device: r.device.clone(),
                device_changed: device_string(&r.device) != device_string(session.info()),
            }),
    };
    validate_checkpoint_policy(run.checkpoint_every, run.keep_last)?;
    snapshot(&o.paths[0], &o.paths[1], &run, &p.config)?;
    p.corpus.copy_cache_to(&o.paths[1].join("documents.jsonl"));
    let snapshot_project = project(&o.paths[1])?;
    if snapshot_project.identity != p.identity {
        return Err("Project changed while creating the run snapshot".into());
    }
    // Read windows from the pinned snapshot, not the editable source directory.
    let p = snapshot_project;
    let mut state;
    let mut generation = if let Some(g) = prior {
        copy_tree(
            &gen_dir(&o.paths[0], g.step),
            &gen_dir(&o.paths[1], g.step),
            &p.config,
        )?;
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
        state = if p.config.adapter.is_some() {
            call_resident(
                &session,
                &prepared,
                "lm_initial",
                &[ResidentInput::Str(&native_path(
                    &p.directory.join("base.nckpt"),
                )?)],
            )?
        } else {
            call_resident(&session, &prepared, "lm_initial", &[])?
        };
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
    let mut retained = vec![generation.step];
    let mut pruned = Vec::new();
    let mut checkpoints_written = u64::from(previous.is_none());
    let mut data = windows(&p, "train")?;
    let mut order = sampling::WindowOrder::new(
        data.len(),
        generation.seed,
        generation.epoch,
        p.config.shuffle,
    )?;
    debug_assert_eq!(order.len(), data.len());
    let mut last_checkpoint_step = generation.step;
    while generation.step < target {
        let next = generation.step + 1;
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
            let window = data.get(order.get(cursor)?)?;
            ids.values.extend(window.ids);
            labels.values.extend(window.labels);
            tokens += window.valid;
            cursor += 1;
            if cursor == data.len() {
                cursor = 0;
                epoch += 1;
                order = sampling::WindowOrder::new(
                    data.len(),
                    generation.seed,
                    epoch,
                    p.config.shuffle,
                )?;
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
        injected_fault("after_update", next)?;
        if next.is_multiple_of(run.checkpoint_every) || next == target {
            let dest = gen_dir(&o.paths[1], next);
            fs::create_dir(&dest).map_err(|e| e.to_string())?;
            store_resident(&session, &prepared, &updated, &dest)?;
            injected_fault("before_publish", next)?;
            publish_generation(&p, &dest, &mut generation)?;
            checkpoints_written += 1;
            last_checkpoint_step = next;
            injected_fault("after_publish", next)?;
            retained.push(next);
            if let Some(keep) = run.keep_last {
                while retained.len() > keep {
                    let step = retained[0];
                    retention::remove_owned_generation(
                        &o.paths[1],
                        &p.identity,
                        step,
                        resources::checkpoint_file_cap(&p.config),
                    )?;
                    pruned.push(step);
                    retained.remove(0);
                }
            }
        }
        state = updated;
        writeln!(io::stderr().lock(), "{}", json!({"message_type":"lm_update","step":next,"learning_rate":lr,"valid_tokens":tokens,"epoch":epoch,"cursor":cursor,"checkpoint_saved":last_checkpoint_step==next,"last_checkpoint_step":last_checkpoint_step})).map_err(|e| e.to_string())?;
    }
    session_report(
        json!({"status":"complete","run":o.paths[1],"step":generation.step,"target_updates":target,"resumed_from_step":start,
        "updates_executed":target-start,"recovery_skipped_generations":skipped,"device":session.info(),"identity":p.identity,
        "checkpoint":gen_dir(&o.paths[1],generation.step).join("checkpoint.nckpt"),"resident_training":true,"data_cache":p.corpus.cache_report(),
        "checkpoint_loads_in_update_loop":0,"training_program_preparations":1,
        "checkpoint_every":run.checkpoint_every,"keep_last":run.keep_last,"checkpoints_written":checkpoints_written,
        "retained_generations":retained,"pruned_generations":pruned,"parent":run.parent}),
        &session,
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
            let weights = if p.config.adapter.is_some() {
                call_resident(
                    session,
                    &program,
                    "lm_inference_weights",
                    &[ResidentInput::Value(&weights)],
                )?
            } else {
                weights
            };
            Ok(Self::Generated(inference::Predictor::new(
                session,
                program.program,
                weights,
                &p.config,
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
                    .export_f32(&value, program.options)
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
    requested_device: Option<&str>,
    dense_evaluation: bool,
) -> Result<(Project, Run, ExecutionSession, Scratch, Generation)> {
    let p = project(path)?;
    if dense_evaluation {
        resources::validate_dense_evaluation(&p.config)?;
    }
    let r = read_run(path, &p)?;
    let requested = requested_device
        .map(str::to_owned)
        .unwrap_or_else(|| device_string(&r.device));
    let session = configured_session(&p.config, &requested)?;
    require_precision(&p.config, &session)?;
    let scratch = Scratch::new()?;
    let (g, _) = latest(&p, path, &session, &scratch, false, true)?;
    Ok((p, r, session, scratch, g))
}
fn evaluate(o: &Options) -> Result<Value> {
    let (p, r, session, scratch, g) = evaluation_context(&o.paths[0], o.device.as_deref(), true)?;
    let mut engine = InferenceEngine::load(&p, &o.paths[0], &g, &session, &scratch)?;
    let attention_width = if matches!(
        session.info().selected.as_str(),
        "portable-cpu" | "wgpu-resident"
    ) {
        0
    } else {
        p.config.heads * p.config.context
    };
    let largest_tensor = p.config.context
        * p.config
            .vocab_size
            .max(p.config.width)
            .max(architecture::feedforward_width(&p.config))
            .max(attention_width);
    let batch_size = if engine.optimized() {
        o.batch_size
            .min(p.config.resources.max_tensor_elements / largest_tensor)
    } else {
        1
    };
    if batch_size == 0 {
        return Err("Dense evaluation tensors exceed the resource profile; reduce context or increase --max-tensor-elements in a new project".into());
    }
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
    session_report(
        json!({"status":"evaluated","split":o.split,"step":g.step,"identity":p.identity,"tokens":tokens,"windows":data.len(),"negative_log_likelihood_sum":total,"mean_token_nll":mean,"perplexity":if ppl.is_finite() { Some(ppl) } else { None },"perplexity_overflow":!ppl.is_finite(),"uniform_token_baseline_nll":(vocab as f64).ln(),"uniform_token_baseline_perplexity":vocab,"uniform_byte_baseline_nll":if p.config.format==FORMAT { Some(256.0f64.ln()) } else { None },"uniform_byte_baseline_perplexity":if p.config.format==FORMAT { Some(256) } else { None },"vocab_size":vocab,"tokenizer":if p.config.format==FORMAT { "byte" } else { "byte_bpe" },"padding_excluded":true,"document_boundaries_preserved":true,"batch_size":batch_size,"weights_only_load":g.weights_sha256.is_some(),"inference":engine.stats(),"device":session.info(),"training_device":r.device,"data_cache":p.corpus.cache_report()}),
        &session,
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
    let (p, r, session, scratch, g) = evaluation_context(&o.paths[0], o.device.as_deref(), false)?;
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
    session_report(
        json!({"status":"generated","step":g.step,"identity":p.identity,"seed":o.seed,"temperature":o.temperature,"generated_tokens":generated_tokens,"generated_token_count":generated_tokens.len(),"generated_bytes":generated,"generated_byte_count":generated.len(),"text":String::from_utf8_lossy(&bytes),"utf8_valid":valid,"decoding":"whole-stream UTF-8, invalid/incomplete sequences replaced with U+FFFD; exact bytes retained","vocab_size":p.config.vocab_size,"tokenizer":if p.config.format==FORMAT { "byte" } else { "byte_bpe" },"cache_enabled":o.cache && engine.optimized(),"weights_only_load":g.weights_sha256.is_some(),"inference":engine.stats(),"device":session.info(),"training_device":r.device,"data_cache":p.corpus.cache_report()}),
        &session,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scratch_removes_owned_cache_but_preserves_unknown_entries() {
        let scratch = Scratch::new().unwrap();
        let directory = scratch.directory.clone();
        fs::write(directory.join("worker.nr"), "owned worker").unwrap();
        fs::write(
            directory.join(".worker.nr.neura-token-cache"),
            "owned cache",
        )
        .unwrap();
        fs::write(directory.join("unrelated.txt"), "preserve").unwrap();
        drop(scratch);
        assert!(!directory.join("worker.nr").exists());
        assert!(!directory.join(".worker.nr.neura-token-cache").exists());
        assert_eq!(
            fs::read(directory.join("unrelated.txt")).unwrap(),
            b"preserve"
        );
        fs::remove_file(directory.join("unrelated.txt")).unwrap();
        fs::remove_dir(directory).unwrap();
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
