//! F32 low-rank adaptation of query/value projections. Frozen tensors are
//! checkpointed and verified, but are never arguments to AdamW or its moments.
#[cfg(test)]
use super::MAX_SOURCE;
use super::PreparedProgram;
use super::{Config, MAX_CHECKPOINT_MANIFEST, Project, Result, Scratch, bounded, hash};
use super::{
    Generation, Options, Run, RunParent, call_resident, evaluation_context, gen_dir, native_path,
    prepare_resident, project, publish_generation, store_resident, write_json, write_new,
};
use neura_runtime::{ExecutionSession, ResidentInput, ResidentValue};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use serde_json::json;
use std::fs;
use std::path::Path;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct AdapterConfig {
    pub format: String,
    pub rank: usize,
    pub alpha: f32,
    pub base_identity: String,
    pub base_weights_sha256: String,
    pub base_params_sha256: String,
}

pub(super) fn base_config(c: &Config) -> Config {
    let mut base = c.clone();
    base.adapter = None;
    base
}

pub(super) fn validate(c: &Config) -> Result<()> {
    let Some(a) = &c.adapter else { return Ok(()) };
    if a.format != "neura.lm.lora.qv.v1"
        || !(1..=c.width).contains(&a.rank)
        || !a.alpha.is_finite()
        || a.alpha <= 0.0
        || a.alpha > 1024.0
        || a.alpha / a.rank as f32 <= 0.0
        || [
            &a.base_identity,
            &a.base_weights_sha256,
            &a.base_params_sha256,
        ]
        .iter()
        .any(|s| s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        return Err("Invalid LoRA configuration: rank 1..width, finite alpha in (0,1024], valid frozen-base SHA-256 identities required".into());
    }
    if c.precision != super::architecture::Precision::F32 {
        return Err("LoRA currently requires f32 precision; rounded-BF16 and quantized adapters are not supported".into());
    }
    Ok(())
}

pub(super) fn trainable_parameters(c: &Config) -> u64 {
    c.adapter.as_ref().map_or_else(
        || c.parameters(),
        |a| {
            let kv_width = if c.architecture == super::architecture::Architecture::Modern {
                super::architecture::kv_heads(c) * (c.width / c.heads)
            } else {
                c.width
            };
            c.blocks as u64 * a.rank as u64 * (3 * c.width + kv_width) as u64
        },
    )
}

pub(super) fn model_source(c: &Config) -> String {
    if c.architecture == super::architecture::Architecture::Modern {
        return modern_model_source(c);
    }
    let a = c
        .adapter
        .as_ref()
        .expect("adapter generator requires adapter config");
    let (w, r, t, v) = (c.width, a.rank, c.context, c.vocab_size);
    let loss_expression = if c.loss_chunk_size == 0 {
        "cross_entropy(forward(p, ids), labels, -1)"
    } else {
        "base_loss(merge_adapter(p), ids, labels)"
    };
    let mut s = super::model_source(&base_config(c))
        .replace("Params", "BaseParams")
        .replace("initialize(", "base_initialize(")
        .replace("forward(", "base_forward(")
        .replace("loss(", "base_loss(");
    s.push_str(&format!("\n# LoRA Q/V: base is frozen, only A/B enter autodiff and AdamW.\ntype LowRank = ((\"a\", Tensor[f32, {w}, {r}]), (\"b\", Tensor[f32, {r}, {w}]))\ntype AdapterParams = ("));
    for b in 0..c.blocks {
        s.push_str(&format!(
            "(\"block{b}\", ((\"query\", LowRank), (\"value\", LowRank))),"
        ));
    }
    s.push_str(")\ntype Params = ((\"base\", BaseParams), (\"adapter\", AdapterParams))\n\nfn initialize_adapter(seed: i64) -> AdapterParams:\n    return (");
    for b in 0..c.blocks {
        s.push_str(&format!("(\"block{b}\", ((\"query\", ((\"a\", randn(seed + {}, {w}, {r}) * 0.01), (\"b\", zeros({r}, {w})))), (\"value\", ((\"a\", randn(seed + {}, {w}, {r}) * 0.01), (\"b\", zeros({r}, {w})))))),",2*b,2*b+1));
    }
    s.push_str(")\n\nfn initialize(seed: i64) -> Params:\n    return ((\"base\", base_initialize(seed)), (\"adapter\", initialize_adapter(seed)))\n\nfn merge_adapter(p: Params) -> BaseParams:\n    return ((\"token_embedding\", p.base.token_embedding), ");
    if c.architecture == super::architecture::Architecture::LearnedAbsolute {
        s.push_str("(\"position_embedding\", p.base.position_embedding), ");
    }
    let scale = a.alpha / a.rank as f32;
    for b in 0..c.blocks {
        s.push_str(&format!("(\"block{b}\", ((\"attention\", ((\"query\", p.base.block{b}.attention.query + (p.adapter.block{b}.query.a @ p.adapter.block{b}.query.b) * {scale:?}), (\"key\", p.base.block{b}.attention.key), (\"value\", p.base.block{b}.attention.value + (p.adapter.block{b}.value.a @ p.adapter.block{b}.value.b) * {scale:?}), (\"output\", p.base.block{b}.attention.output))), (\"feedforward\", p.base.block{b}.feedforward))),"));
    }
    s.push_str(&format!("(\"head\", p.base.head))\n\nfn forward(p: Params, ids: Tensor[i64, 1, {t}]) -> Tensor[f32, 1, {t}, {v}]:\n    return base_forward(merge_adapter(p), ids)\n\nfn loss(p: Params, ids: Tensor[i64, 1, {t}], labels: Tensor[i64, 1, {t}]) -> Tensor[f32]:\n    return {loss_expression}\n\nfn adapter_loss(a: AdapterParams, base: BaseParams, ids: Tensor[i64, 1, {t}], labels: Tensor[i64, 1, {t}]) -> Tensor[f32]:\n    return loss(((\"base\", base), (\"adapter\", a)), ids, labels)\n"));
    s
}

pub(super) fn template(p: &Project) -> String {
    format!(
        "({}, initial, adamw_init(initial.adapter), 0, 0, {}, 0)",
        serde_json::to_string(&p.identity).unwrap(),
        p.config.seed
    )
}

pub(super) fn check_model(p: &Project, scratch: &Scratch) -> Result<()> {
    scratch.load(&format!("{}\nfn main() -> unit:\n    let p = initialize({})\n    let ids = tensor_i64([{:?}])\n    let output = forward(p, ids)\n    let value = value_and_grad(adapter_loss, p.adapter, p.base, ids, ids)\n",p.source,p.config.seed,vec![0;p.config.context]))?;
    Ok(())
}

pub(super) fn resident_source(p: &Project) -> Result<String> {
    let (t, a, v, seed) = (
        p.config.context,
        p.config.accumulate,
        p.config.vocab_size,
        p.config.seed,
    );

    let identity = serde_json::to_string(&p.identity).unwrap();
    let mut s = format!(
        "{}\ntype ResidentLmState = (str, Params, (AdapterParams, AdapterParams, i64), i64, i64, i64, i64)\n\nfn lm_initial(base_path: str) -> ResidentLmState:\n    let base = load_checkpoint(base_path, base_initialize({seed}))\n    let initial = ((\"base\", base), (\"adapter\", initialize_adapter({seed})))\n    return {}\n\nfn lm_restore(path: str) -> ResidentLmState:\n    let initial = initialize({seed})\n    let state = load_checkpoint(path, {})\n    assert(state[0] == {identity})\n    assert(state[2][2] == state[3])\n    return state\n\nfn lm_weights(path: str) -> Params:\n    return load_checkpoint(path, initialize({seed}))\n\nfn lm_inference_weights(p: Params) -> BaseParams:\n    return merge_adapter(p)\n\nfn lm_store(state: ResidentLmState, path: str, weights: str) -> unit:\n    save_checkpoint(path, state)\n    save_checkpoint(weights, state[1])\n\nfn lm_forward(p: Params, ids: Tensor[i64, 1, {t}]) -> Tensor[f32, 1, {t}, {v}]:\n    return forward(p, ids)\n\nfn lm_accumulate(accumulation: (AdapterParams, i64), p: AdapterParams, base: BaseParams, ids: Tensor[i64, 1, {t}], labels: Tensor[i64, 1, {t}], next: i64) -> (AdapterParams, i64):\n    let (value, gradient) = value_and_grad(adapter_loss, p, base, ids, labels)\n    let result = grad_accum_add(accumulation, gradient, count_valid(labels, -1))\n    emit_metric(\"microbatch_loss_before_update\", item(value), next)\n    return result\n\nfn lm_update(state: ResidentLmState, ids: Tensor[i64, {a}, {t}], labels: Tensor[i64, {a}, {t}], lr: f32, next: i64, epoch: i64, cursor: i64) -> ResidentLmState:\n    assert(next == state[3] + 1)\n    let p = state[1].adapter\n    let base = state[1].base\n    var accumulation = grad_accum_init(p)\n",
        p.source,
        template(p),
        template(p)
    );
    for i in 0..a {
        s.push_str(&format!("    accumulation = lm_accumulate(accumulation, p, base, narrow(ids, 0, {i}, 1), narrow(labels, 0, {i}, 1), next)\n"));
    }
    s.push_str("    let gradients = clip_grad_norm(grad_accum_mean(accumulation), 1.0)\n    let (updated, optimizer) = adamw(p, gradients, state[2], lr, 0.9, 0.999, 0.00000001, 0.01)\n    assert(optimizer[2] == next)\n    assert_finite(updated)\n    return (state[0], ((\"base\", base), (\"adapter\", updated)), optimizer, next, epoch, state[5], cursor)\n");
    if p.source == model_source(&p.config) {
        s.push_str(
            &super::inference::generated_source(&base_config(&p.config))
                .replace("Params", "BaseParams"),
        );
    }
    s.push_str(&super::validation_source(p));
    Ok(s)
}

fn manifest_state(bytes: &[u8]) -> Result<Value> {
    let manifest: Value = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    if manifest["format"] != "neura.checkpoint.sharded" || manifest["version"] != 2 {
        return Err("LoRA base must be a version-2 sharded checkpoint".into());
    }
    manifest
        .get("state")
        .cloned()
        .ok_or("Checkpoint has no state".into())
}
pub(super) fn state_digest(state: &Value) -> Result<String> {
    Ok(hash(&serde_json::to_vec(state).map_err(|e| e.to_string())?))
}
pub(super) fn base_manifest_digest(bytes: &[u8]) -> Result<String> {
    state_digest(&manifest_state(bytes)?)
}

fn field<'a>(node: &'a Value, name: &str) -> Result<&'a Value> {
    if node["kind"] != "Tuple" {
        return Err("Adapter parameter tree is not a tuple".into());
    }
    for pair in node["value"]
        .as_array()
        .ok_or("Missing named parameter tree")?
    {
        let Some(values) = pair["value"].as_array() else {
            continue;
        };
        if values.len() == 2 && values[0]["kind"] == "Str" && values[0]["value"] == name {
            return Ok(&values[1]);
        }
    }
    Err(format!("Adapter parameter tree lacks '{name}'"))
}

pub(super) fn validate_project(path: &Path, c: &Config) -> Result<()> {
    let Some(a) = &c.adapter else { return Ok(()) };
    let bytes = bounded(&path.join("base.nckpt"), MAX_CHECKPOINT_MANIFEST)?;
    if hash(&bytes) != a.base_weights_sha256
        || base_manifest_digest(&bytes)? != a.base_params_sha256
    {
        return Err("Pinned frozen-base checkpoint identity changed".into());
    }
    Ok(())
}

pub(super) fn validate_checkpoint(p: &Project, path: &Path, weights_only: bool) -> Result<()> {
    let Some(a) = &p.config.adapter else {
        return Ok(());
    };
    let state = manifest_state(&bounded(path, MAX_CHECKPOINT_MANIFEST)?)?;
    let params = if weights_only {
        &state
    } else {
        state["value"]
            .as_array()
            .and_then(|v| v.get(1))
            .ok_or("Missing adapter checkpoint parameters")?
    };
    if state_digest(field(params, "base")?)? != a.base_params_sha256 {
        return Err(
            "Frozen base changed inside adapter checkpoint; refusing training or inference".into(),
        );
    }
    Ok(())
}

fn loaded_weights(
    p: &Project,
    run: &Path,
    g: &Generation,
    session: &ExecutionSession,
    program: &PreparedProgram,
) -> Result<ResidentValue> {
    if g.weights_sha256.is_some() {
        call_resident(
            session,
            program,
            "lm_weights",
            &[ResidentInput::Str(&native_path(
                &gen_dir(run, g.step).join("weights.nckpt"),
            )?)],
        )
    } else {
        call_resident(
            session,
            program,
            "lm_restore",
            &[ResidentInput::Str(&native_path(
                &gen_dir(run, g.step).join("checkpoint.nckpt"),
            )?)],
        )?
        .get(1)
        .ok_or_else(|| format!("Run {} has no saved parameters", p.identity))
    }
}

fn copy_project(
    base: &Project,
    dest: &Path,
    config: &Config,
    corpus: &Path,
    replace_corpus: bool,
    generated: &str,
) -> Result<()> {
    write_json(&dest.join("config.json"), config)?;
    write_new(&dest.join("model.nr"), generated.as_bytes())?;
    super::copy_corpus(corpus, &dest.join("documents.jsonl"), config.corpus_limits)?;
    if base.config.format == super::BPE_FORMAT {
        let bytes = bounded(
            &base.directory.join("tokenizer.json"),
            super::MAX_TOKENIZER_RECORD,
        )?;
        if replace_corpus {
            let mut record: super::TokenizerRecord =
                serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
            let data = super::data::Corpus::scan_with_limits(
                corpus,
                &base.tokenizer,
                config.corpus_limits,
            )?;
            // Keep original tokenizer-training provenance; this field pins the
            // distinct adaptation corpus without pretending BPE was retrained.
            record.active_corpus_train_sha256 = Some(data.training_fingerprint());
            write_json(&dest.join("tokenizer.json"), &record)?;
        } else {
            write_new(&dest.join("tokenizer.json"), &bytes)?;
        }
    }
    Ok(())
}

pub(super) fn create(o: &Options) -> Result<Value> {
    let (base, _, session, scratch, g) =
        evaluation_context(&o.paths[0], o.device.as_deref(), false)?;
    if base.config.adapter.is_some() || base.source != super::model_source(&base.config) {
        return Err(
            "adapt requires an unmodified generated base model; merge an existing adapter first"
                .into(),
        );
    }
    if base.config.precision != super::architecture::Precision::F32 {
        return Err("LoRA requires an f32 base model".into());
    }
    let corpus = o
        .corpus
        .clone()
        .unwrap_or_else(|| base.directory.join("documents.jsonl"));
    let scanned =
        super::data::Corpus::scan_with_limits(&corpus, &base.tokenizer, base.config.corpus_limits)?;
    super::validate_corpus_windows(&scanned, &base.config)?;
    let mut config = base.config.clone();
    config.adapter = Some(AdapterConfig {
        format: "neura.lm.lora.qv.v1".into(),
        rank: o.rank,
        alpha: o.alpha,
        base_identity: base.identity.clone(),
        base_weights_sha256: "0".repeat(64),
        base_params_sha256: "0".repeat(64),
    });
    let generated = super::preflight_generated_source(&config, &scratch)?;
    super::require_precision(&config, &session)?;
    let program = prepare_resident(&base, &session, &scratch)?;
    let weights = loaded_weights(&base, &o.paths[0], &g, &session, &program)?;
    fs::create_dir(&o.paths[1])
        .map_err(|e| format!("Adapter project destination must not exist: {e}"))?;
    let frozen_path = o.paths[1].join("base.nckpt");
    call_resident(
        &session,
        &program,
        "lm_export_weights",
        &[
            ResidentInput::Value(&weights),
            ResidentInput::Str(&native_path(&frozen_path)?),
        ],
    )?;
    let frozen = bounded(&frozen_path, MAX_CHECKPOINT_MANIFEST)?;
    let a = config.adapter.as_mut().unwrap();
    a.base_weights_sha256 = hash(&frozen);
    a.base_params_sha256 = base_manifest_digest(&frozen)?;
    copy_project(
        &base,
        &o.paths[1],
        &config,
        &corpus,
        o.corpus.is_some(),
        &generated,
    )?;
    scanned.copy_cache_to(&o.paths[1].join("documents.jsonl"));
    let created = project(&o.paths[1])?;
    check_model(&created, &scratch)?;
    super::session_report(
        json!({"status":"adapter_created","project":o.paths[1],"identity":created.identity,"base_identity":base.identity,"base_step":g.step,"rank":o.rank,"alpha":o.alpha,"trainable_parameters":trainable_parameters(&config),"frozen_parameters":base.config.parameters(),"optimizer_includes_base":false,"precision":"f32","data_cache":created.corpus.cache_report()}),
        &session,
    )
}

pub(super) fn merge(o: &Options) -> Result<Value> {
    let (adapter, old_run, session, scratch, g) =
        evaluation_context(&o.paths[0], o.device.as_deref(), false)?;
    if adapter.config.adapter.is_none() || adapter.source != model_source(&adapter.config) {
        return Err("merge requires an unmodified generated LoRA model; edited adapter code cannot be replaced safely".into());
    }
    let config = base_config(&adapter.config);
    let generated = super::preflight_generated_source(&config, &scratch)?;
    super::require_precision(&config, &session)?;
    let program = prepare_resident(&adapter, &session, &scratch)?;
    let weights = loaded_weights(&adapter, &o.paths[0], &g, &session, &program)?;
    let merged = call_resident(
        &session,
        &program,
        "lm_inference_weights",
        &[ResidentInput::Value(&weights)],
    )?;
    fs::create_dir(&o.paths[1])
        .map_err(|e| format!("Merged run destination must not exist: {e}"))?;
    copy_project(
        &adapter,
        &o.paths[1],
        &config,
        &adapter.directory.join("documents.jsonl"),
        false,
        &generated,
    )?;
    adapter
        .corpus
        .copy_cache_to(&o.paths[1].join("documents.jsonl"));
    let output = project(&o.paths[1])?;
    let run = Run {
        format: config.format.clone(),
        identity: output.identity.clone(),
        device: session.info().clone(),
        target_updates: 0,
        checkpoint_every: 1,
        keep_last: None,
        parent: Some(RunParent {
            operation: "merge".into(),
            identity: adapter.identity.clone(),
            step: g.step,
            checkpoint_sha256: g.checkpoint_sha256.clone(),
            device: old_run.device.clone(),
            device_changed: super::device_string(&old_run.device)
                != super::device_string(session.info()),
        }),
    };
    write_json(&o.paths[1].join("run.json"), &run)?;
    fs::create_dir(o.paths[1].join("generations")).map_err(|e| e.to_string())?;
    let destination = gen_dir(&o.paths[1], 0);
    fs::create_dir(&destination).map_err(|e| e.to_string())?;
    let output_program = prepare_resident(&output, &session, &scratch)?;
    let state = call_resident(
        &session,
        &output_program,
        "lm_from_weights",
        &[ResidentInput::Value(&merged)],
    )?;
    store_resident(&session, &output_program, &state, &destination)?;
    let mut generation = Generation {
        format: config.format.clone(),
        identity: output.identity.clone(),
        step: 0,
        epoch: 0,
        cursor: 0,
        seed: config.seed,
        checkpoint_sha256: String::new(),
        weights_sha256: None,
    };
    publish_generation(&output, &destination, &mut generation)?;
    super::session_report(
        json!({"status":"adapter_merged","run":o.paths[1],"identity":output.identity,"adapter_identity":adapter.identity,"adapter_step":g.step,"step":0,"optimizer_reset":true,"standalone":true,"parameters":config.parameters(),"device":session.info()}),
        &session,
    )
}

fn modern_model_source(c: &Config) -> String {
    let a = c.adapter.as_ref().expect("adapter configuration");
    let (w, r, t, v) = (c.width, a.rank, c.context, c.vocab_size);
    let loss_expression = if c.loss_chunk_size == 0 {
        "cross_entropy(forward(p, ids), labels, -1)"
    } else {
        "base_loss(merge_adapter(p), ids, labels)"
    };
    let k = super::architecture::kv_heads(c) * (w / c.heads);
    let mut s = super::model_source(&base_config(c))
        .replace("Params", "BaseParams")
        .replace("initialize(", "base_initialize(")
        .replace("forward(", "base_forward(")
        .replace("loss(", "base_loss(");
    s.push_str(&format!("\n# Frozen modern decoder with independent Q/V low-rank shapes.\ntype QueryLowRank = ((\"a\", Tensor[f32, {w}, {r}]), (\"b\", Tensor[f32, {r}, {w}]))\ntype ValueLowRank = ((\"a\", Tensor[f32, {w}, {r}]), (\"b\", Tensor[f32, {r}, {k}]))\ntype AdapterParams = ("));
    for b in 0..c.blocks {
        s.push_str(&format!(
            "(\"block{b}\", ((\"query\", QueryLowRank), (\"value\", ValueLowRank))),"
        ));
    }
    s.push_str(")\ntype Params = ((\"base\", BaseParams), (\"adapter\", AdapterParams))\n\nfn initialize_adapter(seed: i64) -> AdapterParams:\n    return (");
    for b in 0..c.blocks {
        s.push_str(&format!("(\"block{b}\", ((\"query\", ((\"a\", randn(seed + {}, {w}, {r}) * 0.01), (\"b\", zeros({r}, {w})))), (\"value\", ((\"a\", randn(seed + {}, {w}, {r}) * 0.01), (\"b\", zeros({r}, {k})))))),",2*b,2*b+1));
    }
    s.push_str(")\n\nfn initialize(seed: i64) -> Params:\n    return ((\"base\", base_initialize(seed)), (\"adapter\", initialize_adapter(seed)))\n\nfn merge_adapter(p: Params) -> BaseParams:\n    return ((\"token_embedding\", p.base.token_embedding), ");
    let scale = a.alpha / a.rank as f32;
    for b in 0..c.blocks {
        s.push_str(&format!("(\"block{b}\", ((\"attention_norm\", p.base.block{b}.attention_norm), (\"attention\", ((\"query\", p.base.block{b}.attention.query + (p.adapter.block{b}.query.a @ p.adapter.block{b}.query.b) * {scale:?}), (\"key\", p.base.block{b}.attention.key), (\"value\", p.base.block{b}.attention.value + (p.adapter.block{b}.value.a @ p.adapter.block{b}.value.b) * {scale:?}), (\"output\", p.base.block{b}.attention.output))), (\"feedforward_norm\", p.base.block{b}.feedforward_norm), (\"feedforward\", p.base.block{b}.feedforward))),"));
    }
    s.push_str("(\"final_norm\", p.base.final_norm)");
    if !c.tie_embeddings {
        s.push_str(", (\"head\", p.base.head)");
    }
    s.push_str(&format!(")\n\nfn forward(p: Params, ids: Tensor[i64, 1, {t}]) -> Tensor[f32, 1, {t}, {v}]:\n    return base_forward(merge_adapter(p), ids)\n\nfn loss(p: Params, ids: Tensor[i64, 1, {t}], labels: Tensor[i64, 1, {t}]) -> Tensor[f32]:\n    return {loss_expression}\n\nfn adapter_loss(a: AdapterParams, base: BaseParams, ids: Tensor[i64, 1, {t}], labels: Tensor[i64, 1, {t}]) -> Tensor[f32]:\n    return loss(((\"base\", base), (\"adapter\", a)), ids, labels)\n"));
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use neura_runtime::{DeviceRequest, IntTensorData, TensorData};

    #[test]
    fn adapter_gradient_crosses_a_frozen_later_block_and_matches_finite_difference() {
        let c = Config {
            width: 4,
            heads: 1,
            blocks: 2,
            context: 4,
            adapter: Some(AdapterConfig {
                format: "neura.lm.lora.qv.v1".into(),
                rank: 2,
                alpha: 4.0,
                base_identity: "0".repeat(64),
                base_weights_sha256: "0".repeat(64),
                base_params_sha256: "0".repeat(64),
            }),
            ..Config::default()
        };
        let source = format!(
            "{}\nfn fixture() -> Params:\n    return initialize(73)\n\nfn probe(b: Tensor[f32, 2, 4], p: Params, ids: Tensor[i64, 1, 4]) -> Tensor[f32]:\n    let a = ((\"block0\", ((\"query\", p.adapter.block0.query), (\"value\", ((\"a\", p.adapter.block0.value.a), (\"b\", b))))), (\"block1\", p.adapter.block1))\n    let logits = forward(((\"base\", p.base), (\"adapter\", a)), ids)\n    return sum(narrow(logits, 2, 0, 1))\n\nfn analytic(p: Params, ids: Tensor[i64, 1, 4]) -> Tensor[f32, 2, 4]:\n    let (value, gradient) = value_and_grad(probe, p.adapter.block0.value.b, p, ids)\n    return gradient\n\nfn measured(b: Tensor[f32, 2, 4], p: Params, ids: Tensor[i64, 1, 4]) -> f32:\n    return item(probe(b, p, ids))\n",
            model_source(&c)
        );
        let scratch = Scratch::new().unwrap();
        let loaded = scratch.load(&source).unwrap();
        let session = ExecutionSession::new(DeviceRequest::Cpu).unwrap();
        let program = PreparedProgram {
            program: session.prepare(&loaded.source, &loaded.program).unwrap(),
            options: c.execution_options(),
        };
        let params = call_resident(&session, &program, "fixture", &[]).unwrap();
        let ids = IntTensorData {
            shape: vec![1, 4],
            values: vec![65, 66, 67, 68],
        };
        let gradient = call_resident(
            &session,
            &program,
            "analytic",
            &[
                ResidentInput::Value(&params),
                ResidentInput::I64Tensor(&ids),
            ],
        )
        .unwrap();
        let gradient = session
            .export_f32(&gradient, super::super::execution_options())
            .unwrap()
            .values;
        let index = (0..gradient.len())
            .max_by(|&a, &b| gradient[a].abs().total_cmp(&gradient[b].abs()))
            .unwrap();
        assert!(
            gradient[index].abs() > 1e-5,
            "Expected a nonzero data gradient through the frozen second block"
        );
        let epsilon = 0.005;
        let mut changed = TensorData {
            shape: vec![2, 4],
            values: vec![0.0; 8],
        };
        changed.values[index] = epsilon;
        let plus = call_resident(
            &session,
            &program,
            "measured",
            &[
                ResidentInput::F32Tensor(&changed),
                ResidentInput::Value(&params),
                ResidentInput::I64Tensor(&ids),
            ],
        )
        .unwrap()
        .as_f32()
        .unwrap();
        changed.values[index] = -epsilon;
        let minus = call_resident(
            &session,
            &program,
            "measured",
            &[
                ResidentInput::F32Tensor(&changed),
                ResidentInput::Value(&params),
                ResidentInput::I64Tensor(&ids),
            ],
        )
        .unwrap()
        .as_f32()
        .unwrap();
        let numerical = (plus - minus) / (2.0 * epsilon);
        assert!(
            (gradient[index] - numerical).abs() < 1e-4 + 0.02 * numerical.abs(),
            "analytic={} finite_difference={numerical}",
            gradient[index]
        );
    }
    #[test]
    fn modern_gqa_adapter_uses_compact_value_projection_and_preserves_tied_head() {
        let c = Config {
            architecture: super::super::architecture::Architecture::Modern,
            width: 8,
            heads: 4,
            kv_heads: Some(1),
            blocks: 2,
            context: 3,
            ffn_width: Some(16),
            tie_embeddings: true,
            adapter: Some(AdapterConfig {
                format: "neura.lm.lora.qv.v1".into(),
                rank: 2,
                alpha: 4.0,
                base_identity: "0".repeat(64),
                base_weights_sha256: "0".repeat(64),
                base_params_sha256: "0".repeat(64),
            }),
            ..Config::default()
        };
        c.validate().unwrap();
        assert_eq!(trainable_parameters(&c), 2 * 2 * (3 * 8 + 2));
        let code = format!(
            "{}\nfn probe() -> Tensor[f32, 3]:\n    let p = initialize(42)\n    let ids = tensor_i64([[65,66,67]])\n    let labels = tensor_i64([[66,67,68]])\n    let (value, gradient) = value_and_grad(adapter_loss,p.adapter,p.base,ids,labels)\n    let delta = forward(p,ids) - base_forward(p.base,ids)\n    let (updated, state) = adamw(p.adapter,gradient,adamw_init(p.adapter),0.001,0.9,0.999,0.00000001,0.01)\n    assert_finite(updated)\n    return concat(concat(reshape(sum(delta * delta),1),reshape(sum(gradient.block0.value.b * gradient.block0.value.b),1),0),reshape(value,1),0)\n",
            model_source(&c)
        );
        let scratch = Scratch::new().unwrap();
        let loaded = scratch.load(&code).unwrap();
        let session = ExecutionSession::new(DeviceRequest::Cpu).unwrap();
        let program = PreparedProgram {
            program: session.prepare(&loaded.source, &loaded.program).unwrap(),
            options: c.execution_options(),
        };
        let value = call_resident(&session, &program, "probe", &[]).unwrap();
        let value = session.export_f32(&value, c.execution_options()).unwrap();
        assert_eq!(
            value.values[0], 0.0,
            "zero-B adapters preserve the frozen model exactly"
        );
        assert!(
            value.values[1] > 0.0,
            "the compact value projection must receive gradients"
        );
        assert!(value.values[2].is_finite());
    }
    #[test]
    fn adapter_wrapper_source_limit_is_checked_before_exporting_the_base() {
        let mut config = Config {
            architecture: super::super::architecture::Architecture::Modern,
            width: 256,
            heads: 128,
            kv_heads: Some(1),
            blocks: 1,
            context: 2,
            tie_embeddings: true,
            resources: super::super::resources::ResourceProfile::scalable(),
            adapter: Some(AdapterConfig {
                format: "neura.lm.lora.qv.v1".into(),
                rank: 1,
                alpha: 1.0,
                base_identity: "0".repeat(64),
                base_weights_sha256: "0".repeat(64),
                base_params_sha256: "0".repeat(64),
            }),
            ..Config::default()
        };
        // Find an otherwise valid base near the fixed source-size boundary.
        // This only generates text; it never allocates model weights.
        let found = (1..=128).find(|&blocks| {
            config.blocks = blocks;
            super::super::model_source(&base_config(&config)).len() <= MAX_SOURCE
                && model_source(&config).len() > MAX_SOURCE
        });
        assert!(
            found.is_some(),
            "fixture must cross the source cap only after adding LoRA"
        );
        config.validate().unwrap();
        let scratch = Scratch::new().unwrap();
        let error = super::super::preflight_generated_source(&config, &scratch).unwrap_err();
        assert!(error.contains("Generated model source exceeds"), "{error}");
        assert!(
            !scratch.directory.join("worker.nr").exists(),
            "oversized source must fail before parse/export"
        );
    }
}
