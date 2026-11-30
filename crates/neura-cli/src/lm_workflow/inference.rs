//! Resident inference for the exact generated architecture. All tensor math is
//! ordinary checked Neura code, including the optional immutable KV cache.
//! Edited models must use their actual `forward` function in the parent module.
use super::{Config, Result, architecture};
use neura_runtime::{
    ExecutionOptions, ExecutionSession, IntTensorData, PreparedProgram, ResidentInput,
    ResidentValue,
};
use serde::Serialize;

/// Source appended to a generated model's own aliases and definitions. These
/// helpers never read a checkpoint or construct optimizer state.
pub(super) fn generated_source(c: &Config) -> String {
    if c.architecture == architecture::Architecture::Modern {
        return architecture::modern::inference_source(c);
    }
    let (h, d, w, v, t) = (c.heads, c.width / c.heads, c.width, c.vocab_size, c.context);
    let mut source = String::from(
        "\n# Resident inference: immutable per-block key/value tensors.\ntype InferenceCache = (",
    );
    for block in 0..c.blocks {
        source.push_str(&format!("(\"block{block}\", ((\"key\", Tensor[f32, 1, {h}, *, {d}]), (\"value\", Tensor[f32, 1, {h}, *, {d}]))),"));
    }
    source.push_str(")\n\n");
    source.push_str(&format!("fn infer_batch[B,T](p: Params, ids: Tensor[i64, B, T]) -> Tensor[f32, B, T, {v}]:\n    let tokens = dim(ids, 1)\n    assert(dim(ids, 0) > 0)\n    assert(tokens > 0)\n    assert(tokens <= {t})\n"));
    source.push_str(&full_body(c, "dim(ids, 0)", false, false));
    if c.loss_chunk_size == 0 {
        source.push_str(&format!("\nfn infer_last[T](p: Params, ids: Tensor[i64, 1, T]) -> Tensor[f32, 1, 1, {v}]:\n    return narrow(infer_batch(p, ids), 1, dim(ids, 1) - 1, 1)\n\nfn infer_prefill[T](p: Params, ids: Tensor[i64, 1, T]) -> (InferenceCache, Tensor[f32, 1, 1, {v}]):\n    let tokens = dim(ids, 1)\n    assert(tokens > 0)\n    assert(tokens <= {t})\n"));
    } else {
        source.push_str(&format!("\nfn infer_last[T](p: Params, ids: Tensor[i64, 1, T]) -> Tensor[f32, 1, 1, {v}]:\n    let tokens = dim(ids, 1)\n    assert(tokens > 0)\n    assert(tokens <= {t})\n"));
        source.push_str(&full_body(c, "1", false, true));
        source.push_str(&format!("\nfn infer_prefill[T](p: Params, ids: Tensor[i64, 1, T]) -> (InferenceCache, Tensor[f32, 1, 1, {v}]):\n    let tokens = dim(ids, 1)\n    assert(tokens > 0)\n    assert(tokens <= {t})\n"));
    }
    source.push_str(&full_body(c, "1", true, c.loss_chunk_size != 0));
    source.push_str(&format!("\nfn infer_step(p: Params, cache: InferenceCache, ids: Tensor[i64, 1, 1], position: i64) -> (InferenceCache, Tensor[f32, 1, 1, {v}]):\n    assert(position > 0)\n    assert(position < {t})\n    let h0 = embedding(p.token_embedding, ids) + narrow(p.position_embedding, 0, position, 1)\n"));
    // The ordinary causal_attention primitive uses an f64 scale internally.
    // This explicit f32 expression may differ by rounding; parity is numerical,
    // never advertised as bitwise identity or identical sampled text.
    let scale = (1.0 / (d as f64).sqrt()) as f32;
    for block in 0..c.blocks {
        let next = block + 1;
        source.push_str(&format!("    assert(dim(cache.block{block}.key, 2) == position)\n    assert(dim(cache.block{block}.value, 2) == position)\n    let n{block} = layer_norm(h{block})\n    let q{block} = transpose(reshape(n{block} @ p.block{block}.attention.query, 1, 1, {h}, {d}), 1, 2)\n    let next_key{block} = transpose(reshape(n{block} @ p.block{block}.attention.key, 1, 1, {h}, {d}), 1, 2)\n    let next_value{block} = transpose(reshape(n{block} @ p.block{block}.attention.value, 1, 1, {h}, {d}), 1, 2)\n    let k{block} = concat(cache.block{block}.key, next_key{block}, 2)\n    let v{block} = concat(cache.block{block}.value, next_value{block}, 2)\n    let scores{block} = (q{block} @ transpose(k{block}, 2, 3)) * {scale:?}\n    let head{block} = softmax(scores{block}, -1) @ v{block}\n    let attended{block} = reshape(transpose(head{block}, 1, 2), 1, 1, {w})\n    let r{block} = h{block} + attended{block} @ p.block{block}.attention.output\n    let f{block} = relu(layer_norm(r{block}) @ p.block{block}.feedforward.up_weight + p.block{block}.feedforward.up_bias)\n    let h{next} = r{block} + f{block} @ p.block{block}.feedforward.down_weight + p.block{block}.feedforward.down_bias\n"));
    }
    source.push_str(&format!(
        "    let logits = layer_norm(h{}) @ p.head.weight + p.head.bias\n    return ({}, logits)\n",
        c.blocks,
        cache_value(c)
    ));
    specialize(c, source)
}

fn specialize(c: &Config, mut source: String) -> String {
    if c.precision == architecture::Precision::Bf16Rounded {
        for block in 0..c.blocks {
            for (left, right) in [
                (
                    format!("n{block}"),
                    format!("p.block{block}.attention.query"),
                ),
                (format!("n{block}"), format!("p.block{block}.attention.key")),
                (
                    format!("n{block}"),
                    format!("p.block{block}.attention.value"),
                ),
                (
                    format!("attended{block}"),
                    format!("p.block{block}.attention.output"),
                ),
                (
                    format!("layer_norm(r{block})"),
                    format!("p.block{block}.feedforward.up_weight"),
                ),
                (
                    format!("f{block}"),
                    format!("p.block{block}.feedforward.down_weight"),
                ),
            ] {
                source = source.replace(
                    &format!("{left} @ {right}"),
                    &architecture::matmul(c, &left, &right),
                );
            }
        }
        let left = format!("layer_norm(h{})", c.blocks);
        source = source.replace(
            &format!("{left} @ p.head.weight"),
            &architecture::matmul(c, &left, "p.head.weight"),
        );
    }
    if c.architecture == architecture::Architecture::Rope {
        source = source
            .replace(" + narrow(p.position_embedding, 0, 0, tokens)", "")
            .replace(" + narrow(p.position_embedding, 0, position, 1)", "");
        let mut result = String::new();
        let mut step = false;
        for line in source.lines() {
            if line.starts_with("fn infer_step(") {
                step = true;
            }
            let projection = line.trim_start().starts_with("let q")
                || line.trim_start().starts_with("let k")
                || line.trim_start().starts_with("let next_key");
            if projection
                && let Some((left, right)) = line.split_once(" = ")
                && right.starts_with("transpose(")
            {
                result.push_str(&format!(
                    "{left} = rope({right}, {}, 10000.0)\n",
                    if step { "position" } else { "0" }
                ));
            } else {
                result.push_str(line);
                result.push('\n');
            }
        }
        source = result;
    }
    source
}

fn full_body(c: &Config, batch: &str, cache: bool, last_only: bool) -> String {
    let (h, d, w) = (c.heads, c.width / c.heads, c.width);
    let mut source = String::from(
        "    let h0 = embedding(p.token_embedding, ids) + narrow(p.position_embedding, 0, 0, tokens)\n",
    );
    for block in 0..c.blocks {
        let next = block + 1;
        source.push_str(&format!("    let n{block} = layer_norm(h{block})\n    let q{block} = transpose(reshape(n{block} @ p.block{block}.attention.query, {batch}, tokens, {h}, {d}), 1, 2)\n    let k{block} = transpose(reshape(n{block} @ p.block{block}.attention.key, {batch}, tokens, {h}, {d}), 1, 2)\n    let v{block} = transpose(reshape(n{block} @ p.block{block}.attention.value, {batch}, tokens, {h}, {d}), 1, 2)\n    let attended{block} = reshape(transpose(causal_attention(q{block}, k{block}, v{block}), 1, 2), {batch}, tokens, {w})\n    let r{block} = h{block} + attended{block} @ p.block{block}.attention.output\n    let f{block} = relu(layer_norm(r{block}) @ p.block{block}.feedforward.up_weight + p.block{block}.feedforward.up_bias)\n    let h{next} = r{block} + f{block} @ p.block{block}.feedforward.down_weight + p.block{block}.feedforward.down_bias\n"));
    }
    if last_only {
        // Chunked training can permit T*V above the per-tensor budget. Preserve
        // the full decoder context/KV cache but project only the requested row.
        source.push_str(&format!(
            "    let last_hidden = narrow(h{}, 1, tokens - 1, 1)\n    let logits = layer_norm(last_hidden) @ p.head.weight + p.head.bias\n",
            c.blocks
        ));
        if cache {
            source.push_str(&format!("    return ({}, logits)\n", cache_value(c)));
        } else {
            source.push_str("    return logits\n");
        }
        return source;
    }
    source.push_str(&format!(
        "    let logits = layer_norm(h{}) @ p.head.weight + p.head.bias\n",
        c.blocks
    ));
    if cache {
        source.push_str(&format!(
            "    return ({}, narrow(logits, 1, tokens - 1, 1))\n",
            cache_value(c)
        ));
    } else {
        source.push_str("    return logits\n");
    }
    source
}

fn cache_value(c: &Config) -> String {
    let mut value = String::from("(");
    for block in 0..c.blocks {
        value.push_str(&format!(
            "(\"block{block}\", ((\"key\", k{block}), (\"value\", v{block}))),"
        ));
    }
    value.push(')');
    value
}

#[derive(Clone, Default, Debug, Serialize)]
pub(super) struct InferenceStats {
    pub batch_calls: u64,
    pub uncached_calls: u64,
    pub prefill_calls: u64,
    pub cached_steps: u64,
    /// A prefix changed or learned absolute positions were reassigned.
    pub cache_rebuilds: u64,
    pub reused_logits: u64,
    pub exported_logit_elements: u64,
}

/// One prepared model and one immutable weight tree. No optimizer moments are
/// retained here. The exact execution session must outlive all resident handles.
pub(super) struct Predictor<'session> {
    session: &'session ExecutionSession,
    program: PreparedProgram,
    weights: ResidentValue,
    options: ExecutionOptions,
    context: usize,
    vocab: usize,
    cache: Option<ResidentValue>,
    prefix: Vec<i64>,
    logits: Vec<f32>,
    stats: InferenceStats,
}

impl<'session> Predictor<'session> {
    pub(super) fn new(
        session: &'session ExecutionSession,
        program: PreparedProgram,
        weights: ResidentValue,
        config: &Config,
    ) -> Self {
        Self {
            session,
            program,
            weights,
            options: config.execution_options(),
            context: config.context,
            vocab: config.vocab_size,
            cache: None,
            prefix: vec![],
            logits: vec![],
            stats: InferenceStats::default(),
        }
    }

    #[cfg(test)]
    fn options() -> ExecutionOptions {
        Config::default().execution_options()
    }

    fn export(&mut self, value: &ResidentValue, shape: &[usize]) -> Result<Vec<f32>> {
        if value.tensor_shape() != Some(shape) {
            return Err(format!(
                "Generated inference returned {:?}; expected {shape:?}",
                value.tensor_shape()
            ));
        }
        let tensor = self
            .session
            .export_f32(value, self.options)
            .map_err(|d| d.render())?;
        if tensor.values.iter().any(|x| !x.is_finite()) {
            return Err("Generated inference returned non-finite logits".into());
        }
        self.stats.exported_logit_elements += tensor.values.len() as u64;
        Ok(tensor.values)
    }

    /// Every row has an independent causal context. Padding is allowed on input;
    /// the caller excludes padded labels while reducing evaluation losses.
    pub(super) fn predict_batch(&mut self, rows: &[Vec<i64>]) -> Result<Vec<f32>> {
        let length = rows.first().map_or(0, Vec::len);
        if rows.is_empty()
            || rows.len() > 64
            || length == 0
            || length > self.context
            || rows.iter().any(|row| {
                row.len() != length || row.iter().any(|&id| id < 0 || id as usize > self.vocab)
            })
        {
            return Err("Inference batch requires 1..64 equally sized nonempty rows, within context, with valid token/padding IDs".into());
        }
        let elements = rows
            .len()
            .checked_mul(length)
            .and_then(|n| n.checked_mul(self.vocab));
        if elements.is_none_or(|n| n > self.options.max_tensor_elements) {
            return Err(
                "Inference logits exceed the per-tensor budget; reduce evaluation batch size"
                    .into(),
            );
        }
        let input = IntTensorData {
            shape: vec![rows.len(), length],
            values: rows.iter().flatten().copied().collect(),
        };
        let value = self
            .session
            .call_prepared(
                &self.program,
                "infer_batch",
                &[
                    ResidentInput::Value(&self.weights),
                    ResidentInput::I64Tensor(&input),
                ],
                self.options,
                None,
            )
            .map_err(|d| d.render())?;
        let logits = self.export(&value, &[rows.len(), length, self.vocab])?;
        self.stats.batch_calls += 1;
        Ok(logits)
    }

    /// Return the next-token logits for the current bounded token window.
    /// A cache is reusable only for a strict one-token extension of its prefix.
    /// Sliding a full window changes *all* learned absolute positions, so simply
    /// dropping its oldest K/V entry would be mathematically incorrect.
    pub(super) fn next_logits(&mut self, tokens: &[i64], use_cache: bool) -> Result<Vec<f32>> {
        if tokens.is_empty()
            || tokens.len() > self.context
            || tokens.iter().any(|&id| id < 0 || id as usize >= self.vocab)
        {
            return Err(
                "Generation requires a nonempty context of valid non-padding token IDs".into(),
            );
        }
        if !use_cache {
            let input = IntTensorData {
                shape: vec![1, tokens.len()],
                values: tokens.to_vec(),
            };
            let value = self
                .session
                .call_prepared(
                    &self.program,
                    "infer_last",
                    &[
                        ResidentInput::Value(&self.weights),
                        ResidentInput::I64Tensor(&input),
                    ],
                    self.options,
                    None,
                )
                .map_err(|d| d.render())?;
            let logits = self.export(&value, &[1, 1, self.vocab])?;
            self.stats.uncached_calls += 1;
            return Ok(logits);
        }
        if self.cache.is_some() && tokens == self.prefix {
            self.stats.reused_logits += 1;
            return Ok(self.logits.clone());
        }
        let extend = self.cache.is_some()
            && self.prefix.len() < self.context
            && tokens.len() == self.prefix.len() + 1
            && tokens.starts_with(&self.prefix);
        let value = if extend {
            let input = IntTensorData {
                shape: vec![1, 1],
                values: vec![*tokens.last().unwrap()],
            };
            self.session
                .call_prepared(
                    &self.program,
                    "infer_step",
                    &[
                        ResidentInput::Value(&self.weights),
                        ResidentInput::Value(self.cache.as_ref().unwrap()),
                        ResidentInput::I64Tensor(&input),
                        ResidentInput::Int(self.prefix.len() as i64),
                    ],
                    self.options,
                    None,
                )
                .map_err(|d| d.render())?
        } else {
            let input = IntTensorData {
                shape: vec![1, tokens.len()],
                values: tokens.to_vec(),
            };
            self.session
                .call_prepared(
                    &self.program,
                    "infer_prefill",
                    &[
                        ResidentInput::Value(&self.weights),
                        ResidentInput::I64Tensor(&input),
                    ],
                    self.options,
                    None,
                )
                .map_err(|d| d.render())?
        };
        let cache = value
            .get(0)
            .ok_or("Generated inference did not return a KV cache")?;
        let tensor = value
            .get(1)
            .ok_or("Generated inference did not return logits")?;
        let logits = self.export(&tensor, &[1, 1, self.vocab])?;
        if extend {
            self.stats.cached_steps += 1;
        } else {
            self.stats.prefill_calls += 1;
            if self.cache.is_some() {
                self.stats.cache_rebuilds += 1;
            }
        }
        // Publish a new immutable cache only after the entire call and explicit
        // output transfer succeeded; a failed call preserves the previous cache.
        self.cache = Some(cache);
        self.prefix = tokens.to_vec();
        self.logits = logits.clone();
        Ok(logits)
    }

    pub(super) fn stats(&self) -> &InferenceStats {
        &self.stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lm_workflow::{Scratch, model_source};
    use neura_runtime::DeviceRequest;

    fn fixture(config: &Config, session: &ExecutionSession) -> (PreparedProgram, ResidentValue) {
        let scratch = Scratch::new().unwrap();
        let source = format!(
            "{}{}\nfn inference_test_weights() -> Params:\n    return initialize(42)\n",
            model_source(config),
            generated_source(config)
        );
        let loaded = scratch.load(&source).unwrap();
        let program = session.prepare(&loaded.source, &loaded.program).unwrap();
        let weights = session
            .call_prepared(
                &program,
                "inference_test_weights",
                &[],
                Predictor::options(),
                None,
            )
            .unwrap();
        (program, weights)
    }

    fn close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - e).abs() <= 1e-5 + 1e-5 * e.abs(),
                "logit {i}: {a} != {e}"
            );
        }
    }

    #[test]
    fn cached_logits_match_full_forward_through_prefix_growth_and_window_shifts() {
        let config = Config {
            width: 4,
            heads: 2,
            blocks: 2,
            context: 4,
            ..Config::default()
        };
        let session = ExecutionSession::new(DeviceRequest::Cpu).unwrap();
        let (program, weights) = fixture(&config, &session);
        let mut predictor = Predictor::new(&session, program, weights, &config);
        for tokens in [
            &[65][..],
            &[65, 66],
            &[65, 66, 67],
            &[65, 66, 67, 68],
            &[66, 67, 68, 69],
            &[67, 68, 69, 70],
            &[70, 71],
        ] {
            let cached = predictor.next_logits(tokens, true).unwrap();
            let full = predictor.next_logits(tokens, false).unwrap();
            close(&cached, &full);
            let mut padded = vec![config.vocab_size as i64; config.context];
            padded[..tokens.len()].copy_from_slice(tokens);
            let input = IntTensorData {
                shape: vec![1, config.context],
                values: padded,
            };
            let original = session
                .call_prepared(
                    &predictor.program,
                    "forward",
                    &[
                        ResidentInput::Value(&predictor.weights),
                        ResidentInput::I64Tensor(&input),
                    ],
                    Predictor::options(),
                    None,
                )
                .unwrap();
            let original = session.export_f32(&original, Predictor::options()).unwrap();
            let start = (tokens.len() - 1) * config.vocab_size;
            close(&cached, &original.values[start..start + config.vocab_size]);
        }
        assert_eq!(predictor.stats().cached_steps, 3);
        assert_eq!(predictor.stats().cache_rebuilds, 3);
        assert_eq!(predictor.stats().prefill_calls, 4);
        let old = predictor.next_logits(&[70, 71], true).unwrap();
        assert_eq!(predictor.next_logits(&[70, 71], true).unwrap(), old);
        assert_eq!(predictor.stats().reused_logits, 2);
        assert!(predictor.next_logits(&[], true).is_err());
        assert!(
            predictor
                .next_logits(&[config.vocab_size as i64], true)
                .is_err()
        );
    }

    #[test]
    fn batched_logits_match_independent_rows_for_multiple_heads_and_variable_vocabulary() {
        let config = Config {
            width: 4,
            heads: 2,
            blocks: 2,
            context: 4,
            vocab_size: 272,
            ..Config::default()
        };
        let session = ExecutionSession::new(DeviceRequest::Cpu).unwrap();
        let (program, weights) = fixture(&config, &session);
        let rows = vec![
            vec![260, 65, 66, 272],
            vec![70, 271, 272, 272],
            vec![10, 12, 13, 14],
        ];
        let input = IntTensorData {
            shape: vec![1, config.context],
            values: rows[0].clone(),
        };
        let original = session
            .call_prepared(
                &program,
                "forward",
                &[
                    ResidentInput::Value(&weights),
                    ResidentInput::I64Tensor(&input),
                ],
                Predictor::options(),
                None,
            )
            .unwrap();
        let original = session.export_f32(&original, Predictor::options()).unwrap();
        let mut predictor = Predictor::new(&session, program, weights, &config);
        let together = predictor.predict_batch(&rows).unwrap();
        let per_row = config.context * config.vocab_size;
        close(&together[..per_row], &original.values);
        for (i, row) in rows.iter().enumerate() {
            let separate = predictor.predict_batch(std::slice::from_ref(row)).unwrap();
            close(&together[i * per_row..(i + 1) * per_row], &separate);
        }
        assert_eq!(predictor.stats().batch_calls, 4);
        assert!(predictor.predict_batch(&[vec![1, 2], vec![3]]).is_err());
        assert!(predictor.predict_batch(&[vec![-1]]).is_err());
    }

    #[test]
    fn rope_cached_logits_preserve_bounded_window_semantics_across_multiple_layers() {
        let config = Config {
            width: 8,
            heads: 2,
            blocks: 2,
            context: 4,
            architecture: architecture::Architecture::Rope,
            ..Config::default()
        };
        let session = ExecutionSession::new(DeviceRequest::Cpu).unwrap();
        let (program, weights) = fixture(&config, &session);
        let mut predictor = Predictor::new(&session, program, weights, &config);
        for prefix in [
            &[65][..],
            &[65, 66],
            &[65, 66, 67],
            &[65, 66, 67, 68],
            &[66, 67, 68, 69],
            &[67, 68, 69, 70],
        ] {
            let cached = predictor.next_logits(prefix, true).unwrap();
            close(&cached, &predictor.next_logits(prefix, false).unwrap());
            let mut padded = vec![256; config.context];
            padded[..prefix.len()].copy_from_slice(prefix);
            let input = IntTensorData {
                shape: vec![1, config.context],
                values: padded,
            };
            let original = session
                .call_prepared(
                    &predictor.program,
                    "forward",
                    &[
                        ResidentInput::Value(&predictor.weights),
                        ResidentInput::I64Tensor(&input),
                    ],
                    Predictor::options(),
                    None,
                )
                .unwrap();
            let original = session.export_f32(&original, Predictor::options()).unwrap();
            let start = (prefix.len() - 1) * 256;
            close(&cached, &original.values[start..start + 256]);
        }
        assert_eq!(predictor.stats().cached_steps, 3);
        assert_eq!(predictor.stats().cache_rebuilds, 2);
        let rows = vec![vec![65, 66, 67, 68], vec![12, 42, 99, 256]];
        let batch = predictor.predict_batch(&rows).unwrap();
        for (i, row) in rows.iter().enumerate() {
            close(
                &batch[i * 4 * 256..(i + 1) * 4 * 256],
                &predictor.predict_batch(std::slice::from_ref(row)).unwrap(),
            );
        }
    }
    #[test]
    fn modern_grouped_attention_cache_and_tied_head_match_training_forward() {
        for (tie_embeddings, native_gqa) in
            [(false, false), (true, false), (false, true), (true, true)]
        {
            for kv in [1, 2] {
                let config = Config {
                    architecture: architecture::Architecture::Modern,
                    width: 8,
                    heads: 4,
                    kv_heads: Some(kv),
                    blocks: 2,
                    context: 4,
                    ffn_width: Some(24),
                    tie_embeddings,
                    native_gqa,
                    ..Config::default()
                };
                config.validate().unwrap();
                let session = ExecutionSession::new(DeviceRequest::Cpu).unwrap();
                let (program, weights) = fixture(&config, &session);
                let mut predictor = Predictor::new(&session, program, weights, &config);
                for prefix in [
                    &[65][..],
                    &[65, 66],
                    &[65, 66, 67],
                    &[65, 66, 67, 68],
                    &[66, 67, 68, 69],
                ] {
                    let cached = predictor.next_logits(prefix, true).unwrap();
                    close(&cached, &predictor.next_logits(prefix, false).unwrap());
                    let mut padded = vec![256; config.context];
                    padded[..prefix.len()].copy_from_slice(prefix);
                    let input = IntTensorData {
                        shape: vec![1, config.context],
                        values: padded,
                    };
                    let original = session
                        .call_prepared(
                            &predictor.program,
                            "forward",
                            &[
                                ResidentInput::Value(&predictor.weights),
                                ResidentInput::I64Tensor(&input),
                            ],
                            config.execution_options(),
                            None,
                        )
                        .unwrap();
                    let original = session
                        .export_f32(&original, config.execution_options())
                        .unwrap();
                    let start = (prefix.len() - 1) * 256;
                    close(&cached, &original.values[start..start + 256]);
                    let cache = predictor.cache.as_ref().unwrap();
                    // Named fields are ordinary (name,value) pairs in Neura.
                    let key = cache
                        .get(0)
                        .unwrap()
                        .get(1)
                        .unwrap()
                        .get(0)
                        .unwrap()
                        .get(1)
                        .unwrap();
                    assert_eq!(
                        key.tensor_shape(),
                        Some([1, kv, prefix.len(), 2].as_slice())
                    );
                }
                let rows = vec![vec![65, 66, 67, 68], vec![70, 71, 256, 256]];
                let together = predictor.predict_batch(&rows).unwrap();
                for (index, row) in rows.iter().enumerate() {
                    close(
                        &together[index * 1024..(index + 1) * 1024],
                        &predictor.predict_batch(std::slice::from_ref(row)).unwrap(),
                    );
                }
            }
        }
    }

    #[test]
    fn modern_gradients_and_adamw_update_include_tied_embeddings_and_norm_gains() {
        let config = Config {
            architecture: architecture::Architecture::Modern,
            width: 4,
            heads: 2,
            kv_heads: Some(1),
            blocks: 2,
            context: 3,
            ffn_width: Some(8),
            tie_embeddings: true,
            ..Config::default()
        };
        let code = format!(
            "{}\nfn training_test() -> Tensor[f32, 3]:\n    let p = initialize(42)\n    let ids = tensor_i64([[65,66,67]])\n    let labels = tensor_i64([[66,67,68]])\n    let (before, gradient) = value_and_grad(loss, p, ids, labels)\n    let (next, state) = adamw(p, gradient, adamw_init(p), 0.0001, 0.9, 0.999, 0.00000001, 0.01)\n    assert_finite(next)\n    return concat(concat(reshape(sum(gradient.token_embedding * gradient.token_embedding),1),reshape(sum(gradient.final_norm * gradient.final_norm),1),0),reshape(loss(next,ids,labels),1),0)\n",
            model_source(&config)
        );
        let scratch = Scratch::new().unwrap();
        let loaded = scratch.load(&code).unwrap();
        let session = ExecutionSession::new(DeviceRequest::Cpu).unwrap();
        let program = session.prepare(&loaded.source, &loaded.program).unwrap();
        let result = session
            .call_prepared(
                &program,
                "training_test",
                &[],
                config.execution_options(),
                None,
            )
            .unwrap();
        let result = session
            .export_f32(&result, config.execution_options())
            .unwrap();
        assert!(
            result.values[0] > 0.0,
            "tied embedding must receive a gradient"
        );
        assert!(
            result.values[1] > 0.0,
            "RMSNorm gain must receive a gradient"
        );
        assert!(result.values[2].is_finite());
    }
}
