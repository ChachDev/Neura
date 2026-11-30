//! Explicit, serialized resource envelopes. These are logical execution limits,
//! never a promise that a model fits physical host memory or device VRAM.
use super::{Config, Result};
use neura_runtime::{ExecutionLimits, ExecutionOptions};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ResourceProfile {
    pub max_tensor_elements: usize,
    pub max_total_elements: u64,
    pub max_matmul_work: u64,
    pub max_steps: u64,
    pub memory_budget_mib: Option<u64>,
}
impl Default for ResourceProfile {
    fn default() -> Self {
        Self {
            max_tensor_elements: 4_194_304,
            max_total_elements: 2_000_000_000,
            max_matmul_work: 100_000_000_000,
            max_steps: 10_000_000,
            memory_budget_mib: None,
        }
    }
}
impl ResourceProfile {
    pub(super) fn is_default(&self) -> bool {
        *self == Self::default()
    }
    pub(super) fn scalable() -> Self {
        Self {
            max_tensor_elements: 268_435_456,
            max_total_elements: 1_000_000_000_000,
            max_matmul_work: 1_000_000_000_000_000,
            max_steps: 100_000_000,
            memory_budget_mib: Some(8192),
        }
    }
    pub(super) fn validate(&self) -> Result<()> {
        if self.max_tensor_elements == 0
            || self.max_tensor_elements > u32::MAX as usize
            || self.max_total_elements == 0
            || self.max_total_elements > 1_000_000_000_000_000
            || self.max_matmul_work == 0
            || self.max_matmul_work > 1_000_000_000_000_000_000
            || self.max_steps == 0
            || self.max_steps > 1_000_000_000
            || self
                .memory_budget_mib
                .is_some_and(|n| n == 0 || n > 1_048_576)
        {
            return Err("Invalid resource profile: tensor elements 1..u32::MAX, cumulative elements <=10^15, matmul work <=10^18, steps <=10^9, optional memory budget 1..1048576 MiB".into());
        }
        Ok(())
    }
    pub(super) fn limits(&self) -> ExecutionLimits {
        ExecutionLimits {
            max_steps: self.max_steps,
            max_total_elements: self.max_total_elements,
            max_matmul_work: self.max_matmul_work,
        }
    }
    pub(super) fn options(&self) -> ExecutionOptions {
        ExecutionOptions {
            limits: self.limits(),
            max_tensor_elements: self.max_tensor_elements,
            max_live_tensor_bytes: self
                .memory_budget_mib
                .map(|n| n.saturating_mul(1024 * 1024)),
        }
    }
}
pub(super) fn checkpoint_payload_bytes(c: &Config) -> u64 {
    4 * c.parameters() + 8 * super::adapters::trainable_parameters(c)
}
pub(super) fn portable_checkpoint_cap(c: &Config) -> u64 {
    c.resources
        .memory_budget_mib
        .map_or(8 * 1024 * 1024 * 1024, |mib| {
            (mib * 1024 * 1024).max(8 * 1024 * 1024 * 1024)
        })
}

pub(super) fn checkpoint_manifest_cap(c: &Config) -> usize {
    ((8 * 1024 * 1024u64) * portable_checkpoint_cap(c).div_ceil(8 * 1024 * 1024 * 1024))
        .min(64 * 1024 * 1024) as usize
}
pub(super) fn checkpoint_file_cap(c: &Config) -> usize {
    // Two payloads, at most one partial shard per node, and generation metadata.
    (2 * portable_checkpoint_cap(c).div_ceil(4 * 1024 * 1024) as usize + 2 * 16_384 + 3)
        .max(100_000)
}

pub(super) fn training_vocabulary(c: &Config) -> usize {
    if c.loss_chunk_size == 0 {
        c.vocab_size
    } else {
        c.loss_chunk_size.min(c.vocab_size)
    }
}
pub(super) fn dense_logit_elements(c: &Config) -> u64 {
    c.context as u64 * c.vocab_size as u64
}
pub(super) fn training_logit_elements(c: &Config) -> u64 {
    c.context as u64 * training_vocabulary(c) as u64
}
pub(super) fn chunked_loss_scratch_bytes(c: &Config) -> u64 {
    // One vocabulary tile plus four normalization/target/count statistics per row.
    // Full parameter gradients and other live tensors are accounted separately.
    4 * c.context as u64 * (training_vocabulary(c) as u64 + 4)
}
pub(super) fn validate_dense_evaluation(c: &Config) -> Result<()> {
    if dense_logit_elements(c) > c.resources.max_tensor_elements as u64 {
        return Err("Dense evaluation logits exceed max_tensor_elements; chunked loss reduces training storage only. Reduce context/vocabulary or explicitly increase the tensor budget in a new project".into());
    }
    Ok(())
}
pub(super) fn validate_training_backend(c: &Config, portable: bool) -> Result<()> {
    if c.loss_chunk_size != 0
        && !portable
        && dense_logit_elements(c) > c.resources.max_tensor_elements as u64
    {
        return Err("Chunked linear cross-entropy uses a dense fallback on Candle, exceeding max_tensor_elements; train on portable-cpu or wgpu-resident, or increase the explicit tensor budget".into());
    }
    Ok(())
}

pub(super) fn validate_model(c: &Config) -> Result<()> {
    c.resources.validate()?;
    let w = c.width as u64;
    let t = c.context as u64;
    let v = c.vocab_size as u64;
    let f = super::architecture::feedforward_width(c) as u64;
    let products = [
        ("token embedding", (v + 1).checked_mul(w)),
        ("projection", w.checked_mul(w)),
        ("feedforward", w.checked_mul(f)),
        ("hidden activations", t.checked_mul(w)),
        ("feedforward activations", t.checked_mul(f)),
        (
            "training logits",
            t.checked_mul(training_vocabulary(c) as u64),
        ),
        (
            "loss statistics",
            t.checked_mul(if c.loss_chunk_size == 0 { 1 } else { 4 }),
        ),
        (
            "accumulation token batch",
            t.checked_mul(c.accumulate as u64),
        ),
    ];
    for (name, count) in products {
        if count.is_none_or(|n| n > c.resources.max_tensor_elements as u64) {
            return Err(format!(
                "Generated {name} exceeds the {}-element resource profile; reduce its dimensions or explicitly increase --max-tensor-elements",
                c.resources.max_tensor_elements
            ));
        }
    }
    let parameters = c.parameters();
    let trainable = super::adapters::trainable_parameters(c);
    let checkpoint_bytes = parameters
        .checked_mul(4)
        .and_then(|n| trainable.checked_mul(8).and_then(|m| n.checked_add(m)))
        .ok_or("Checkpoint size estimate overflow")?;
    if checkpoint_bytes > portable_checkpoint_cap(c) {
        return Err("Generated parameters and AdamW moments exceed the checkpoint payload resource cap; larger portable models need an explicit memory budget".into());
    }
    let lower_bound = parameters
        .checked_mul(4)
        .and_then(|n| trainable.checked_mul(16).and_then(|m| n.checked_add(m)))
        .ok_or("Training storage estimate overflow")?;
    if c.resources
        .memory_budget_mib
        .is_some_and(|mib| lower_bound > mib * 1024 * 1024)
    {
        return Err(format!(
            "Known training tensor storage alone needs {lower_bound} bytes and exceeds the declared memory budget; activations and temporaries need additional memory"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{architecture::Architecture, parse};
    use super::*;
    #[test]
    fn legacy_serialization_stays_unchanged() {
        let c = Config::default();
        let json = serde_json::to_value(&c).unwrap();
        for absent in [
            "architecture",
            "precision",
            "kv_heads",
            "ffn_width",
            "tie_embeddings",
            "resources",
            "native_gqa",
            "loss_chunk_size",
            "corpus_limits",
            "shuffle",
        ] {
            assert!(
                json.get(absent).is_none(),
                "{absent} unexpectedly changes old identities"
            );
        }
        let restored: Config = serde_json::from_value(json).unwrap();
        assert_eq!(restored.execution_options().max_tensor_elements, 4_194_304);
        for blocks in 1..=4 {
            let legacy_seed = Config {
                seed: (i64::MAX - 32) as u64,
                blocks,
                ..Config::default()
            };
            legacy_seed.validate().unwrap();
        }
    }
    #[test]
    fn profiles_preserve_overrides_independent_of_argument_order() {
        for args in [
            [
                "project",
                "--memory-budget-mib",
                "4096",
                "--resource-profile",
                "scalable",
            ],
            [
                "project",
                "--resource-profile",
                "scalable",
                "--memory-budget-mib",
                "4096",
            ],
        ] {
            let options = parse("new", &args.map(str::to_string)).unwrap();
            assert_eq!(options.config.resources.memory_budget_mib, Some(4096));
            assert_eq!(options.config.resources.max_tensor_elements, 268_435_456);
            assert_eq!(
                options.config.execution_options().limits.max_matmul_work,
                1_000_000_000_000_000
            );
        }
    }
    #[test]
    fn corpus_profiles_and_native_gqa_are_explicit_and_bounded() {
        for args in [
            [
                "project",
                "--corpus-profile",
                "scalable",
                "--max-corpus-mib",
                "128",
                "--max-documents",
                "42",
                "--max-windows",
                "1234",
            ],
            [
                "project",
                "--max-windows",
                "1234",
                "--max-documents",
                "42",
                "--max-corpus-mib",
                "128",
                "--corpus-profile",
                "scalable",
            ],
        ] {
            let options = parse("new", &args.map(str::to_string)).unwrap();
            assert_eq!(options.config.corpus_limits.max_bytes, 128 * 1024 * 1024);
            assert_eq!(options.config.corpus_limits.max_documents, 42);
            assert_eq!(options.config.corpus_limits.max_windows, 1234);
        }
        for args in [
            vec!["project", "--max-corpus-mib", "18446744073709551615"],
            vec!["project", "--max-windows", "0"],
            vec!["project", "--max-documents", "0"],
            vec!["project", "--native-gqa", "on"],
        ] {
            assert!(
                parse(
                    "new",
                    &args.into_iter().map(str::to_string).collect::<Vec<_>>()
                )
                .is_err()
            );
        }
        let mut c = Config {
            architecture: Architecture::Modern,
            heads: 2,
            kv_heads: Some(1),
            native_gqa: true,
            ..Config::default()
        };
        c.validate().unwrap();
        let source = super::super::model_source(&c);
        assert!(source.contains("grouped_causal_attention(q0, k0, v0)"));
        assert!(!source.contains("expanded_k"));
        c.native_gqa = false;
        assert!(super::super::model_source(&c).contains("expanded_k0"));
    }
    #[test]
    fn scalable_model_removes_demo_dimensions_but_requires_real_budgets() {
        let mut c = Config {
            architecture: Architecture::Modern,
            width: 512,
            heads: 8,
            kv_heads: Some(2),
            blocks: 12,
            context: 2048,
            tie_embeddings: true,
            resources: ResourceProfile::scalable(),
            ..Config::default()
        };
        c.validate().unwrap();
        assert!(c.parameters() > 30_000_000);
        c.resources.memory_budget_mib = Some(1);
        assert!(
            c.validate()
                .unwrap_err()
                .contains("training tensor storage")
        );
        c.resources = ResourceProfile::scalable();
        c.resources.max_tensor_elements = 100;
        assert!(c.validate().is_err());
        c.resources = ResourceProfile::scalable();
        c.context = 65_536;
        c.resources.max_matmul_work = 100;
        assert!(c.validate().unwrap_err().contains("max_matmul_work"));
    }
    #[test]
    fn oversized_shapes_and_checkpoint_payloads_are_rejected_before_generation() {
        let mut c = Config {
            architecture: Architecture::Modern,
            width: 16_384,
            heads: 128,
            blocks: 128,
            context: 16,
            resources: ResourceProfile {
                max_tensor_elements: u32::MAX as usize,
                memory_budget_mib: Some(1_048_576),
                ..ResourceProfile::scalable()
            },
            ..Config::default()
        };
        assert!(c.validate().unwrap_err().contains("checkpoint"));
        c.width = usize::MAX;
        assert!(c.validate().is_err());
        c.width = 8;
        c.blocks = 1;
        c.kv_heads = Some(3);
        c.heads = 4;
        assert!(c.validate().unwrap_err().contains("KV heads"));
    }
    #[test]
    fn tied_embeddings_and_gqa_have_exact_parameter_and_cache_savings() {
        let mut c = Config {
            architecture: Architecture::Modern,
            width: 8,
            heads: 4,
            blocks: 2,
            ffn_width: Some(24),
            ..Config::default()
        };
        // Embedding + 2*(Q,K,V,O + three FFN matrices + two gains) + final gain + output.
        assert_eq!(
            c.parameters(),
            257 * 8 + 2 * (4 * 8 * 8 + 3 * 8 * 24 + 2 * 8) + 8 + 8 * 256
        );
        let dense = c.parameters();
        c.kv_heads = Some(1);
        assert_eq!(dense - c.parameters(), 2 * 2 * 8 * (8 - 2));
        let untied = c.parameters();
        c.tie_embeddings = true;
        assert_eq!(untied - c.parameters(), 8 * 256);
    }
    #[test]
    fn explicit_portable_budget_allows_a_state_above_legacy_checkpoint_limit() {
        let mut c = Config {
            architecture: Architecture::Modern,
            width: 2048,
            heads: 16,
            kv_heads: Some(4),
            blocks: 24,
            context: 2048,
            resources: ResourceProfile {
                memory_budget_mib: Some(32768),
                ..ResourceProfile::scalable()
            },
            ..Config::default()
        };
        c.validate().unwrap();
        assert!(checkpoint_payload_bytes(&c) > 8 * 1024 * 1024 * 1024);
        assert_eq!(portable_checkpoint_cap(&c), 32 * 1024 * 1024 * 1024);
        assert_eq!(checkpoint_manifest_cap(&c), 32 * 1024 * 1024);
        c.resources.memory_budget_mib = None;
        assert!(
            c.validate()
                .unwrap_err()
                .contains("checkpoint payload resource cap")
        );
    }
    #[test]
    fn default_sources_and_config_bytes_match_pre_chunked_projects() {
        for (architecture, source_hash, config_hash) in [
            (
                Architecture::LearnedAbsolute,
                "338bad1b475bd02b385e270087a53d9c79c34da0394be8836e1f1a58ecfea67c",
                "689c1cd0d9ec31bef70f8c336a15d1d779457a2d49e981bb6c11a2445c909f3b",
            ),
            (
                Architecture::Rope,
                "d2aa35e2a6563e5872798644d8d171b2b93df21a1c8f6354d1963f5c3eb7d846",
                "712e4a9374dcf68ea297f6d314b43b9578afeb258a49b7a5c54c8d933f9459df",
            ),
            (
                Architecture::Modern,
                "7ae287f665d471372386b78c94cb8ca061a698c6d5c6fb44d1dcfc1944ef8959",
                "619576e36b8c22815d0732a21443ec97daa98ff44f969ffc185fec662a00dead",
            ),
        ] {
            let c = Config {
                architecture,
                ..Config::default()
            };
            assert_eq!(
                super::super::hash(super::super::model_source(&c).as_bytes()),
                source_hash
            );
            assert_eq!(
                super::super::hash(&serde_json::to_vec_pretty(&c).unwrap()),
                config_hash
            );
            let mut saved = serde_json::to_value(&c).unwrap();
            saved["loss_chunk_size"] = serde_json::json!(0);
            let restored: Config = serde_json::from_value(saved).unwrap();
            assert_eq!(
                super::super::model_source(&restored),
                super::super::model_source(&c)
            );
        }
    }
    #[test]
    fn chunked_loss_limits_are_explicit_and_do_not_relax_dense_evaluation() {
        let mut c = Config {
            width: 4,
            context: 16,
            loss_chunk_size: 17,
            resources: ResourceProfile {
                max_tensor_elements: 2048,
                ..ResourceProfile::default()
            },
            ..Config::default()
        };
        c.validate().unwrap();
        assert_eq!(training_logit_elements(&c), 272);
        assert_eq!(chunked_loss_scratch_bytes(&c), 4 * 16 * (17 + 4));
        assert_eq!(dense_logit_elements(&c), 4096);
        assert!(validate_dense_evaluation(&c).is_err());
        assert!(
            validate_training_backend(&c, false)
                .unwrap_err()
                .contains("dense fallback")
        );
        validate_training_backend(&c, true).unwrap();
        c.loss_chunk_size = 0;
        assert!(c.validate().is_err());
        c.loss_chunk_size = 129;
        assert!(c.validate().is_err());
        c.loss_chunk_size = 17;
        c.precision = super::super::architecture::Precision::Bf16Rounded;
        assert!(c.validate().unwrap_err().contains("requires f32"));
        for chunk in ["0", "65537", "18446744073709551615", "-1"] {
            assert!(
                parse(
                    "new",
                    &["p".into(), "--loss-chunk-size".into(), chunk.into()]
                )
                .is_err()
            );
        }
        let o = parse(
            "new",
            &["p".into(), "--loss-chunk-size".into(), "65536".into()],
        )
        .unwrap();
        assert_eq!(o.config.loss_chunk_size, 65536);
        assert_eq!(training_vocabulary(&o.config), 256);
    }
}
