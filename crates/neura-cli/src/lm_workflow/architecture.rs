//! Versioned generated architectures. The legacy generator in the parent is
//! deliberately left unchanged, so existing project identities stay stable.
use super::{Config, Result};
use serde::{Deserialize, Serialize};
pub(super) mod modern;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Architecture {
    #[default]
    LearnedAbsolute,
    Rope,
    Modern,
}
impl Architecture {
    pub(super) fn is_default(&self) -> bool {
        *self == Self::LearnedAbsolute
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Precision {
    #[default]
    F32,
    Bf16Rounded,
}
impl Precision {
    pub(super) fn is_default(&self) -> bool {
        *self == Self::F32
    }
}

pub(super) fn kv_heads(c: &Config) -> usize {
    c.kv_heads.unwrap_or(c.heads)
}

pub(super) fn feedforward_width(c: &Config) -> usize {
    c.ffn_width.unwrap_or_else(|| {
        if c.architecture == Architecture::Modern {
            (8 * c.width).div_ceil(3).div_ceil(8) * 8
        } else {
            2 * c.width
        }
    })
}

pub(super) fn requires_streaming_attention(c: &Config) -> bool {
    c.heads
        .checked_mul(c.context)
        .and_then(|n| n.checked_mul(c.context))
        .is_none_or(|n| n > c.resources.max_tensor_elements)
}

pub(super) fn validate(c: &Config) -> Result<()> {
    let maximum = match c.architecture {
        Architecture::LearnedAbsolute => 128,
        Architecture::Rope if c.resources.is_default() => 2048,
        _ => 65_536,
    };
    if !(2..=maximum).contains(&c.context) {
        return Err(format!(
            "Context must be 2..{maximum} for {:?}",
            c.architecture
        ));
    }
    if c.architecture != Architecture::LearnedAbsolute
        && (c.heads == 0 || !(c.width / c.heads).is_multiple_of(2))
    {
        return Err(
            "RoPE requires an even per-head width; choose width/heads divisible by two".into(),
        );
    }
    if c.architecture != Architecture::Modern
        && (c.kv_heads.is_some() || c.ffn_width.is_some() || c.tie_embeddings || c.native_gqa)
    {
        return Err(
            "kv_heads, ffn_width, tied embeddings and native GQA require the modern architecture"
                .into(),
        );
    }
    let k = kv_heads(c);
    if k == 0 || k > c.heads || !c.heads.is_multiple_of(k) {
        return Err("KV heads must be positive and divide query heads".into());
    }
    if !(2..=131_072).contains(&feedforward_width(c)) {
        return Err("Feedforward width must be 2..131072".into());
    }
    let logits = c
        .context
        .checked_mul(super::resources::training_vocabulary(c));
    if logits.is_none_or(|n| n > c.resources.max_tensor_elements)
        || (c.resources.is_default() && requires_streaming_attention(c))
    {
        return Err(format!(
            "Context/head/vocabulary dimensions exceed the {}-element attention or training-logits tensor limit; reduce context, heads, or vocabulary, or explicitly configure a larger resource profile",
            c.resources.max_tensor_elements
        ));
    }
    // Streaming removes score storage, not its quadratic arithmetic cost.
    let work = (c.context as u64)
        .checked_mul(c.context as u64)
        .and_then(|n| n.checked_mul(c.width as u64))
        .and_then(|n| n.checked_mul(2));
    if work.is_none_or(|n| n > c.resources.max_matmul_work) {
        return Err("A single attention call exceeds max_matmul_work; reduce context/width or explicitly increase its work budget".into());
    }
    Ok(())
}

pub(super) fn matmul(c: &Config, left: &str, right: &str) -> String {
    match c.precision {
        Precision::F32 => format!("({left} @ {right})"),
        Precision::Bf16Rounded => format!("matmul_bf16({left}, {right})"),
    }
}

/// Opt-in output projection. Dense forward remains available for evaluation;
/// only training loss skips materializing the full token-by-vocabulary tensor.
pub(super) fn chunked_projection_source(c: &Config, weight: &str, bias: Option<&str>) -> String {
    let (t, v, chunk) = (c.context, c.vocab_size, c.loss_chunk_size);
    let projection = matmul(c, "encode_hidden(p, ids)", weight);
    let forward = bias.map_or_else(|| projection.clone(), |b| format!("{projection} + {b}"));
    let loss_bias = bias.map_or_else(|| format!("zeros({v})"), str::to_owned);
    format!(
        "\nfn forward(p: Params, ids: Tensor[i64, 1, {t}]) -> Tensor[f32, 1, {t}, {v}]:\n    return {forward}\n\nfn loss(p: Params, ids: Tensor[i64, 1, {t}], labels: Tensor[i64, 1, {t}]) -> Tensor[f32]:\n    return linear_cross_entropy(encode_hidden(p, ids), {weight}, {loss_bias}, labels, {chunk}, -1)\n"
    )
}

pub(super) fn model_source(c: &Config) -> String {
    if c.architecture == Architecture::Modern {
        return modern::model_source(c);
    }
    let (w, t, f, v, h, d) = (
        c.width,
        c.context,
        2 * c.width,
        c.vocab_size,
        c.heads,
        c.width / c.heads,
    );
    let rope = c.architecture == Architecture::Rope;
    let (entry, output_width) = if c.loss_chunk_size == 0 {
        ("forward", v)
    } else {
        ("encode_hidden", w)
    };
    let mut s = format!(
        "# Generated Transformer: architecture={:?}, precision={:?}; padding input ID {v}.\ntype Attention = ((\"query\", Tensor[f32, {w}, {w}]), (\"key\", Tensor[f32, {w}, {w}]), (\"value\", Tensor[f32, {w}, {w}]), (\"output\", Tensor[f32, {w}, {w}]))\ntype Feedforward = ((\"up_weight\", Tensor[f32, {w}, {f}]), (\"up_bias\", Tensor[f32, {f}]), (\"down_weight\", Tensor[f32, {f}, {w}]), (\"down_bias\", Tensor[f32, {w}]))\ntype Block = ((\"attention\", Attention), (\"feedforward\", Feedforward))\ntype Params = ((\"token_embedding\", Tensor[f32, {}, {w}]), ",
        c.architecture,
        c.precision,
        v + 1
    );
    if !rope {
        s.push_str(&format!(
            "(\"position_embedding\", Tensor[f32, {t}, {w}]), "
        ));
    }
    for b in 0..c.blocks {
        s.push_str(&format!("(\"block{b}\", Block), "));
    }
    s.push_str(&format!("(\"head\", ((\"weight\", Tensor[f32, {w}, {v}]), (\"bias\", Tensor[f32, {v}]))))\n\nfn initialize(seed: i64) -> Params:\n    return ((\"token_embedding\", randn(seed, {}, {w}) * 0.1), ",v+1));
    if !rope {
        s.push_str(&format!(
            "(\"position_embedding\", randn(seed + 1, {t}, {w}) * 0.05),"
        ));
    }
    s.push('\n');
    for b in 0..c.blocks {
        let a = 2 + b * 6;
        s.push_str(&format!("        (\"block{b}\", ((\"attention\", ((\"query\", randn(seed + {a}, {w}, {w}) * 0.1), (\"key\", randn(seed + {}, {w}, {w}) * 0.1), (\"value\", randn(seed + {}, {w}, {w}) * 0.1), (\"output\", randn(seed + {}, {w}, {w}) * 0.1))), (\"feedforward\", ((\"up_weight\", randn(seed + {}, {w}, {f}) * 0.1), (\"up_bias\", zeros({f})), (\"down_weight\", randn(seed + {}, {f}, {w}) * 0.1), (\"down_bias\", zeros({w})))))),\n",a+1,a+2,a+3,a+4,a+5));
    }
    s.push_str(&format!("        (\"head\", ((\"weight\", randn(seed + {}, {w}, {v}) * 0.1), (\"bias\", zeros({v})))))\n\nfn {entry}(p: Params, ids: Tensor[i64, 1, {t}]) -> Tensor[f32, 1, {t}, {output_width}]:\n    let h0 = embedding(p.token_embedding, ids){}\n",2+c.blocks*6,if rope {""}else{" + p.position_embedding"}));
    for b in 0..c.blocks {
        let project = |name: &str| {
            format!(
                "transpose(reshape({}, 1, {t}, {h}, {d}), 1, 2)",
                matmul(c, &format!("n{b}"), &format!("p.block{b}.attention.{name}"))
            )
        };
        let q = project("query");
        let k = project("key");
        let value = project("value");
        let q = if rope {
            format!("rope({q}, 0, 10000.0)")
        } else {
            q
        };
        let k = if rope {
            format!("rope({k}, 0, 10000.0)")
        } else {
            k
        };
        s.push_str(&format!("    let n{b} = layer_norm(h{b})\n    let q{b} = {q}\n    let k{b} = {k}\n    let v{b} = {value}\n    let attended{b} = reshape(transpose(causal_attention(q{b}, k{b}, v{b}), 1, 2), 1, {t}, {w})\n    let r{b} = h{b} + {}\n    let f{b} = relu({} + p.block{b}.feedforward.up_bias)\n    let h{} = r{b} + {} + p.block{b}.feedforward.down_bias\n",matmul(c,&format!("attended{b}"),&format!("p.block{b}.attention.output")),matmul(c,&format!("layer_norm(r{b})"),&format!("p.block{b}.feedforward.up_weight")),b+1,matmul(c,&format!("f{b}"),&format!("p.block{b}.feedforward.down_weight"))));
    }
    if c.loss_chunk_size != 0 {
        s.push_str(&format!("    return layer_norm(h{})\n", c.blocks));
        s.push_str(&chunked_projection_source(
            c,
            "p.head.weight",
            Some("p.head.bias"),
        ));
        return s;
    }
    s.push_str(&format!("    return {} + p.head.bias\n\nfn loss(p: Params, ids: Tensor[i64, 1, {t}], labels: Tensor[i64, 1, {t}]) -> Tensor[f32]:\n    return cross_entropy(forward(p, ids), labels, -1)\n",matmul(c,&format!("layer_norm(h{})",c.blocks),"p.head.weight")));
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn long_context_is_bounded_before_attention_allocation() {
        let mut c = Config {
            architecture: Architecture::Rope,
            width: 8,
            heads: 2,
            context: 1024,
            ..Config::default()
        };
        validate(&c).unwrap();
        c.context = 2048;
        assert!(validate(&c).is_err());
        c.heads = 1;
        validate(&c).unwrap();
        c.vocab_size = 4096;
        assert!(validate(&c).is_err());
        c.context = 4;
        c.width = 6;
        c.heads = 2;
        assert!(validate(&c).is_err());
    }
}
