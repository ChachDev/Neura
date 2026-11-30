//! Opt-in modern decoder. Training and inference share the same block emitter.
use super::{Architecture, Config, feedforward_width, kv_heads, matmul};

pub(crate) fn model_source(c: &Config) -> String {
    debug_assert_eq!(c.architecture, Architecture::Modern);
    let (w, t, v, f, k) = (
        c.width,
        c.context,
        c.vocab_size,
        feedforward_width(c),
        kv_heads(c) * (c.width / c.heads),
    );
    let mut s = format!(
        "# Generated modern decoder: RMSNorm, SwiGLU, RoPE, GQA; precision={:?}.\ntype Attention = ((\"query\", Tensor[f32, {w}, {w}]), (\"key\", Tensor[f32, {w}, {k}]), (\"value\", Tensor[f32, {w}, {k}]), (\"output\", Tensor[f32, {w}, {w}]))\ntype Feedforward = ((\"gate_weight\", Tensor[f32, {w}, {f}]), (\"up_weight\", Tensor[f32, {w}, {f}]), (\"down_weight\", Tensor[f32, {f}, {w}]))\ntype Block = ((\"attention_norm\", Tensor[f32, {w}]), (\"attention\", Attention), (\"feedforward_norm\", Tensor[f32, {w}]), (\"feedforward\", Feedforward))\ntype Params = ((\"token_embedding\", Tensor[f32, {}, {w}]), ",
        c.precision,
        v + 1
    );
    for b in 0..c.blocks {
        s.push_str(&format!("(\"block{b}\", Block), "));
    }
    s.push_str(&format!("(\"final_norm\", Tensor[f32, {w}])"));
    if !c.tie_embeddings {
        s.push_str(&format!(", (\"head\", Tensor[f32, {w}, {v}])"));
    }
    let projection = (1.0 / (w as f64).sqrt()) as f32;
    let residual = (1.0 / (2.0 * c.blocks as f64 * w as f64).sqrt()) as f32;
    let down = (1.0 / (2.0 * c.blocks as f64 * f as f64).sqrt()) as f32;
    s.push_str(&format!(")\n\nfn initialize(seed: i64) -> Params:\n    return ((\"token_embedding\", randn(seed, {}, {w}) * 0.02),\n",v+1));
    for b in 0..c.blocks {
        let a = 1 + 7 * b;
        s.push_str(&format!("        (\"block{b}\", ((\"attention_norm\", zeros({w}) + 1.0), (\"attention\", ((\"query\", randn(seed + {a}, {w}, {w}) * {projection:?}), (\"key\", randn(seed + {}, {w}, {k}) * {projection:?}), (\"value\", randn(seed + {}, {w}, {k}) * {projection:?}), (\"output\", randn(seed + {}, {w}, {w}) * {residual:?}))), (\"feedforward_norm\", zeros({w}) + 1.0), (\"feedforward\", ((\"gate_weight\", randn(seed + {}, {w}, {f}) * {projection:?}), (\"up_weight\", randn(seed + {}, {w}, {f}) * {projection:?}), (\"down_weight\", randn(seed + {}, {f}, {w}) * {down:?}))))),\n",a+1,a+2,a+3,a+4,a+5,a+6));
    }
    s.push_str(&format!("        (\"final_norm\", zeros({w}) + 1.0)"));
    if !c.tie_embeddings {
        s.push_str(&format!(
            ", (\"head\", randn(seed + {}, {w}, {v}) * {projection:?})",
            1 + 7 * c.blocks
        ));
    }
    if c.loss_chunk_size != 0 {
        s.push_str(&format!(")\n\nfn encode_hidden(p: Params, ids: Tensor[i64, 1, {t}]) -> Tensor[f32, 1, {t}, {w}]:\n"));
        s.push_str(&body(c, "1", &t.to_string(), false, false, true));
        s.push_str(&super::chunked_projection_source(c, &head(c), None));
        return s;
    }
    s.push_str(&format!(
        ")\n\nfn forward(p: Params, ids: Tensor[i64, 1, {t}]) -> Tensor[f32, 1, {t}, {v}]:\n"
    ));
    s.push_str(&body(c, "1", &t.to_string(), false, false, false));
    s.push_str(&format!("\nfn loss(p: Params, ids: Tensor[i64, 1, {t}], labels: Tensor[i64, 1, {t}]) -> Tensor[f32]:\n    return cross_entropy(forward(p, ids), labels, -1)\n"));
    s
}

pub(crate) fn inference_source(c: &Config) -> String {
    let (v, t, k, d) = (c.vocab_size, c.context, kv_heads(c), c.width / c.heads);
    let mut s =
        String::from("\n# Compact, immutable grouped-query KV cache.\ntype InferenceCache = (");
    for b in 0..c.blocks {
        s.push_str(&format!("(\"block{b}\", ((\"key\", Tensor[f32, 1, {k}, *, {d}]), (\"value\", Tensor[f32, 1, {k}, *, {d}]))),"));
    }
    s.push_str(")\n\n");
    s.push_str(&format!("fn infer_batch[B,T](p: Params, ids: Tensor[i64, B, T]) -> Tensor[f32, B, T, {v}]:\n    let tokens = dim(ids, 1)\n    assert(dim(ids, 0) > 0)\n    assert(tokens > 0)\n    assert(tokens <= {t})\n"));
    s.push_str(&body(c, "dim(ids, 0)", "tokens", false, false, false));
    s.push_str(&format!("\nfn infer_last[T](p: Params, ids: Tensor[i64, 1, T]) -> Tensor[f32, 1, 1, {v}]:\n    let tokens = dim(ids, 1)\n    assert(tokens > 0)\n    assert(tokens <= {t})\n"));
    s.push_str(&body(c, "1", "tokens", false, true, false));
    s.push_str(&format!("\nfn infer_prefill[T](p: Params, ids: Tensor[i64, 1, T]) -> (InferenceCache, Tensor[f32, 1, 1, {v}]):\n    let tokens = dim(ids, 1)\n    assert(tokens > 0)\n    assert(tokens <= {t})\n"));
    s.push_str(&body(c, "1", "tokens", true, true, false));
    s.push_str(&format!("\nfn infer_step(p: Params, cache: InferenceCache, ids: Tensor[i64, 1, 1], position: i64) -> (InferenceCache, Tensor[f32, 1, 1, {v}]):\n    assert(position > 0)\n    assert(position < {t})\n"));
    s.push_str(&body(c, "1", "1", true, false, false));
    s
}

/// Expand grouped keys only for the attention operation. Cache storage keeps KV
/// heads. A balanced concatenation avoids a linear chain of increasingly large
/// temporaries when the backend does not fuse grouped attention.
fn expand(c: &Config, name: &str) -> String {
    if kv_heads(c) == c.heads {
        return name.to_string();
    }
    fn tree(c: &Config, name: &str, start: usize, end: usize) -> String {
        if end - start == 1 {
            return format!("narrow({name}, 1, {}, 1)", start / (c.heads / kv_heads(c)));
        }
        let mid = start + (end - start) / 2;
        format!(
            "concat({}, {}, 1)",
            tree(c, name, start, mid),
            tree(c, name, mid, end)
        )
    }
    tree(c, name, 0, c.heads)
}

fn cache_value(c: &Config) -> String {
    let mut s = String::from("(");
    for b in 0..c.blocks {
        s.push_str(&format!(
            "(\"block{b}\", ((\"key\", k{b}), (\"value\", v{b}))),"
        ));
    }
    s.push(')');
    s
}

fn body(
    c: &Config,
    batch: &str,
    tokens: &str,
    cache: bool,
    last: bool,
    hidden_only: bool,
) -> String {
    let step = cache && !last;
    let (w, h, k, d) = (c.width, c.heads, kv_heads(c), c.width / c.heads);
    let offset = if step { "position" } else { "0" };
    let mut s = String::from("    let h0 = embedding(p.token_embedding, ids)\n");
    for b in 0..c.blocks {
        s.push_str(&format!(
            "    let n{b} = rms_norm(h{b}) * p.block{b}.attention_norm\n"
        ));
        for (name, heads, rope) in [("query", h, true), ("key", k, true), ("value", k, false)] {
            let projected = format!(
                "transpose(reshape({}, {batch}, {tokens}, {heads}, {d}), 1, 2)",
                matmul(c, &format!("n{b}"), &format!("p.block{b}.attention.{name}"))
            );
            let projected = if rope {
                format!("rope({projected}, {offset}, 10000.0)")
            } else {
                projected
            };
            let short = match name {
                "query" => "q",
                "key" => "k",
                _ => "v",
            };
            let prefix = if step && name != "query" { "next_" } else { "" };
            s.push_str(&format!("    let {prefix}{short}{b} = {projected}\n"));
        }
        if step {
            s.push_str(&format!("    assert(dim(cache.block{b}.key, 2) == position)\n    assert(dim(cache.block{b}.value, 2) == position)\n    let k{b} = concat(cache.block{b}.key, next_k{b}, 2)\n    let v{b} = concat(cache.block{b}.value, next_v{b}, 2)\n"));
        }
        if !c.native_gqa {
            s.push_str(&format!(
                "    let expanded_k{b} = {}\n    let expanded_v{b} = {}\n",
                expand(c, &format!("k{b}")),
                expand(c, &format!("v{b}"))
            ));
        }
        let attended = if c.native_gqa {
            let operation = if step {
                "grouped_attention"
            } else {
                "grouped_causal_attention"
            };
            format!("{operation}(q{b}, k{b}, v{b})")
        } else if step {
            // Attention itself stays f32, like causal_attention in full forward.
            let scale = (1.0 / (d as f64).sqrt()) as f32;
            s.push_str(&format!(
                "    let scores{b} = (q{b} @ transpose(expanded_k{b}, 2, 3)) * {scale:?}\n"
            ));
            format!("(softmax(scores{b}, -1) @ expanded_v{b})")
        } else {
            format!("causal_attention(q{b}, expanded_k{b}, expanded_v{b})")
        };
        s.push_str(&format!("    let attended{b} = reshape(transpose({attended}, 1, 2), {batch}, {tokens}, {w})\n    let r{b} = h{b} + {}\n    let m{b} = rms_norm(r{b}) * p.block{b}.feedforward_norm\n    let f{b} = silu({}) * {}\n    let h{} = r{b} + {}\n",
            matmul(c,&format!("attended{b}"),&format!("p.block{b}.attention.output")),
            matmul(c,&format!("m{b}"),&format!("p.block{b}.feedforward.gate_weight")),
            matmul(c,&format!("m{b}"),&format!("p.block{b}.feedforward.up_weight")),
            b+1,matmul(c,&format!("f{b}"),&format!("p.block{b}.feedforward.down_weight"))));
    }
    let hidden = if last {
        format!("narrow(h{}, 1, {tokens} - 1, 1)", c.blocks)
    } else {
        format!("h{}", c.blocks)
    };
    if hidden_only {
        s.push_str(&format!("    return rms_norm({hidden}) * p.final_norm\n"));
        return s;
    }
    let head = head(c);
    s.push_str(&format!(
        "    let normalized = rms_norm({hidden}) * p.final_norm\n    let logits = {}\n",
        matmul(c, "normalized", &head)
    ));
    if cache {
        s.push_str(&format!("    return ({}, logits)\n", cache_value(c)));
    } else {
        s.push_str("    return logits\n");
    }
    s
}

fn head(c: &Config) -> String {
    if c.tie_embeddings {
        format!(
            "transpose(narrow(p.token_embedding, 0, 0, {}))",
            c.vocab_size
        )
    } else {
        "p.head".into()
    }
}
