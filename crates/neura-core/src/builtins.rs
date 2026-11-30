//! Shared builtin names and effects for name resolution and autodiff validation.

pub fn is_builtin(name: &str) -> bool {
    allowed_in_grad(name)
        || matches!(
            name,
            "dim"
                | "count_valid"
                | "grad_accum_init"
                | "grad_accum_add"
                | "grad_accum_mean"
                | "save_state"
                | "load_state"
                | "print"
                | "assert"
                | "assert_finite"
                | "emit_metric"
                | "range"
                | "item"
                | "csv_batches"
                | "data_batches"
                | "save_tensors"
                | "load_tensors"
                | "save_checkpoint"
                | "load_checkpoint"
                | "fingerprint"
                | "sgd"
                | "value_and_grad"
                | "randn"
                | "adamw_init"
                | "adamw"
                | "clip_grad_norm"
                | "token_batch"
                | "token_count"
                | "tokenize"
                | "decode_tokens"
        )
}

pub fn allowed_in_grad(name: &str) -> bool {
    matches!(
        name,
        "tensor"
            | "tensor_i64"
            | "zeros"
            | "reshape"
            | "transpose"
            | "narrow"
            | "concat"
            | "sum"
            | "mean"
            | "softmax"
            | "log_softmax"
            | "tanh"
            | "relu"
            | "mse"
            | "stop_gradient"
            | "f32"
            | "embedding"
            | "cross_entropy"
            | "linear_cross_entropy"
            | "layer_norm"
            | "rms_norm"
            | "silu"
            | "causal_attention"
            | "grouped_attention"
            | "grouped_causal_attention"
            | "matmul_bf16"
            | "rope"
    )
}
