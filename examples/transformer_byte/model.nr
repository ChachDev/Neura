# One causal Transformer block. Shapes are explicit because Neura has no type aliases yet.
fn initialize(seed: i64) -> ((str, Tensor[f32, 257, 8]), (str, Tensor[f32, 8, 8]), (str, ((str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]))), (str, ((str, Tensor[f32, 8, 16]), (str, Tensor[f32, 16]), (str, Tensor[f32, 16, 8]), (str, Tensor[f32, 8]))), (str, ((str, Tensor[f32, 8, 257]), (str, Tensor[f32, 257])))):
    return (
        ("token_embedding", randn(seed, 257, 8) * 0.2),
        ("position_embedding", randn(seed + 1, 8, 8) * 0.05),
        ("attention", (
            ("query", randn(seed + 2, 8, 8) * 0.35),
            ("key", randn(seed + 3, 8, 8) * 0.35),
            ("value", randn(seed + 4, 8, 8) * 0.35),
            ("output", randn(seed + 5, 8, 8) * 0.35)
        )),
        ("feedforward", (
            ("up_weight", randn(seed + 6, 8, 16) * 0.35),
            ("up_bias", zeros(16)),
            ("down_weight", randn(seed + 7, 16, 8) * 0.25),
            ("down_bias", zeros(8))
        )),
        ("head", (
            ("weight", randn(seed + 8, 8, 257) * 0.2),
            ("bias", zeros(257))
        ))
    )

fn forward(p: ((str, Tensor[f32, 257, 8]), (str, Tensor[f32, 8, 8]), (str, ((str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]))), (str, ((str, Tensor[f32, 8, 16]), (str, Tensor[f32, 16]), (str, Tensor[f32, 16, 8]), (str, Tensor[f32, 8]))), (str, ((str, Tensor[f32, 8, 257]), (str, Tensor[f32, 257])))), ids: Tensor[i64, 2, 8]) -> Tensor[f32, 2, 8, 257]:
    let encoded = embedding(p[0][1], ids) + p[1][1]
    let normalized = layer_norm(encoded)
    let q = normalized @ p[2][1][0][1]
    let k = normalized @ p[2][1][1][1]
    let v = normalized @ p[2][1][2][1]
    let attended = causal_attention(q, k, v) @ p[2][1][3][1]
    let residual = encoded + attended
    let hidden = relu(layer_norm(residual) @ p[3][1][0][1] + p[3][1][1][1])
    let transformed = hidden @ p[3][1][2][1] + p[3][1][3][1]
    return layer_norm(residual + transformed) @ p[4][1][0][1] + p[4][1][1][1]

fn loss(p: ((str, Tensor[f32, 257, 8]), (str, Tensor[f32, 8, 8]), (str, ((str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]))), (str, ((str, Tensor[f32, 8, 16]), (str, Tensor[f32, 16]), (str, Tensor[f32, 16, 8]), (str, Tensor[f32, 8]))), (str, ((str, Tensor[f32, 8, 257]), (str, Tensor[f32, 257])))), ids: Tensor[i64, 2, 8], labels: Tensor[i64, 2, 8]) -> Tensor[f32]:
    return cross_entropy(forward(p, ids), labels, -1)

# This file is fingerprinted, so architecture and optimizer changes reject old checkpoints.
fn update(p: ((str, Tensor[f32, 257, 8]), (str, Tensor[f32, 8, 8]), (str, ((str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]))), (str, ((str, Tensor[f32, 8, 16]), (str, Tensor[f32, 16]), (str, Tensor[f32, 16, 8]), (str, Tensor[f32, 8]))), (str, ((str, Tensor[f32, 8, 257]), (str, Tensor[f32, 257])))), gradients: ((str, Tensor[f32, 257, 8]), (str, Tensor[f32, 8, 8]), (str, ((str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]))), (str, ((str, Tensor[f32, 8, 16]), (str, Tensor[f32, 16]), (str, Tensor[f32, 16, 8]), (str, Tensor[f32, 8]))), (str, ((str, Tensor[f32, 8, 257]), (str, Tensor[f32, 257])))), state: (((str, Tensor[f32, 257, 8]), (str, Tensor[f32, 8, 8]), (str, ((str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]))), (str, ((str, Tensor[f32, 8, 16]), (str, Tensor[f32, 16]), (str, Tensor[f32, 16, 8]), (str, Tensor[f32, 8]))), (str, ((str, Tensor[f32, 8, 257]), (str, Tensor[f32, 257])))), ((str, Tensor[f32, 257, 8]), (str, Tensor[f32, 8, 8]), (str, ((str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]))), (str, ((str, Tensor[f32, 8, 16]), (str, Tensor[f32, 16]), (str, Tensor[f32, 16, 8]), (str, Tensor[f32, 8]))), (str, ((str, Tensor[f32, 8, 257]), (str, Tensor[f32, 257])))), i64)) -> (((str, Tensor[f32, 257, 8]), (str, Tensor[f32, 8, 8]), (str, ((str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]))), (str, ((str, Tensor[f32, 8, 16]), (str, Tensor[f32, 16]), (str, Tensor[f32, 16, 8]), (str, Tensor[f32, 8]))), (str, ((str, Tensor[f32, 8, 257]), (str, Tensor[f32, 257])))), (((str, Tensor[f32, 257, 8]), (str, Tensor[f32, 8, 8]), (str, ((str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]))), (str, ((str, Tensor[f32, 8, 16]), (str, Tensor[f32, 16]), (str, Tensor[f32, 16, 8]), (str, Tensor[f32, 8]))), (str, ((str, Tensor[f32, 8, 257]), (str, Tensor[f32, 257])))), ((str, Tensor[f32, 257, 8]), (str, Tensor[f32, 8, 8]), (str, ((str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]), (str, Tensor[f32, 8, 8]))), (str, ((str, Tensor[f32, 8, 16]), (str, Tensor[f32, 16]), (str, Tensor[f32, 16, 8]), (str, Tensor[f32, 8]))), (str, ((str, Tensor[f32, 8, 257]), (str, Tensor[f32, 257])))), i64)):
    return adamw(p, clip_grad_norm(gradients, 1.0), state, 0.02, 0.9, 0.999, 0.00000001, 0.01)
