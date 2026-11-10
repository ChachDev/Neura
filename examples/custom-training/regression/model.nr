# Fixed literal initialization: no RNG, shuffle, dropout or scheduler.
fn initialize() -> (Tensor[f32, 2, 3], Tensor[f32, 3], Tensor[f32, 3, 1], Tensor[f32, 1]):
    return (tensor([[0.3, -0.5, 0.7], [0.4, 0.6, -0.3]]), tensor([0.1, -0.2, 0.05]), tensor([[0.5], [-0.4], [0.2]]), tensor([0.0]))

# version, model ID, revision, AdamW, file row order, no RNG
fn contract() -> (i64, i64, i64, i64, i64, i64):
    return (1, 2001, 1, 1, 1, 0)

fn recipe() -> (f32, i64, i64, i64, f32):
    return (0.03, 4, 2, 200, 0.01)

fn columns() -> (str, str):
    return ("x1,x2", "y")

fn metric() -> str:
    return "validation MSE:"

fn predict[B](p: (Tensor[f32, 2, 3], Tensor[f32, 3], Tensor[f32, 3, 1], Tensor[f32, 1]), x: Tensor[f32, B, 2]) -> Tensor[f32, B, 1]:
    return tanh(x @ p[0] + p[1]) @ p[2] + p[3]

fn loss[B](p: (Tensor[f32, 2, 3], Tensor[f32, 3], Tensor[f32, 3, 1], Tensor[f32, 1]), x: Tensor[f32, B, 2], y: Tensor[f32, B, 1]) -> Tensor[f32]:
    return mse(predict(p, x), y)
