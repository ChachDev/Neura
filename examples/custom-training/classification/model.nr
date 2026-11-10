# Fixed literal initialization: no RNG, shuffle, dropout or scheduler.
fn initialize() -> (Tensor[f32, 2, 4], Tensor[f32, 4], Tensor[f32, 4, 2], Tensor[f32, 2]):
    return (tensor([[0.3, -0.5, 0.7, -0.2], [0.4, 0.6, -0.3, -0.7]]), tensor([0.1, -0.2, 0.05, 0.3]), tensor([[0.5, -0.2], [-0.4, 0.3], [0.2, -0.5], [0.6, 0.1]]), tensor([0.0, 0.0]))

# version, model ID, revision, AdamW, file row order, no RNG
fn contract() -> (i64, i64, i64, i64, i64, i64):
    return (1, 2002, 1, 1, 1, 0)

fn recipe() -> (f32, i64, i64, i64, f32):
    return (0.03, 4, 2, 200, 0.04)

fn columns() -> (str, str):
    return ("x1,x2", "y0,y1")

fn metric() -> str:
    return "validation cross entropy:"

fn predict[B](p: (Tensor[f32, 2, 4], Tensor[f32, 4], Tensor[f32, 4, 2], Tensor[f32, 2]), x: Tensor[f32, B, 2]) -> Tensor[f32, B, 2]:
    return tanh(x @ p[0] + p[1]) @ p[2] + p[3]

fn loss[B](p: (Tensor[f32, 2, 4], Tensor[f32, 4], Tensor[f32, 4, 2], Tensor[f32, 2]), x: Tensor[f32, B, 2], y: Tensor[f32, B, 2]) -> Tensor[f32]:
    return cross_entropy(predict(p, x), y)
