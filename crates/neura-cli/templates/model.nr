fn initialize() -> (Tensor[f32, 2, 1], Tensor[f32, 1]):
    return (zeros(2, 1), zeros(1))

# v1, linear-regression ID, revision, AdamW, file row order, no RNG
fn contract() -> (i64, i64, i64, i64, i64, i64):
    return (1, 1001, 1, 1, 1, 0)

# learning rate, microbatch rows, microbatches/update, epochs, validation cap
fn recipe() -> (f32, i64, i64, i64, f32):
    return (0.08, 4, 1, 120, 0.000001)

fn columns() -> (str, str):
    return ("x1,x2", "y")

fn metric() -> str:
    return "validation MSE:"

fn predict[B](p: (Tensor[f32, 2, 1], Tensor[f32, 1]), x: Tensor[f32, B, 2]) -> Tensor[f32, B, 1]:
    return x @ p[0] + p[1]

fn loss[B](p: (Tensor[f32, 2, 1], Tensor[f32, 1]), x: Tensor[f32, B, 2], y: Tensor[f32, B, 1]) -> Tensor[f32]:
    return mse(predict(p, x), y)
