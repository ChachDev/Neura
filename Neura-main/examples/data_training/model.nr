fn predict[B](p: (Tensor[f32, 2, 1], Tensor[f32, 1]), x: Tensor[f32, B, 2]) -> Tensor[f32, B, 1]:
    return x @ p[0] + p[1]

fn loss[B](p: (Tensor[f32, 2, 1], Tensor[f32, 1]), x: Tensor[f32, B, 2], y: Tensor[f32, B, 1]) -> Tensor[f32]:
    return mse(predict(p, x), y)
