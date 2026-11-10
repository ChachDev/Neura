fn forward[B](p: (Tensor[f32, 2, 4], Tensor[f32, 4], Tensor[f32, 4, 1], Tensor[f32, 1]), x: Tensor[f32, B, 2]) -> Tensor[f32, B, 1]:
    return tanh(x @ p[0] + p[1]) @ p[2] + p[3]

fn loss[B](p: (Tensor[f32, 2, 4], Tensor[f32, 4], Tensor[f32, 4, 1], Tensor[f32, 1]), x: Tensor[f32, B, 2], y: Tensor[f32, B, 1]) -> Tensor[f32]:
    return mse(forward(p, x), y)
