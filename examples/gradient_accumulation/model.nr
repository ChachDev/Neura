fn forward[B](p: (Tensor[f32, 2, 2], Tensor[f32, 2]), x: Tensor[f32, B, 2]) -> Tensor[f32, B, 2]:
    return x @ p[0] + p[1]

fn loss[B](p: (Tensor[f32, 2, 2], Tensor[f32, 2]), x: Tensor[f32, B, 2], y: Tensor[f32, B, 2]) -> Tensor[f32]:
    return cross_entropy(forward(p, x), y)
