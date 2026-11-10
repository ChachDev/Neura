# Vocabulary order: <start>, hello, neura, <end>.
# One-hot inputs/targets keep this example within the current f32 language.
fn logits[B](p: (Tensor[f32, 4, 4], Tensor[f32, 4]), x: Tensor[f32, B, 4]) -> Tensor[f32, B, 4]:
    return x @ p[0] + p[1]

fn probabilities[B](p: (Tensor[f32, 4, 4], Tensor[f32, 4]), x: Tensor[f32, B, 4]) -> Tensor[f32, B, 4]:
    return softmax(logits(p, x), -1)

fn loss[B](p: (Tensor[f32, 4, 4], Tensor[f32, 4]), x: Tensor[f32, B, 4], y: Tensor[f32, B, 4]) -> Tensor[f32]:
    # Mean categorical cross entropy for one-hot (or normalized soft) labels.
    return -mean(sum(y * log_softmax(logits(p, x), -1), -1))
