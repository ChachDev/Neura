# Fixed XOR dataset and asymmetric initial weights; CPU f32, no ambient RNG.
fn forward[B](p: (Tensor[f32, 2, 4], Tensor[f32, 4], Tensor[f32, 4, 1], Tensor[f32, 1]), x: Tensor[f32, B, 2]) -> Tensor[f32, B, 1]:
    return tanh(x @ p[0] + p[1]) @ p[2] + p[3]

fn loss[B](p: (Tensor[f32, 2, 4], Tensor[f32, 4], Tensor[f32, 4, 1], Tensor[f32, 1]), x: Tensor[f32, B, 2], y: Tensor[f32, B, 1]) -> Tensor[f32]:
    return mse(forward(p, x), y)

fn main() -> unit:
    let x = tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    let y = tensor([[-1.0], [1.0], [1.0], [-1.0]])
    var p = (tensor([[0.3, -0.5, 0.7, -0.2], [0.4, 0.6, -0.3, -0.7]]), tensor([0.1, -0.2, 0.05, 0.3]), tensor([[0.5], [-0.4], [0.2], [0.6]]), tensor([0.0]))
    print("initial MSE:", loss(p, x, y))
    for step in range(1500):
        let (value, gradients) = value_and_grad(loss, p, x, y)
        p = sgd(p, gradients, 0.1)
    let final_loss = loss(p, x, y)
    assert(item(final_loss) < 0.001)
    print("final MSE:", final_loss)
    print("predictions:", forward(p, x))
