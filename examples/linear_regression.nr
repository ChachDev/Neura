fn loss[B](p: (Tensor[f32, 1, 1], Tensor[f32, 1]), x: Tensor[f32, B, 1], y: Tensor[f32, B, 1]) -> Tensor[f32]:
    return mse(x @ p[0] + p[1], y)

fn main() -> unit:
    let x = tensor([[-1.0], [-0.5], [0.0], [0.5], [1.0]])
    let y = tensor([[-1.0], [0.0], [1.0], [2.0], [3.0]])
    var params = (tensor([[0.0]]), tensor([0.0]))
    print("initial loss:", loss(params, x, y))
    for step in range(200):
        let (value, gradients) = value_and_grad(loss, params, x, y)
        params = sgd(params, gradients, 0.1)
    let final_loss = loss(params, x, y)
    assert(item(final_loss) < 0.000001)
    print("final loss:", final_loss)
    print("weight, bias:", params)
