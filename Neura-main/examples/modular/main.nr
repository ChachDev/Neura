from models.mlp import forward, loss as objective

fn main() -> unit:
    let x = tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    let y = tensor([[-1.0], [1.0], [1.0], [-1.0]])
    var p = (tensor([[0.3, -0.5, 0.7, -0.2], [0.4, 0.6, -0.3, -0.7]]), tensor([0.1, -0.2, 0.05, 0.3]), tensor([[0.5], [-0.4], [0.2], [0.6]]), tensor([0.0]))
    print("initial MSE:", objective(p, x, y))
    for step in range(1500):
        let (value, gradients) = value_and_grad(objective, p, x, y)
        p = sgd(p, gradients, 0.1)
    let final_loss = objective(p, x, y)
    assert(item(final_loss) < 0.001)
    print("final MSE:", final_loss)
    print("predictions:", forward(p, x))
