fn project[B](x: Tensor[f32, B, 2], weights: Tensor[f32, 2, 1]) -> Tensor[f32, B, 1]:
    return x @ weights

fn main() -> unit:
    let x = tensor([[1.0, 2.0], [3.0, 4.0]])
    let weights = tensor([[2.0], [1.0]])
    let y = project(x, weights)
    print("projection:", y)
    assert(item(mse(y, tensor([[4.0], [10.0]]))) == 0.0)
