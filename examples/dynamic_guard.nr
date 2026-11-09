fn product(x: Tensor[f32, 2, *], w: Tensor[f32, *, 1]) -> Tensor[f32, 2, 1]:
    return x @ w

fn main() -> unit:
    var x: Tensor[f32, 2, *] = zeros(2, 3)
    if true:
        x = zeros(2, 3)
    else:
        x = zeros(2, 5)
    let w = zeros(4, 1)
    print(product(x, w))
