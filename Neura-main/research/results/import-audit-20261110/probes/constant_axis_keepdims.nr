fn main() -> unit:
    let axis = 1
    let keep = true
    let x = tensor([[1.0, 3.0], [5.0, 7.0]])
    let y: Tensor[f32, 2, 1] = mean(x, axis=axis, keepdims=keep)
    assert(item(sum(y)) == 8.0)
    print("ok")
