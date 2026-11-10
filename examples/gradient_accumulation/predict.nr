from model import forward

fn main() -> unit:
    let p = load_tensors("model.safetensors", (zeros(2, 2), zeros(2)))
    let x = tensor([[1.0, 0.2], [-0.7, 1.0], [0.3, -0.9]])
    print(forward(p, x))
