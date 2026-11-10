from model import initialize, predict

fn main() -> unit:
    let p = load_tensors("model.safetensors", initialize())
    let x = tensor([[0.25, -0.75], [-0.25, 0.75]])
    let output = predict(p, x)
    assert(item(mse(output, tensor([[0.25], [0.75]]))) < 0.000001)
    print("loaded model predictions:", output)
