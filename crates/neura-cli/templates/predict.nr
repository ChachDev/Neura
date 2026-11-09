from model import predict

fn main() -> unit:
    let p = load_tensors("model.safetensors", (zeros(2, 1), zeros(1)))
    let x = tensor([[0.25, -0.75], [-0.25, 0.75]])
    let output = predict(p, x)
    assert(item(mse(output, tensor([[0.25], [0.75]]))) < 0.000001)
    print("loaded model predictions:", output)
