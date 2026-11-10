from model import initialize, predict

fn main() -> unit:
    let p = load_tensors("model.safetensors", initialize())
    print("loaded model predictions:", predict(p, tensor([[-0.75, -0.75], [-0.75, 0.75], [0.75, -0.75], [0.75, 0.75]])))
