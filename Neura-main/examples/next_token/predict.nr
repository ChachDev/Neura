from model import probabilities

fn main() -> unit:
    let p = load_tensors("model.safetensors", (zeros(4, 4), zeros(4)))
    let contexts = tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    let expected = tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]])
    let prediction = probabilities(p, contexts)
    assert(item(mse(prediction, expected)) < 0.002)
    print("columns: <start>, hello, neura, <end>")
    print("next-token probabilities:", prediction)
