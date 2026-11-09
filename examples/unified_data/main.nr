# The same native training program reads CSV, TSV and JSONL.
fn loss[B](p: (Tensor[f32, 2, 1], Tensor[f32, 1]), x: Tensor[f32, B, 2], y: Tensor[f32, B, 1]) -> Tensor[f32]:
    return mse(x @ p[0] + p[1], y)

fn train(path: str) -> (Tensor[f32, 2, 1], Tensor[f32, 1]):
    let rows = data_batches(path, "x1,x2", "y", 4)
    var p = (zeros(2, 1), zeros(1))
    for epoch in range(120):
        for batch in rows:
            let (x, y) = batch
            let (value, gradients) = value_and_grad(loss, p, x, y)
            p = sgd(p, gradients, 0.08)
    return p

fn main() -> unit:
    let csv = train("train.csv")
    let tsv = train("train.tsv")
    let jsonl = train("train.jsonl")
    assert(item(mse(csv[0], tsv[0])) < 0.0000000001)
    assert(item(mse(csv[1], tsv[1])) < 0.0000000001)
    assert(item(mse(csv[0], jsonl[0])) < 0.0000000001)
    assert(item(mse(csv[1], jsonl[1])) < 0.0000000001)
    let x = tensor([[0.5, 0.25], [-0.5, 0.75]])
    let y = tensor([[1.75], [0.25]])
    assert(item(loss(csv, x, y)) < 0.000001)
    print("CSV, TSV and JSONL train the same model:", csv)
