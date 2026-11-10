from model import loss, predict

fn main() -> unit:
    let training = data_batches("train.csv", "x1,x2", "y", 4)
    let validation = data_batches("validation.csv", "x1,x2", "y", 4)
    var p = (zeros(2, 1), zeros(1))
    for epoch in range(120):
        var training_batches = 0
        for batch in training:
            let (x, y) = batch
            let (value, gradients) = value_and_grad(loss, p, x, y)
            p = sgd(p, gradients, 0.08)
            training_batches = training_batches + 1
        assert(training_batches > 0, "Training data must contain at least one row")
    var validation_batches = 0
    for batch in validation:
        let (x, y) = batch
        let error = loss(p, x, y)
        assert(item(error) < 0.000001)
        print("validation MSE:", error)
        validation_batches = validation_batches + 1
    assert(validation_batches > 0, "Validation data must contain at least one row")
    save_tensors("model.safetensors", p)
    print("saved model:", p)
