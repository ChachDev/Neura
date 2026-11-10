from model import loss, probabilities

fn main() -> unit:
    let training = data_batches("train.csv", "start,hello,neura,end", "next_start,next_hello,next_neura,next_end", 4)
    let validation = data_batches("validation.csv", "start,hello,neura,end", "next_start,next_hello,next_neura,next_end", 4)
    var p = (zeros(4, 4), zeros(4))
    var training_batches = 0
    for epoch in range(200):
        for batch in training:
            let (x, y) = batch
            let (value, gradients) = value_and_grad(loss, p, x, y)
            p = sgd(p, gradients, 0.5)
            training_batches = training_batches + 1
    assert(training_batches > 0)
    var validation_batches = 0
    for batch in validation:
        let (x, y) = batch
        let error = loss(p, x, y)
        assert(item(error) < 0.03)
        assert(item(mse(probabilities(p, x), y)) < 0.002)
        print("validation cross entropy:", error)
        validation_batches = validation_batches + 1
    assert(validation_batches > 0)
    save_tensors("model.safetensors", p)
    print("saved next-token model")
