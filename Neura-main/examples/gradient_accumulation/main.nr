from model import loss

fn main() -> unit:
    let training = csv_batches("train.csv", "x0,x1", "y0,y1", 4)
    var p = (randn(7, 2, 2) * 0.05, zeros(2))
    var optimizer = adamw_init(p)
    for epoch in range(2):
        var accumulator = grad_accum_init(p)
        var microbatches = 0
        for batch in training:
            let (x, y) = batch
            let (value, gradients) = value_and_grad(loss, p, x, y)
            accumulator = grad_accum_add(accumulator, gradients, dim(x, 0))
            microbatches = microbatches + 1
            if microbatches == 3:
                let mean = grad_accum_mean(accumulator)
                let (next_p, next_optimizer) = adamw(p, mean, optimizer, 0.03)
                p = next_p
                optimizer = next_optimizer
                accumulator = grad_accum_init(p)
                microbatches = 0
        if microbatches > 0:
            let mean = grad_accum_mean(accumulator)
            let (next_p, next_optimizer) = adamw(p, mean, optimizer, 0.03)
            p = next_p
            optimizer = next_optimizer
    save_state("training.nstate", (p, optimizer))
    save_tensors("model.safetensors", p)
    print("optimizer updates")
    print(optimizer[2])
