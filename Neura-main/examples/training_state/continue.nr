from model import loss

fn main() -> unit:
    let x = tensor([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1], [0.1, 0.9]])
    let y = tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    let prototype = (zeros(2, 2), zeros(2))
    let (saved_p, saved_optimizer) = load_state("training.nstate", (prototype, adamw_init(prototype)))
    var p = saved_p
    var optimizer = saved_optimizer
    for step in range(20):
        let (value, gradients) = value_and_grad(loss, p, x, y)
        let (next_p, next_optimizer) = adamw(p, gradients, optimizer, 0.03)
        p = next_p
        optimizer = next_optimizer
    save_state("training.nstate", (p, optimizer))
    print("optimizer step")
    print(optimizer[2])
    print("loss on the four training rows")
    print(item(loss(p, x, y)))
