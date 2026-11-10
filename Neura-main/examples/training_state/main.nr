from model import loss

fn main() -> unit:
    let x = tensor([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1], [0.1, 0.9]])
    let y = tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    var p = (randn(7, 2, 2) * 0.05, zeros(2))
    var optimizer = adamw_init(p)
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
