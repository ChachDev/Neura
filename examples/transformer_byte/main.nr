from model import initialize, loss, update

fn main() -> unit:
    let identity = ("byte-tokenizer-v1.seq8.batch2.example-v1", fingerprint("model.nr"), fingerprint("corpus.txt"))
    let sequences = (token_count("corpus.txt") + 6) / 8
    assert(sequences > 0)
    let probe = token_batch("corpus.txt", 8, 2, 7, 0)
    var p = initialize(42)
    var optimizer = adamw_init(p)
    var step = 0
    var epoch = 0
    let seed = 2026
    var cursor = 0
    let initial_loss = item(loss(p, probe[0], probe[1]))
    emit_metric("initial_probe_loss", initial_loss, step)
    for iteration in range(32):
        let (ids, labels, next_cursor) = token_batch("corpus.txt", 8, 2, seed + epoch, cursor)
        let (value, gradients) = value_and_grad(loss, p, ids, labels)
        let (next, next_optimizer) = update(p, gradients, optimizer)
        p = next
        optimizer = next_optimizer
        step = step + 1
        cursor = next_cursor
        if cursor >= sequences:
            cursor = 0
            epoch = epoch + 1
        emit_metric("train_loss_before_update", item(value), step)
    let final_loss = item(loss(p, probe[0], probe[1]))
    assert(final_loss < initial_loss, "The fixed training probe must improve")
    assert(optimizer[2] == step)
    assert_finite(p)
    emit_metric("probe_loss", final_loss, step)
    save_checkpoint("checkpoint.neura.json", (identity, p, optimizer, step, epoch, seed, cursor, initial_loss))
    save_tensors("model.safetensors", p)
    print("checkpoint step:", step, "epoch:", epoch, "cursor:", cursor)
