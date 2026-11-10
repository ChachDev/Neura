from model import initialize, loss, update

fn main() -> unit:
    let identity = ("byte-tokenizer-v1.seq8.batch2.example-v1", fingerprint("model.nr"), fingerprint("corpus.txt"))
    let sequences = (token_count("corpus.txt") + 6) / 8
    assert(sequences > 0)
    let probe = token_batch("corpus.txt", 8, 2, 7, 0)
    let initial_parameters = initialize(42)
    let prototype = (identity, initial_parameters, adamw_init(initial_parameters), 0, 0, 2026, 0, 0.0)
    let restored = load_checkpoint("checkpoint.neura.json", prototype)
    var p = restored[1]
    var optimizer = restored[2]
    var step = restored[3]
    var epoch = restored[4]
    let seed = restored[5]
    var cursor = restored[6]
    let initial_loss = restored[7]
    assert(step >= 0 and epoch >= 0 and cursor >= 0 and cursor < sequences)
    assert(optimizer[2] == step)
    print("resumed checkpoint step:", step, "epoch:", epoch, "cursor:", cursor)
    for iteration in range(16):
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
