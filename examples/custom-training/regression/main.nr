# Reusable trainer v1. This file is identical for all custom-model examples.
# It is also the default entry point, preserving the six-file `neura new` API.
from model import initialize, loss, contract, recipe, columns, metric

# Check every model hook through the existing transitive differentiated subset.
# These functions are never invoked by training; `check` visits all functions.
# The sentinel gives value_and_grad a fixed scalar prototype without requiring
# model-specific parameter types or executing a dummy training operation.
fn _model_effect_probe(sentinel: Tensor[f32]) -> Tensor[f32]:
    let initial = initialize()
    let metadata: (i64, i64, i64, i64, i64, i64) = contract()
    let settings: (f32, i64, i64, i64, f32) = recipe()
    let selected: (str, str) = columns()
    let label: str = metric()
    return sentinel

fn _check_model_effects() -> unit:
    let (value, gradient) = value_and_grad(_model_effect_probe, zeros())

# This is the execution adapter, not a checkpoint publisher. Native state stays
# v1; the tuple result is (epochs, total updates, rows/epoch, pending batches).
fn _fit(resume: bool, epochs: i64) -> (i64, i64, i64, i64):
    let metadata: (i64, i64, i64, i64, i64, i64) = contract()
    # version, model ID, model revision, AdamW, file row order, no RNG
    assert(metadata[0] == 1)
    assert(metadata[1] > 0)
    assert(metadata[2] > 0)
    assert(metadata[3] == 1)
    assert(metadata[4] == 1)
    assert(metadata[5] == 0)
    let (lr, batch_size, accumulation_steps, default_epochs, max_loss) = recipe()
    assert(lr > 0.0)
    assert(batch_size > 0)
    assert(accumulation_steps > 0)
    assert(epochs >= 0)
    let selected = columns()
    let training = data_batches("train.csv", selected[0], selected[1], batch_size)
    # Dataset iteration reopens the file. Count the deterministic plan without
    # gradients before loading or accepting a resume boundary, even for epochs 0.
    var rows_per_epoch = 0
    var batches_per_epoch = 0
    for batch in training:
        let (x, y) = batch
        rows_per_epoch = rows_per_epoch + dim(x, 0)
        batches_per_epoch = batches_per_epoch + 1
    assert(rows_per_epoch > 0)
    assert(batches_per_epoch > 0)
    let updates_per_epoch = (batches_per_epoch - 1) / accumulation_steps + 1
    var p = initialize()
    var optimizer = adamw_init(p)
    var completed_epochs = 0
    if resume:
        let saved = load_state("training.nstate", (metadata, p, optimizer, 0, tensor([lr]), batch_size, accumulation_steps))
        # load_state checks structure/shapes, not integer/scalar values.
        assert(saved[0][0] == metadata[0])
        assert(saved[0][1] == metadata[1])
        assert(saved[0][2] == metadata[2])
        assert(saved[0][3] == metadata[3])
        assert(saved[0][4] == metadata[4])
        assert(saved[0][5] == metadata[5])
        assert(saved[3] >= 0)
        assert(saved[2][2] >= 0)
        assert(saved[2][2] == saved[3] * updates_per_epoch)
        assert(item(sum(saved[4])) == lr)
        assert(saved[5] == batch_size)
        assert(saved[6] == accumulation_steps)
        p = saved[1]
        optimizer = saved[2]
        completed_epochs = saved[3]
    for epoch in range(epochs):
        var accumulator = grad_accum_init(p)
        var microbatches = 0
        var rows = 0
        var batches = 0
        let previous_updates = optimizer[2]
        for batch in training:
            let (x, y) = batch
            let (value, gradients) = value_and_grad(loss, p, x, y)
            accumulator = grad_accum_add(accumulator, gradients, dim(x, 0))
            microbatches = microbatches + 1
            rows = rows + dim(x, 0)
            batches = batches + 1
            if microbatches == accumulation_steps:
                let mean_gradient = grad_accum_mean(accumulator)
                let (next_p, next_optimizer) = adamw(p, mean_gradient, optimizer, lr, 0.9, 0.999, 0.00000001, 0.0)
                p = next_p
                optimizer = next_optimizer
                # neura-custom-update-v1
                accumulator = grad_accum_init(p)
                microbatches = 0
        if microbatches > 0:
            let mean_gradient = grad_accum_mean(accumulator)
            let (next_p, next_optimizer) = adamw(p, mean_gradient, optimizer, lr, 0.9, 0.999, 0.00000001, 0.0)
            p = next_p
            optimizer = next_optimizer
            # neura-custom-update-v1
            accumulator = grad_accum_init(p)
            microbatches = 0
        assert(rows == rows_per_epoch)
        assert(batches == batches_per_epoch)
        assert(optimizer[2] == previous_updates + updates_per_epoch)
        assert(microbatches == 0)
        assert(accumulator[1] == 0)
        completed_epochs = completed_epochs + 1
        assert(optimizer[2] == completed_epochs * updates_per_epoch)
    # Only completed epochs with a flushed accumulation window are saved.
    save_state("training.nstate", (metadata, p, optimizer, completed_epochs, tensor([lr]), batch_size, accumulation_steps))
    save_tensors("model.safetensors", p)
    print("completed epochs:", completed_epochs)
    print("optimizer updates:", optimizer[2])
    print("saved model:", p)
    return (completed_epochs, optimizer[2], rows_per_epoch, 0)

fn fit(resume: bool, epochs: i64) -> unit:
    let boundary = _fit(resume, epochs)

fn fit_epoch(resume: bool) -> (i64, i64, i64, i64):
    return _fit(resume, 1)

fn verify() -> unit:
    let p = load_tensors("model.safetensors", initialize())
    let selected = columns()
    let settings = recipe()
    let validation = data_batches("validation.csv", selected[0], selected[1], settings[1])
    var rows = 0
    for batch in validation:
        let (x, y) = batch
        let error = loss(p, x, y)
        assert(item(error) < settings[4])
        rows = rows + dim(x, 0)
        print(metric(), error)
    assert(rows > 0)

fn main() -> unit:
    let settings = recipe()
    fit(false, settings[3])
    verify()
