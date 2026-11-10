# Neura training project

A CPU regression project with streaming CSV batches and saved model weights.
Training fits `y = 2*x1 + x2 + 0.5` and checks held-out MSE below 0.000001.

From this directory:

```text
neura check .
neura run .
neura run predict.nr
```

`main.nr` holds the training loop. `train.csv` and `validation.csv` contain
separate training and validation rows. `model.nr` declares prediction and loss;
`value_and_grad` differentiates through their calls. Only one batch is loaded at
a time. The final partial batch is kept, and each epoch reopens the stream.
`data_batches` also reads TSV and JSONL/NDJSON with the same column selection;
changing the source format does not require a different training loop.
Training and validation must both contain rows; an empty input stops the program
before it saves or replaces model weights.

Training writes `model.safetensors` beside the source, replacing an older weight
file atomically. `predict.nr` loads those weights in a separate invocation and
checks its predictions. These are model weights for inference, not a complete
optimizer/RNG checkpoint for resuming training.

The directory entry point is `main.nr`. Imports resolve relative to each source
file and stay inside the entry directory. This project needs no Python, CUDA,
network service or external package. Neura is experimental; the language and
module rules may change.
