# Neura training project

From this directory:

```text
neura check .
neura run .
neura run predict.nr
```

The default linear regression learns `y = 2*x1 + x2 + 0.5` and asserts validation
MSE below 0.000001. Training uses native autodiff, row-weighted gradient
accumulation and AdamW (beta1 0.9, beta2 0.999, epsilon 1e-8, weight decay 0).
`model.nr` owns initialization, exact parameter shapes, prediction, loss,
versioned model metadata, column selection and the recipe. Edit that file to
change the model. `main.nr` is the reusable trainer plus its default entry point;
the same trainer source also runs MLP regression and classification examples.
The six original project filenames and commands are retained.

`train.csv` and `validation.csv` contain separate rows. A microbatch is loaded at
a time, the last partial batch is kept, and every epoch reopens the data in file
row order. Accumulation weights mean gradients by row count and flushes the tail
before the next epoch. There is no shuffle, random initialization, dropout,
scheduler, augmentation or hidden RNG state in this recipe.

Training writes native `training.nstate` (model metadata, parameters, AdamW
moments/step, completed epochs and update-affecting settings) and inference
weights `model.safetensors` beside the source. The saved boundary is a completed
epoch with an empty accumulation window. A fresh `neura run .` starts again.

For a manual continuation, create `continue.nr` beside these files:

```neura
from main import fit, verify

fn main() -> unit:
    fit(true, 10)
    verify()
```

Then run `neura check continue.nr` and `neura run continue.nr`. Loading checks
native state structure/shapes and the trainer checks metadata and settings before
updates. Manual continuation replaces the local state and weights. It does not
detect same-shape edits to source/data unless the declared model revision changes.

For a journal integration, `fit_epoch(resume)` runs exactly one epoch and returns
`(completed_epochs, total_optimizer_updates, rows_per_epoch, pending_microbatches)`.
The last field is zero after an explicit accumulator flush/reset. A data prepass
checks the expected optimizer step against saved epochs before any resumed update.
The existing static checker also checks initialization/settings hooks through an
unused effect probe: IO, RNG, mutation and control flow in these hooks are outside
this pure straight-line model contract. The probe never runs during training.

For continuation with full source/data/settings and executable hash checks, use
the repository's `examples/custom-training/train.py` launcher, pointing its source
argument at this directory. It copies inputs into a new run and preserves its
parent. See `docs/custom-model-training.md` in the Neura repository for commands,
the exact contract and its limits. That optional launcher requires Python's
standard library; the three commands above require only Neura.

These examples continue successfully completed runs. They do not provide a
crash recovery journal or arbitrary-program/mid-epoch recovery. Native state and
inference weights are two separate writes. `neura check` never executes code;
data widths/nonempty batches and numerical state can still require runtime
guards (`guarded`), so a successful check is not a proof of arbitrary model
semantics. Imports stay within the entry directory. Neura is experimental.
