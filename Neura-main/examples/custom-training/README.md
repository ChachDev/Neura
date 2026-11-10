# Two custom models, one Neura trainer

`regression/model.nr` defines a 2→3→1 tanh MLP with MSE;
`classification/model.nr` defines a 2→4→2 tanh MLP with cross-entropy. Their
`main.nr` files are byte-identical to the trainer embedded in `neura new`.
Initialization, shapes, objective and recipe live in each `model.nr`.

From the repository root, after the CPU build:

```powershell
python examples/custom-training/train.py examples/custom-training/classification target/trainer-chat/first --neura target/trainer-chat/debug/neura.exe --epochs 1
python examples/custom-training/train.py examples/custom-training/classification target/trainer-chat/second --neura target/trainer-chat/debug/neura.exe --epochs 1 --resume target/trainer-chat/first
python examples/custom-training/train.py examples/custom-training/classification target/trainer-chat/full --neura target/trainer-chat/debug/neura.exe --verify
& './target/trainer-chat/debug/neura.exe' run target/trainer-chat/full/predict.nr
```

Use new output paths. Replace `classification` with `regression` for the other
model. The optional Python launcher only checks/copies inputs and invokes Neura;
it binds every input file, executable and native state to a completed-run receipt.
All training runs in `.nr` using native autodiff/accumulation/AdamW/state builtins.

Direct commands also work: `neura run <model-dir>` trains the default 200 epochs
and checks validation. `train.nr` starts one epoch, `continue.nr` adds one,
`reference.nr` starts two, and `predict.nr` loads inference weights in a new
process. These direct commands replace local artifacts and only compare native
metadata/settings; use separate copies for comparison or the inventory launcher
to reject same-shape changes to source/data.

`epoch.nr` runs exactly one fresh epoch through `fit_epoch(false)`;
`next_epoch.nr` runs one more with `fit_epoch(true)`. The adapter returns
`(completed_epochs, total_optimizer_updates, rows_per_epoch, pending_microbatches)`:
`(1, 2, 9, 0)` then `(2, 4, 9, 0)` for these examples. Native state remains v1.
The trainer checks expected optimizer steps against a read-only data prepass
before resume, then checks consumed rows/updates and an empty accumulator.

The existing checker also checks model initialization/settings hooks through an
unused effect probe. IO, RNG and control-flow effects in these hooks are rejected
before execution; no extra gradient call runs during training. This intentionally
restricts hooks to the pure straight-line subset supported by the checker.

The fixtures use fixed literals, CSV row order and no RNG/shuffle. Batch rows are
4+4+1; accumulation 2 produces updates for 8 and 1 rows each epoch. Only flushed
epoch boundaries are saved. This is completed-run continuation, not a recovery
journal, text-run integration, or a proof for arbitrary models.

See [the full contract, limits and integration handoff](../../docs/custom-model-training.md)
and run `python scripts/verify_custom_trainer.py --neura target/trainer-chat/debug/neura.exe`
for independent numerical and separate-process restart checks.
