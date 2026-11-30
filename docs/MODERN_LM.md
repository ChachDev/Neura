# Modern decoder and explicit resource profiles

The opt-in modern architecture generates ordinary, editable Neura source. It uses learned RMSNorm gains (epsilon 1e-6), rotary positions, SwiGLU feedforward blocks, grouped-query attention (GQA), and an optional shared token/output embedding. Existing byte and RoPE projects keep their previous source and default configuration serialization.

Create a small project for software checks:

~~~text
neura lm new modern-demo --architecture modern --width 32 --heads 4 --kv-heads 1 --blocks 2 --context 32 --ffn-width 88 --tie-embeddings on
neura lm plan modern-demo --device portable-cpu --json
neura lm train modern-demo modern-run --device portable-cpu --steps 2
neura lm generate modern-run --device portable-cpu --prompt Neura --tokens 16
~~~

The portable-cpu selector runs the portable engine on the CPU. The commands above do not request a GPU. The lm plan command checks source and reports estimates without probing hardware or executing the model.

## Architecture choices

- --kv-heads defaults to the query-head count. It must divide --heads. Smaller values reduce key/value projection parameters and cache storage. The cache retains only KV heads. With --native-gqa on, portable attention consumes these compact heads directly; otherwise ordinary narrow/concat operations expand them at the attention boundary. The Candle implementation bounds its compatibility expansion before allocation.
- --ffn-width defaults to ceil((8 * width / 3) / 8) * 8 for Modern. This is configurable independently of model width.
- --tie-embeddings on reuses the non-padding rows of the input embedding as the output projection. It removes a separate width * vocab_size parameter matrix. It is one parameter leaf with gradients from both uses.
- All three options require --architecture modern. RoPE requires an even per-head width.
- The F32 Q/V LoRA workflow supports Modern, including compact value projections, tied output weights and preserved normalization gains. Rounded-BF16 LoRA remains unsupported.
- Full forward, batched inference, prefill and incremental decoding share the same Modern block generator. Sliding a full context still rebuilds the cache to preserve bounded-window semantics.

## Explicit resource limits

The default profile retains the previous logical limits: 4,194,304 elements per tensor, 2 billion cumulative tensor elements, 100 billion cumulative matrix-product work units, and 10 million interpreter steps per call. Defaults are omitted from serialized configurations, preserving old project identities.

The --resource-profile scalable preset selects:

| Limit | Value |
| --- | ---: |
| Elements per tensor | 268,435,456 |
| Cumulative tensor elements | 1,000,000,000,000 |
| Matrix-product work units | 1,000,000,000,000,000 |
| Interpreter steps | 100,000,000 |
| Declared tensor memory budget | 8,192 MiB |

Override individual limits with --max-tensor-elements, --max-total-elements, --max-matmul-work, --max-steps, and --memory-budget-mib. Explicit overrides win regardless of argument order. The selected limits are saved in config.json and used for initialization, updates, restore, evaluation, decoding and checkpoint operations.

Width is bounded to 2..16384, blocks to 1..128 and query heads to 1..128. Modern and explicitly configured RoPE contexts may reach 65536, subject to shape, source-size, arithmetic and storage checks. These upper bounds do not imply that their combination is feasible.

Before creating a project, Neura validates tensor sizes and known checkpoint/training-state storage. The training lower bound is 4 * all_parameters + 16 * trainable_parameters bytes; it excludes activation and temporary peaks. An explicitly declared budget below that bound is rejected. The portable engine also enforces its live tensor allocation budget. The Candle path uses the declared budget for preflight estimates; it does not measure total live allocations.

When a full attention score tensor would exceed the tensor limit, training and evaluation require portable-cpu or wgpu-resident:N, whose attention implementation streams scores. The quadratic arithmetic work is still charged. Dense output logits remain subject to the per-tensor cap. Opt-in [chunked loss](lm-chunked-loss.md) removes the full logits tensor from portable training; evaluation still checks its dense output separately.

## Storage and remaining limits

Gradient accumulation uses a local function per microbatch, so completed microbatch gradients leave scope instead of remaining in the update environment. The accumulator and the current microbatch still require memory.

Portable checkpoint restore streams tensors into the backend and validates the resulting typed state without initializing a second prototype model. This also applies to loading a frozen LoRA base. Existing source/config identities remain unchanged.

The Candle checkpoint payload contract remains 8 GiB. Portable checkpoints accept a larger explicitly declared memory budget as their payload cap (at least 8 GiB, at most 1 TiB); models with a training state above 8 GiB require a portable workflow. Format v2 remains compatible for checkpoints within the original bounds. BPE vocabulary supports up to 65536 tokens. The separate --corpus-profile scalable selects larger streaming data limits and a stateless window permutation; [data limits and sampling](lm-scalability.md) describe the bounded training sample and memory costs. Model weights, gradients and optimizer states remain F32, including when projection operands/results use rounded BF16. The resource preset does not add tensor paging, distributed training, activation recomputation, or sharded optimizer states. Chunked cross-entropy is separately selected with --loss-chunk-size and requires F32.

The lm plan report includes parameter counts, separate trainable/frozen counts, KV-cache bytes, configured limits and memory_fit_verified: false. Actual GPU availability, adapter binding limits, memory fit, numerical parity and performance still need hardware validation. No quality score is implied by architecture features or passing software tests.
