# Neura: от небольших моделей к большим

> Обновление 11 ноября 2026: ограничения и результаты ниже описывают исходную
> версию исследования, а не текущий набор операций. В коде уже есть i64-тензоры,
> embedding, осевые reductions, batched matmul, causal attention, masked CE,
> именованные деревья параметров, aliases и доступ к полям. Новый workflow `lm`
> связывает CPU-обучение, оценку, генерацию и восстановление по update.
> [Бинарные checkpoint v2](binary-checkpoints.md) имеют отдельные пределы;
> старые `.nstate` и `model train` сохраняют свои ограничения. Новая проверка
> NVIDIA, mixed precision и распределённое обучение остаются отдельной работой.

Дата исследования: 10 ноября 2026 года. Это архитектурное решение и план приёмки, а не заявление о поддержке перечисленных возможностей. Текущий executable и новые результаты проверки фиксируются в [отчёте аудита](../research/results/scalability-audit-20261110/audit.json). Основной [план развития](development-roadmap.md) сохраняет собственные критерии готовности.

## Решение

Развивать **один язык и контракт обучения с несколькими исполнителями**. Определение модели, параметры, loss, данные и проверяемая цель обучения принадлежат Neura. Способ размещения и выполнения вычислений выбирается отдельным планом: локальный reference executor, производительный native GPU executor, позднее ограниченный адаптер распределённого executor. Поддержка определяется сочетанием операции, dtype, backward, формы, устройства и checkpoint, а не числом параметров в рекламном описании.

Для маленькой модели сохраняется локальный запуск без Python, сети и кластера. Большой запуск может потребовать отдельный Linux executor и соответствующее оборудование. Наличие такого адаптера не означает, что текущий Candle runtime приобрёл FSDP или что любой `.nr` автоматически переносим.

```mermaid
flowchart TD
    A[Модель и обучение на Neura] --> B[Проверка типов, форм и эффектов]
    B --> C[Версионируемый Tensor IR и контракт состояния]
    C --> D[План ресурсов и проверка возможностей executor]
    D --> E[Локальный reference CPU/CUDA]
    D --> F[Native GPU с resident state]
    D --> G[Опциональный distributed adapter]
    E --> H[Метрики, provenance и checkpoint manifest]
    F --> H
    G --> H
```

IR, planner и новые executors на этой схеме ещё предстоит реализовать. Текущий путь — checker → интерпретатор → Candle.

## Что было подтверждено на момент исходного исследования

Два направления объединены: `model train/resume/recover` работают с editable `model.nr`, одинаковым trainer и общим журналом text/custom. Forward, loss, gradients, accumulation и AdamW исполняет `.nr`. Родительские артефакты сохраняются; commit происходит после полной эпохи с пустым accumulator. Незавершённая эпоха повторяется.

[Последний интеграционный отчёт](../research/results/custom-trainer/recovery-delivery.json) относится к CPU executable `target/trainer-chat/release/neura.exe` с SHA-256 `b7912370e5abe6b3cf4203435fa3de5a5cd5fff65b2256b63cabe3d5f727b5fc`: 353 release tests, 56 независимых custom recovery и 47 text recovery checks. Это историческая привязка; текущую перепроверку и любые последующие изменения смотреть в отчёте настоящего аудита. Численные примеры имеют 13 и 22 параметра и 9 train rows: они подтверждают механизм, а не производительность на реальной большой модели.

Новые возможности пока не перенесены в `dist`: там прежние CPU/CUDA executables. Старые CUDA acceptance нельзя переносить на новую интеграцию. Повторный аудит также выявил `Access denied / os error 5` в Windows I/O: полная матрица не считается чистой, пока причина и повторные результаты не отражены отдельно.

## Границы исходной версии (исторические)

| Ограничение | Следствие | Источник в проекте |
| --- | --- | --- |
| Только Tensor f32, `@` rank 2; нет integer token IDs, embedding/gather, axis reductions, masks и batched attention | Даже маленький Transformer ещё требует расширения семантики языка | `crates/neura-core/src/check.rs`, `crates/neura-runtime/src/interpreter.rs` |
| Один Tensor ≤ 4 194 304 элементов | Не проходит, например, embedding `[32000,4096]`: 131 072 000 элементов / 500 MiB f32 | `interpreter.rs`, `MAX_TENSOR_ELEMENTS` |
| Native state суммарно ≤ 4 194 304 Tensor-элементов, файл ≤ 64 MiB | Custom AdamW probe требует `3P+2 ≤ 4 194 304`, то есть **P ≤ 1 398 100**; это верхняя граница формата, не обещание успешного обучения такой модели | `state.rs`, `custom_model_state.rs::validate_contract` |
| State ≤ 1024 leaves, probe требует `3L+13 ≤ 1024` | Не более 337 parameter leaves в данном контракте; большие модели требуют именованной структуры и другого хранения | `custom_model_state.rs` |
| Один ExecutionSession содержит один Device | Нет коллективных операций, process groups и распределения модели | `device.rs` |
| Workflow ограничивает обычный файл 8 MiB, inventory 74 файла / 256 entries | Streaming data builtin сам по себе не делает model workflow пригодным для огромного dataset | `text_workflow.rs`, `checkpoint_journal.rs` |
| `max_total_elements` и work counters накопительные | Это предел работы/логических элементов, а не измерение RAM/VRAM | `neura-runtime/src/lib.rs`, `training.rs` |

Существующие границы нельзя просто выключить. Например, finite-mask reduction использует U32 sum, корректность которого опирается на ограниченный размер Tensor. Более высокий предел требует проверки индексации, integer overflow, размерностей, allocator и валидаторов всех форматов.

## Три разных задачи пользователя

| Задача | Что должно быть удобно | Что нужно для масштаба |
| --- | --- | --- |
| Обучить небольшую собственную модель с нуля | Один понятный `.nr` проект, CPU по умолчанию, явные данные/validation, предсказание в новом процессе | Низкая служебная стоимость и надёжная диагностика |
| Дообучить большую pretrained модель | Зафиксировать архитектуру, base weights, tokenizer и выбрать full / LoRA / QLoRA | BF16, activation recomputation, frozen/trainable ownership, потоковая загрузка и adapter checkpoints |
| Полностью обучать огромную модель | Та же модель/loss/data semantics, явный план устройств и recovery | Sharding состояния, распределённое исполнение, communication overlap, долговременные checkpoints, реальные cluster acceptance |

Inference — ещё один отдельный режим. Загрузка quantized weights для inference не доказывает возможность backward или обучения. «Универсальный» означает единый понятный интерфейс для поддержанного сценария, с точным отказом для неподдержанного.

## Память: считать конкретный режим

Пусть P — число всех параметров, T — число trainable параметров. Для простого полного f32 AdamW нижний логический набор — параметры `4P`, gradients `4P`, два момента `8P`: **16P bytes**. Это не peak: отдельно нужны activations, accumulation, временные обновления, allocator/workspace, data buffers и при distributed — communication buffers. В нынешнем immutable runtime новые p/m/v и AD copies могут жить одновременно со старыми.

| Параметры | Только BF16 веса, GB | F32 параметры + gradients + AdamW, GB |
| --- | ---: | ---: |
| 100 млн | 0.2 | 1.6 |
| 1 млрд | 2 | 16 |
| 7 млрд | 14 | 112 |
| 70 млрд | 140 | 1 120 |

GB здесь десятичные, `10^9 bytes`; ни одна строка не является измерением или обещанием вместимости. Для 7B последние 112 GB — около 104.3 GiB, ещё до activations. BF16 training с FP32 master weights не обязательно уменьшает этот набор: `2P` weights + `2P` grads + `4P` master + `8P` moments снова дают `16P`; с FP32 gradients — `18P`. Экономия activations и скорость при этом могут измениться.

Для LoRA замороженная база остаётся в памяти; optimizer/gradients относятся к T. Для условной 4-bit базы сырой payload — `P/2 bytes`, но quantization metadata, неquantized слои, dequantization workspace и activations добавляются. QLoRA обучает adapters через замороженную quantized базу; это не полный AdamW update всех 4-bit weights. [Первичная работа QLoRA](https://arxiv.org/abs/2305.14314), [официальное руководство PEFT](https://huggingface.co/docs/peft/developer_guides/quantization).

На N data-parallel replicas обычный DDP хранит реплику model state на каждом rank: `16P/N` к нему применять нельзя. Sharded state может приблизить постоянную часть к делению между ranks, но full layer all-gather, activations и buffers всё равно создают пики. ZeRO разделяет optimizer, затем gradients, затем параметры; offload переносит часть хранения в RAM/NVMe, расходуя пропускную способность и время. [DeepSpeed ZeRO](https://www.deepspeed.ai/tutorials/zero/).

Planner должен показывать категории **точно посчитано / оценка / измерено / неизвестно**, host/device/disk отдельно. Пока неизвестны activations и workspace, нельзя сообщать «поместится». Он предлагает другой microbatch, recompute, adapter или sharding; изменение objective, loss reduction, global batch, optimizer или precision требует явного нового плана. Рост batch accumulation уменьшает microbatch activations, но не хранение базы и моментов.

## Контракты, которые нужно ввести

### 1. Именованное состояние и resident session

Каждый parameter/buffer имеет стабильный ID, shape, dtype, trainable/frozen статус, optimizer group и alias/tied ownership. Логическая структура отделяется от storage/shard placement. Meta/lazy initialization проверяет размерности до выделения всех weights; init может сразу заполнять нужный shard без полного host prototype.

Обучающая сессия и p/m/v остаются на device между updates и эпохами. Сейчас каждая эпоха создаёт новый Interpreter и initialization/prototype, затем загружает всё состояние. Для большой модели это лишние materialization/upload. Resident state требует явного контракта владения и aliasing, сохраняя наблюдаемую семантику immutable значений языка; скрытая мутация произвольных Tensor недопустима.

Reference режим сохраняет нынешние численные правила f32 state / f64 update. Производительный режим с другими compute/accumulation dtype — отдельный versioned numerical contract с допусками, overflow/skip/scaler semantics и независимым oracle. На GPU проверять наличие forward **и backward** нужного kernel, а не только функцию с подходящим названием.

Это уже существенная проверка для закреплённого Candle 0.11.1, commit `59f8e903ca80a32ea7f8514b39748fc979e69e82`: quantized `QMatMul::QTensor` использует `apply_op1_no_bwd`, а FlashAttn реализует `CustomOp3` без собственного backward. Поэтому ни GGUF inference, ни наличие FlashAttention wrapper не подтверждают trainable op. Для QLoRA нужен в том числе gradient по входу замороженного слоя, иначе градиент не дойдёт до более раннего adapter. [Pinned quantized forward](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/quantized/mod.rs#L1287-L1290), [FlashAttn](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-flash-attn/src/lib.rs#L223), [default CustomOp3 backward](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/custom_op.rs#L143).

### 2. Typed Tensor IR и executor capabilities

Frontend проверяет `.nr`, выделяет tensor graph и host/control effects. IR описывает dtype, symbolic shapes, ops/gradients, state access и reduction semantics. Executor заранее заявляет op/dtype/layout/backward, device topology, checkpoint, precision, limits и reproducibility scope. Неподдержанный effect или operator отклоняется до model allocation и запуска worker.

IR также сохраняет границы модулей/блоков для собираемых parameter groups: одного плоского списка Tensor недостаточно для эффективного FSDP schedule. Placement отличает shard, replica и partial reduction; backend не меняет глобальный смысл Tensor при локальном хранении части данных. При неравных sequence lengths distributed loss/accumulation использует общий явный denominator, а не среднее средних ranks.

Первый внешний distributed adapter, если он оправдан, — **один ограниченный PyTorch FSDP2 executor**. Нужен корректный lowering проверенного IR, а не генерация произвольного Python из любого AST. Для CPU и native GPU Python остаётся необязательным. FSDP2 использует sharded DTensor и all-gather/reduce-scatter; его API служит ориентиром, а не уже реализованной функцией Neura. [Официальный FSDP2 API](https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html).

Запуск сохраняет exact source/IR, op semantics version, backend/runtime/kernel versions, hardware/precision/parallel plan, data/tokenizer и immutable config. Совпадение backend name недостаточно для bitwise reproducibility.

### 3. Checkpoint v2: manifest и binary shards

Сохранить reader v1 для существующих небольших run. Новый формат имеет именованный manifest и bounded binary shards: offsets, dtype/shape, IDs, hashes, optimizer groups, ownership/layout и global progress. Чтение и hash идут порциями; не материализуются все state в host tuple/JSON hex. Full inference export — отдельная операция, не обязательная часть каждого training checkpoint.

Checkpoint хранит committed optimizer step, consumed samples/tokens, sampler/shuffle epoch+cursor, per-rank RNG, scheduler/scaler state и empty/pending accumulation semantics. Следующая практичная граница — полный effective-batch update, checkpoint по steps/time; epoch-only recovery слишком дорого для эпохи на миллиардах samples. Выбранный loss denominator — rows или unmasked tokens — также часть контракта.

Distributed generation публикуется только после завершения всех ожидаемых shards/ranks и согласованного global step. Один rank failure не оставляет допустимый частичный checkpoint. Resharding при другом world size — отдельная проверяемая миграция; математическая эквивалентность не означает побитовое совпадение RNG и reduction order. [Distributed Checkpoint PyTorch](https://docs.pytorch.org/docs/2.15/distributed.checkpoint.html) показывает отдельные save/load/resharding механизмы и требования к versions.

Нынешний reader повторно валидирует payload всех generations, а live checks заново читают dataset. Новый reader проверяет metadata chain и выбранный набор shards с bounded memory; изменение этого протокола требует отдельной integrity specification. Retention удаляет только generations без удерживающих ссылок после проверенного commit и сохраняет нужные chain anchors. Нельзя просто удалить старые каталоги, от которых зависит нынешняя hash chain. Неизменяемые dataset shard manifests позволяют проверять source chunks при чтении вместо повторного полного прохода после каждой эпохи.

### 4. Data, language и доступность для AI

Сначала добавить integer token IDs и проверяемые gather/embedding, axis reductions, stable log-softmax, masked loss, batched matmul и reference attention с backward. Затем byte tokenizer contract и небольшую обучаемую attention-модель. Для mixed precision, fused attention и quantized base нужны собственные op/dtype/backward acceptance, а не только наличие inference kernel в Candle.

Общая единица данных — версионированный sample/sequence с provenance, group/split и явным target contract. Числовые таблицы, текст, изображения, аудио и видео получают свои decoding/collation adapters; targets аннотаций превращаются в типизированные задачи. Не декодировать целиком видео или огромный dataset перед запуском. Для sequence batches сохранить masks, lengths и packing policy; validation/test не смешиваются с train.

Человек и агент используют одинаковые plan, diagnostics и артефакты. Будущий `model plan` должен читать metadata без allocation, возвращать причины несовместимости и оценку памяти в JSON и обычном тексте. Эта команда пока **не реализована**. Агент может предложить конфигурацию/patch, но не менять незаметно данные, optimizer или precision ради красивого результата.

## Порядок разработки и доказательства

| Этап | Законченное поведение | Проверка готовности |
| --- | --- | --- |
| S0: стабилизация поставки | Одинаково понятный CPU executable, release manifest и честный статус CUDA; богатые I/O diagnostics; новые recovery verifiers в CI | Fresh workspace tests, 103 independent recovery checks, source/binary binding; Windows failures локализованы, а не спрятаны повторным запуском |
| S1: model/resource contract | Именованные parameters/buffers, versioned capabilities и planner без allocation | Маленькие fixtures, tied ownership, unsupported dtype/op, overflow, deterministic JSON; все unknown memory categories сохранены |
| S2: storage/session | Resident native session, checkpoint v2 с bounded shards; v1 reader сохранён | Roundtrip выше прежних caps, missing/corrupt shard, out-of-budget до allocation, interrupted save с прежним checkpoint, измеренный host/device peak |
| S3: language для последовательностей | R10–R16: integer IDs → indexing/embedding → reductions/masks/attention → маленький Transformer | Независимые gradients, repeated IDs, extreme logits/all-masked contract, train/save/resume/predict; dataset/tokenizer lineage к концу приёмки |
| S4: эффективная одна GPU | BF16 policy, recompute, затем LoRA; QLoRA только после проверенного input backward quantized ops | Frozen base неизменна; adapter gradients/resume верны; task quality, tokens/s и measured peaks против reference при фиксированной задаче |
| S5: распределённый пилот | Один executor adapter и narrow IR subset; сначала 2-rank correctness, затем sharding | Global loss denominator, gradients/updates, rank failure и restart; communication/memory measurements на реальных устройствах |
| S6: большие модели | Поддержанный pretrained family и LoRA pilot; full pretraining отдельным последующим профилем | Не менее одного целого run на требуемом scale с quality, throughput, peak, checkpoint/restart и pinned provenance |

S1 и reference language ops можно проектировать независимо от dataset UI. Закрытие пользовательского sequence pipeline всё равно требует lineage/held-out data. Нельзя объявить S4/S6 готовыми по запуску MLP или проверке пустого sharding manifest.

Для огромных dense/MoE моделей data sharding со временем дополняется tensor/pipeline/context/expert parallelism по подтверждённому bottleneck; реализовывать их все заранее одному разработчику нецелесообразно. Размер всех MoE weights определяет storage, даже если на token активна лишь часть experts. Кластерные планы и платные запуски выполняются только при наличии ресурсов; текущий аудит их не запускал.

[Официальное руководство Megatron](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html) описывает эти разные оси параллелизма. Их присутствие в другой системе не означает, что они поддержаны Neura.

## Следующий ограниченный продуктовый результат

После устранения S0 — **S1: `model plan` и именованный контракт**, затем resident session + sharded checkpoint. Это делает ограничения понятными до обучения и убирает архитектурный барьер хранения. Параллельно следующий языкосемантический срез — integer Tensor/gather из существующего backlog. Практическая большая цель — сначала воспроизводимый fine-tuning одной pretrained модели с адаптерами, затем подтверждённый distributed режим. Собственный GPU-компилятор и обучение огромной LLM с нуля не нужны для проверки полезности этих этапов.
