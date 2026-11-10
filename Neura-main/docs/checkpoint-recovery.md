# Восстановление обучения после сбоя

Общий механизм M1.2 обслуживает opt-in journal точного generated text trainer
и versioned model/trainer contract команд `neura model`. Адаптеры различаются
проверкой источников и native payload, но используют одни scan/commit, OS lock
и no-replace publication. Текущий model subset описан в
[собственных моделях](custom-model-training.md). Первая граница восстановления — **полностью завершённая эпоха с пустым accumulation window**. Незавершённая эпоха выполняется заново от последнего опубликованного поколения. Восстановление каждого optimizer update, середины batch или непустого окна накопления в этот контракт не входит.

Обновления SGD/AdamW, чтение batch, loss, градиенты и flush последнего неполного окна выполняет прежняя программа Neura. Rust запускает её через `ExecutionSession` по одной эпохе, проверяет состояние и публикует checkpoint. Скрытого второго optimizer в Rust нет. Настройки остаются version 4, generated trainer version 1, native `.nstate` version 1, completed receipt version 5 / `neura-text-v5`, checkpoint contract version 1.

## Команды text workflow

```powershell
# Обычный prepare; settings задаёт общее число эпох этого запуска.
neura text prepare labels.json prepared --epochs 3 --batch 4 --accumulate 3 --recipe adamw --json

# Новый journal и новый completed-run destination; оба пути должны отсутствовать.
neura text train prepared run --device cpu --checkpoint-dir journal --json

# Продолжение завершённого родителя на две дополнительные эпохи с новым journal.
neura text resume parent-run next-run --epochs 2 --checkpoint-dir next-journal --json

# После сбоя: новый процесс, существующий journal, отсутствующий output.
neura text recover journal recovered-run --json
```

`train` и `resume` без `--checkpoint-dir` сохраняют прежнее поведение. `recover` принимает только два пути, необязательный `--device` и `--json`; число эпох и budgets менять нельзя. Он заканчивает исходный план, а не добавляет новые эпохи. Для следующего сегмента служит `text resume` от завершённого run.

Исходник, checkpoint root и run destination не могут находиться друг внутри друга. Существующий destination не заменяется. Родительский completed run и подготовленные файлы не изменяются. Checkpoint root — явный отдельный пользовательский путь: после его публикации он сохраняется и при обычной ошибке, и при успешном завершении. Это позволяет повторить `recover` в ещё один новый destination, даже если все эпохи уже committed и остаётся только собрать completed run и метрики.

Явно выбранное устройство проверяется до чтения входных файлов. При `resume` без `--device` наследуется фактический backend/ordinal родителя. Внутри одного journal `recover` требует тот же backend и ordinal; изменить их можно отдельным completed-run resume с явным `--device`. Fingerprint исполняемого файла должен совпасть с записанным. Другой binary, даже с той же строкой версии, не является совместимым recovery runtime.

## Команды собственных моделей

```powershell
neura model train examples/custom-training/classification model-run --epochs 2 --device cpu --checkpoint-dir model-journal --json
neura model resume model-run next-model-run --epochs 1 --checkpoint-dir next-model-journal --json
neura model recover next-model-journal recovered-model-run --json
```

`model train` всегда требует новый явный `--checkpoint-dir`; без `--epochs`
он берёт default из `model.recipe()`. `model resume` принимает completed
`model-run.json` и требует положительные дополнительные `--epochs` и новый
journal. `model recover` принимает существующий journal и новый output,
заканчивает исходный план, не меняя epochs/limits. Paths не пересекаются;
готовый output не заменяется. Binary hash обязателен, а recovery сохраняет
backend/ordinal. Без `--device` resume наследует backend/ordinal parent;
явный override возможен только при completed-run resume и записывается в
progress. Побитовое равенство между backend/ordinal не обещается.

Model contract v1 требует canonical `main.nr` из текущего `neura new`,
редактируемый pure `model.nr`, literal tuples `contract`/`recipe`/`columns`,
AdamW и CSV row order. Используются те же gradients/updates в `.nr` и native
`.nstate`; custom payload не подменяет обучение Rust-кодом. RNG, shuffle,
пользовательский scheduler и произвольный dataloader не поддерживаются.
Старый Python launcher `run.json` и completed text `run.json` не принимаются
как model parent. Команды model не запускают validation `verify()` и не
объявляют качество модели проверенным по validation cap.

## Layout text journal и строгие версии

```text
journal/
  plan.json
  input/
    manifest.json
    settings.json
    main.nr
    training-control.nstate
    train.csv
    validation.csv
    test.csv
    ... parent receipt/state files for a resumed segment
  .writer-lock
  generations/
    generation-000001/
      checkpoint.json
      model.safetensors
      optimizer.nstate        # только AdamW
    generation-000002/
      ...
    .neura-text-.../          # неопубликованный staging, не checkpoint
```

[`checkpoint-journal.schema.json`](../spec/checkpoint-journal.schema.json) задаёт `plan.json`; [`checkpoint-generation.schema.json`](../spec/checkpoint-generation.schema.json) задаёт каждый `checkpoint.json`. Обе schemas самостоятельны, используют JSON Schema 2020-12, запрещают неизвестные поля и фиксируют version 1. Они описывают форму, но не заменяют runtime-проверки hashes, lineage и численного состояния. [`text-run.schema.json`](../spec/text-run.schema.json) сохраняет required-поля receipt v5; opt-in completed run дополнительно закрепляет `checkpoint.json` в `files`.

Text `plan.json` неизменяем. Он содержит:

- `boundary: completed-epoch-empty-accumulator-v1`;
- `data_order: train-csv-file-order-repeat-from-start-v1`;
- `rng: initialization-only-no-stochastic-training-v1`;
- `budget_policy: equal-share-per-requested-epoch-v1`;
- runtime binary hash, recorded `device` и hash его компактной структурной сериализации;
- исходные execution limits и полный hash inventory `input/`;
- исходный `progress` с числом эпох сегмента, целевым числом эпох всей цепочки и lineage завершённого родителя.

`plan.progress.completed_epochs` означает **целевое** число завершённых эпох после окончания плана. Текущий durable прогресс читается из последнего полного поколения. `input/` — независимый снимок source/data/settings/control и, для resumed сегмента, родительского receipt и закреплённых им файлов состояния. Снимок содержит полный inventory `.nr`, включая неиспользуемые исходники; exact generated-trainer проверка дополнительно ограничивает допустимый код текущего среза. Восстановление не требует наличия первоначальной папки source. Её последующее изменение не изменяет уже опубликованный snapshot.

Inventory сравнивается целиком: новые и пропавшие файлы, изменение code/data/settings/state, symlink или hash mismatch отвергаются. Обход ограничен глубиной 32, 256 filesystem entries и 74 файлами checkpoint snapshot. На отдельные payload действуют существующие лимиты размера: 64 MiB для weights/native state, 8 MiB для прочих файлов; действуют и более строгие ограничения source snapshot и native state.

`checkpoint.json` содержит exact SHA-256 bytes `plan.json`, hash предыдущего `checkpoint.json` этого journal, номер поколения, фактические completed epochs/updates/rows и exact payload inventory. У первого поколения `previous_checkpoint_sha256` обязателен и равен `null`; родитель из предыдущего completed run связан через plan lineage, а не через эту цепочку.

Пусть `R` — число train rows, `B` — batch, `A` — accumulation steps, `P` — эпохи завершённого родителя, `E` — номер поколения текущего journal. Тогда:

```text
generation = completed_epochs_this_run = E
completed_epochs = P + E
updates_per_epoch = ceil(ceil(R / B) / A)
completed_updates = (P + E) * updates_per_epoch
completed_train_rows_this_run = E * R
pending_microbatches = 0
```

Text AdamW сохраняет ровно `model.safetensors` и native `optimizer.nstate` с `(p, (m, v, step))`. Проверяются структуры, shapes, конечность, неотрицательность `v`, совпадение raw параметров с inference weights и точное равенство step ожидаемому `completed_updates`. SGD сохраняет только `model.safetensors`, без вымышленного optimizer state; число обновлений проверяется по детерминированному плану. Параметры generated classifier имеют shapes `[256, C]` и `[C]`.

## Layout и contract model journal

```text
model-journal/
  plan.json                  # neura-model-checkpoint-journal, schema_version 1
  input/
    main.nr                  # canonical reusable trainer
    model.nr                 # editable pure model
    train.csv
    ... all other source/data/settings, including unused files
    _model_probe.nr
    _model_epoch.nr
    _model-control.nstate
    model-probe.nstate        # native shape/recipe/initial AdamW prototype
    parent/                  # copied complete parent only for resumed segments
      model-run.json
      ... pinned parent files
    training.nstate           # initial parent state only for resumed segments
    model.safetensors
    boundary.nstate
  .writer-lock
  generations/
    generation-000001/
      checkpoint.json        # same shared generation schema/version
      model.safetensors
      training.nstate
      boundary.nstate
```

Model [plan schema](../spec/model-checkpoint-journal.schema.json) и completed
[receipt schema](../spec/model-run.schema.json) самостоятельны и запрещают
неизвестные поля. Schema generation общая с text: она допускает либо прежний
text payload (weights плюс optimizer для AdamW), либо ровно три model payload
files. Смешивать эти наборы нельзя. Runtime выбирает exact payload по адаптеру
и не полагается только на JSON Schema.

План сохраняет native `contract`: metadata `(1, model_id, revision, 1, 1, 0)`,
Tensor/tuple flag и ordered shapes, lr/batch/accumulation/default epochs/
validation cap, CSV columns и независимо подсчитанные train rows.
`rng: literal-initialization-no-stochastic-training-v1`, boundary, data order
и equal-share budget policy заданы явно. `source_files` — весь исходный bundle;
`input_files` — полный snapshot с generated adapters/prototype и независимой
копией completed parent. Изменение или удаление исходной папки после публикации
journal не влияет на recovery. Добавление файла в snapshot, изменение hashes,
unknown version/fields/structure или changed contract вызывают отказ.

`progress` содержит `epochs_this_run`, `completed_epochs`, обязательный nullable
`parent_receipt_sha256` и `device_override`. В plan completed_epochs задаёт
цель, в completed receipt — фактический итог. Fresh segment имеет null parent,
false override и `completed_epochs == epochs_this_run`. Resumed segment связывает
hash скопированного `parent/model-run.json`, его полный inventory, исходный
contract и общий source fingerprint; parent не требуется искать по внешнему
пути при restart. Completed receipt `model-run.json` (`neura-model-run`, v1)
закрепляет plan hash, contract, binary/device/limits и full output inventory,
включая последний `checkpoint.json`. Его наличие само по себе не заменяет journal
и не является криптографическим доказательством подлинности данных.

`_model_epoch.nr` вызывает `fit_epoch`, затем сохраняет native boundary tuple.
Read-only decoder проверяет native envelope v1, exact shapes/tree, finite f32,
nonnegative second moments, `step == completed_epochs * updates_per_epoch`,
совпадение raw parameter bits с safetensors и boundary
`(completed_epochs, step, train_rows, 0)`. State создаётся штатным `save_state`.
Decoder ограничивает rank и nesting depth числом 16, aggregate elements —
4 194 304, leaves — 1024; safetensors header — 1 MiB. Проверка contract отдельно
требует, чтобы параметры вместе с двумя moment trees и recipe scalars
укладывались в native budgets. Ограничения runtime и размеров файлов сохраняются.
Проверка всей цепочки поколений использует ту же arithmetic выше; native state
или tuple с несовместимыми counters не допускается до следующего update.

До initialization обычный checker проверяет probe/epoch entry и pure hook/loss
effect gate. Literal declaration gate дополнительный и действует на recovery
subset. Типы и shapes проверяются статически, если известны; `guarded` условия
проверяются runtime. Checker не доказывает смысл mean loss, произвольную
эквивалентность модели и чистоту функций вне достижимых hooks/loss.

Initialization probe расходует отдельный бюджет, равный исходным explicit либо
inherited execution limits. Training делит эти исходные limits по числу
первоначально запрошенных эпох. Prepass Dataset внутри каждой эпохи входит в
её долю; на replay незавершённой эпохи бюджет расходуется заново. Recovery не
выдаёт больший share из-за меньшего числа оставшихся эпох. Это ограничение
работы каждого исполнения, а не durable учёт всей работы до process death.

## Публикация и lifecycle

1. Подготовка создаёт journal во временной соседней директории: копирует и проверяет input, записывает plan, синхронизирует файлы и публикует новый root без замены существующего пути. Обучение начинается после публикации этого независимого root.
2. Writer удерживает OS lock `.writer-lock`. Windows использует handle без sharing, Unix — неблокирующий exclusive `flock`. Lock освобождается ОС при завершении процесса; сам файл сохраняется, чтобы не создавать гонку удаления и повторного открытия. Не применяются предположения о stale PID.
3. Для эпохи создаётся expendable рабочий snapshot output. Control `(1, fresh/resume)` задаёт ровно одну эпоху text trainer; model adapter вызывает `fit_epoch(resume)`. Его tail flush завершает все обновления до возврата из языка.
4. Проверенные state files копируются в новое соседнее staging-поколение. Metadata записывается после состояния; files синхронизируются. Только затем директория целиком переименовывается в `generation-NNNNNN` без замены существующего поколения.
5. Публикация completed run происходит отдельно после последнего checkpoint, проверки артефактов и расчёта train/validation metrics. В run включается metadata последнего поколения; journal остаётся самостоятельным источником восстановления.

Нормальное удаление expendable staging не удаляет `input/` или опубликованные поколения. После process death могут остаться временные output/staging директории. Recovery игнорирует неопубликованные директории с префиксом `.neura-text-` внутри `generations/`; они не могут вытеснить последнее завершённое поколение. Удалять их для восстановления не требуется.

На Unix синхронизируются также директории перед и после rename. Windows использует no-replace rename с write-through запросом. Этот срез рассчитан на остановку и новый запуск процесса; сохранность при отключении питания, неисправности носителя или произвольном поведении filesystem не сертифицирована. Это ограничение не отменяет проверку целостности после restart.

## Выбор состояния при restart

Reader проверяет plan и весь input inventory, затем **всю** цепочку опубликованных поколений по порядку. Имена должны быть каноническими и непрерывными с `generation-000001`; версия, hashes, progress arithmetic и optimizer state проверяются до обучения. Неизвестное опубликованное имя, gap, лишний payload, torn metadata/state или повреждённое committed поколение дают ясный `NR-TEXT-114`. Reader не скрывает такую ошибку автоматическим откатом к более старому поколению. Model adapter дополнительно выдаёт `NR-MODEL-001` при несовместимых contract/state/receipt; ошибки общего journal сохраняют диагностику общего механизма.

Если завершённых поколений ещё нет, неизменяемый input задаёт границу эпохи 0 этого сегмента. Fresh trainer повторяет ту же детерминированную инициализацию; resumed trainer загружает закреплённое состояние completed родителя. В обоих случаях повторяется первая эпоха сегмента. Это восстановление от snapshot, а не утверждение, что незавершённые updates пережили сбой.

Если committed поколение есть, recovery загружает его полное состояние и начинает следующую эпоху с начала `train.csv`. Updates незавершённой эпохи отбрасываются вместе с рабочим snapshot. Уже committed эпохи не повторяются: они представлены сохранёнными параметрами и optimizer state. При сбое после последнего поколения, но до публикации run, следующий процесс не выполняет training updates и заново собирает завершённый артефакт.

Budgets делятся поровну по **изначально запрошенному** числу эпох сегмента: на одну эпоху выделяется `floor(original_limit / epochs_this_run)` отдельно для каждого из трёх execution limits. Нулевой share отвергается. Recovery сохраняет эту долю и не увеличивает её, когда оставшихся эпох меньше. Такой policy может отклонить программу, которая укладывалась в общий лимит обычного train, но требует неравных долей по эпохам. Потраченное на незавершённую эпоху до process death время/работа не является durable spent-work счётчиком и при replay расходуется повторно.

Обучение использует fixed train-file order без shuffle и без stochastic операций после initialization. Курсор внутри эпохи, RNG state, dropout, scheduler и пользовательский dataloader не сохраняются. Edited/generated-incompatible text `.nr` не получают recovery посредством ослабления validation. Они сохраняют обычный путь `text train`. Для editable custom model предусмотрен отдельный ограниченный `model` contract с canonical trainer; он не ослабляет exact generated-code gate text workflow.

## Fault injection и проверка

Для воспроизводимой process-death проверки предусмотрен `NEURA_CHECKPOINT_FAULT=<phase>:<E>`; совпадение вызывает немедленный выход 86, обходя обычный cleanup:

- `before-generation:E` — эпоха уже исполнилась, публикация поколения ещё не началась;
- `after-state:E` — state скопирован в unpublished stage, metadata ещё нет;
- `after-generation:E` — полное поколение опубликовано;
- `before-run:E` — все эпохи committed, completed run ещё не опубликован.

Fault variable следует убрать перед обычным восстановлением. Эти точки моделируют смерть процесса вокруг публикации, а не случайную остановку на каждой инструкции или аппаратное отключение питания.

Эти же `NEURA_CHECKPOINT_FAULT` точки действуют для model journal.
Для проверки незавершённой model эпохи существует test-only
`NEURA_MODEL_EPOCH_FAULT=after-update:E`. В уже проверенный canonical trainer
AST добавляется private observer сразу после первого настоящего AdamW update
эпохи E: он сохраняет native `(p, optimizer)` в expendable рабочий snapshot,
останавливает `.nr` через injected `assert(false)`, затем CLI немедленно
завершает процесс кодом 86 без cleanup. В source inventory и committed payload
observer не входит; `.nr` optimizer/update не подменяется. Проверка marker и
optimizer step показывает, что незавершённая эпоха действительно изменила
параметры до остановки. Это управляемая process-death точка после update,
а не OS kill внутри kernel или во время произвольного I/O. Recovery игнорирует
partial observation, загружает последнее полное поколение и повторяет всю
незавершённую эпоху. Обе fault variables нужно удалить перед recover.


Целевые tests находятся в [`checkpoint_recovery.rs`](../crates/neura-cli/tests/checkpoint_recovery.rs); независимый process-level verifier — [`verify_checkpoint_recovery.py`](../scripts/verify_checkpoint_recovery.py). Сборки и временные файлы этого направления используют `target/checkpoint-chat/`, новые proof files и logs — только `research/results/checkpoint-journal/`. Пример воспроизведения после сборки:

```powershell
$env:CARGO_TARGET_DIR = 'target/checkpoint-chat'
C:/Users/Chach/.cargo/bin/cargo.exe test -p neura-cli --test checkpoint_recovery
python scripts/verify_checkpoint_recovery.py --binary target/checkpoint-chat/debug/neura.exe --output research/results/checkpoint-journal/recovery-verifier.json
```

Verifier сохраняет hashes binary/source и отдельные command logs; существующий proof output не перезаписывается. При повторе нужно выбрать новый путь. Oracle для численного сравнения — непрерывный generated run того же binary на том же backend: сравниваются raw f32 веса и полное native AdamW state, а не timing, JSON receipt identity или file metadata. Матрица должна покрывать SGD/AdamW, accumulation tails, restart chain, epoch 0, сбои до/после публикации, corruption/version/hash/schema checks и неизменность parent/destination. Наличие этого документа и schemas само по себе не означает прохождение матрицы. Фактически выполненные проверки и их статус следует читать из новых proof files; прежние CPU/CUDA delivery reports описывают исходную версию. Новая CUDA acceptance этим документом не заявлена.

Финальная локальная CPU-проверка 10 ноября 2026: [release recovery proof](../research/results/checkpoint-journal/recovery-release.json) прошёл **47 assertions в 86 новых CLI-процессах**, без изменения исходников во время проверки. [Build binding](../research/results/checkpoint-journal/release-build-binding.json) фиксирует одинаковый inventory до и после сборки. Использованный binary — `target/checkpoint-chat/proof-final/neura.exe`, SHA-256 `0ef417de81661143472133b41f0f519284ef69bea60bd887e960e96174a74d5b`. [Прежний independent resume verifier](../research/results/checkpoint-journal/legacy-resume-release.json) прошёл 17 CPU assertions, включая независимый first-update numerical reference. Новые восемь integration tests и прежние CLI suites прошли в release; core/data/runtime suites — в CPU debug. Сводные counts, hashes и команды находятся в [delivery proof](../research/results/checkpoint-journal/delivery.json).

## Объединённая проверка model/trainer

Model CLI подключён к общим `scan_latest`, `commit_generation`, `WriterLock`
и публикации каталога. Контракт языка —
`fit_epoch(resume: bool) -> (completed_epochs, optimizer_updates, train_rows, 0)`;
adapter сериализует boundary штатным `save_state` и проверяет full native state
перед commit. Интеграция не меняет generated text contract или native format.

[Model recovery verification](../research/results/custom-trainer/recovery-verification.json)
фиксирует фактически выполненные process/restart/fault/corruption проверки и
hashes этой интеграции. Исторические
[epoch adapter results](../research/results/custom-trainer/epoch-adapter-verification.json)
и [text delivery proof](../research/results/checkpoint-journal/delivery.json)
не объявляют автоматически новую сборку проверенной. Статус R05/R06 нужно
оценивать по объединённой матрице и roadmap; один документ или schema его
не закрывают. CUDA acceptance, произвольные модели, mid-epoch recovery,
аппаратный power-loss и authenticity receipts здесь не заявлены.

Ранняя изолированная проверка text recovery встречала ещё разрабатывавшийся
custom trainer с entrypoint `train(...)`; после перехода на `fit` девять
custom tests прошли. Эти исторические logs сохранены. Они относятся к этапу
до общей model journal integration и не заменяют её повторную проверку.
