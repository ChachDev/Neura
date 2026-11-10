# Собственная модель и общий trainer

Две MLP-модели и обычный scaffold обучаются одним исходником trainer на Neura.
Команды `neura model train`, `resume` и `recover` подключают этот trainer к
общему журналу M1.2. Восстановление начинается с последней завершённой эпохи
с пустым накоплением; незавершённая эпоха повторяется целиком. Этот интерфейс
принимает явный ограниченный model contract, а не произвольную программу `.nr`.
Общий механизм публикации описан в [checkpoint recovery](checkpoint-recovery.md).
Статус R05/R06 определяется объединённой проверкой, а не наличием команд или
этого документа; см. [границы разработки](parallel-development.md).

## Быстрый запуск

CPU-сборка из корня репозитория, PowerShell:

```powershell
$env:CARGO_TARGET_DIR = 'target/trainer-chat'
& 'C:/Users/Chach/.cargo/bin/cargo.exe' build -p neura-cli --locked
& './target/trainer-chat/debug/neura.exe' new target/trainer-chat/my-model
& './target/trainer-chat/debug/neura.exe' check target/trainer-chat/my-model
& './target/trainer-chat/debug/neura.exe' run target/trainer-chat/my-model
& './target/trainer-chat/debug/neura.exe' run target/trainer-chat/my-model/predict.nr
```

`new` сохраняет прежние шесть имён файлов, JSON receipt и сигнатуру
`project::create(&Path) -> Result<PathBuf, Diagnostic>`. `model.nr` теперь
объявляет инициализацию, формы параметров, prediction/loss и настройки.
`main.nr` содержит общий trainer и короткий default entry. Это позволяет
импортировать trainer, сохраняя совместимость старого scaffold. В нём больше
нет отдельного списка параметров для линейной модели. Алгоритм обновления
scaffold изменён с SGD на явный AdamW; пользовательские команды сохранены.

Для двух собственных моделей с checkpoint после каждой эпохи:

```powershell
& './target/trainer-chat/debug/neura.exe' check examples/custom-training/regression
& './target/trainer-chat/debug/neura.exe' check examples/custom-training/classification
& './target/trainer-chat/debug/neura.exe' model train examples/custom-training/regression target/trainer-chat/reg-run --checkpoint-dir target/trainer-chat/reg-journal --epochs 2 --device cpu --json
& './target/trainer-chat/debug/neura.exe' model train examples/custom-training/classification target/trainer-chat/class-run --checkpoint-dir target/trainer-chat/class-journal --epochs 2 --device cpu --json
& './target/trainer-chat/debug/neura.exe' run target/trainer-chat/class-run/predict.nr
```

Пути run и journal должны быть новыми и отдельными от source и друг от друга.
Forward, loss, gradients, accumulation и AdamW исполняются `.nr` программой
через существующий runtime. Rust проверяет input/contract/state, запускает
одну эпоху и публикует полное поколение. Python для этих команд не требуется.
`model train/resume/recover` сохраняют состояние, но не вызывают отдельный `verify()` и не
обещают прохождение validation cap. Проверку validation можно вызвать через
собственный entrypoint с импортом `verify`; `predict.nr` загружает итоговые веса.

## Одна реализация trainer, разные модели

Файлы `crates/neura-cli/templates/main.nr` и `main.nr` обоих примеров совпадают
побайтово. Trainer статически импортирует `model.initialize`, `loss`, `contract`,
`recipe`, `columns`, `metric`. Он выводит локальные типы `p` и optimizer из
`initialize()`; тип функции не принимает абстрактный `Model` или callable.
`value_and_grad` получает явно именованную импортированную функцию `loss`.

| Модель | Плоский tuple параметров | Prediction и loss |
| --- | --- | --- |
| Scaffold | `[2,1]`, `[1]` — 3 параметра | Линейная регрессия, MSE |
| MLP regression | `[2,3]`, `[3]`, `[3,1]`, `[1]` — 13 параметров | `tanh(x @ W1 + b1) @ W2 + b2`, MSE |
| MLP classification | `[2,4]`, `[4]`, `[4,2]`, `[2]` — 22 параметра | Та же форма forward с другим hidden/output, cross-entropy по logits |

Регрессия учит `2*x1+x2+0.5`, классификация — два класса по знаку `x1*x2`.
Это небольшие синтетические задачи: 9 train и 4 отдельных validation строки.
Они проверяют контракт исполнения, а не качество на реальном датасете.

Модель объявляет конкретные типы в `initialize`, `predict[B]`, `loss[B]`.
Можно заменить Tensor/число элементов плоского tuple, согласовав эти сигнатуры,
без изменения trainer. Проверены tuple из двух и четырёх Tensor. Неструктурированные
модули, parameter groups, вложенные trainable tuples, произвольный optimizer и
универсальный callable API этим срезом не добавлены.

## Контракт v1

`model.nr` предоставляет следующие функции:

| Функция | Тип/смысл |
| --- | --- |
| `initialize()` | Tensor или непустой плоский tuple Tensor; конкретные f32 формы задаёт модель |
| `predict[B](p, x)` | Явные формы входа/выхода, чистые tensor-операции |
| `loss[B](p, x, y)` | Скалярный Tensor; среднее по строкам batch для данного контракта accumulation |
| `contract()` | `(i64, i64, i64, i64, i64, i64)` = `(1, model_id, model_revision, 1, 1, 0)` |
| `recipe()` | `(f32, i64, i64, i64, f32)` = `(lr, batch_size, accumulation_steps, default_epochs, validation_cap)` |
| `columns()` | `(str, str)` — CSV-имена features и targets |
| `metric()` | Строка для подписи validation loss |

`model_id` и `model_revision` положительны. Шестёрка metadata означает версию
контракта, идентификатор модели, revision, AdamW, file-row-order, отсутствие RNG.
При изменении модели/loss следует поднять revision и начать свежий run. Все
файлы settings, включая встроенный `recipe`, дополнительно покрываются hashes.

В v1 фиксированы AdamW beta1 `0.9`, beta2 `0.999`, eps `1e-8`, weight decay `0`.
Для optimizer применяется существующий численный контракт runtime: сохранённые
значения f32, вычисления обновления в f64, затем округление параметров и моментов
в f32. SGD проверяется независимым oracle как builtin, но этот trainer выбирает
только AdamW. Изменение optimizer означает новую версию trainer/контракта.

Порядок исполнения: прочитать очередной microbatch → вычислить mean loss/gradient
при текущих `p` → добавить gradient с весом `dim(x, 0)` → обновить AdamW после
`accumulation_steps` microbatch → сбросить accumulator. В конце эпохи неполное
окно обязательно обновляется. В примерах batch `4`, accumulation `2`: девять строк
дают окна `8 + 1` и два update за эпоху. Mean определяется по числу строк;
другой loss reduction требует нового явного контракта, checker его не выводит.

Эпохи повторяют строки CSV в исходном порядке. Инициализация использует
фиксированные literals/zeros; shuffle, RNG, dropout, scheduler, augmentation и
AMP отсутствуют. Нельзя поставить код RNG в модель и сохранить metadata `0`,
считая произвольный процесс воспроизводимым: общего анализа таких эффектов нет.

## Native state и продолжение в новом процессе

Trainer экспортирует `fit(resume: bool, epochs: i64) -> unit`,
`fit_epoch(resume: bool) -> (i64, i64, i64, i64)` и `verify() -> unit`.
`epochs` означает дополнительные полные эпохи; `0` позволяет
проверить load/save без update. `verify` отдельно загружает inference weights и
проверяет все validation batches против model cap. Default entry вызывает
`fit(false, recipe()[3])`, затем `verify()`.

`fit_epoch(resume)` — adapter v1 для внешнего владельца journal. Он выполняет
ровно одну эпоху через ту же реализацию и возвращает
`(completed_epochs, total_optimizer_updates, rows_per_epoch, pending_microbatches)`.
Последнее значение всегда `0`: trainer явно сбрасывает tail accumulator и
проверяет его native item count перед сохранением. Для девяти строк примеров
fresh вызов возвращает `(1, 2, 9, 0)`, следующий процесс с resume — `(2, 4, 9, 0)`.
Вызовы показаны в `epoch.nr` и `next_epoch.nr`; они печатают boundary tuple.
Journal consumer может сохранить этот tuple штатным `save_state` в своём рабочем
каталоге. Сам adapter не создаёт journal или дополнительный формат checkpoint.

В `training.nstate` сохраняется только штатный native `neura-state` version 1:

```text
(
  metadata: (contract_version, model_id, model_revision, optimizer_kind, data_order, rng_kind),
  params,
  optimizer: (first_moments, second_moments, optimizer_step),
  completed_epochs: i64,
  learning_rate: Tensor[f32, 1],
  batch_size: i64,
  accumulation_steps: i64
)
```

`save_state`/`load_state` владеют сериализацией. Новый serializer не вводится.
Prototype от `initialize()`/`adamw_init()` задаёт точную структуру и формы.
После загрузки trainer сравнивает значения metadata, lr, batch/accum settings и
проверяет неотрицательные counters до gradients/update. Неподдержанная версия
native envelope, лишние поля, неверные виды узлов или формы отвергаются runtime.
Допустимая граница — завершённая эпоха с полностью flushed accumulator; само
незавершённое окно, data cursor или RNG state в payload не входят.

Перед update выполняется один проход по Dataset без autodiff: он считает строки
и microbatches, требует непустые данные и определяет
`updates_per_epoch = ceil(microbatches / accumulation_steps)`. Загруженный step
должен точно равняться `completed_epochs * updates_per_epoch`, включая load с
`epochs = 0`. Во время эпохи проверяются фактически прочитанные строки,
microbatches и число update. Несогласованные положительные counters отвергаются
до нового update или save. Этот prepass также расходует обычный runtime budget;
лимиты не повышаются. Он не заменяет hashes: изменение данных с тем же числом
update на эпоху может пройти native counter checks, но отклоняется inventory
проверками `model resume`/`recover` или прежнего Python launcher.

Продолжение завершённого run и восстановление после сбоя — разные операции:

```powershell
# Один завершённый сегмент.
& './target/trainer-chat/debug/neura.exe' model train examples/custom-training/classification target/trainer-chat/class-1 --checkpoint-dir target/trainer-chat/class-journal-1 --epochs 1 --device cpu --json
# Ещё одна эпоха с сохранением родителя и отдельным новым journal.
& './target/trainer-chat/debug/neura.exe' model resume target/trainer-chat/class-1 target/trainer-chat/class-2 --checkpoint-dir target/trainer-chat/class-journal-2 --epochs 1 --json
# Если процесс предыдущей команды завершился до публикации class-2:
& './target/trainer-chat/debug/neura.exe' model recover target/trainer-chat/class-journal-2 target/trainer-chat/class-recovered --json
```

`resume --epochs N` добавляет N полных эпох к завершённому родителю;
`recover` завершает первоначальный план journal, не меняя число эпох и лимиты.
Без явного `--device` resume наследует фактические backend/ordinal родителя.
Явный `--device` фиксируется как `progress.device_override`; сравнение bits
между устройствами не обещается. Recover требует записанные backend/ordinal
и тот же executable SHA-256. Ни parent, ни опубликованные поколения не меняются.

Для ручного пути в каждом примере есть `train.nr` (fresh 1), `continue.nr`
(ещё 1), `reference.nr` (fresh 2), `predict.nr`. Они импортируют `fit` из
`main.nr`. `neura run examples/custom-training/classification/train.nr`, затем
`continue.nr` — действительно отдельные процессы, но заменяют локальные
`training.nstate`/`model.safetensors`. Свежий `reference.nr` также заменяет их.
Для сравнения используйте разные копии каталога либо launcher.

## Прежний inventory launcher и пределы проверок

Сохранённый `examples/custom-training/train.py` предоставляет прежнее
продолжение только успешно завершённых запусков без checkpoint journal.
Его `run.json` не принимается командой `model resume`; начните свежий
`model train`, чтобы перейти на журнал.

`train.py` принимает source directory, новый destination, `--neura`, optional
`--epochs`, `--resume <completed-parent>`, `--verify`. Устройство фиксировано CPU,
лимиты Neura остаются стандартными. Весь inventory файлов source directory,
включая вложенные/неимпортированные `.nr`, data и settings, копируется и хешируется;
отдельно фиксируются executable, launcher и созданный `_invoke.nr`. Служебные
выходы `training.nstate`, `model.safetensors`, `run.json`, `_invoke.nr`,
`check.jsonl`, `train.stdout.txt`, `train.stderr.txt` зарезервированы. Symlink
входы и inventory свыше 256 файлов/64 MiB отвергаются.

Перед продолжением launcher строго читает `run.json` формата
`neura-custom-training-inventory` version 1: неизвестные поля/версия, duplicate
keys, плохие пути/hashes отвергаются. Проверяются весь input inventory родителя,
native state, weights, invocation и identity текущих исходников/executable/launcher.
Новая директория и процесс Neura создаются после этих identity checks.
Далее `neura check` проверяет собранные модули, и отдельный `neura run` выполняет
обучение. Перед публикацией receipt identity проверяется повторно. Родитель
сохраняется. Если check/runtime/проверка identity не прошли, незавершённый output
может остаться без receipt; использовать его как parent нельзя.

Receipt — inventory успешного запуска, не checkpoint journal и не подписанное
доказательство подлинности. Он не претендует на отказоустойчивую публикацию
поколений или атомарность пары state/weights. Повреждение самого receipt после
записи приводит к отказу продолжения. Для изменённого кода нужен fresh run.

`neura check` до исполнения ловит несовместимые init/loss/parameter сигнатуры,
tuple/rank/известные размеры, недопустимые типы state и запрещённые эффекты из
дифференцируемого loss, включая достижимые helpers. Дополнительно общий trainer
содержит неисполняемый scalar probe: вызов `value_and_grad` в отдельной helper
функции делает `initialize`, `contract`, `recipe`, `columns`, `metric` и их
достижимые helpers частью существующей static effect-проверки. Ни default entry,
ни `fit` не вызывают probe в runtime. Так `check` отклоняет IO, RNG, optimizer,
mutation, branches и loops в этих hooks до запуска модели; второй parser или
regex-анализатор языка не вводится. Контракт намеренно ограничен этим чистым
straight-line subset. Gate действует при проверке `main.nr` или entry,
импортирующего trainer. Прямой `check model.nr` и inference entry `predict.nr`,
импортирующий только model, этого probe не включают. Symbolic batch, строки
columns через функции, непустой reduction, значения targets и численного state
могут давать `guarded`: проверки остаются в runtime, `--strict` их отвергает.
Содержимое `.nstate` читается при `run`, поэтому ошибка его формы — runtime
диагностика до update, а не результат чтения файла командой `check`.

Checker не доказывает смысл mean loss, численную корректность initialization,
эквивалентность новой модели или чистоту функций, не достижимых из проверяемых
hooks/loss. Отдельный `predict`, не используемый loss, не получает автоматического
доказательства чистоты. Launcher также не является sandbox. Прямой `neura run` не умеет
вычислять source/data hashes: неизменённый revision не обнаружит same-shape
правку кода. Для такого продолжения используйте `model resume`/`recover` либо inventory
launcher. Проверки не
обещают совпадение bits между устройствами, платформами и сборками.

## Воспроизведение доказательств

```powershell
$env:CARGO_TARGET_DIR = 'target/trainer-chat'
& 'C:/Users/Chach/.cargo/bin/cargo.exe' test -p neura-cli --test custom_trainer --locked
& 'C:/Users/Chach/.cargo/bin/cargo.exe' test -p neura-cli --test end_to_end --locked
python scripts/verify_custom_trainer.py --neura target/trainer-chat/debug/neura.exe
```

Независимый verifier использует только стандартную библиотеку Python, явный
float64 tanh backprop и MSE/cross-entropy derivatives; derivatives дополнительно
сверяются central finite differences. Он сравнивает forward, все gradients,
взвешенное accumulation, SGD/AdamW, моменты, первый настоящий update trainer и
первый update после restart. Продолжение `1 + 1` против `2` сравнивает полный
native tree и f32 bits, а не только итоговый loss. Отдельные процессы проверяют
load/save, default validation/prediction, scaffold и отрицательные случаи.
Точные допуски, команды, hashes и численные ошибки — в
[`research/results/custom-trainer/epoch-adapter-verification.json`](../research/results/custom-trainer/epoch-adapter-verification.json).
Предыдущие `verification.json` и `summary.json` сохраняют доказательства первого
среза; hashes того executable/trainer относятся к прежним исходникам.

## Подключённый checkpoint contract v1

`model train` требует побайтово canonical `main.nr` из текущего `neura new`.
Менять можно `model.nr`, его чистые helpers, данные и settings до fresh run.
`contract()`, `recipe()` и `columns()` должны сразу возвращать literal tuples:
метаданные i64, численные настройки и строки CSV соответственно. Вызовы helper
в этих трёх declarations допустимы при обычном `run`, но не в recovery v1.
Initialization, prediction и loss остаются обычными операциями языка в
поддержанном чистом static subset; hidden Rust forward/backward не вводится.
Ревизия модели не заменяет hashes: любое изменение полного inventory, включая
неиспользуемый source, запрещает продолжение прежней цепочки.

До исполнения initialization CLI проверяет собранный bundle через probe
entrypoint обычным checker и effect gate. Затем отдельный native probe получает tuple
параметров, AdamW prototype и recipe. Его бюджет фиксируется исходными
inherited/explicit execution limits и расходуется отдельно от эпох.
Каждая эпоха получает `floor(original_limit / epochs_this_run)` по каждому
из трёх execution limits. Нулевой share запрещён; после сбоя доли не растут.
Незавершённая работа расходует бюджет заново при replay; durable spent-work
counter не ведётся. Dataset prepass внутри каждой эпохи входит в её долю.

Model journal `plan.json` имеет `kind: neura-model-checkpoint-journal`,
`schema_version: 1`. [Строгая schema плана](../spec/model-checkpoint-journal.schema.json)
фиксирует native contract: metadata, Tensor/tuple flag, упорядоченные shapes,
lr, batch, accumulation, default epochs, validation cap, columns и train rows.
`source_files` покрывает полный source/data/settings inventory, `input_files`
— его независимый snapshot, generated adapters/prototype и копию completed
parent с закреплёнными файлами. Исходная source/parent папка после публикации
journal для recovery не нужна. При новом train/resume source дополнительно
проверяется на изменение до публикации результата.

`_model_epoch.nr` вызывает `fit_epoch(resume)` и сохраняет native
`boundary.nstate`: `(completed_epochs, optimizer_updates, train_rows, 0)`.
Каждое поколение содержит ровно `model.safetensors`, `training.nstate`,
`boundary.nstate` и `checkpoint.json` общего механизма M1.2. Перед commit и
при чтении всей цепочки проверяются native envelope/version/structure/shapes,
конечность f32, неотрицательность вторых моментов, точный AdamW step,
epoch/row counters, пустое накопление и побитовое совпадение weights с `p`.
Payload создаёт только штатный `save_state`; дополнительного serializer нет.

Completed receipt называется `model-run.json`, `format: neura-model-run`,
`schema_version: 1`; см. [строгую schema](../spec/model-run.schema.json).
Он закрепляет source/full output inventories, contract, binary/device/limits,
progress и SHA-256 plan. `checkpoint.json`, скопированный из последнего поколения,
проверяется вместе с payload и его арифметикой. Receipt не заменяет journal,
не является подписью подлинности и не совместим с `text-run` или старым
launcher `run.json`. Неизвестные поля, версии, типы и изменённые inventory,
state, contract, lineage или trainer отклоняются, а не мигрируются молча.

Все epoch commits, chain scan, lock и no-replace publication используют
`checkpoint_journal.rs`, общий с text workflow. Model adapter не создаёт
альтернативную реализацию journal. CLI integration находится в
`custom_model.rs`; read-only native validation — в `custom_model_state.rs`.
Публичный стык языка остаётся `fit_epoch(bool) -> (i64, i64, i64, i64)`.
Текущая политика: AdamW, CSV file-row order с начала каждой эпохи, literal
initialization, без shuffle/RNG/dropout/scheduler. Произвольные модели,
середина эпохи, CUDA acceptance и сохранность при отключении питания не
покрываются этим контрактом.

Фактические restart/fault/corruption проверки объединённого пути и identity
проверенного executable находятся в
[recovery verification](../research/results/custom-trainer/recovery-verification.json).
Ранние `summary.json`, `epoch-adapter-summary.json` и numerical verifier reports
сохраняют исторические доказательства своих сборок; их hashes не относятся
автоматически к новой интеграции.
