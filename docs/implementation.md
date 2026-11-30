# Текущая реализация Neura

Дополнение: [новый `wgpu-resident:N` и `portable-cpu`](resident-llm.md) используют отдельный portable-f32 контракт. GPU хранит параметры и выполняет forward/backward/AdamW; аппаратная проверка этого режима пока не проведена. Прежние CPU/CUDA/hybrid-контракты ниже сохраняются.

Сводка v6 от 13 ноября 2026: добавлены RoPE, BF16-rounded проекции, f32 LoRA
для Q/V, проверяемый дисковый кеш токенов, явный перенос устройства и интервалы
checkpoint с opt-in retention. WGPU выполняет matmul и его backward на GPU;
хранение тензоров, остальные операции и AdamW остаются на CPU. Это не полностью
GPU-resident runtime и не полный mixed precision. Прежние CPU/f32/default source
сохраняют совместимость. [Контракты языка](language-extensions.md),
[исполнители](portable-backends.md), [RoPE](lm-context.md), [LoRA](lm-adapters.md),
[кеш данных](lm-data-cache.md), [перенос и recovery](lm-portability-and-recovery.md).

На текущем срезе выполнены default workspace: 547 passed, 0 failed, 0 ignored;
сценарий из 49 CLI-команд для новых LM-возможностей на CPU; сравнение v5/v6 с точным совпадением
манифеста после 8 шагов и продолжения 8→10 с непрерывным v6-обучением.
[Сводный отчёт v6](../research/results/lm-v6-validation.json) фиксирует область
приёмки; эти результаты не доказывают аппаратное исполнение CUDA/WGPU, ускорение
или качество большой LLM. [Аудит переноса 10 ноября](import-audit-2026-11-10.md)
и CUDA-отчёты ниже относятся к историческим срезам. [Следующие этапы](development-roadmap.md).

Предыдущая локальная CPU release-сборка объединила epoch journal для text и custom
models: `model train/resume/recover` используют обычные `.nr` forward/backward,
общий механизм поколений и native state. [Объединённый отчёт](../research/results/custom-trainer/recovery-delivery.json)
фиксирует identity и приёмку того этапа; `dist` и прежняя CUDA acceptance относятся к
своим историческим binaries. Полный [контракт собственных моделей](custom-model-training.md)
ограничивает trainer, metadata, эффекты и границу восстановления.

Реализация — Rust workspace из `neura-core`, `neura-runtime`, `neura-data` и
`neura-cli`. Core выполняет лексический, синтаксический и семантический анализ.
Runtime интерпретирует проверенное AST, используя Candle 0.11.1 и выбранный
матричный исполнитель; отдельного HIR и оптимизирующего компилятора пока нет.
Data содержит числовые readers, BPE и контракт разметки; CLI предоставляет
рабочие сценарии, кеш корпуса и локальную студию.

## Поддержанный язык

Файл содержит объявления `fn` и явные `from ... import ...`; точка входа `fn main() -> unit`. `check` допускает библиотечный файл без main. CLI принимает файл либо папку с `main.nr`; `neura new` создаёт готовый проект обучения. Функции имеют явные типы аргументов и результата, локальные значения выводятся. Уровни блока определяются отступами; tabs в отступах отклоняются. Комментарии, multiline brackets, UTF-8, BOM и CRLF поддерживаются.

Обычные значения: bool, i64, f32, str, unit, Dataset, конечные tuples и списки. Списки можно хранить в переменных, индексировать и передавать поддержанным builtins, включая создание Tensor и checkpoint. Числа с точкой либо экспонентой имеют тип f32; `tensor` создаёт f32, `tensor_i64` — i64. `f32(n)` явно преобразует i64 и сохраняет уже существующий f32. Переполнение целого и деление целого на ноль диагностируются.

`let` неизменяем, `var` допускает переприсвоение. Tuple patterns и константные индексы поддерживаются; однородные непустые списки допускают динамический i64-индекс с проверкой границ. `if` принимает bool; `for` перебирает `range(n)` либо батчи Dataset. Пользовательские функции вызываются по имени с positional arguments. Некоторые tensor builtins принимают ограниченные именованные аргументы `axis` и `keepdims`.

Не реализованы top-level constants, классы, closures, общие keyword arguments
пользовательских функций, общий синтаксис tensor indexing/slicing, comprehensions
и chained comparisons. Ограниченные срезы доступны через `narrow`, объединение —
через `concat`. Неподдержанные конструкции отклоняются, без успешного summary.

## Модули

Загрузчик читает локальный граф файлов, разрешает явные импорты и изолирует имена функций до проверки типов. Он сохраняет исходные path, hash и локальные byte offsets каждого файла в общей карте исходников. Checker и runtime работают с разрешённым AST; прямой вызов `parse` с последующим `check`/`run` отклоняет неразрешённые импорты. Для нескольких файлов используется `neura_core::load`.

Путь импорта относителен к импортирующему файлу и ограничен каталогом точки входа после canonicalization. Реэкспорты, циклы и внешние пакеты отклоняются. Бюджеты: 64 файла, глубина импорта 32, 1 MiB на файл и 4 MiB суммарно. Семантика и примеры: [модули](modules.md).

## Тензоры

Tensor имеет f32 либо i64 dtype, устройство текущей сессии и известный rank. Аннотации принимают конкретные размеры, объявленные shape parameters и независимые `*`. Пример контракта: `fn f[B](x: Tensor[f32, B, 2]) -> Tensor[f32, B, 1]`. Целочисленные тензоры хранят токены и class IDs; общая целочисленная tensor arithmetic не реализована. Устройство не задаётся новым dtype или отдельным синтаксисом модели.

Базовые builtins: `tensor(data)`, `tensor_i64(data)`, `zeros(dim, ...)`, `randn(seed, dim, ...)`, `reshape(t, dim, ...)`, `transpose(t)`, `tanh(t)`, `relu(t)`, `mse(prediction, target)`, `stop_gradient(t)`, `item(t)`, `dim(t, axis)`. `transpose(t, a, b)` меняет две выбранные оси; вариант без осей сохраняет матричный контракт. `dim` возвращает размер неотрицательной оси как i64, читает metadata и запрещён внутри autodiff. `item` извлекает scalar того же dtype из rank-zero Tensor.

`sum(t)` и `mean(t)` сворачивают все оси; варианты с явно заданной статической осью поддерживают `keepdims`. `softmax` и `log_softmax` работают по выбранной оси, по умолчанию последней. Арифметика f32 Tensor поддерживает выравниваемый справа broadcasting; `@` принимает `[...,M,K] @ [...,K,N]` с broadcasting ведущих осей. MSE требует равных форм без broadcasting target.

`embedding`, `layer_norm` и `causal_attention` поддерживают небольшой Transformer. `cross_entropy` сохраняет прежний контракт f32 soft targets `[B,C]` и добавляет i64 class IDs для `logits[...,C]`, включая `ignore_index`. Численные правила прежних операций определяет [RFC](rfcs/0001-core-contract.md); точные сигнатуры и ограничения расширений — [контракт новых операций](language-extensions.md).

## Устройства исполнения

`ExecutionSession::new(DeviceRequest)` выбирает CPU, строгий CUDA ordinal,
`wgpu-hybrid:N` либо auto и владеет контекстом Candle и матричным исполнителем.
В гибридном режиме контекст тензоров — CPU. Её `run` и `call_tensor_function`
повторно используют сессию с новым бюджетом каждого вызова; успешное завершение
синхронизируется. `run_with_observer` выдаёт Print/Metric во время исполнения;
`run_with_options` принимает отдельный лимит одного тензора. Старые функции
runtime без выбора устройства используют CPU. Features CLI `cuda` и `wgpu`
включают соответствующие дополнительные исполнители.

`prepare` и `call_prepared` позволяют удерживать проверенную программу и состояние
между вызовами. `ResidentValue` содержит неизменяемое значение, привязанное к
сессии; тензоры отделяются от графа градиентов без обязательного переноса на CPU.
Явный экспорт, контракты, проверка конечности и новые бюджеты каждого вызова
сохраняются. `neura lm` использует этот путь для обучения, пакетной оценки и
генерации с KV cache. [Границы и совместимость](lm-scaling.md).

Auto пробует только CUDA ordinal 0 и может выбрать CPU при первоначальной
недоступности, сохраняя причину; WGPU автоматически не выбирается. Строгий
CUDA/WGPU-запрос возвращает ошибку при недоступности исполнителя. Ни ошибка
операции, ни OOM не создают fallback или повторное исполнение. `DeviceInfo`
проверяет requested/selected/backend/ordinal и причину fallback; `capabilities`
описывает размещение операций, а `backend_stats` — успешные WGPU dispatches и
передачи. Эти сведения не являются инвентаризацией всех GPU или измерением памяти.

На host остаются bounded codecs, числовые readers, stateless RNG и явные
входы/выходы. CUDA soft-target cross-entropy и AdamW используют resident f64
вычисления с возвратом f32; integer IDs/labels имеют отдельные host-границы.
WGPU-feature предлагает Vulkan/DirectX 12/Metal путь для matmul/backward,
с CPU-хранением и остальными CPU-операциями. Это не полный mixed precision
и не асинхронный pipeline. Нативные ROCm/DirectML, multi-GPU и distributed training
не реализованы. [Выбор, сборка и исторические измерения](device-training.md).

## Дифференцирование

`value_and_grad(loss, params, context...)` принимает именованную функцию. `params` — f32 Tensor либо непустое рекурсивное tuple-дерево таких тензоров, включая именованные узлы `(name, subtree)`; loss возвращает скалярный f32 Tensor. Градиенты возвращаются в той же структуре. `sgd(params, gradients, lr)` создаёт новые значения параметров. `adamw_init` и `adamw` сохраняют явное tuple-состояние `(m,v,step)` и прежний алгоритм, поддерживая такое же дерево параметров. `clip_grad_norm` ограничивает общую норму его листьев; `assert_finite` явно проверяет числовое дерево. Прежний [контракт ядра обучения](training-core.md) дополняется [правилами новых структур](language-extensions.md#именованные-параметры-и-обучение).

Внутри дифференцируемой функции и её достижимых вызовов разрешён прямолинейный поддержанный tensor код. IO, item, loops/branches, recursion, вложенное дифференцирование и произвольные внешние вызовы отклоняются. Прежняя история параметров и история context не переносятся в новый вызов; результаты отсоединяются от tape.

Входные tuple позиции с одинаковым parameter handle отклоняются. Один параметр можно использовать повторно внутри loss. ReLU использует собственную конвенцию производной 0 в нуле.

`grad_accum_init/add/mean` накапливают взвешенное среднее градиентов вне autodiff. Состояние — `(mean_G, count:i64)`, где G повторяет Tensor либо непустой плоский tuple Tensor; add принимает положительное число items и проверяет конечность/точные формы. Обновление mean выполняется на выбранном устройстве во внутренних f64 с округлением в f32 после каждого add. Parameters остаются неизменными до единственного optimizer update окна. [API и исполняемый пример](training-core.md#накопление-градиентов).

## Данные, веса и разметка

`data_batches(path, features, targets, batch_size)` создаёт Dataset для CSV, TSV и JSONL/NDJSON; `csv_batches` сохраняет строгий CSV-контракт. Каждый цикл открывает новый ограниченный reader, оставляет последний неполный батч и выдаёт пару Tensor с общей динамической размерностью B. Статические ширины выводятся из строковых литералов выбора колонок; проверка программы не открывает источник. Путь относится к файлу `.nr`, содержащему вызов. Поддержаны числовые f32: reader формирует host-данные, затем runtime создаёт Tensor на устройстве сессии. Загрузка данных внутри autodiff запрещена. JSONL допускает нечисловые метаданные в невыбранных полях. CLI `data inspect` принимает файлы/папки и сообщает доступный адаптер; `label create --input` определяет текст и медиа. Это не декодер произвольных документов в обучающие тензоры.

`save_tensors` и `load_tensors` сохраняют f32 Tensor либо рекурсивное tuple-дерево таких тензоров в safetensors с проверкой структуры, форм и dtype по прототипу. Именованные узлы используют стабильные пути; перестановка именованных соседей сохраняет назначение весов, дубликаты имён отклоняются. Запись атомарная; загрузка копирует ограниченный буфер. Это веса для inference. Отдельные `save_state/load_state` сохраняют прежний формат `.nstate` с ограниченным деревом Tensor/i64/tuple и точными f32 bits, включая параметры и состояние AdamW.

`save_checkpoint/load_checkpoint` добавляют отдельный ограниченный формат `neura.checkpoint`: скаляры, строки, f32/i64 Tensor и tuple/list, версия формата, идентификатор RNG и SHA-256 состояния. Загрузка проверяет структуру, формы и dtype, а строки сравнивает с прототипом буквально. `fingerprint` позволяет закрепить модель и корпус. Шаг, эпоху, seed и cursor программа передаёт явно; стек и открытые readers автоматически не сохраняются. Новый формат не заменяет `.nstate` и журналы `text/model`.

`tokenize/decode_tokens` используют UTF-8 byte IDs `0..255` и padding ID `256`; `token_count` и `token_batch` читают текстовый корпус ограниченными батчами. `token_batch` принимает seed и cursor, возвращает входы, targets с ignore ID `-1` и следующий cursor. Это byte tokenizer, без BPE; [пример Transformer](../examples/transformer_byte/README.md) показывает обучение и продолжение в новом процессе.

`text prepare/train/evaluate/suggest` связывают принятую классификацию текста с обычной редактируемой программой `.nr`. Подготовка строит 256 word-hash/L2 признаков и one-hot цели, разделяет группы идентичного содержимого на train/validation/test и сохраняет строгий manifest. Новый запуск содержит снимок программы, данных, весов и hashes; существующие пути не перезаписываются. `predict` выполняется через сессию с копируемыми конечными CPU f32 входом/выходом и runtime guards, вычисляя модель на выбранном backend. Поэтому изменение функции модели влияет на настоящие предсказания. Receipt v5 закрепляет `DeviceInfo` и nullable `progress`; settings v4 сохраняет `accumulation_steps` и `generated_trainer_version`, dataset manifest сохраняет v1. `text prepare --accumulate N` задаёт 1..1024 microbatches на окно; default1 обновляет параметры после каждого batch без accumulator, больший N взвешивает mean-gradients фактическим числом строк и завершает неполное окно в конце эпохи. По умолчанию оценка использует записанный фактический backend, явное переопределение показывается в результате. Оценка показывает accuracy/confusion и train-majority baseline; предложения имеют status proposed и не получают выдуманную confidence. [Сценарий и ограничения](text-classification.md).

Локальная студия поддерживает классы и UTF-8 byte spans текста, нормализованные рамки изображений, рамки зафиксированных кадров видео с `time_ms`, интервалы видео/аудио и video_track с периодом/ключевыми рамками поверх live video. Фото и frozen canvas масштабируются и перемещаются; video/audio используют собственные элементы управления. Проект связывает источники с SHA-256, хранит происхождение и статус метки. Внешние предложения проходят проверку перед импортом, экспорт содержит только accepted. Сохранение использует ETag и межпроцессную файловую блокировку. Это разметка и экспорт; media Tensor Dataset, сегментация масок, автоматический трекинг и подключённая нейросеть пока отсутствуют. Полный [пользовательский цикл](data-workflows.md), [плееры и кадры](media-labeling.md), [контракт](rfcs/0002-data-and-review.md), [исследование](research-data-labeling.md) и [измерения](performance.md).

Классы можно добавлять, переименовывать и переставлять; удаление доступно только для классов, неиспользуемых ни в одном статусе. Переименование обновляет метки всех образцов одной операцией, сохраняя ID, targets, статус, происхождение и индивидуальные цвета. Необязательное `labeling` хранит инструкцию, цвета/описания классов и профили инструментов по модальности; старые проекты версии 1 сохраняют прежнее поведение. Профиль задаёт инструменты для новых меток в редакторе; существующие остаются доступны для проверки, исправления и экспорта. Настройки применяются локально, поддерживают Undo/Redo и сохраняются общей кнопкой Save; переносимый профиль содержит только конфигурацию.

Обычный `/api/project` принимает только изменения аннотаций; явный `/api/project/configuration` допускает также имя, классы и настройки. Оба пути сохраняют ETag и неизменность источников, их порядка и отпечатков. Проверяются UTF-8 бюджеты инструкции 16 KiB и описания класса 2 KiB, строгий `#RRGGBB`, допустимые инструменты и начальный режим. Отсутствующие необязательные настройки допустимы; явный `null` вместо `labeling`, инструкции, цвета или описания отклоняется без изменения проекта. Перед применением учитываются будущие переименования во всех метках и размер проекта в compact/pretty JSON до 8 MiB; файл переносимого профиля ограничен 2 MiB.


`text resume <run> <new-run> --epochs N` продолжает только завершённый неизменённый generated trainer v1. Обычный `.nr` получает `(epochs_this_run, mode)` из закреплённого `training-control.nstate`; Rust проверяет артефакты и публикует отдельный снимок. Receipt связывает completed epochs, родителя, его raw receipt hash и фактическое устройство. AdamW восстанавливает параметры/моменты/step, SGD — параметры. Изменённая программа может обучаться с `progress:null`; автоматическое продолжение для неё не заявляется. Существующие epoch journals и команды `text/model recover` восстанавливают опубликованные поколения по отдельным контрактам [текстового сценария](text-classification.md) и [собственных моделей](custom-model-training.md).

## Проверки и диагностика

Checker обходит все функции и обе ветви условия, не выполняя программу. Известные несовместимости дают error, неизвестные требования форм — guards. Runtime дополнительно проверяет фактические shapes на границах вызовов и операций.

JSON diagnostic format: [schema](../spec/diagnostic.schema.json). Summary: [schema](../spec/check-summary.schema.json). Spans используют UTF-8 byte offsets и hash точных исходных байтов; отображаемые столбцы считаются по Unicode scalar values. CLI/IO ошибки могут не иметь source span.

Exit codes: 0 — успех, 1 — ошибка программы или strict guard failure, 2 — CLI/IO, 3 — внутренний сбой. CLI `run` немедленно выдаёт `print` в stdout и `emit_metric(name, value, step)` в stderr; при `--json` метрики имеют отдельный JSONL-контракт. Уже выданный прогресс сохраняется при последующей ошибке. Старый runtime capture API по-прежнему возвращает строку печатного вывода при успешном выполнении.

Ошибки записи CLI, включая закрытый stdout, дают код 2 и diagnostic `NR-IO-006` в stderr, если он доступен. Ошибка самого stderr не вызывает повторный panic. Неполученный из-за ошибки записи summary не считается успешной проверкой.

Runtime имеет бюджеты шагов, глубины вызовов, tensor allocations, matmul work и вывода. `run --max-steps N`, `--max-total-elements N` и `--max-matmul-work N` независимо задают конечные накопительные бюджеты через неизменённый `ExecutionLimits`; прежние defaults сохранены. `--max-total-tensor-elements` — alias `--max-total-elements`. `--max-tensor-elements N` отдельно задаёт предел одного тензора через `ExecutionOptions`, по умолчанию 4 194 304 элемента. `text train` записывает более подходящие для подготовленного сценария budgets в запуск. Эти счётчики не измеряют живую память. Глубина вызовов и общий внутренний вывод Print/Metric ограничены независимо; процессная sandbox и точный учёт backend memory не реализованы.

При явном `run --device ... --json` stderr дополнительно содержит JSONL `execution_device`; stdout остаётся выводом программы. `doctor` возвращает один фактический выбор устройства. Opt-in `--execution-report new.json` атомарно публикует отдельный отчёт успешного main после синхронизации, без перезаписи. Время исключает инициализацию устройства, а `limits` обозначает пределы, не actual counters и не VRAM peak. [Контракт времени](device-training.md#время-и-отчёты).

## Проверка разработки

```powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
cargo test --workspace --locked
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
python scripts/verify_data_workflow.py --binary target/debug/neura.exe
python scripts/verify_text_workflow.py --binary target/debug/neura.exe
python scripts/verify_labeling_configuration.py --binary target/debug/neura.exe
node tests/media_capture_races.mjs
node tests/video_track_math.mjs
node tests/labeling_configuration_helpers.mjs
python research/contract_probe.py
python research/mlp_reference.py
```

Rust integration tests запускают реальный CLI, статические ошибки, runtime guards, регрессию, MLP, CSV и загрузку весов. Fixture MLP проверяет все 17 исходных градиентов против отдельного аналитического reference, предварительно сверенного с конечными разностями. Python нужен только для проверочных скриптов и воспроизведения исследовательских oracle; запуск языка от него не зависит.

## Исторические проверки до переноса

Все результаты в следующих разделах относятся к указанным прежним снимкам, а не к текущей сборке после переноса. Их hashes, числа тестов и аппаратные измерения сохранены как исторические свидетельства. Новые CPU, HTTP и браузерные проверки перечислены в [аудите переноса](import-audit-2026-11-10.md); NVIDIA для повторной проверки недоступна.

Поставка с продолжением обучения до переноса закреплена в [сводном отчёте resume](../research/results/resume-delivery.json). Предшествующий этап с накоплением градиентов также сохранён в [архивном отчёте](../research/results/archive/pre-resume-20261110-80df0653-7785a5be/accumulation-delivery.json).

### Проверка накопления градиентов

[Итог этапа](../research/results/accumulation-delivery.json) фиксирует 309 CPU Rust tests, 307 CUDA workspace tests и пять отдельно выполненных аппаратных тестов, строгий Clippy, release builds и совпадающие 70 исходных файлов. Бинарники: CPU `80df0653…167aa0`, CUDA `7785a5be…3241a`. Это проверка того этапа; следующий исторический срез относится к предшествующей ему реализации.

[Независимый oracle](../research/results/accumulation-numerics.json) исполняет одну программу на CPU и CUDA: 20 case-device проверок, включая weighted mean 4+1, конечные экстремальные значения и SGD/AdamW параметры/моменты после каждого окна двух эпох. В корпусе 13 строк, microbatch4 и accumulation3 дают окна 12 и 1; максимальное абсолютное расхождение с float64 reference — около `2,98e-8`. Это проверка конкретной семантики mean-gradients, без универсального утверждения об операторах, памяти и скорости.

[Реальный CSV-пример](../research/results/accumulation-example.json) прошёл четыре optimizer updates, сохранение и prediction в новом процессе на CPU/CUDA. [Default1 сравнение](../research/results/accumulation-default-compatibility.json) двух CPU-рецептов сохранило bytes программы/данных/весов/state прежней сборки при новых версиях settings/receipt. Это отдельные результаты, не перенос старых проверок на новые API.

### Результат локальной проверки

Ниже сохранён исторический срез до добавления накопления градиентов: CPU `9e519f72…7f8b2`, CUDA `101ef504…399be`. Он не подтверждает новые API. Отчёты закреплены в архиве; текущий независимый проверочный сценарий — [verify_accumulation.py](../scripts/verify_accumulation.py). CPU-прогон и успешная сборка CUDA сами по себе не считаются доказательством выполнения на GPU.

10 ноября 2026 года на Windows x86_64 MSVC с Rust 1.99.1 прошли 290 CPU Rust tests: 88 core, 99 runtime, 60 data и 43 CLI. [Исторический CPU release-прогон](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/device-release-checks.json) фиксирует успешные fmt, строгий Clippy, tests и release build. SHA-256 CPU-бинарника `dist/neura.exe`: `9e519f723e1fefa3caa5b5ff435c3d1d493400a25519e01ee12d038e0f07f8b2`. Это не включает аппаратные CUDA-тесты. [Архив среза до аудита](../research/results/archive/technical-audit-20261110-e9cce9c6-3f892177/device-release-checks.json) сохраняет его отдельный fingerprint.

[Пять проверок устройств на CPU-сборке](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/device-execution-cpu.json) покрывают doctor и причину auto fallback, строгий отказ CUDA до пользовательского I/O, отдельный синхронизированный execution-report без перезаписи, receipt v3 с устройством и явное переопределение inference. Тот же CPU release повторно прошёл smoke 23, текстовый SGD workflow 22, data/HTTP workflow 55, configuration HTTP/CLI 14 и training-core oracle 17 проверок.

CUDA release `dist/cuda/neura.exe` с SHA-256 `101ef504569cc9a7e9bb9fe9f75ad87ad372abf908fc4db93bdabdda10d399be` собран без LNK4098. [Отчёт сборки и parity](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/cuda-release-checks.json) фиксирует CUDA workspace: 288 passed и 4 ignored; отдельно запущены и прошли три аппаратных parity-теста и один тест scalar allocation budget. Строгий CUDA Clippy также завершился успешно. Feature-зависимый состав тестов отличается от CPU, поэтому эти числа не складываются с CPU290. Оба release закрепляют одинаковые 67 исходных файлов.

[Семь CLI-проверок](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/device-execution.json), где `cuda_exercised:true`, дополнительно сравнивают CPU/CUDA forward, исходные градиенты, AdamW и моменты двухслойной модели в заданных допусках, загрузку состояния между backend, запрет повторного выполнения после ошибки и receipt/inference override. Это локальные проверки, без утверждения о всех GPU или скорости.

[Локальный CUDA-комплект](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/cuda-runtime-bundle.json) содержит исполняемый файл, необходимые NVIDIA runtime DLL и соответствующие лицензии; doctor со строгим `cuda:0` проверен из обычного PowerShell. Драйвер и компилятор в комплект не входят. [GPU-демо состояния](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/training-gpu-demo.json) исторической сборки `101ef504…399be` выполняет 20 шагов и затем ещё 20 в новом процессе: loss четырёх учебных строк меняется `0.29835957 → 0.14706953`. Это не held-out качество и не performance benchmark. [Команды без Python](device-training.md#проверенный-cuda-release-и-демо).

[Технический аудит](technical-audit.md) устранил экспоненциальное копирование ограничений, символических форм и составных типов, ограничил static/runtime value work и UTF-8 вывод, исправил CR coordinates, scalar allocation charges и публикацию предложений внутри сохранённого run. [17 CLI-регрессий](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/audit-regressions.json) дополняют unit tests. На одинаковых входах две runtime-пробы до исправления достигали внешнего предела 256 MiB; после него снимки OS PeakWorkingSetSize показывали 4,81 и 6,48 MiB, с ожидаемыми успехом и контролируемым отказом. Это короткие контрпримеры resource gap, без измерения полного пика baseline или памяти обучения. Статическая Tensor-диагностика теперь не приписывает device до выбора execution session.

[Независимые численные проверки](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/numerical-audit.json) прошли десять математических сценариев на каждом из CPU и CUDA. Для [побайтово одинаковой программы baseline/final](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/numerical-baseline-comparison.json) наблюдавшиеся loss/gradients совпали численно. [Итог аудита](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/technical-audit-checks.json) фиксирует область доказательств; это не полный охват операторов и не измерение скорости.

[Исторические замеры трёх фиксированных задач](../research/results/archive/technical-audit-20261110-e9cce9c6-3f892177/training-device-benchmark.json) относятся к CUDA-сборке `3f892177…ef180` до технического аудита. После исправлений замеры не повторялись. В отчёте три CPU/CUDA пары на задачу, с раздельными синхронизированным main и временем всего процесса. Во всех наблюдениях CUDA медленнее CPU; GPU был занят посторонней работой — [снимки окружения](../research/results/archive/technical-audit-20261110-e9cce9c6-3f892177/training-benchmark-environment.json) показывают 98% до и 97% после. Это условный диагностический результат прежней сборки, без изолированного сравнения, измерения пиковой VRAM или установленной причины всего разрыва. [Таблица и границы вывода](device-training.md#замеры-на-общем-gpu).

Проверены также загрузка модулей на стеке 1 MiB, ограничения графа, выход через symbolic link, одинаковый результат MLP в одном и нескольких файлах, локальные spans импортов и закрытые потоки вывода CLI. Проверки покрывают неполные CSV-батчи, бюджеты до накопления всех источников/подсказок, повреждённые веса, одновременные сохранения, физический manifest через symlink, модальности audio/frame_box/video_track, интерполяцию и ограничения ключевых рамок, а также необязательный цвет метки с сохранением provenance и совместимости старых JSON.

Оптимизированный исполняемый файл прошёл 23 smoke case, включая намеренные ошибки, strict guards, модульный MLP, проверку CSV-программ и создание проекта с обучением и отдельным inference без перезаписи существующих файлов. На фиксированном XOR примере MSE уменьшился с 1.2629075 до примерно 4.48e-13; предсказания близки к `[-1, 1, 1, -1]`. Разбиение на модули сохранило тот же stdout и численный результат. Это демонстрация корректного маленького training workflow, без утверждения о превосходстве скорости или качестве больших моделей.

Отдельный [workflow report](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/data-workflow.json) фиксирует 55 проверок release-бинарника: CSV training и fresh-process weight reload, поток/eager с равными значениями, текстовый импорт, proposals и локальный HTTP API с конфликтами сохранения, audio/video byte ranges и точным HEAD Content-Length. Audio Segment, Video FrameBox и VideoTrack сохраняются, повторно читаются и экспортируются вместе с периодом, ключевыми рамками и цветом; неподходящие модальности, геометрия, времена и цвета отклоняются. Изменение цвета не повышает статус предложения модели; принятие и экспорт сохраняют цвет и сведения о происхождении.

Дополнительно пройдены 3 [детерминированных теста захвата](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/media-capture-races.json): callback во время seek не связывает старый timestamp с новыми пикселями; timeout незавершённого seek не создаёт снимок; переход к другому образцу отменяет прежнюю работу. Они исполняют actual media functions с управляемыми событиями и дополняют браузерные проверки, не имитируя доказательство декодирования. Ещё 4 [регрессии геометрии и отмены](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/video-track-math.json) исполняют функции из редактора: сокращение периода с 256 положениями не создаёт лишних точек; обрезка между положениями сохраняет траекторию и исключённый конец; пустой участок до/после опорных точек удерживает геометрию; отмена после смены образца не выбирает чужую метку с тем же ID.

Браузерные и визуальные отчёты ниже — исторические прогоны. HTML студии того среза имел SHA-256 `c192a969b0f60aa7b227bddf8a8de9f4ad6b1b9da394326b9d0863035899ac1c`, совпадающий с отчётами card-edit, keyboard-ranges, dataset-configuration и profile-settings. После переноса HTML изменён, и новая браузерная проверка зафиксирована отдельно в [аудите переноса](import-audit-2026-11-10.md). Более ранние отчёты остаются привязаны к собственным снимкам; совпадение HTML само по себе не подменяет повторную проверку всего нового бинарника.

40 [браузерных E2E gates](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/card-edit-browser.json) проверяют Unicode/provenance, цвета, рамки, реальные video/audio decoder, waveform, FrameBox/PNG и перезагрузку. Проверены создание отрезка одним жестом, изменение границ и сдвиг без дубликата, нулевое итоговое движение, отмена через Escape/pointercancel/navigation, zoom, удаление с полным Undo и защита Delete при вводе. Видео сразу открывает режим объектов. Новые сценарии проверяют рисование рамки поверх live video, отдельные периоды объектов, изменение положения и размера с сохранением того же ID, интерполяцию и удержание крайних положений, исключённый конец периода, границы видеопикселей на трёх размерах окна, обрезку периода, удаление ключевого положения и сохранение происхождения модельного предложения при отсутствии правки. Карточка «Изменить» проверяется на дробной рамке, нарисованной мышью: смена класса при закрытых координатах сохраняет точную геометрию, совместное исправление класса и координат переживает сохранение/перезагрузку, выход рамки за изображение показывает ошибку без изменения проекта. Отданный HTML сверяется с исходником, console/network errors пусты. Предыдущие [37 video-track gates](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/video-tracks-browser.json), [28 timeline gates](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/timeline-studio-browser.json), [18 UX gates](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/ux-studio-browser.json) и [14 media gates](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/media-studio-browser.json) сохранены как свидетельства своих сборок. Удобство для новых пользователей, VFR/EXIF corpus и экономия времени разметчика требуют отдельного исследования.

10 [проверок удержания B в реальном браузере](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/keyboard-ranges-browser.json) дополнительно проверяют растущий аудиоинтервал по часам плеера, физическую клавишу B/И, игнорирование повтора, выбранный класс/цвет, ровно одну human-метку при отпускании, Undo/Redo и сохранение/перезагрузку. Проверены фокус в полях и dialog, Escape, перемотка, навигация, нулевая длительность, восстановление выбранного отрезка и карточки при отмене, закрытие старой формы после добавления, видео только в режиме отрезка и удержание экранной кнопки на ширине 390 px. Потеря фокуса окна в headless Chrome проверяется явно помеченным событием window blur, без утверждения о реальном переключении окон ОС.

Настройки датасета прошли [14 HTTP/CLI проверок](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/labeling-configuration-workflow.json) и [10 браузерных сценариев](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/dataset-configuration-browser.json): классы, атомарное переименование, сохранение provenance, общий Save/Undo, профили инструментов и перенос конфигурации на новые источники. [4 регрессии функций редактора](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/labeling-configuration-helpers.json) покрывают будущий размер переименованных меток, переполнение pretty JSON при допустимом compact запросе, строгие типы цвета/списков и обмен названиями с Undo/Redo. В [12 визуальных срезах](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/profile-settings-inspect.json) настроек и рабочей инструкции на трёх ширинах — 0 FAIL. Эти результаты подтверждают проверенное поведение, без измерения удобства или качества обучения.

Текстовый рецепт `--recipe sgd` прошёл [22 проверки release-бинарника](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/text-workflow.json), включающие 34 реальных вызова CLI. Все 771 параметр после одного SGD update сверены с независимым численным reference: максимальная ошибка около 1.16e-9 при допуске 1e-6. Предсказания настоящей `.nr` сверены по значениям и MSE, метрики — по accuracy/confusion/majority. Проверены изменение `forward`, исключения и дубликаты, imports snapshot, drift, запрет перезаписи и повтор предложений после отклонения. Искусственный пример дал 9/9 на test против majority 3/9; это свидетельство интеграции, без вывода о качестве реального NLP. [Предыдущий прогон 220 Rust tests до нового ядра](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/text-release-checks.json) привязан к своему снимку исходников. [Демо](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/text-demo.json) фиксирует сохранённую программу, модель и шесть предложений для студии.

Машинный [smoke report](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/neura-smoke.json) хранит stdout/stderr, exit codes, hashes исходников и бинарного файла. Повторение на собранном бинарном файле:

```powershell
python scripts/smoke.py --binary target/release/neura.exe
python scripts/verify_data_workflow.py --binary target/release/neura.exe
python scripts/verify_text_workflow.py --binary target/release/neura.exe
python scripts/verify_labeling_configuration.py --binary target/release/neura.exe
```

Первичная локальная платформа — Windows x86_64 MSVC. Workflow CI настроен на Windows и Linux, но удалённый запуск пока не выполнялся; отсутствие прогона не считается подтверждением переносимости. Потребительские преимущества относительно Python и baseline-инструментов остаются предметом отдельного испытания по [плану](validation.md).


Новое ядро обучения проходит [17 независимых проверок](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/training-core.json) с 39 вызовами готового CLI: фиксированные RNG-векторы, cross-entropy и обе производные, finite differences, AdamW по умолчанию и с заданными коэффициентами, строгая загрузка и точное продолжение состояния в другом процессе. Все 771 параметр нового текстового рецепта после первого шага имеют максимальную ошибку 0 относительно отдельного reference; ошибки моментов не превышают 9.32e-10. На искусственных данных train cross-entropy снизилась с 1.11380279 до 0.08161954 за 20 эпох. Это проверка корректности, а не качества реального датасета или превосходства производительности.

[Предыдущий полный прогон ядра обучения](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/training-release-checks.json) фиксирует 255 Rust tests и свой бинарник; CPU-прогон того среза с 290 tests указан выше. [Готовое демо состояния](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/training-demo.json) сохраняет шаг 40 после отдельных процессов с шагами 20 и 40; loss четырёх учебных строк снижается 0.29835957 → 0.14706953. [Контракт и запуск](training-core.md).
