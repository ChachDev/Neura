# Neura

### Языковая модель: полный локальный цикл

`neura lm` создаёт небольшую Transformer-модель на обычном Neura:
именованные поля и типы, накопление градиентов по полезным токенам, AdamW,
график learning rate, независимая оценка и генерация. По умолчанию каждое обновление имеет
контрольную точку; продолжение и восстановление выполняются в новой папке.
Состояние модели хранится в памяти между обновлениями. Добавлены BPE-токенизатор
(`lm new --vocab 512`), чтение корпуса по документам, пакетная оценка и KV cache
для генерации штатной модели. Без `--vocab` сохраняется байтовый режим.
Новые опции добавляют RoPE, f32 LoRA для Q/V, проверяемый дисковый кеш токенов,
перенос сохранённого запуска на другое устройство и настройку частоты checkpoint.
По умолчанию остаются CPU, f32, обучаемые абсолютные позиции и сохранение каждого
шага; исходники прежних штатных проектов сохраняют совместимость.

```powershell
./target/debug/neura.exe lm new target/lm-project
./target/debug/neura.exe lm plan target/lm-project --json
./target/debug/neura.exe lm train target/lm-project target/lm-run --steps 20
./target/debug/neura.exe lm evaluate target/lm-run --split validation
./target/debug/neura.exe lm generate target/lm-run --prompt "Neura" --tokens 32
./target/debug/neura.exe lm resume target/lm-run target/lm-run-more --steps 20
```

[Данные, настройки и восстановление](docs/lm-workflow.md) ·
[BPE, состояние в памяти и кеш](docs/lm-scaling.md) ·
[Большие словари, корпуса и компактный GQA](docs/lm-scalability.md) ·
[Обучение без полной матрицы логитов](docs/lm-chunked-loss.md) ·
[RoPE и контекст](docs/lm-context.md) ·
[LoRA и объединение весов](docs/lm-adapters.md) ·
[Дисковый кеш токенов](docs/lm-data-cache.md) ·
[Перенос и политика сохранений](docs/lm-portability-and-recovery.md) ·
[Бинарные контрольные точки](docs/binary-checkpoints.md).
Это ограниченный сценарий для небольших моделей. Качество большой LLM,
ускорение и аппаратная корректность новых путей CUDA/WGPU требуют отдельных
измерений. `--precision bf16-rounded` округляет матричные проекции; хранение
весов и оптимизатор остаются f32. Полного mixed precision и распределённого
обучения пока нет.

```powershell
neura lm new target/rope-project --architecture rope --context 256 --width 16 --heads 4
neura lm train target/rope-project target/rope-run --steps 20 --checkpoint-every 5 --keep-last 3
neura lm adapt target/rope-run target/adapter-project --rank 2 --alpha 4
neura lm train target/adapter-project target/adapter-run --steps 20
neura lm merge target/adapter-run target/merged-run
neura lm evaluate target/merged-run --device cpu --split validation
```

Выходные папки должны быть новыми. LoRA обучает только f32-поправки Q/V при
замороженной базе; объединение создаёт обычную модель с новым оптимизатором.

Собственный язык программирования для ML: `.nr` → проверка типов и форм → выполнение и обучение.

Neura использует Python-подобный синтаксис, собственные lexer/parser, проверку типов и интерпретатор на Rust. `neura-core`, `neura-runtime` и `neura-data` — внутренние части реализации; программы пользователя пишутся на Neura и запускаются командой `neura run`. Python и его ML-пакеты для запуска не требуются. Вычисления и autodiff выполняются через проверяемые исполнители: Candle для прежних CPU/CUDA-режимов и собственный portable-граф для `portable-cpu` и `wgpu-resident:N`. Новый WGPU-режим хранит модель и выполняет обучение на GPU; его аппаратная совместимость и скорость ещё требуют проверки. [Резидентный LLM-исполнитель](docs/resident-llm.md). Опциональный `wgpu-hybrid:N` выполняет матричные произведения и их backward на GPU, сохраняя тензоры, остальные операции и AdamW на CPU. Это гибридное исполнение с передачей данных на каждой матричной операции, без обещания ускорения.

Текущая alpha обучает небольшие модели из CSV, TSV, JSONL и байтового текста, сохраняет веса и продолжает обучение в новом процессе. Подтверждённые классы текста можно подготовить в датасет, обучить обычной программой `.nr`, оценить и вернуть предложения модели в студию. Добавлен [учебный causal Transformer](examples/transformer_byte/README.md): byte IDs, embedding, attention и checkpoint с явным состоянием. Полное mixed precision и обучение больших LLM пока не реализованы; небольшой пример не доказывает качество большой языковой модели.

## Содержание

- [Установка](#установка)
- [Использование](#использование)
- [Текущие возможности](#текущие-возможности)
- [Документация](#документация)
- [Участие](#участие)
- [Лицензия](#лицензия)

## Установка

Все команды сборки и проверки выполняются из корня репозитория, рядом с этим
README и `Cargo.toml`. Здесь находится единственный рабочий Cargo workspace
с исходниками в `crates/`.

Нужен Rust 1.99.1. На Windows используется MSVC toolchain и Visual Studio C++ Build Tools; CUDA и Python для запуска языка не требуются.

```powershell
cargo build --release --locked
cargo install --path crates/neura-cli --locked
```

Установка помещает `neura` в Cargo bin directory; этот каталог должен присутствовать в PATH. До установки можно использовать `cargo run -p neura-cli --` вместо `neura`.

Для NVIDIA CUDA собирайте `neura-cli` с `--features cuda`; нужны совместимые Toolkit/NVCC, C++ compiler и драйвер. [Сборка и выбор устройства](docs/device-training.md) описывают отдельную CUDA-сборку и её ограничения. CPU-сборка продолжает работать без CUDA Toolkit.

Для гибридного WGPU-исполнения используйте `--features wgpu` и явный выбор
`--device wgpu-hybrid:0`. Совместимость адаптера определяется при запуске;
наличие feature не доказывает аппаратную поддержку. [Режимы и проверка](docs/portable-backends.md).

## Использование

```text
fn main() -> unit:
    let x = tensor([[1.0, 2.0], [3.0, 4.0]])
    let weights = tensor([[2.0], [1.0]])
    print(x @ weights)
```

### CLI

```powershell
neura new my-model
neura check my-model
neura run my-model
neura run my-model/predict.nr
neura run examples/hello.nr
neura check examples/tensors.nr --json
neura run examples/linear_regression.nr
neura run examples/train_mlp.nr
neura run examples/next_token
neura run examples/transformer_byte
neura run examples/transformer_byte/resume.nr
neura run examples/modular
neura check examples/dynamic_guard.nr --strict
neura doctor --json
neura run examples/train_mlp.nr --device auto
```

Один обучающий код для трёх форматов:

```text
let training = data_batches("train.jsonl", "x1,x2", "y", 64)
```

Можно заменить источник на CSV или TSV, сохранив тот же цикл `for batch in training`. [Рабочий пример](examples/unified_data/main.nr) обучает три одинаковые модели и проверяет их равенство; запустите `neura run examples/unified_data`. `csv_batches` сохранён для программ, которым нужен именно CSV.

Общий вход источников:

```powershell
neura data inspect ./my-data
neura label create labels.json --classes объект,речь --input ./media
```

`inspect` принимает файл или папку и показывает формат и доступный адаптер. `--input` автоматически добавляет текст, фото, видео и аудио; флаг можно повторять. Определение PDF, Parquet или неизвестного бинарного файла не означает, что их декодер уже реализован. [Контракт данных](docs/data-workflows.md).

`check` не выполняет программу. Результат — `verified`, `guarded`, `invalid` либо `unsupported`. `--strict` отклоняет оставшиеся условия форм. Пример `dynamic_guard.nr` специально содержит несовместимые runtime размеры; `shape_error.nr` показывает статическую ошибку.

`new` создаёт `main.nr`, `model.nr`, `train.csv`, `validation.csv`, `predict.nr` и README. Обучение проверяет MSE на отдельных данных и сохраняет `model.safetensors`; `predict.nr` загружает веса для предсказания. Родительская папка должна существовать. Существующие файлы и папки не перезаписываются. `run` и `check` принимают папку проекта с точкой входа `main.nr`.

`model.nr` задаёт initialization, параметры, prediction/loss и recipe; общий
`main.nr` управляет AdamW, accumulation и native state. Два [MLP-примера](examples/custom-training/README.md)
используют одинаковый trainer. Для сохранения каждой завершённой эпохи и
восстановления после прерывания доступны отдельные команды текущей сборки:

```text
neura model train examples/custom-training/classification my-run --epochs 4 --checkpoint-dir my-journal
neura model recover my-journal recovered-run
neura model resume my-run next-run --epochs 2 --checkpoint-dir next-journal
```

Выходные пути должны быть новыми. Журнал и snapshot независимы от исходной папки;
recovery повторяет незавершённую эпоху с последнего полного checkpoint. Изменённые
code/data/settings или несовместимое native state дают отказ. Контракт v1
ограничен фиксированным порядком CSV и AdamW без shuffle/RNG; automatic validation
в `model train` не выполняется. [Контракт и команды](docs/custom-model-training.md).

JSON-режим `check` выводит diagnostics и summary как JSON Lines в stdout. При `run --json` ошибки и события `emit_metric(name, value, step)` идут в stderr, а `print` — в stdout. Прогресс выдаётся сразу и сохраняется при последующей ошибке. Явный `--device` дополнительно выводит в stderr запись `execution_device`; без этого флага сведения об устройстве не добавляются. `--execution-report new.json` отдельно сохраняет устройство и синхронизированное время успешного исполнения.

`run` по умолчанию использует CPU. `--device cuda:N` строго выбирает NVIDIA GPU с указанным ordinal; `auto` проверяет CUDA 0 и может выбрать CPU с явной причиной до выполнения программы. Ошибка операции или нехватка памяти не запускает программу повторно на CPU. `doctor` показывает один фактический выбор устройства, а не список всех GPU.

При ошибке записи вывода CLI завершает работу с кодом 2 и пытается сообщить об ошибке в stderr.

`new --json` выдаёт в stdout запись [project_created](spec/project-created.schema.json); при ошибке — diagnostic в stderr.

### Разметка данных

Готовая демонстрация текста, рамок, кадров видео и аудио:

```powershell
neura label serve examples/labeling/media-demo.json
```

Свой проект из текстового столбца CSV:

```powershell
neura label import-csv examples/labeling/tickets.csv text tickets.json --classes положительно,проблема,вопрос
neura label suggest tickets.json examples/labeling/keywords.json
neura label serve tickets.json
```

Откройте локальный URL, напечатанный сервером. Доступны выделение текста, рамки изображений и зафиксированных кадров видео, интервалы аудио/видео, собственный плеер, горячие клавиши, undo/redo и сохранение. `suggest` создаёт подсказки по вашим ключевым словам. Для предложений внешней модели есть `label import-proposals`; редактор требует их проверки человеком. `label export` выгружает только подтверждённые метки.

Настройки датасета позволяют добавлять и переименовывать классы, выбирать их цвета и порядок клавиш 1–9, описывать правила и оставлять нужные инструменты для каждой модальности. Настройки сохраняются вместе с проектом; переносимый профиль можно использовать с другими данными через `label create --profile` и `label import-csv --profile`. [Настройка и повторное использование](docs/media-labeling.md#настроить-датасет).

Номер и выбранный цвет связывают объект с его карточкой и отметкой на шкале. Нажатие на карточку показывает нужный объект; у отрезка доступны явные начало, конец и длительность. Цвет каждой метки можно изменить и сохранить.

Для звука, а также видео в режиме «Отрезок», протяните свободный участок шкалы — отрезок появится сразу. Потяните границу выбранной метки для изменения или её середину для переноса. Масштаб шкалы помогает точности; короткая звуковая волна строится автоматически. Во время прослушивания можно удерживать B (И в русской раскладке): отпустите клавишу в конце нужного участка, чтобы создать метку выбранного класса. «Удалить» и Delete убирают метку, а Ctrl+Z возвращает её целиком.

Для объекта в видео обведите его прямо на плеере в режиме «Объекты видео» и задайте время появления/исчезновения. Рамка показывается поверх видео в его периоде. Перемещение или изменение размера рамки в другом моменте задаёт ключевое положение того же объекта; между положениями используется линейная интерполяция. Это ручная разметка, автоматическая модель слежения пока не подключена.

Создание смешанного проекта, команды и форматы: [данные и разметка](docs/data-workflows.md), [работа с медиаплеерами](docs/media-labeling.md). Медиа пока не превращается автоматически в Tensor Dataset для обучения.

### Обучение по разметке текста

```powershell
neura text prepare examples/text_classification/labeled.json ./tickets-data --epochs 20 --batch 16
neura text train ./tickets-data ./tickets-run-001
neura text evaluate ./tickets-run-001 --split test
neura text suggest ./tickets-run-001 examples/text_classification/unlabeled.json ./ticket-proposals.jsonl
```

Папки и файл результата должны быть новыми. В `tickets-data/main.nr` находятся редактируемые функции модели и обучения. Оценка и предложения исполняют её настоящую функцию `predict`; подтверждение предложений остаётся за человеком. Manifest закрепляет признаки, классы и три выборки, а запуск — программу, данные, веса, сборку Neura и фактическое устройство. Для обучения доступен `text train --device cpu|auto|cuda:N`; оценка использует сохранённый backend, пока явно не указан другой. Учебный пример искусственный и не доказывает качество на реальных обращениях. [Полный рабочий цикл](docs/text-classification.md).

## Текущие возможности

Функции с аннотациями, локальный вывод типов, `let`/`var`, tuples, списки, `if`/`for`, строки, `i64` и `f32`. Tensor[f32] поддерживает broadcasting, batched matmul, transpose двух осей, reshape, sum/mean по осям с `keepdims`, softmax/log-softmax, tanh/ReLU, MSE, `value_and_grad` и SGD. Tensor[i64] хранит токены и class IDs; добавлены embedding, layer norm и causal attention. Одно устройство выбирается на сессию исполнения. `item` извлекает скаляр вне дифференцируемой функции.

Локальные модули используют явные импорты: `from models.mlp import loss as objective`. Имена функций из разных файлов изолированы; autodiff проходит через импортированные функции. Правила поиска и ограничения описаны в [документации модулей](docs/modules.md).

`csv_batches` читает выбранные числовые колонки ограниченными батчами и сохраняет последний неполный батч. `save_tensors`/`load_tensors` сохраняют и проверяют веса в safetensors, включая именованные деревья параметров. Файловый IO запрещён внутри autodiff. Для длинных запусков доступны `--max-steps`, `--max-total-elements` (также `--max-total-tensor-elements`), `--max-tensor-elements` и `--max-matmul-work`. Это отдельные логические бюджеты, а не измерение живой RAM/VRAM.

Для классификации доступны `randn(seed, ...)`, `cross_entropy`, `adamw_init/adamw` и сохранение явного состояния через `save_state/load_state`. Текстовый генератор по умолчанию использует AdamW; `--recipe sgd` сохраняет простой прежний baseline. [Контракт и пример продолжения](docs/training-core.md).

Новые `token_batch`, `clip_grad_norm`, `assert_finite` и `save_checkpoint/load_checkpoint`
дополняют существующее ядро. Прежние RNG, soft-target cross entropy, native state
и журналы `text/model` сохранены. [Контракты расширений и совместимость](docs/language-extensions.md).

`text prepare --batch 4 --accumulate 3` накапливает mean-gradients по фактическому числу строк и обновляет параметры раз в окно, включая последнее неполное. API `dim` и `grad_accum_*` доступен обычным `.nr` программам. [Пример с 13 строками](examples/gradient_accumulation/README.md) показывает microbatches 4 и окна 12+1 без обещания ускорения или полного checkpoint.

`rope(x, offset, theta)` и `matmul_bf16(a, b)` доступны обычным `.nr` программам
и участвуют в autodiff. BF16-rounded — явный режим округления проекций, а LoRA —
отдельный f32-сценарий адаптации; ни один не включается автоматически при выборе GPU.
MLP использует фиксированные данные XOR и начальные параметры. Package manager,
Python bridge, специальные `model`/`train` блоки и multi-GPU пока не реализованы.
Точные новые контракты описаны в [справочнике расширений](docs/language-extensions.md).

## Документация

- [Аудит правильного архива и проверка переноса](docs/import-audit-2026-11-10.md)
- [Расширения языка, потоковый текст и Transformer](docs/language-extensions.md)
- [Разработка и проверка реализации](docs/implementation.md)
- [План развития: этапы, зависимости и критерии приёмки](docs/development-roadmap.md)
- [Масштабирование моделей: текущие пределы, память и архитектура исполнителей](docs/model-scale-architecture.md)
- [Технический аудит: исправления, доказательства и приоритеты](docs/technical-audit.md)
- [Модули и создание проектов](docs/modules.md)
- [Данные, обучение и разметка](docs/data-workflows.md)
- [Классификация текста от разметки до предложений модели](docs/text-classification.md)
- [CPU/CUDA, сборка и отчёты исполнения](docs/device-training.md)
- [CPU, CUDA и гибридный WGPU: возможности и аппаратная проверка](docs/portable-backends.md)
- [RoPE и ограничения длинного контекста](docs/lm-context.md)
- [LoRA: замороженная база, адаптация и объединение](docs/lm-adapters.md)
- [Проверяемый дисковый кеш токенов](docs/lm-data-cache.md)
- [Перенос устройств, интервалы checkpoint и восстановление](docs/lm-portability-and-recovery.md)
- [Фото, кадры видео и аудио](docs/media-labeling.md)
- [Контракты данных и проверки разметки](docs/rfcs/0002-data-and-review.md)
- [Исследование инструментов разметки](docs/research-data-labeling.md)
- [Метод и результаты измерений памяти и времени](docs/performance.md)
- [Проект семантики](docs/rfcs/0001-core-contract.md)
- [Стратегия](docs/strategy.md)
- [Исследование развития языка и сравнение с Soup](docs/research-neura-direction-2026-11.md)
- [Критерии качества](docs/validation.md)
- [Исходная концепция](docs/vision.md)

## Участие

[Автоматические проверки](.github/workflows/ci.yml) запускаются при push и pull
request на Windows, Linux и macOS. Они собирают именно корневой workspace.
[Проверка CUDA](.github/workflows/cuda.yml) запускается вручную на подготовленном
Linux runner с NVIDIA и меткой `cuda`; обычная CPU-проверка не требует GPU.
Для WGPU есть [отдельный workflow](.github/workflows/wgpu.yml). CPU-тесты и
проверка шейдера без устройства не заменяют аппаратный запуск. Исторические
CUDA-отчёты относятся к указанным в них бинарникам и не подтверждают новые пути v6.

Проверки разметчика используют установленный Chrome, Edge или Chromium и Node 22+;
браузер и пакеты не скачиваются. `NEURA_BROWSER` задаёт нестандартный путь браузера.
Команда создаёт отдельные локальные проекты и профили браузера, проверяет все
четыре модальности, настройки, клавиатуру и сенсорный ввод:

```powershell
python scripts/verify_labeling_browser.py --binary target/debug/neura.exe --suite all --output target/labeling-browser
```

JSON-отчёты и снимки экрана сохраняются в каталоге результата. Для отдельного набора
есть `--suite browser`, `--suite configuration` и `--suite keyboard`.
На Linux путь бинарника указывается без `.exe`.

Для изменений нужны воспроизводимый пример и проверки затронутого поведения. Перед передачей изменений выполняются `cargo test --workspace --locked`, `cargo fmt --all --check` и `cargo clippy --workspace --all-targets --locked -- -D warnings`. Публичный tracker и политика внешних PR пока не настроены; вопросы обсуждаются с автором проекта.

## Лицензия

Исходный код и документация Neura распространяются под Apache License 2.0.
Полный текст лицензии находится в [LICENSE](LICENSE).

Лицензия Neura не меняет условия использования сторонних библиотек, датасетов и
весов моделей. При распространении сборок необходимо включать применимые лицензии
и уведомления сторонних компонентов, в том числе библиотек NVIDIA в CUDA-комплекте.
