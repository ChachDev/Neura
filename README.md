# Neura

Собственный язык программирования для ML: `.nr` → проверка типов и форм → выполнение и обучение.

Neura использует Python-подобный синтаксис, собственные lexer/parser, проверку типов и интерпретатор на Rust. `neura-core`, `neura-runtime` и `neura-data` — внутренние части реализации; программы пользователя пишутся на Neura и запускаются командой `neura run`. Python и его ML-пакеты для запуска не требуются. Вычисления и autodiff выполняет Candle CPU через адаптер с правилами Neura.

Текущая alpha обучает небольшие модели на CPU из CSV, TSV, JSONL и байтового текста. Есть регрессия, MLP и маленький causal Transformer: целочисленные токены, embeddings, attention, AdamW, живые метрики и сохранение полного явного состояния обучения. Разметчик помогает подготовить данные. Подготовлен [экспериментальный CUDA backend](docs/cuda.md), пока без проверки на NVIDIA. Смешанная точность и распределённое обучение не реализованы; примеры не доказывают качество большой языковой модели.

## Содержание

- [Установка](#установка)
- [Использование](#использование)
- [Текущие возможности](#текущие-возможности)
- [Документация](#документация)
- [Участие](#участие)
- [Лицензия](#лицензия)

## Установка

Нужен Rust 1.99.1. На Windows используется MSVC toolchain и Visual Studio C++ Build Tools; CUDA и Python для запуска языка не требуются.

```powershell
cargo build --release --locked
cargo install --path crates/neura-cli --locked
```

Установка помещает `neura` в Cargo bin directory; этот каталог должен присутствовать в PATH. До установки можно использовать `cargo run -p neura-cli --` вместо `neura`.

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
neura run examples/next_token/predict.nr
neura run examples/transformer_byte
neura run examples/transformer_byte/resume.nr
neura run examples/modular
neura check examples/dynamic_guard.nr --strict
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

JSON-режим `check` выводит diagnostics и summary как JSON Lines в stdout. При `run --json` ошибки и структурированные метрики идут в stderr, а `print` — в stdout. Вывод поступает сразу; уже напечатанный прогресс сохраняется при последующей ошибке.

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

Номер и выбранный цвет связывают объект с его карточкой и отметкой на шкале. Нажатие на карточку показывает нужный объект; у отрезка доступны явные начало, конец и длительность. Цвет каждой метки можно изменить и сохранить.

Для звука, а также видео в режиме «Отрезок», протяните свободный участок шкалы — отрезок появится сразу. Потяните границу выбранной метки для изменения или её середину для переноса. Масштаб шкалы помогает точности; короткая звуковая волна строится автоматически. «Удалить» и Delete убирают метку, а Ctrl+Z возвращает её целиком.

Для объекта в видео обведите его прямо на плеере в режиме «Объекты видео» и задайте время появления/исчезновения. Рамка показывается поверх видео в его периоде. Перемещение или изменение размера рамки в другом моменте задаёт ключевое положение того же объекта; между положениями используется линейная интерполяция. Это ручная разметка, автоматическая модель слежения пока не подключена.

Создание смешанного проекта, команды и форматы: [данные и разметка](docs/data-workflows.md), [работа с медиаплеерами](docs/media-labeling.md). Медиа пока не превращается автоматически в Tensor Dataset для обучения.

«Настройки» позволяют добавлять, переименовывать и упорядочивать классы, сохранять
цвета, описания, инструкцию и набор инструментов для текста, фото, видео и аудио.
Изменения применяются локально, поддерживают Undo/Redo и записываются общей кнопкой
«Сохранить». Профиль можно скачать из формы либо через `label export-profile` и
использовать с `label create --profile` / `label import-csv --profile` на новых данных.
В режиме отрезка удержание B или кнопки «Удерживайте · B» создаёт интервал по времени
воспроизведения. Отмена не добавляет аннотацию; смена источника сбрасывает
незавершённый интервал.

## Текущие возможности

Функции с аннотациями, локальный вывод типов, `let`/`var`, tuples, списки, `if`/`for`, строки, `i64` и `f32`. CPU `Tensor[f32]` поддерживает broadcasting, batched matmul, transpose по двум осям, reshape, reductions с `keepdims`, softmax/log-softmax, tanh/ReLU, MSE и autodiff. `Tensor[i64]` хранит токены; `embedding`, `cross_entropy` с ignore-index, `layer_norm` и `causal_attention` образуют основу текстовой модели. Оптимизаторы — SGD и AdamW; доступны gradient clipping, `randn(seed, ...)` и проверки конечности.

[Пример следующего токена](examples/next_token/README.md) проходит полный цикл обучения, сохранения и загрузки. Это учебная bigram-модель с четырьмя токенами и 20 параметрами; она проверяет работу языка, а не качество на естественном тексте.

Локальные модули используют явные импорты: `from models.mlp import loss as objective`. Имена функций из разных файлов изолированы; autodiff проходит через импортированные функции. Правила поиска и ограничения описаны в [документации модулей](docs/modules.md).

`csv_batches` читает выбранные числовые колонки ограниченными батчами и сохраняет последний неполный батч. `save_tensors`/`load_tensors` сохраняют и проверяют веса в safetensors. Файловый IO запрещён внутри autodiff. Для длинных запусков доступны `run --max-steps N`, `--max-tensor-elements N`, `--max-total-tensor-elements N` и `--max-matmul-work N`. Каждый флаг меняет отдельный положительный бюджет; по умолчанию прежние ограничения сохраняются. Это лимиты размера тензора и накопленной работы, а не измерение живой памяти. [Контракт операций и лимитов](docs/training.md).

[Causal Transformer](examples/transformer_byte/README.md) использует 4 969 параметров и байтовый поток. Его checkpoint хранит именованные параметры, моменты AdamW, шаг, epoch, seed, cursor и fingerprints. Это маленький проверочный корпус, не оценка качества естественного языка. Package manager, Python bridge и специальные `model`/`train` блоки пока не реализованы. Полная граница версии описана в [текущем subset](docs/implementation.md).

## Документация

- [Разработка и проверка реализации](docs/implementation.md)
- [Обучение, операции по осям и лимиты](docs/training.md)
- [Экспериментальная NVIDIA/CUDA сборка и приёмка](docs/cuda.md)
- [Исправления и повторная проверка от 10 ноября 2026](docs/audit-implementation-2026-11-10.md)
- [Предыдущий аудит](docs/audit-followup-2026-11-10.md)
- [Модули и создание проектов](docs/modules.md)
- [Данные, обучение и разметка](docs/data-workflows.md)
- [Фото, кадры видео и аудио](docs/media-labeling.md)
- [Контракты данных и проверки разметки](docs/rfcs/0002-data-and-review.md)
- [Исследование инструментов разметки](docs/research-data-labeling.md)
- [Метод и результаты измерений памяти и времени](docs/performance.md)
- [Проект семантики](docs/rfcs/0001-core-contract.md)
- [Стратегия](docs/strategy.md)
- [Критерии качества](docs/validation.md)
- [Исходная концепция](docs/vision.md)

## Участие

Проверки настроек и профилей используют реальный локальный сервер. Браузерные
проверки дополнительно требуют установленный Chrome, Edge или Chromium и Node 22+;
пакеты и браузеры не скачиваются. `NEURA_BROWSER` задаёт нестандартный путь браузера.

```powershell
node tests/labeling_configuration_helpers.mjs
python scripts/verify_labeling_configuration.py --binary target/debug/neura.exe --output target/labeling-configuration.json
python scripts/verify_labeling_browser.py --binary target/debug/neura.exe --suite all --output target/labeling-browser
```

Последняя команда создаёт отдельные временные проекты и профили браузера, проверяет
разметку всех четырёх модальностей, форму настроек, клавиатуру, сенсорную кнопку
и сохранение после перезагрузки.
В каталоге результата остаются JSON-отчёты и снимки экрана. `--suite configuration`
или `--suite keyboard` запускает одну группу, `--suite browser` — основную студию.
На Linux путь бинарника без `.exe`.

Для изменений нужны воспроизводимый пример и проверки затронутого поведения. Перед передачей изменений выполняются `cargo test --workspace --locked`, `cargo fmt --all --check` и `cargo clippy --workspace --all-targets --locked -- -D warnings`. Публичный tracker и политика внешних PR пока не настроены; вопросы обсуждаются с автором проекта.

## Лицензия

UNLICENSED. Лицензия проекта пока не выбрана; Apache 2.0 в исходной концепции обозначена как предварительный вариант.
