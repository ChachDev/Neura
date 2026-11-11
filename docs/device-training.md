# Обучение на CPU и CUDA

Устройство выбирается для исполнения обычной программы `.nr`. CPU остаётся значением по умолчанию; опциональная CUDA-сборка добавляет выбор NVIDIA GPU. Синтаксис модели, проверка форм и файловые контракты остаются общими.

Обновление LM с постоянным состоянием, BPE, пакетной оценкой и KV cache проверено
локально на CPU. Приведённые ниже исторические CUDA-отчёты не подтверждают эти
новые пути. Для новой сборки на NVIDIA предусмотрены
`python scripts/verify_cuda.py --binary target/release/neura --device cuda:0`
и ручной workflow `CUDA correctness`. Отдельный аппаратный тест
`cargo test -p neura-runtime --features cuda --lib cuda_host_read_materializes_only_the_logical_view_storage -- --ignored`
проверяет, что чтение маленького среза не выгружает весь исходный буфер.
На Windows добавьте `.exe` к пути бинарника. Эти проверки требуют реальной GPU;
отсутствие CUDA завершает проверку ошибкой.

## Выбор устройства

| Запрос | Поведение |
| --- | --- |
| `cpu` | CPU, включая CUDA-сборку |
| `cuda` или `cuda:0` | Строго CUDA device 0 |
| `cuda:N` | Строго CUDA device с указанным ordinal |
| `auto` | Проба CUDA 0; CPU с явной причиной, если инициализация недоступна |

`N` — неотрицательный driver ordinal до `i32::MAX`. Его смысл зависит от устройств, видимых процессу. Разные NVIDIA GPU выбираются одним контрактом, без привязки исходного кода к конкретной модели карты. Каждая сессия использует одно устройство; multi-GPU и распределённого обучения пока нет.

```powershell
neura doctor --json
neura doctor --device cuda:0 --json
neura run examples/train_mlp.nr --device cpu
neura run examples/train_mlp.nr --device auto
neura run examples/train_mlp.nr --device cuda:1
```

У `doctor` запрос по умолчанию — `auto`; у `run` — `cpu`. Doctor создаёт один выбор и сообщает результат. Он не перечисляет все GPU, не измеряет VRAM и не доказывает поддержку всех операций конкретной моделью карты. `cuda_compiled` означает наличие CUDA в исполняемом файле, а не доступность GPU.

`auto` проверяет доступность, не выбирает самое быстрое устройство для данной программы. CPU по умолчанию остаётся осознанным совместимым поведением.

Строгий CUDA-запрос при отсутствии поддержки в сборке, драйвера или устройства завершается ошибкой до выполнения пользовательского кода. Auto fallback возможен только при первоначальном выборе. Ошибка операции, OOM или синхронизации не повторяет программу на CPU и не меняет устройство посреди обучения.

## Сборка

Обычная CPU-сборка не требует CUDA:

```powershell
cargo build -p neura-cli --release --locked
```

Для CUDA нужны NVIDIA GPU, совместимый драйвер, CUDA Toolkit с NVCC и подходящий C++ host compiler. На Windows также должны быть доступны runtime DLLs используемых библиотек CUDA. Откройте окружение Visual Studio C++ для x64 и настройте Toolkit так, чтобы NVCC и его зависимости находились сборкой и процессом исполнения.

CUDA-вариант связывается с библиотеками CUDA динамически: необходимые DLL должны находиться системным загрузчиком уже при старте процесса. Если DLL отсутствует, приложение может не дойти до `main`, поэтому Neura JSON и auto fallback в таком случае недоступны. Для локального комплекта обеспечьте необходимые runtime DLL и установленный совместимый NVIDIA driver. CPU-вариант запускается без CUDA; fallback работает после успешного старта CUDA-процесса, при ошибке инициализации устройства.

Для локальной поддерживаемой пары CUDA Toolkit 13.2.1 / MSVC 19.51 (toolset 14.51) на Windows используются стандартный preprocessor C++ и динамический MSVC CRT:

```powershell
$env:NVCC_PREPEND_FLAGS = "-Xcompiler=/Zc:preprocessor -Xcompiler=/MD"
Remove-Item -LiteralPath Env:NVCC_CCBIN -ErrorAction SilentlyContinue
```

`/Zc:preprocessor` нужен заголовкам CCCL этой версии; `/MD` согласует host-объекты NVCC с динамическим CRT Rust MSVC. `NVCC_CCBIN` в проверяемом окружении не установлен: compiler берётся из активного x64 Developer окружения. Это не отключение проверки версии compiler; compatibility bypass не используется. Флаги относятся к Windows MSVC, их не следует переносить в Linux-сборку.

Для CUDA + Windows MSVC без `crt-static` build scripts явно выбирают DLL CRT через `/NODEFAULTLIB:LIBCMT`. Источником локального LNK4098 оказался prebuilt C driver-loader в официальной `cuda.lib` 13.2.1 с директивами `DEFAULTLIB:LIBCMT`; CUDA kernel objects уже используют `/MD`. Предупреждение устанавливало конфликт запросов default libraries, а не доказывало одновременную загрузку двух CRT: исходный MAP уже не содержал членов LIBCMT. Это [документированный выбор согласованного CRT](https://learn.microsoft.com/en-us/cpp/error-messages/tool-errors/linker-tools-warning-lnk4098?view=msvc-170), а не `/IGNORE` предупреждения. Изолированная [проверка CRT](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/cuda-windows-crt.json) фиксирует выбор MSVCRT/UCRT и вызов `cuInit`; сам по себе этот probe не является проверкой обучения на GPU.

```powershell
cargo build -p neura-cli --release --locked --features cuda --target-dir target/cuda
./target/cuda/release/neura.exe doctor --device cuda:0 --json
```

В закреплённой build-зависимости `cudaforge 0.1.6` выбор compute capability сначала проверяет `CUDA_COMPUTE_CAP`, затем `nvidia-smi`. Артефакт содержит ядра для выбранной при сборке архитектуры; перенос на другую архитектуру нужно проверять или пересобирать под цель. Это не универсальный GPU-exe, хотя язык и `--device` не закрепляют конкретную модель карты.

В CI без видимой GPU можно явно задать `CUDA_COMPUTE_CAP` согласно целевому устройству. Успешная cross-сборка не заменяет запуск на таком устройстве; выбор ordinal при исполнении не пересобирает ядра.

На Linux имя исполняемого файла — `neura`, без `.exe`. Отдельный target directory сохраняет CPU-бинарник. Установка CUDA-варианта в Cargo bin возможна через `cargo install --path crates/neura-cli --locked --features cuda`; она заменяет установленный вариант команды, поэтому учитывайте fingerprint при работе с сохранёнными текстовыми запусками.

Версия Candle закреплена: `candle-core = 0.11.1`, feature CLI `cuda` передаётся runtime и `candle-core/cuda`. Не отключайте проверки совместимости NVCC вместо выбора поддерживаемого компилятора. [Таблица NVIDIA для 13.2 Update 1](https://docs.nvidia.com/cuda/archive/13.2.1/cuda-installation-guide-microsoft-windows/index.html#system-requirements) включает MSVC 195x. Это выбор совместимой пары инструментов, а не ограничение Neura одной видеокартой или обязательная версия Toolkit для всех окружений. [Роль NVCC и host compiler](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#supported-host-compilers).

## Программа и сессия

`ExecutionSession` выполняет выбор один раз и владеет Candle device/context. Повторные `run` и типизированные вызовы используют это устройство; каждый вызов получает отдельные конечные бюджеты. Старые функции runtime без выбора устройства сохраняют CPU-поведение.

Конструкторы тензоров, broadcasting, rank-two matmul, активации, autodiff и шаги обучения используют выбранное устройство. CUDA ReLU сохраняет соглашения Neura в нуле и для NaN. Пользовательский dtype остаётся f32; cross-entropy и CUDA AdamW используют внутренние f64 вычисления с возвратом f32. Автоматического FP16/BF16 или loss scaling нет. Для сравнения CPU/CUDA нужны численные допуски; побитовая идентичность разных backend, GPU и окружений не обещана.

Границы host/device явны в реализации: литералы, CSV-батчи и stateless `randn` создаются на host и передаются устройству. `item`, `print`, типизированный tensor API, safetensors и формат состояния требуют ограниченного чтения либо копирования на host. CUDA cross-entropy, проверки конечности градиентов и AdamW не выгружают полные рабочие массивы для вычисления на CPU; для проверок возвращаются ограниченные скалярные результаты. Это не полностью асинхронный data pipeline и не обещание ускорения на маленьких батчах.

Бюджеты элементов и matmul оценивают накопительную работу, а не живую память или VRAM. Защитные charges CUDA могут отличаться от CPU из-за промежуточных операций. Больший бюджет не увеличивает физическую память GPU. `save_state` сохраняет значения и состояние оптимизатора по [своему контракту](training-core.md), без автоматического RNG/cursor checkpoint.

Точка расширения для других устройств — выбор сессии и адаптер операций. Реализованы CPU и CUDA. AMD/ROCm, Metal, автоматический выбор произвольного provider и совместное использование нескольких устройств пока отсутствуют.

## Текстовый рабочий цикл

```powershell
neura text prepare ./labels.json ./prepared
neura text train ./prepared ./run-gpu --device cuda:0 --json
neura text evaluate ./run-gpu --split validation --json
neura text evaluate ./run-gpu --split test --device cpu --json
```

Все команды этого примера должны использовать один и тот же CUDA-совместимый исполняемый файл. Он может выбирать и CPU. Подготовка из другого бинарника отклоняется fingerprint-проверкой; после смены сборки создайте новый prepared dataset и run.

Одна сессия обслуживает обучение и post-fit train/validation оценку. Receipt версии 5 фиксирует `device` и `progress`; settings версии 4 фиксируют `accumulation_steps` и `generated_trainer_version`, dataset manifest — 1. При evaluate/suggest по умолчанию восстанавливается записанный фактический backend и ordinal, а не исходный запрос `auto`. Явный `--device` переопределяет выбор; результат содержит `device`, `recorded_device` и `device_override`, не изменяя receipt. Автоматического `text resume` пока нет. [Полный цикл и ограничения](text-classification.md).

## Время и отчёты

Без новых флагов stdout программы и прежний `run --json` сохраняются. При явном `--device` выбор печатается в stderr; в JSON-режиме это отдельная строка `{message_type:"execution_device", schema_version:1, device:...}`. Следующие строки stderr могут содержать diagnostics. Машинный потребитель должен читать stderr как JSON Lines и различать `message_type`.

```powershell
neura run examples/train_mlp.nr --device cuda:0 --execution-report ./new-execution.json --json
```

Execution report создаётся только после успешного исполнения и синхронизации, атомарно, без замены существующего файла. Занятое имя отклоняется до пользовательского исполнения. При ошибке программы новый report не публикуется. Поля: `device`, `elapsed_ms`, `synchronized:true`, `timing_scope` и `limits`. Limits — настроенные пределы, а не фактически использованные counters. Отчёт не содержит измерения пиковой RAM/VRAM.

`timing_scope = synchronized_main_execution_excluding_device_initialization`: измеряется `main`, включая выполняемые им чтение и запись файлов, после выбора устройства и синхронизации. Загрузка/проверка исходников и создание CUDA context находятся вне интервала. Синхронизация после исполнения включает завершение работы GPU. В text train такой интервал возвращается как `training_elapsed_ms`; отдельное `elapsed_ms` дополнительно включает post-fit оценку и публикацию после настройки. Времена не входят в идентичность receipt.

Полное время нового процесса измеряется отдельно: оно включает запуск CLI, проверки, инициализацию backend и завершение. Его нельзя напрямую сравнивать с main-only интервалом. Для вывода об ускорении нужны одинаковые программа, данные, бюджеты, несколько запусков и сведения об окружении. Успешная CPU-проверка не подтверждает CUDA; CUDA-сборка без запуска также не считается аппаратной проверкой.

## Подтверждённый CPU-срез

[CPU release-проверка](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/device-release-checks.json) содержит 290 успешных Rust tests, fmt, строгий Clippy и release build. [Пять проверок устройств и CLI](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/device-execution-cpu.json) выполнены на том же `dist/neura.exe` с SHA-256 `9e519f723e1fefa3caa5b5ff435c3d1d493400a25519e01ee12d038e0f07f8b2`. Они проверяют CPU/auto/strict-CUDA политику CPU-сборки, отчёт времени, receipt v3 и inference override. Эти результаты не являются GPU-бенчмарком.

## Проверенный CUDA release и демо

Локальный CUDA release с SHA-256 `101ef504569cc9a7e9bb9fe9f75ad87ad372abf908fc4db93bdabdda10d399be` собран без linker warnings. [Отчёт сборки/parity](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/cuda-release-checks.json) фиксирует 288 passed / 4 ignored в CUDA workspace и успешный строгий Clippy; отдельно запущены и прошли три аппаратных parity-теста и один scalar allocation budget test. [Семь проверок CLI](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/device-execution.json) относятся к тому же бинарнику. Проверяются численное соответствие CPU/CUDA в фиксированных допусках, state/weights, ошибка без CPU retry и настоящий текстовый workflow. Это не измерение ускорения и не гарантия всех аппаратных архитектур. Состав CPU/CUDA тестов зависит от features; их totals не следует складывать.

В `dist/cuda` собраны `neura.exe`, необходимые NVIDIA runtime DLL и лицензии пакетов. [Manifest комплекта](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/cuda-runtime-bundle.json) фиксирует hashes и успешный doctor из обычного PowerShell; системный NVIDIA driver нужен отдельно. Python и компилятор для запуска готового комплекта не требуются:

```powershell
./dist/cuda/neura.exe doctor --device cuda:0 --json
```

Для обучения и явного продолжения создайте новую рабочую копию примера, выбрав несуществующее имя папки:

```powershell
New-Item -ItemType Directory ./my-gpu-training -ErrorAction Stop
Copy-Item examples/training_state/*.nr ./my-gpu-training/
./dist/cuda/neura.exe run ./my-gpu-training/main.nr --device cuda:0
./dist/cuda/neura.exe run ./my-gpu-training/continue.nr --device cuda:0
```

Первая команда Neura сохраняет шаг 20, вторая загружает параметры и моменты и сохраняет шаг 40. Повтор `main.nr` начинает заново и заменяет state в рабочей копии. [GPU-демо](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/training-gpu-demo.json) текущей сборки `101ef504…399be` получило loss `0.29835957 → 0.14706953` на четырёх обучающих строках; сохранённые `.nr` находятся в указанной отчётом target-папке. Это демонстрация механики, без held-out оценки или обещания скорости.

Итоговый [аудит комплекта](../research/results/archive/pre-accumulation-20261110-9e519f72-101ef504/device-delivery-audit.json) сопоставляет 67 исходных файлов CPU/CUDA, hashes исполняемых файлов, отчётов, проверочных scripts и runtime DLL. Он проверяет согласованность поставки, не заменяя численные тесты или замеры производительности. [Технический аудит](technical-audit.md) описывает исправленные resource gaps; element/step budgets остаются логическими ограничениями, не измерением VRAM.

## Замеры на общем GPU

[Исторические замеры трёх фиксированных задач](../research/results/archive/technical-audit-20261110-e9cce9c6-3f892177/training-device-benchmark.json) относятся к CUDA-бинарнику `3f892177…ef180` до исправлений технического аудита. После исправлений этот benchmark не повторялся; таблица не описывает скорость нового release. CPU и CUDA использовали один и тот же тогдашний бинарник. Для каждой задачи выполнены три пары измерений с чередованием порядка устройств; каждый запуск — новый процесс. Отдельные CPU/CUDA исполнения до замеров сравнивают все выходные тензоры при `atol=0.0003`, `rtol=0.003`. Всего в отчёте 25 вызовов, включая проверочные. Специального отбрасываемого прогрева нет; обычный driver cache сохранён, поэтому это не cold-cache эксперимент.

Это замеры на общем интерактивном Windows-компьютере с GeForce GTX 1650 Ti, без исключительного доступа к GPU. [Исторические снимки окружения](../research/results/archive/technical-audit-20261110-e9cce9c6-3f892177/training-benchmark-environment.json) показывают загрузку GPU 98% до и 97% после, температуру 85°C и 83°C. Это отдельные снимки вне измеряемых процессов, без непрерывной телеметрии и измерения пикового потребления памяти.

Медианы времени в миллисекундах:

| Задача | Размеры и шаги | CPU main | CUDA main | CPU весь процесс | CUDA весь процесс |
| --- | --- | ---: | ---: | ---: | ---: |
| Линейная CE + AdamW | B=32, F=32, C=4; 12 шагов | 6.079 | 1935.320 | 98.232 | 3431.225 |
| MLP CE + AdamW | B=128, F=128, H=128, C=16; 20 шагов | 39.792 | 4762.154 | 147.394 | 6075.249 |
| Matmul MSE + SGD | B=256, F=512, C=256; 12 шагов | 94.266 | 610.567 | 182.997 | 1972.175 |

`B` — батч, `F` — входные признаки, `H` — скрытая ширина, `C` — выходы. Main — синхронизированный интервал без инициализации устройства: он включает генерацию данных, инициализацию параметров, все шаги, сохранение и вывод loss. Весь процесс дополнительно включает запуск CLI, проверки, создание backend и завершение. Диапазоны отдельных запусков находятся в JSON; эти два интервала нельзя смешивать.

В этих наблюдениях CUDA медленнее CPU во всех трёх задачах. Фоновая нагрузка не позволяет считать результат изолированным сравнением, но также не объясняет автоматически весь разрыв. Вклад запусков kernels, синхронизаций, проверок и внутренних f64 операций отдельно не измерен. Эти данные не устанавливают универсальное преимущество CPU или GPU, экономию памяти либо скорость больших моделей.

## Следующий проверяемый этап

Сначала нужен контролируемый workload с профилем передач, синхронизаций и числа kernels, измерением фактической пиковой VRAM и повторными замерами без посторонней нагрузки. Накопление градиентов уже поддержано и проверено отдельно; перед mixed precision нужен явный численный контракт и проверка устойчивости. Для LoRA нужны также token IDs, embedding, attention и модельный/data pipeline; один GPU backend эти возможности не заменяет. Они остаются планом, как и обучение полного LLM и распределённое выполнение.

Проверки выше сохранены для сборок до накопления градиентов. Текущая поставка и CPU/CUDA-проверки продолжения обучения закреплены в [новом сводном отчёте](../research/results/resume-delivery.json); исходный этап накопления сохранён в [архиве](../research/results/archive/pre-resume-20261110-80df0653-7785a5be/accumulation-delivery.json).
