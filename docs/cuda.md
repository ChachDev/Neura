# NVIDIA/CUDA: экспериментальная сборка и приёмка

Целевое GPU-направление Neura — NVIDIA/CUDA. Обычная сборка продолжает работать
на CPU и не требует NVIDIA. Добавлены optional Cargo feature `cuda`, выбор
устройства, размещение тензоров и проверки для будущей GPU-машины.

**Статус на 10 ноября 2026:** CPU проверен; CUDA не собрана полностью и не
запущена на NVIDIA. На текущей машине нет доступа к GPU-серверу и нет `nvcc`.
Пробная CUDA-сборка остановилась в build script зависимости именно на
`nvcc --version`. Подготовленный код не означает подтверждённую поддержку GPU.

## Выбор устройства

```text
neura run examples/hello.nr --device cpu
neura run examples/transformer_byte --device cuda:0
neura run examples/transformer_byte/resume.nr --device cuda:0
```

По умолчанию используется CPU. `cuda:N` выбирает неотрицательный номер устройства
в видимом CUDA окружении. Запрошенная CUDA никогда не подменяется CPU:

- `NR-DEVICE-001`: binary собран без feature `cuda`;
- `NR-DEVICE-002`: не удалось инициализировать CUDA, библиотеку, драйвер или устройство;
- `NR-DEVICE-003`: tensor оказался на другом устройстве.

Инициализация происходит до выполнения `main`. `check` проверяет программу
без запуска GPU. Для встраивания runtime предусмотрены `DeviceSpec`,
`RuntimeOptions` и `run_with_options`; прежние API сохраняют CPU по умолчанию.

Вычисления и создаваемые тензоры используют выбранное устройство. Версионированный
RNG формирует значения на CPU и переносит их на GPU. Запись весов/checkpoint
переносит данные на CPU; загрузка размещает их на выбранном устройстве. Формат
состояния не привязан к устройству. Равенство результатов CPU/GPU в пределах
погрешности ещё предстоит подтвердить; побитовое равенство не обещается.

## Сборка на сервере

Нужны Rust из `rust-toolchain.toml`, NVIDIA GPU с рабочим драйвером, CUDA Toolkit
с `nvcc` и совместимый C++ compiler. На Windows нужен MSVC; на Linux — доступный
host C++ toolchain. Зависимости зафиксированы Cargo.lock: Candle 0.11.1,
candle-kernels 0.11.1 и cudarc 0.19.10.

Backend использует CUDA driver/runtime, cuBLAS/cuBLASLt, cuRAND и NVRTC.
Пути поиска CUDA-библиотек должны быть настроены в окружении сервера. Часть
библиотек линкуется при сборке, поэтому CUDA binary может требовать их даже
при запуске с `--device cpu`. Для компьютеров без CUDA используйте обычную сборку.

```text
nvcc --version
nvidia-smi
cargo build -p neura-cli --release --features cuda --locked
```

Добавьте каталог Toolkit `bin` в PATH: pinned cudarc вызывает `nvcc --version`
по имени. Другие build tools учитывают `NVCC`, `CUDA_HOME` и `CUDA_PATH`, но
эти переменные не заменяют PATH для всей цепочки сборки. Для сборки без
видимого GPU можно явно задать `CUDA_COMPUTE_CAP` под целевую видеокарту;
`NVCC_CCBIN` задаёт host compiler. Эти параметры нельзя выбирать произвольно:
они должны соответствовать реальному GPU и установленному Toolkit. Проверенная
матрица версий драйвера/Toolkit/GPU пока отсутствует.

## Обязательная приёмка на NVIDIA

Из корня репозитория, сначала обычные тесты, затем отдельные GPU gates:

```text
cargo test --workspace --locked
cargo test -p neura-runtime --features cuda --locked cuda_ -- --ignored --test-threads=1
python scripts/verify_cuda.py --binary target/release/neura --device cuda:0
```

На Windows укажите `target/release/neura.exe`. Rust GPU tests используют
`NEURA_CUDA_DEVICE` (по умолчанию `0`); при выборе другого номера установите
эту переменную и передайте тот же номер Python runner. Python нужен только
для приёмочного runner, стандартной библиотеки достаточно.

GPU tests специально `ignored` в обычном запуске: зелёный CPU suite не должен
выглядеть как GPU validation. Явный запуск GPU tests требует CUDA и завершится
ошибкой при её отсутствии. Проверяются:

- значения ReLU, ноль, NaN, layouts и производная;
- repeated-ID embedding, attention, layer norm, cross entropy, все градиенты;
- clipping и AdamW, reload весов и checkpoint;
- перенос checkpoint CPU → CUDA и CUDA → CPU с продолжением optimizer;
- новый процесс Transformer: обучение, сохранение, resume и сравнение loss.

`verify_cuda.py` возвращает ненулевой код при недоступной CUDA, несовпадении
результатов или ошибке восстановления. Отчёт `target/cuda-validation.json`
содержит SHA-256 binary, платформу, сведения `nvidia-smi`, результаты и ошибку.
Неудачный запуск CPU-only binary — проверка отказа, а не успешная GPU приёмка.

## Следующий этап после успешной приёмки

Зафиксировать модель GPU, драйвер, Toolkit и все результаты в отчёте. Затем
проверить нехватку GPU-памяти, несколько размеров батча, длительный запуск,
throughput и пиковую память. Сейчас finite checks и вывод могут читать данные
обратно на CPU; производительность такого пути не измерена. Attention хранит
квадратную матрицу, обучение использует f32, checkpoint ограничен 64 MiB.

Mixed precision, loss scaling, gradient accumulation, activation checkpointing,
эффективная attention и distributed training требуют отдельной реализации и
численной проверки. Текущая подготовка CUDA их не добавляет.
