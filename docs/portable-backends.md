# Исполнение на разных устройствах

Модели остаются обычными программами Neura. Проверка типов, autodiff, сохранения
и LM-команды используют общий интерфейс сессии. Возможности сборки и фактическое
устройство — разные сведения: наличие feature не подтверждает работоспособность
драйвера, а успешная компиляция не считается аппаратной проверкой.

| Выбор | Хранение тензоров | Матричные операции и их backward | Остальные операции и AdamW |
| --- | --- | --- | --- |
| `cpu` | CPU | CPU | CPU |
| `cuda:N` | CUDA | Candle/CUDA | Candle/CUDA |
| `wgpu-hybrid:N` | CPU | WGPU | CPU |

Гибридный WGPU-режим — реальное выполнение матричных произведений на выбранном
GPU, включая производные этих произведений и attention. Он загружает операнды
и возвращает результат для каждой операции. **Это не полностью GPU-resident
обучение**, не обещание ускорения и не уменьшение хранения параметров в RAM.
Для маленьких матриц передача данных может стоить дороже вычисления на CPU.
Такое разделение сохраняет текущие чувствительные вычисления Neura в f64 и
позволяет постепенно расширять GPU-исполнитель без изменения языка.

## Сборка

```powershell
# Переносимый CPU-вариант: CUDA Toolkit и GPU не нужны.
cargo build -p neura-cli --release --locked

# CPU и дополнительный WGPU-исполнитель.
cargo build -p neura-cli --release --features wgpu --locked
```

WGPU собран с Vulkan, DirectX 12 и Metal. Это даёт путь к совместимым GPU AMD,
Intel, NVIDIA и Apple, в зависимости от ОС, драйвера и доступных возможностей.
Собственная поддержка ROCm/HIP, DirectML и полностью GPU-resident WGPU runtime
в эту реализацию не входят. Для нативной CUDA остаётся отдельный feature
`cuda` и [его требования к сборке](device-training.md).

Обычный CI проверяет CPU на Windows/Linux/macOS. Дополнительный CI компилирует
WGPU-вариант и проверяет WGSL-шейдер и границы численных операций без выбора GPU.
Успешность этих jobs устанавливается их фактическим запуском после push;
редактирование workflow само по себе не подтверждает результаты GitHub Actions.

## Явный выбор и отчёты

```powershell
./target/release/neura.exe doctor --device wgpu-hybrid:0 --json
./target/release/neura.exe lm train project new-run --device wgpu-hybrid:0 --steps 20 --checkpoint-every 5 --json
./target/release/neura.exe lm evaluate new-run --device cpu --json
```

На Linux/macOS используйте `target/release/neura`. `wgpu-hybrid` означает ordinal
0. Ordinal обозначает пару графического API и адаптера: один GPU может быть
представлен через два API. Порядок: Vulkan, Metal, DirectX 12, затем vendor/device
и имя. Программные CPU/WARP-адаптеры исключены. Изменение драйверов или набора
устройств может менять ordinal; перед важным запуском проверяйте сведения
`capabilities.adapter`.

`auto` сохраняет прежнее поведение CUDA → CPU и не включает гибридный режим.
Явный выбор GPU при отсутствии feature, адаптера или при ошибке операции
завершается ошибкой. CPU retry после неудачного GPU-вызова отсутствует.

`doctor --json` сообщает `available_backends` для сборки и `capabilities` выбранной
сессии. LM-отчёты и `run --execution-report new.json` содержат capabilities и
`backend_stats`: число успешных GPU dispatches, байты загрузки и выгрузки.
Это накопительные логические передачи, а не измерение пика RAM/VRAM. Для CPU
число GPU dispatches равно нулю; гибридный режим имеет `full_gpu_execution:false`.

## Численные режимы

`matmul_bf16(a,b)` принимает и возвращает f32-тензоры, округляет операнды и
результат матричного произведения в BF16. Master weights, optimizer state и
публичное хранение остаются f32. CPU-путь Candle выполняет BF16 GEMM через
расширение в f32; WGPU также использует программное округление и f32-ядро.
CUDA-путь использует доступную реализацию Candle BF16; его поддержку и скорость
нужно проверять на конкретной машине.

Backward использует принятую для преобразований dtype surrogate-производную,
а не математическую производную дискретного квантования. Порядок округлений
при broadcasting закреплён относительно Candle. Тест конечных разностей для
ступенчатого округления не является правильным эталоном этого backward.

`lm new --precision bf16-rounded` применяет этот режим к проекциям, MLP и head;
attention, нормализации, состояния и чувствительные reductions сохраняют свои
нынешние правила. LoRA в этом этапе использует f32. Это экспериментальный
численный режим, а не обещание полного BF16-хранения или экономии VRAM.

## Приёмка на доступной машине

```powershell
# Все новые LM-сценарии на CPU, без обращения к NVIDIA.
python scripts/verify_lm_extensions.py --binary target/release/neura.exe --device cpu --output target/lm-cpu-check.json

# Только на машине с соответствующим GPU и WGPU-сборкой:
$env:NEURA_TEST_WGPU_ORDINAL="0"
cargo test -p neura-runtime --features wgpu --locked --test wgpu_hybrid -- --ignored --test-threads=1
python scripts/verify_lm_extensions.py --binary target/release/neura.exe --device wgpu-hybrid:0 --output target/lm-wgpu-check.json
```

Аппаратный Rust-набор в этом этапе специально исключает NVIDIA; CUDA остаётся
отдельной проверкой. В GitHub есть ручные workflows `wgpu.yml` и `cuda.yml` для
подготовленных self-hosted runners. На Windows WGPU-workflow требует также
Bash, установленный вместе с Git, и Python в PATH.

Скрипт сохраняет команды, stderr/stdout, контрольную сумму бинарника и созданные
запуски. Он проверяет BPE, RoPE, BF16-rounded, LoRA, merge, батчи, KV cache,
редкие сохранения, точное продолжение на одном backend и явное чтение весов
на CPU. Это маленькие искусственные примеры корректности; оценка качества
большой языковой модели и длительные аппаратные нагрузочные испытания остаются
отдельными экспериментами.
