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
| `portable-cpu` | CPU | CPU portable-f32 | CPU portable-f32 |
| `wgpu-resident:N` | GPU | WGPU portable-f32 | WGPU portable-f32 |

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
Собственная поддержка ROCm/HIP и DirectML в эту реализацию не входит. Полное WGPU-resident исполнение добавлено отдельным режимом `wgpu-resident:N` с контрактом f32; [его возможности и ограничения](resident-llm.md). Для нативной CUDA остаётся отдельный feature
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
CUDA-путь проверяет собранные Candle BF16 kernels и небольшой граф с forward,
backward и broadcasting на выбранном устройстве. Наличие CUDA или один успешный
BF16 GEMM ещё не подтверждают весь этот контракт. Результат кешируется в сессии;
`capabilities.bf16_matmul` сообщает
`candle-bf16-forward-backward-broadcast-verified` либо
`unsupported-candle-bf16-forward-backward-broadcast: ...` с причиной отказа.
CPU и WGPU используют программное округление и сохраняют поддержку BF16.

Backward использует принятую для преобразований dtype surrogate-производную,
а не математическую производную дискретного квантования. Порядок округлений
при broadcasting закреплён относительно Candle. Тест конечных разностей для
ступенчатого округления не является правильным эталоном этого backward.

`lm new --precision bf16-rounded` применяет этот режим к проекциям, MLP и head;
attention, нормализации, состояния и чувствительные reductions сохраняют свои
нынешние правила. LoRA в этом этапе использует f32. Это экспериментальный
численный режим, а не обещание полного BF16-хранения или экономии VRAM.

Перед `lm train/resume/recover` этот режим проверяется до создания выходной
папки запуска; `evaluate/generate` проверяют его до загрузки весов и выдачи
результата. Неподдерживаемое устройство возвращает `NR-BF16-001`. F32 на том же
CUDA-устройстве продолжает работать; автоматического перехода BF16 на CPU нет.
Для приложений runtime ту же проверку предоставляет
`ExecutionSession::require_bf16_matmul()`.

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
на CPU. Для KV cache проверяются холодные префиксы длиной 1, 2 и 3 токена с двумя
головами, явные `on/off` и режим по умолчанию, расширение и перестроение окна.
F32 и LoRA выполняются перед отдельным BF16-этапом.

На устройстве с полным BF16-контрактом успешный итог — `status: passed`,
`bf16_exercised: true`. Если CUDA BF16 недоступен, скрипт требует именно
`NR-BF16-001`, отсутствие выходных запусков и неизменность исходного проекта и
CPU-checkpoint для train/resume/recover/evaluate/generate. Такой итог отдельно
помечается `passed_with_unsupported_bf16`, `bf16_status: unsupported`,
`bf16_exercised: false`; он подтверждает корректный отказ, а не численную
BF16-проверку на GPU. Флаг `--require-bf16` в этом случае даёт общий `failed` и
ненулевой код выхода. Другие ошибки, включая необработанную ошибку CUDA kernel,
не считаются ожидаемым отказом.

Это маленькие искусственные примеры корректности; оценка качества
большой языковой модели и длительные аппаратные нагрузочные испытания остаются
отдельными экспериментами.

Новый resident-режим и CPU-эталон используют контракт `neura.portable-f32.v1`; правила f64 и BF16-rounded выше относятся к прежним исполнителям. `portable_stats` отдельно сообщает отслеживаемые живые/пиковые буферы и все kernel dispatches. Аппаратная проверка нового режима на этом этапе не выполнялась.
