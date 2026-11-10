# Сборка NVIDIA/CUDA

Актуальная инструкция находится в [CPU/CUDA: сборка и выбор устройства](device-training.md).
Она описывает `--device cpu|auto|cuda:N`, `doctor`, CUDA Toolkit и ограничения сборки.

Команды выполняются из корня репозитория. Обычная сборка использует CPU и не
требует CUDA. [Ручной CUDA workflow](../.github/workflows/cuda.yml) предназначен
для Linux runner с NVIDIA; новые операции требуют отдельной проверки на GPU.
