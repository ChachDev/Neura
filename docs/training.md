# Обучение и состояние моделей

Текущая версия обучения описана в следующих документах:

- [Ядро обучения](training-core.md): RNG, cross entropy, AdamW и native state.
- [Расширения языка](language-extensions.md): формы тензоров, именованные параметры,
  Transformer, `emit_metric` и явные checkpoints.
- [Собственные модели](custom-model-training.md): общий trainer и накопление градиентов.
- [Восстановление обучения](checkpoint-recovery.md): журналы и продолжение после сбоя.
- [CPU/CUDA](device-training.md): сборка и выбор устройства.

[Учебный Transformer](../examples/transformer_byte/README.md) запускается из
корня репозитория. Его результаты относятся к небольшому искусственному корпусу.
