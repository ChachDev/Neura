# Полный сценарий небольшой языковой модели

Готовый проект создаёт команда `neura lm new`: она генерирует обычный
редактируемый `model.nr` с именованными параметрами и сокращениями типов.

Из корня репозитория:

```powershell
./target/debug/neura.exe lm new target/causal-lm-project --width 8 --context 16 --blocks 1
./target/debug/neura.exe lm plan target/causal-lm-project
./target/debug/neura.exe lm train target/causal-lm-project target/causal-lm-run --steps 20
./target/debug/neura.exe lm evaluate target/causal-lm-run --split validation
./target/debug/neura.exe lm generate target/causal-lm-run --prompt "Neura" --tokens 32
./target/debug/neura.exe lm resume target/causal-lm-run target/causal-lm-more --steps 20
```

Папки назначения должны быть новыми. Стартовые документы демонстрируют работу
команд; для оценки полезного качества замените их независимым корпусом **до**
обучения. Полное описание разделения данных, сохранений, восстановления,
воспроизводимости и ограничений находится в [lm-workflow.md](../../docs/lm-workflow.md).
