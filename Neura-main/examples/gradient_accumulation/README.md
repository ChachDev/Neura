# Накопление градиентов с неполным окном

Пример обучает небольшой линейный классификатор на 13 искусственных строках. CSV читается microbatches по 4 строки, optimizer обновляется после трёх microbatches. В каждой эпохе получаются окна 12 и 1 строка; последнее окно тоже обновляет параметры. После двух эпох ожидается 4 optimizer updates.

Создайте рабочую копию в новой папке:

```powershell
New-Item -ItemType Directory ./my-accumulation -ErrorAction Stop
Copy-Item examples/gradient_accumulation/* ./my-accumulation/
neura check ./my-accumulation
neura run ./my-accumulation --device cpu
neura run ./my-accumulation/predict.nr --device cpu
```

С CUDA-сборкой можно заменить `cpu` на `cuda:0`. Источники и веса разрешаются относительно `.nr`, поэтому менять рабочий каталог не требуется. Повтор `main.nr` начинает обучение заново и заменяет результаты только в рабочей копии.

`grad_accum_add` получает mean-gradient и реальное число строк через `dim(x, 0)`. Среднее взвешивается по строкам, поэтому короткий microbatch не получает вес полного. Внутри окна параметры не меняются; после optimizer update accumulator сбрасывается явно. `grad_accum_mean` не сбрасывает его сам.

`training.nstate` сохраняет параметры, моменты и шаг после завершённых окон. Данные, epoch/cursor и незавершённое окно автоматически не восстанавливаются. Это пример алгоритма и IO, без отдельной test-выборки и вывода о качестве модели.

Накопление уменьшает размер одновременно обрабатываемого batch, но не размер параметров/optimizer state, не увеличивает предел одного Tensor и не гарантирует ускорение. Эквивалентность большому batch здесь относится к row-mean cross-entropy без зависимых от batch операций. Контракт API описан в [ядре обучения](../../docs/training-core.md).
