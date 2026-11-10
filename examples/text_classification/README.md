# Учебная классификация обращений

`labeled.json` содержит 48 искусственных текстов по категориям «возврат», «доставка», «доступ». Категории заданы правилом `neura-demo-fixture-v1`; это демонстрационные данные, не разметка реальных клиентов. Тексты повторяют небольшое число шаблонов, поэтому точность на них не характеризует обобщение на реальные обращения.

`unlabeled.json` содержит шесть новых текстов для демонстрации предложений модели. Исходные JSON не требуется изменять для обучения.

```powershell
neura text prepare examples/text_classification/labeled.json ./tickets-data --epochs 20 --batch 16
neura text train ./tickets-data ./tickets-run-001
neura text evaluate ./tickets-run-001 --split test
neura text suggest ./tickets-run-001 examples/text_classification/unlabeled.json ./ticket-proposals.jsonl
```

Папки и файл результата должны быть новыми. Подробности подготовки, кода `.nr`, проверки артефактов и просмотра предложений: [рабочий цикл](../../docs/text-classification.md).
