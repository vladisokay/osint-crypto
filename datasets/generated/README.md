# datasets/generated

Каталог содержит автоматически созданные воспроизводимые наборы данных.

## Состав

- `validation_contexts_large.jsonl` — расширенный набор для проверки.
- `edge_cases_large.jsonl` — расширенный набор пограничных сценариев.
- `classifier_contexts_large.jsonl` — набор для базовой модели.
- `generation_manifest.json` — параметры генерации.
- `crawl_fixture_large/` — локальный мини-сайт для проверки обхода.

## Повторная генерация

```bash
python -m cli.main generate-large-datasets --output-dir datasets/generated
python -m cli.main generate-large-crawl-fixture --output-dir datasets/generated/crawl_fixture_large
```

Данные генерируются детерминированно и предназначены для локальной проверки.
