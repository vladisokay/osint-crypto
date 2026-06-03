# datasets/generated

Каталог для крупных локальных наборов, которые создаются командами проекта.

## Файлы

- `validation_contexts_large.jsonl` — расширенный набор для контролируемой проверки;
- `edge_cases_large.jsonl` — большой набор пограничных случаев;
- `classifier_contexts_large.jsonl` — большой набор размеченных контекстов;
- `generation_manifest.json` — сводка по созданным файлам;
- `crawl_fixture_large/` — большой локальный сайт для проверки обхода.

## Как получить заново

```bash
python -m cli.main generate-large-datasets --output-dir datasets/generated
python -m cli.main generate-large-crawl-fixture --output-dir datasets/generated/crawl_fixture_large
```

Файлы в этом каталоге воспроизводимы. При необходимости их можно пересобрать из кода.
