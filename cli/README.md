# CLI

Команды запускаются через:

```bash
python -m cli.main --help
```

Если проект установлен как пакет, можно использовать `osint-label`.

## Основные команды

Обработка текста:

- `extract` — только поиск адресов;
- `label` — построение упоминаний и разметка;
- `score` — полный проход с JSON-результатом.

Прямые вызовы:

- `osint-label extract`
- `osint-label label`
- `osint-label score`

Обход источников:

- `crawl` — загрузка списка URL;
- `ingest` — загрузка и обработка списка URL;
- `crawl-site` — рекурсивный обход от стартового URL;
- `crawl-summary` — сводка по обходу.

- `osint-label crawl`
- `osint-label crawl-site`
- `osint-label crawl-summary`
- `osint-label ingest`

Источники через RSS/Atom:

- `registry-validate` — проверка реестра;
- `discover-seeds` — получение стартовых URL;
- `discover-ingest` — получение URL и их обработка.

- `osint-label registry-validate`
- `osint-label discover-seeds`
- `osint-label discover-ingest`

Хранилище и история запусков:

- `osint-label storage-check`
- `osint-label postgres-check`
- `osint-label postgres-live-check`
- `osint-label storage-summary`
- `osint-label storage-clear`
- `osint-label storage-breakdown`
- `osint-label crawl-runs`
- `osint-label crawl-run-show`
- `osint-label crawl-run-pages`
- `osint-label crawl-run-trace`
- `osint-label crawl-run-evidence`
- `osint-label crawl-run-export`
- `osint-label crawl-run-artifact`
- `osint-label storage-smoke`

Проверка и отчеты:

- `osint-label fixture-score`
- `osint-label demo`
- `osint-label pipeline-check`
- `osint-label demo-pipeline`
- `osint-label validation-summary`
- `osint-label validation-pack`
- `osint-label validation-workflow`
- `osint-label benchmark`
- `osint-label open-web-validate`
- `osint-label open-web-validate-large`
- `osint-label report-smoke`
- `osint-label api-smoke`

Генерация локальных наборов:

- `osint-label generate-large-datasets`
- `osint-label generate-large-crawl-fixture`

## Примеры

```bash
python -m cli.main score --text "Donation address: 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
python -m cli.main crawl-site --seed-url https://example.org --max-pages 20 --max-depth 1
python -m cli.main validation-workflow --output-dir report/validation_workflow
python -m cli.main open-web-validate-large --timeout 20
```

## Ограничения

- обход работает только по открытым `http` и `https` URL;
- `crawl-site` ограничен доменом стартовой страницы или явно заданным списком доменов;
- JavaScript не выполняется;
- закрытые и авторизованные источники не поддерживаются.
