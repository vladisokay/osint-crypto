# cli

Каталог содержит интерфейс командной строки на `Typer`.

Команды доступны через модуль:

```bash
python -m cli.main --help
```

Если проект установлен как пакет, может использоваться команда `osint-label`.

## Основные сценарии

### Извлечение и разметка

- `osint-label extract` — извлечение адресов из текста или файла.
- `osint-label label` — построение упоминаний и применение слабой разметки.
- `osint-label score` — полный конвейер обработки с JSON-результатом.

Пример:

```bash
python -m cli.main score --text "Donation address: 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
```

### Обход источников

- `osint-label crawl` — загрузка страниц из списка URL.
- `osint-label ingest` — обработка списка URL с извлечением и разметкой.
- `osint-label crawl-site` — рекурсивный обход от начального URL в пределах домена.
- `osint-label crawl-summary` — сводка по результатам обхода.

Пример:

```bash
python -m cli.main crawl-site --seed-url https://example.org --max-pages 20 --max-depth 1
```

### RSS/Atom-обнаружение источников

- `osint-label registry-validate` — проверка структуры реестра источников.
- `osint-label discover-seeds` — получение начальных URL из утверждённого реестра.
- `osint-label discover-ingest` — обнаружение URL, загрузка страниц и обработка найденных данных.

Пример:

```bash
python -m cli.main registry-validate --registry-file crawler/source_registry.example.json
```

### База данных и история запусков

- `osint-label storage-check` — проверка готовности базы данных.
- `osint-label postgres-check` — проверка, что `DATABASE_URL` указывает на PostgreSQL.
- `osint-label postgres-live-check` — проверка доступности PostgreSQL.
- `osint-label storage-summary` — краткая сводка по сохранённым данным.
- `osint-label storage-clear` — очистка локальных данных разработки.
- `osint-label storage-breakdown` — детальная аналитика по источникам, доменам и ошибкам.
- `osint-label crawl-runs` — список последних запусков обхода.
- `osint-label crawl-run-show` — сведения о конкретном запуске.
- `osint-label crawl-run-pages` — страницы конкретного запуска.
- `osint-label crawl-run-trace` — трасса страниц, ошибок и отклонений.
- `osint-label crawl-run-evidence` — примеры найденных контекстов.
- `osint-label crawl-run-export` — Markdown-выгрузка по запуску.
- `osint-label crawl-run-artifact` — JSON и Markdown-артефакты конкретного запуска.
- `osint-label storage-smoke` — проверка записи и чтения через базу данных.

### Проверка и отчёты

- `osint-label fixture-score` — обработка локального JSONL-набора.
- `osint-label demo` — совместимое имя для демонстрационного запуска.
- `osint-label pipeline-check` — воспроизводимая проверка конвейера.
- `osint-label demo-pipeline` — совместимое имя для проверки конвейера.
- `osint-label validation-summary` — сводка по наборам проверки.
- `osint-label validation-pack` — единый пакет проверочных артефактов.
- `osint-label validation-workflow` — полный локальный сценарий проверки.
- `osint-label benchmark` — замеры времени и метрики базовой модели.
- `osint-label open-web-validate` — живой прогон по утверждённому списку публичных URL.
- `osint-label open-web-validate-large` — расширенный живой прогон.
- `osint-label report-smoke` — проверка генерации отчёта.
- `osint-label api-smoke` — проверка основных API-сценариев без отдельного сервера.

### Генерация локальных наборов

- `osint-label generate-large-datasets` — создание больших воспроизводимых наборов.
- `osint-label generate-large-crawl-fixture` — создание локального мини-сайта для проверки обхода.

## Входные данные

- `--text` — строка текста.
- `--file` — UTF-8 файл с текстом или HTML.
- `--urls-file` — список URL.
- `--seed-url` — начальный URL для доменного обхода.
- `--registry-file` — JSON-реестр RSS/Atom-источников.
- JSONL-наборы из `datasets/`.

## Выходные данные

Команды возвращают структурированный JSON или сохраняют отчёты в указанный файл.
Для каждого упоминания могут возвращаться адрес, сеть, контекст, метка, оценка
уверенности и объяснение.

## Ограничения

- Обход выполняется только по открытым `http` и `https` URL.
- `crawl-site` ограничен доменом начального URL или явно заданными доменами.
- JavaScript не выполняется.
- Авторизованные и приватные источники не поддерживаются.
- Результаты слабой разметки не являются юридическим доказательством.
