# Руководство оператора

Документ описывает локальный запуск основных сценариев системы.

Система обрабатывает только явно заданные источники: текст, HTML, список URL,
начальный URL для обхода или RSS/Atom-реестр. Она не является автономным
поисковым роботом и не выполняет неограниченный обход интернета.

Результаты разметки следует трактовать как вероятностное OSINT-свидетельство,
а не как юридическое заключение.

## Подготовка окружения

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e .[dev]
```

Проверка:

```bash
python -m pytest
python -m ruff check .
```

## Работа без базы данных

Для разовой обработки текста база данных не требуется:

```bash
python -m cli.main score --text "Donation address: 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
```

Проверка локального набора:

```bash
python -m cli.main fixture-score --dataset datasets/demo/sample_contexts.jsonl
```

## Работа с базой данных

Если нужно сохранять результаты, задайте `DATABASE_URL` и примените миграции:

```bash
make db-up
set DATABASE_URL=postgresql+psycopg://osint:osint@localhost:5432/osint
make db-migrate
```

Проверка состояния:

```bash
python -m cli.main storage-check
python -m cli.main storage-summary
python -m cli.main storage-breakdown
```

Команда `storage-summary` показывает краткую сводку, а `storage-breakdown`
возвращает более подробное распределение по источникам, доменам, ошибкам и
меткам.

## Обработка списка URL

Создайте UTF-8 файл с одним URL на строку:

```text
https://example.org/open-report
https://example.org/public-warning
```

Запуск:

```bash
python -m cli.main ingest --urls-file path/to/open_urls.txt
```

Через `Makefile`:

```bash
make ingest URLS=path/to/open_urls.txt
```

При необходимости можно ограничить домены:

```bash
python -m cli.main ingest --urls-file path/to/open_urls.txt --allow-domain example.org
```

## Рекурсивный обход сайта

```bash
python -m cli.main crawl-site --seed-url https://example.org --max-pages 20 --max-depth 1
```

Обход ограничивается доменом начальной страницы или явно заданными доменами. URL
вне разрешённой области отклоняются до загрузки.

## Отчёты

Проверка генерации отчёта:

```bash
python -m cli.main report-smoke --output report/generated_report_postgres_smoke.md
```

Генерация отчёта через модуль:

```bash
python -m report.generate
```

## API

Запуск сервиса:

```bash
python -m uvicorn api.main:app --reload
```

Основные маршруты:

- `GET /health`
- `GET /health/storage`
- `POST /score`
- `POST /crawl-site`
- `GET /metrics/summary`
- `GET /metrics/storage-breakdown`

## Ограничения

- Используются только открытые источники.
- Авторизация и приватные страницы не поддерживаются.
- JavaScript не выполняется.
- Результаты требуют ручной проверки.
- Метки не являются юридическими фактами.
