# OSINT-система для разметки криптоадресов

Проект содержит исследовательскую OSINT-систему. Система работает с открытыми веб-источниками: загружает страницу, извлекает BTC и ETH адреса, строит контекст упоминания и присваивает вероятностную метку.

Результат нужно трактовать как вероятностное OSINT-свидетельство. Это не юридическое доказательство и не юридический вывод о владельце адреса.

## Что реализовано

- извлечение адресов из текста и HTML;
- построение контекста вокруг упоминания;
- слабая разметка по правилам;
- базовая модель `TF-IDF + Logistic Regression`;
- обработка через CLI и HTTP API;
- сохранение результатов в базе данных;
- обход по списку URL и рекурсивный обход в пределах домена;
- отчеты по проверке, запускам обхода и производительности.

## Ограничения

- система не обходит весь интернет;
- JavaScript не выполняется;
- авторизация и закрытые источники не поддерживаются;
- метки и оценки не являются юридическим доказательством.

## Структура проекта

- `crawler/` — загрузка страниц и обход;
- `extractors/` — поиск и нормализация адресов;
- `contexts/` — построение контекста;
- `labeling/` — правила разметки;
- `classifier/` — обучение и оценка базовой модели;
- `storage/` — модели базы данных и сервисный слой;
- `cli/` — команды;
- `api/` — HTTP API;
- `datasets/` — локальные наборы данных;
- `report/` — отчеты и файлы проверки;
- `tests/` — автотесты.

## Установка

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e .[dev]
```

## Базовая проверка

```bash
python -m pytest
python -m ruff check .
```

Если есть `make`:

```bash
make test
make lint
```

## Быстрые команды

Обработка строки:

```bash
python -m cli.main score --text "Donation address: 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
```

Проверка локального набора:

```bash
python -m cli.main fixture-score --dataset datasets/demo/sample_contexts.jsonl
```

Обход по списку URL:

```bash
python -m cli.main ingest --urls-file datasets/demo/crawl_urls.txt
```

Рекурсивный обход сайта:

```bash
python -m cli.main crawl-site --seed-url https://example.org --max-pages 20 --max-depth 1
```

Сводный пакет проверки:

```bash
python -m cli.main validation-workflow --output-dir report/validation_workflow
```

Живой прогон по утвержденному списку открытых страниц:

```bash
python -m cli.main open-web-validate
python -m cli.main open-web-validate-large
```

Сводка по сохраненным данным и отчет:

```bash
python -m cli.main storage-summary
python -m cli.main storage-breakdown
python -m cli.main report-smoke
```

Запуск API:

```bash
python -m uvicorn api.main:app --reload
```

## База данных

Если `DATABASE_URL` не задан, часть команд работает без сохранения в базу.

Пример локального сценария с PostgreSQL:

```bash
make db-up
set DATABASE_URL=postgresql+psycopg://osint:osint@localhost:5432/osint
make db-migrate
make db-smoke
```

Прикладные команды не создают схему автоматически. Сначала нужно применить миграции.

## Данные для проверки

В проекте есть несколько слоев проверки:

- компактные локальные наборы в `datasets/demo/`;
- размеченные наборы для базовой модели в `datasets/processed/`;
- большие сгенерированные наборы в `datasets/generated/`;
- локальные сайты для проверки обхода;
- живые прогоны по утвержденным открытым URL.

Крупные сгенерированные наборы сейчас дают:

- `405` записей для расширенной контролируемой проверки;
- `270` пограничных случаев;
- `540` размеченных контекстов для базовой модели.

Большой локальный сценарий обхода:

- `61` страница;
- `243` обнаруженные ссылки;
- `118` пропущенных дублей;
- `183` отклоненные ссылки.

Команды для синтетических фикстур:

- `make fixture-score`
- `make pipeline-check`
- `make demo`
- `make demo-pipeline`
- `make crawl-demo`
- `make crawl-demo-summary`

Эти синтетические фикстуры нужны для воспроизводимой локальной проверки без зависимости от внешних сайтов.

## Make-команды

- `make install`
- `make test`
- `make lint`
- `make format`
- `make ingest`
- `make registry-validate`
- `make discover-ingest`
- `make fixture-score`
- `make pipeline-check`
- `make demo`
- `make demo-pipeline`
- `make crawl-demo`
- `make crawl-demo-summary`
- `make api`
- `make report`
- `make db-up`
- `make db-down`
- `make db-migrate`
- `make db-smoke`
- `make db-clear`
- `make db-workflow`
- `make db-api-workflow`
- `make db-postgres-workflow`
- `make db-report-workflow`
- `make clean`

## HTTP API

Основные маршруты:

- `GET /health`
- `GET /health/storage`
- `POST /score`
- `POST /crawl-site`
- `GET /crawl-runs/{run_id}/artifact`
- `GET /metrics/summary`
- `GET /metrics/storage-breakdown`

