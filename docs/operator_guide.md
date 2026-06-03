# Руководство оператора

Документ описывает локальный запуск основных сценариев.

## Проверка окружения

```bash
python -m pytest
python -m ruff check .
python -m cli.main storage-check
```

## Обработка текста

```bash
python -m cli.main score --text "Donation address: 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
```

Команда возвращает найденные адреса, контекст, метку, уровень уверенности и объяснение.

## Обработка списка URL

```bash
python -m cli.main ingest --urls-file datasets/demo/crawl_urls.txt
```

Команда загружает страницы из файла и применяет к ним общий путь обработки.

## Рекурсивный обход сайта

```bash
python -m cli.main crawl-site --seed-url https://example.org --max-pages 20 --max-depth 1
```

Обход выполняется в пределах разрешенного домена. Количество страниц и глубина задаются явно.

## Сводка по базе данных

```bash
python -m cli.main storage-summary
python -m cli.main storage-breakdown
python -m cli.main report-smoke
```

Эти команды требуют настроенной базы данных, если нужно читать сохраненные результаты.

## Источники через RSS/Atom

```bash
python -m cli.main registry-validate --registry-file crawler/source_registry.example.json
python -m cli.main discover-seeds --registry-file crawler/source_registry.example.json
python -m cli.main discover-ingest --registry-file crawler/source_registry.example.json
```

Реестр источников используется только для получения стартовых URL из открытых лент.

## Проверка данных и отчетов

```bash
python -m cli.main validation-workflow --output-dir report/validation_workflow
python -m cli.main benchmark
python -m cli.main open-web-validate
python -m cli.main open-web-validate-large
```

Живые проверки зависят от текущей доступности внешних страниц.

## Предупреждение

Результаты разметки являются вероятностным OSINT-свидетельством. Их нельзя использовать как юридическое доказательство.
