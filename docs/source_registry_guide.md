# Реестр RSS/Atom-источников

Документ описывает подготовку JSON-реестра источников для команд
`discover-seeds` и `discover-ingest`.

Реестр нужен для управляемого обнаружения URL из заранее проверенных RSS/Atom
лент. Он не предназначен для широкого поиска по интернету.

## Назначение

Реестр источников:

- хранит список открытых RSS/Atom-лент;
- ограничивает принимаемые URL разрешёнными доменами;
- позволяет повторять запуск с одинаковой конфигурацией;
- отделяет ручную проверку источника от автоматической обработки.

Шаблон находится в файле:

```text
crawler/source_registry.example.json
```

## Формат

Минимальный пример:

```json
{
  "sources": [
    {
      "name": "Open incident feed",
      "kind": "rss",
      "url": "https://example.org/feed.xml",
      "allow_domains": ["example.org"],
      "enabled": true
    }
  ]
}
```

Поля записи:

- `name` — короткое имя источника.
- `kind` — тип источника; в текущей версии используется `rss`.
- `url` — URL открытой RSS или Atom ленты.
- `allow_domains` — домены, с которых разрешено принимать найденные URL.
- `enabled` — признак включения источника в текущий запуск.

## Рекомендации

- Добавляйте только открытые источники, не требующие авторизации.
- Проверяйте условия использования сайта до добавления источника.
- Не расширяйте `allow_domains` шире необходимого.
- Новые источники сначала добавляйте с `enabled: false`.
- Включайте источник только после ручной проверки.

## Проверка

Проверка структуры реестра без сетевых запросов:

```bash
python -m cli.main registry-validate --registry-file path/to/source_registry.json
```

Получение начальных URL:

```bash
python -m cli.main discover-seeds --registry-file path/to/source_registry.json
```

Полная обработка найденных URL:

```bash
python -m cli.main discover-ingest --registry-file path/to/source_registry.json
```

Повторная обработка уже известных URL:

```bash
python -m cli.main discover-ingest --registry-file path/to/source_registry.json --refetch-existing
```

## Ограничения

- Реестр не запускает поиск по всему интернету.
- Поддерживаются только открытые `http` и `https` URL.
- Авторизованные источники не используются.
- JavaScript-страницы не обрабатываются как отдельный браузерный сценарий.
