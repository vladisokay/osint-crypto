# api

HTTP API на `FastAPI`.

## Маршруты

- `GET /health` — доступность сервиса;
- `GET /health/storage` — состояние базы данных;
- `POST /score` — обработка текста или HTML;
- `POST /crawl-site` — запуск рекурсивного обхода;
- `GET /crawl-runs/{run_id}/artifact` — файл выгрузки конкретного запуска;
- `GET /metrics/summary` — краткая сводка;
- `GET /metrics/storage-breakdown` — подробная сводка по хранилищу.

## Замечания

- ответы возвращаются в JSON;
- сохранение в базу работает только при заданном `DATABASE_URL`;
- если база настроена, но миграции не применены, `GET /health/storage` вернет состояние `not_ready`.
