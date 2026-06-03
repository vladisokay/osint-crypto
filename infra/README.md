# infra

Каталог содержит вспомогательные файлы для локальной инфраструктуры.

## Состав

- `docker-compose.yml` — локальный PostgreSQL для разработки и проверки.

## Типовой запуск

```bash
make db-up
set DATABASE_URL=postgresql+psycopg://osint:osint@localhost:5432/osint
make db-migrate
make db-smoke
```

Для очистки данных с сохранением схемы:

```bash
make db-clear
```

## Ограничения

- Конфигурация предназначена для локальной разработки.

