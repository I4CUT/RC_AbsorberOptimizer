"""
recompute_db.py — пересчёт метрик в БД.

Прежний пересчёт без разворота слоёв испортил бы старые записи, а для прогонов
Inverse Design брал весь диапазон вместо целевой полосы. Поэтому теперь это
просто другое имя для migrate_layer_order.py (повторный запуск безопасен).

Запуск:
    python recompute_db.py [--db путь] [--dry-run]
"""

from migrate_layer_order import main, migrate as recompute_all  # noqa: F401

if __name__ == "__main__":
    main()
