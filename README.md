# OpenFoodFacts Clustering (PySpark) — ЛР5

Кластеризация продуктов из набора данных OpenFoodFacts по нутриентам (k-means) на PySpark.

## Что внутри
- `src/spark/session.py` — фабрика Spark-сессии, вся конфигурация Spark в одном месте.
- `src/data/loader.py` — загрузка tab-separated выгрузки OpenFoodFacts и выборка (по умолчанию 10%).
- `src/features/preprocess.py` — разбор и очистка нутриентов через RDD (без pandas), сборка и стандартизация признаков.
- `src/clustering/kmeans.py` — обучение и оценка k-means (силуэт).
- `main.py` — пайплайн: загрузка → выборка 10% → признаки → k-means → запись кластеров.
- `scripts/download_data.py` — потоковая загрузка выгрузки OpenFoodFacts.

Параметры (датасет, число кластеров, доля выборки, список признаков, ресурсы Spark) — в `config.ini`.

## Запуск
1. Скачать данные (полный датасет; для быстрого прогона можно ограничить `OFF_MAX_ROWS`):
   ```
   python scripts/download_data.py
   ```
2. Запустить кластеризацию в Docker:
   ```
   docker compose up --build
   ```
   Результат (присвоение кластеров) пишется в `output/clusters`.

## Тесты
```
pytest -q
```

## Признаки для кластеризации
energy_100g, fat_100g, saturated-fat_100g, carbohydrates_100g, sugars_100g, proteins_100g, salt_100g, fiber_100g (значения на 100 г).
