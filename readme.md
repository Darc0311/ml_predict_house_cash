# Сервис прогнозирования цен на жилье (MLOps, Семинар 1)

**Статус:** In work
**Автор:** Гумённый Ф.А.
**Дата:** 2026-11-10

## Что это
Учебный MLOps-проект: Flask-сервис, который по 4 параметрам квартиры предсказывает цену.
На стадии 1 реализованы API, переключение моделей и базовое сравнение метрик (MAE/RMSE/MAPE).

## Запуск
```bash
python -m venv venv
venv/Scripts/activate      # Windows
pip install -r requirements.txt

# токен и модель берутся из .env (по умолчанию APP_TOKEN=secret_token, MODEL_NAME=baseline_const)
python service/app.py
# или явно:
python service/app.py -m baseline_const

## DVC (Семинар 2)
Данные и препроцессинг версионируются через DVC:

```bash
pip install dvc
dvc init                       # если ещё не инициализирован
dvc add data                   # создаст data.dvc
dvc repro                      # запустит stage preprocess из dvc.yaml
dvc dag                        # покажет граф стадий

## MLflow (Семинар 3)
```bash
mlflow ui --backend-store-uri http://localhost:5000   # или локально: mlflow ui
python train.py

## Дашборд и тесты (Семинар 4)
- Логи предсказаний пишутся в SQLite (`service/predictions.db`), дашборд: `GET /dashboard`.
- Тесты: `pytest -q`.
- Линтер: `ruff check .`.
- Docker: `docker compose up --build`.

## Qwen + Ollama (Семинар 5)
```bash
## Qwen (Семинар 5)
1. Задай в `.env`:
QWEN_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1
QWEN_API_KEY=<твой ключ>
QWEN_MODEL=qwen2.5-7b-instruct

# 2. Запустить сервис
python service/app.py -m mlflow_champion

# 3. Открыть http://127.0.0.1:5000/ и ввести параметры — под ценой появится комментарий Qwen