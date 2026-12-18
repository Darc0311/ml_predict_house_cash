"""Модели предсказания стоимости квартиры.

Каждая модель — функция, которая принимает матрицу признаков X
(список строк в порядке FEATURES) и возвращает последовательность цен.

Чтобы добавить новую модель, достаточно объявить функцию и зарегистрировать
её в MODELS — она сразу станет доступна через `--model` и `MODEL_NAME`.
"""

import numpy as np

FEATURES = (
    "total_meters",
    "floors_count",
    "rooms_1",
    "rooms_2",
    "rooms_3",
    "first_floor",
    "last_floor",
)


def baseline_const(X):
    return [10_000_000 for _ in X]


def lin_reg(X):
    raise NotImplementedError("lin_reg ещё не обучена")


MODELS = {
    "baseline_const": baseline_const,
    "lin_reg": lin_reg,
}


def predict(model_name, X):
    return MODELS[model_name](X)


# ---------------------------------------------------------------------------
# Метрики качества (для сравнения моделей)
# ---------------------------------------------------------------------------

def mae(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def evaluate_model(model_name, X, y_true) -> dict:
    """Считает метрики модели на выборке (X, y_true)."""
    if model_name not in MODELS:
        raise KeyError(f"Модель '{model_name}' не зарегистрирована в MODELS")
    try:
        y_pred = MODELS[model_name](X)
    except NotImplementedError as exc:
        return {"model": model_name, "error": str(exc)}
    return {
        "model": model_name,
        "n_samples": len(y_true),
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "mape": mape(y_true, y_pred),
    }


def compare_models(X, y_true, model_names=None) -> list[dict]:
    """Сравнивает несколько моделей по метрикам MAE/RMSE/MAPE."""
    if model_names is None:
        model_names = list(MODELS.keys())
    return [evaluate_model(name, X, y_true) for name in model_names]