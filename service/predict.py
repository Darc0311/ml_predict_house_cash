"""Модели предсказания стоимости квартиры.

Каждая модель — функция, которая принимает матрицу признаков X
(список строк в порядке FEATURES) и возвращает последовательность цен.

Поддерживается:
  * baseline_const — константа 10 млн;
  * lin_reg — заглушка (NotImplementedError);
  * mlflow_champion — загрузка champion из MLflow Registry (по алиасу/тегу)
    либо из локального .pkl (models/champion.pkl, service/models/champion.pkl).
"""

import logging
import os

import dotenv
import joblib
import numpy as np
import pandas as pd

dotenv.load_dotenv(".env.example")
logger = logging.getLogger(__name__)

FEATURES = (
    "total_meters",
    "floors_count",
    "rooms_1",
    "rooms_2",
    "rooms_3",
    "first_floor",
    "last_floor",
)

CHAMPION_TAG = os.getenv("CHAMPION_TAG", "champion")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME")
CHAMPION_PATH = os.getenv("CHAMPION_PATH")


def baseline_const():
    def const_predictor(X):
        return [10_000_000 for _ in X]
    return const_predictor


def lin_reg(X):
    raise NotImplementedError("lin_reg ещё не обучена")


# ---------------------------------------------------------------------------
# Загрузка champion-модели
# ---------------------------------------------------------------------------

def _load_champion_from_mlflow():
    if not MLFLOW_TRACKING_URI or not MLFLOW_MODEL_NAME:
        return None
    try:
        import mlflow
        from mlflow.exceptions import MlflowException
        from mlflow.tracking import MlflowClient
    except ImportError:
        logger.warning("mlflow не установлен, пропускаем загрузку champion-модели")
        return None

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()
    model_uri = None

    try:
        mv = client.get_model_version_by_alias(MLFLOW_MODEL_NAME, CHAMPION_TAG)
        model_uri = f"models:/{MLFLOW_MODEL_NAME}@{CHAMPION_TAG}"
        logger.info("Найдена модель %s по алиасу @%s (v%s)", MLFLOW_MODEL_NAME, CHAMPION_TAG, mv.version)
    except MlflowException:
        pass

    if model_uri is None:
        versions = client.search_model_versions(f"name='{MLFLOW_MODEL_NAME}'")
        champion_versions = []
        for v in versions:
            has_tag = any(
                (k.lower() == CHAMPION_TAG.lower() and str(val).lower() in ("true", "1", "yes", ""))
                or str(val).lower() == CHAMPION_TAG.lower()
                for k, val in v.tags.items()
            )
            if has_tag:
                champion_versions.append(v)
        if not champion_versions:
            logger.warning("Модель '%s' с алиасом/тегом '%s' не найдена в MLflow",
                           MLFLOW_MODEL_NAME, CHAMPION_TAG)
            return None
        champion = max(champion_versions, key=lambda v: int(v.version))
        model_uri = f"models:/{MLFLOW_MODEL_NAME}/{champion.version}"

    logger.info("Загружаем champion-модель из MLflow: %s", model_uri)
    loaded = mlflow.pyfunc.load_model(model_uri)

    def predictor(X):
        df = pd.DataFrame(X, columns=FEATURES)
        df["total_meters"] = df["total_meters"].astype("float64")
        df["floors_count"] = df["floors_count"].astype("int64")
        for col in ("rooms_1", "rooms_2", "rooms_3"):
            df[col] = df[col].astype("int64")
        for col in ("first_floor", "last_floor"):
            df[col] = df[col].astype(bool)
        return loaded.predict(df)

    return predictor


def _load_champion_from_file():
    candidates = [
        CHAMPION_PATH,
        os.path.join("models", f"{CHAMPION_TAG}.pkl"),
        os.path.join("service", "models", f"{CHAMPION_TAG}.pkl"),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            logger.info("Загружаем champion-модель из файла: %s", path)
            return joblib.load(path).predict
    return None


def mlflow_champion():
    predictor = _load_champion_from_mlflow() or _load_champion_from_file()
    if predictor is None:
        raise RuntimeError("Не удалось загрузить champion-модель из MLflow или файла")
    return predictor


MODELS = {
    "baseline_const": baseline_const,
    "lin_reg": lin_reg,
    "mlflow_champion": mlflow_champion,
}


def predict(model_name, X):
    return MODELS[model_name](X)


# ---------------------------------------------------------------------------
# Метрики качества
# ---------------------------------------------------------------------------

def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true, float) - np.asarray(y_pred, float)) ** 2)))


def mape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    mask = y_true != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def evaluate_model(model_name, X, y_true) -> dict:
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
    if model_names is None:
        model_names = list(MODELS.keys())
    return [evaluate_model(name, X, y_true) for name in model_names]

def get_predictor(name):
    """Возвращает предиктор по имени модели (вызывает загрузчик, если нужно)."""
    if name in MODELS:
        obj = MODELS[name]
        import inspect
        sig = inspect.signature(obj)
        required = [
            p for p in sig.parameters.values()
            if p.default is inspect.Parameter.empty
            and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        if not required:
            return obj()
        return obj
    raise RuntimeError("Predictor name is not allowed")
