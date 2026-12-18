"""
train.py — сравнение моделей прогнозирования цены квартиры
с трекингом в MLflow и назначением champion.

Поддерживает два формата входных данных:
  1) подготовленный CSV (features/all_features.csv):
     колонки: id, rooms, area, floor, total_floors, price, source_file
  2) сырой экспорт domclick (Excel/CSV) с зашифрованными заголовками:
     s6KKu 2 (площадь), s6KKu (комнаты), s6KKu 3 (этаж/этажность),
     si5bH (метро), s5oAg (цена) и др.
     Значения парсятся регулярками (аналогично preprocess.py).

Модели:
  * baseline_const — константа (медиана цены на train)
  * ridge          — Ridge + StandardScaler + log1p(price)
  * linear         — LinearRegression + StandardScaler + log1p(price)
  * random_forest  — RandomForestRegressor (лог-таргет)
"""

import glob
import os
import re
import tempfile

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ----------------------------- Конфигурация -----------------------------
DATA_PATH = os.getenv("TRAIN_DATA_PATH", "features/train_features.csv")
RAW_DATA_DIR = os.getenv("RAW_DATA_DIR", "data")
TARGET_COL = "price"
MODELS_DIR = "models"
CHAMPION_PATH = os.path.join(MODELS_DIR, "champion.pkl")

# 7 фичей, как в service/predict.py
FEATURE_COLS = [
    "total_meters",
    "floors_count",
    "rooms_1",
    "rooms_2",
    "rooms_3",
    "first_floor",
    "last_floor",
]

PARAMS = {
    "test_size": 0.2,
    "random_state": 42,
    "alpha": 100,
    "rf_n_estimators": 200,
    "rf_max_depth": 12,
    "log_target": True,
}

EXPERIMENT_NAME = "domclick_price_regression"
REGISTERED_MODEL_NAME = "LinReg"
CHAMPION_TAG = "champion"
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")

# Заголовки сырого экспорта domclick
RAW_COLS = {
    "area": "s6KKu 2",
    "rooms": "s6KKu",
    "floor_total": "s6KKu 3",
    "metro": "si5bH",
    "price": "s5oAg",
    "href": "sNO6x href",
    "title": "s6KKu",
}


# ----------------------------- Парсинг сырых данных -----------------------------
def _parse_area(value) -> float | None:
    if pd.isna(value):
        return None
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*м[²2]", str(value))
    if m:
        return float(m.group(1).replace(",", "."))
    try:
        return float(str(value).replace(",", "."))
    except ValueError:
        return None


def _parse_rooms(value) -> int | None:
    if pd.isna(value):
        return None
    s = str(value).strip().lower()
    if "студи" in s:
        return 0
    m = re.search(r"(\d+)\s*-\s*комн", s)
    if m:
        return int(m.group(1))
    try:
        return int(float(s))
    except ValueError:
        return None


def _parse_floor_total(value) -> tuple[int | None, int | None]:
    if pd.isna(value):
        return None, None
    m = re.search(r"(\d+)\s*/\s*(\d+)\s*эт", str(value))
    if m:
        return int(m.group(1)), int(m.group(2))
    return None, None


def _parse_price(value) -> float | None:
    if pd.isna(value):
        return None
    s = re.sub(r"[\s\u00a0\u202f]", "", str(value))
    m = re.search(r"(\d+(?:[.,]\d+)?)", s)
    if m:
        try:
            return float(m.group(1).replace(",", "."))
        except ValueError:
            return None
    return None


def _normalize_raw_df(df: pd.DataFrame) -> pd.DataFrame:
    """Преобразует сырой DataFrame domclick к колонкам features."""
    out = pd.DataFrame(index=df.index)
    out["area"] = df[RAW_COLS["area"]].map(_parse_area) if RAW_COLS["area"] in df.columns else None
    out["rooms"] = df[RAW_COLS["rooms"]].map(_parse_rooms) if RAW_COLS["rooms"] in df.columns else None

    if RAW_COLS["floor_total"] in df.columns:
        ft = df[RAW_COLS["floor_total"]].map(_parse_floor_total)
        out["floor"] = [x[0] for x in ft]
        out["total_floors"] = [x[1] for x in ft]
    else:
        out["floor"] = None
        out["total_floors"] = None

    out["price"] = df[RAW_COLS["price"]].map(_parse_price) if RAW_COLS["price"] in df.columns else None
    out["source_file"] = None
    return out


def load_raw_folder(folder: str) -> pd.DataFrame:
    """Читает все Excel/CSV из папки и нормализует сырые заголовки domclick."""
    files = sorted(glob.glob(os.path.join(folder, "*.xls*")) + glob.glob(os.path.join(folder, "*.csv")))
    if not files:
        raise FileNotFoundError(f"В папке '{folder}' нет Excel/CSV файлов")

    frames = []
    for path in files:
        try:
            if path.lower().endswith(".csv"):
                df = pd.read_csv(path, dtype=str)
            else:
                df = pd.read_excel(path, dtype=str)
            df = df.fillna("")
            norm = _normalize_raw_df(df)
            norm["source_file"] = os.path.basename(path)
            frames.append(norm)
            print(f"  {os.path.basename(path)}: {len(norm)} строк")
        except Exception as exc:
            print(f"  ⚠ {os.path.basename(path)}: {exc}")

    if not frames:
        raise ValueError("Не удалось прочитать ни один файл")

    return pd.concat(frames, ignore_index=True)


# ----------------------------- Загрузка данных -----------------------------
def _has_prepared_columns(df: pd.DataFrame) -> bool:
    return {"area", "rooms", "floor", "total_floors", "price"}.issubset(set(df.columns))


def _has_raw_columns(df: pd.DataFrame) -> bool:
    return RAW_COLS["area"] in df.columns and RAW_COLS["price"] in df.columns


def load_data(path: str = DATA_PATH, raw_dir: str = RAW_DATA_DIR) -> pd.DataFrame:
    """Загружает данные: сначала пробует подготовленный CSV, затем сырую папку."""
    df = None

    if os.path.exists(path):
        df = pd.read_csv(path)
        print(f"Загружен подготовленный CSV: {path} ({len(df)} строк)")
        if not _has_prepared_columns(df):
            if _has_raw_columns(df):
                print("  → обнаружены сырые заголовки domclick, нормализуем")
                df = _normalize_raw_df(df)
            else:
                print(f"  ⚠ нет ожидаемых колонок: {list(df.columns)[:10]}...")
                df = None

    if df is None:
        if os.path.isdir(raw_dir):
            print(f"Подготовленный CSV не найден, читаем сырые данные из '{raw_dir}'")
            df = load_raw_folder(raw_dir)
        else:
            raise FileNotFoundError(
                f"Не найден ни '{path}', ни папка сырых данных '{raw_dir}'"
            )

    required = {"area", "rooms", "floor", "total_floors", "price"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"В данных отсутствуют колонки: {missing}")

    before = len(df)
    df = df.dropna(subset=["area", "rooms", "floor", "total_floors", "price"]).copy()
    df = df[(df["price"] > 0) & (df["area"] > 0) & (df["total_floors"] >= 1)]

    q_low, q_high = df["price"].quantile([0.01, 0.99])
    df = df[(df["price"] >= q_low) & (df["price"] <= q_high)]
    print(f"После чистки: {len(df)} (удалено {before - len(df)})")

    if len(df) < 50:
        raise ValueError("Слишком мало данных для обучения (<50 строк).")

    df["total_meters"] = df["area"].astype("float64")
    df["floors_count"] = df["total_floors"].astype("int64")
    df["rooms_1"] = (df["rooms"].astype("int64") == 1).astype("int64")
    df["rooms_2"] = (df["rooms"].astype("int64") == 2).astype("int64")
    df["rooms_3"] = (df["rooms"].astype("int64") == 3).astype("int64")
    df["first_floor"] = (df["floor"].astype("int64") == 1).astype(bool)
    df["last_floor"] = (df["floor"].astype("int64") == df["total_floors"].astype("int64")).astype(bool)
    df[TARGET_COL] = df["price"].astype("float64")

    return df


# ----------------------------- Модели -----------------------------
def build_ridge(alpha: float, random_state: int):
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", Ridge(alpha=alpha, random_state=random_state)),
    ])
    return TransformedTargetRegressor(
        regressor=pipe, func=np.log1p, inverse_func=np.expm1
    )


def build_linear(random_state: int):
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression()),
    ])
    return TransformedTargetRegressor(
        regressor=pipe, func=np.log1p, inverse_func=np.expm1
    )


def build_random_forest(n_estimators: int, max_depth: int, random_state: int):
    reg = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
    )
    return TransformedTargetRegressor(
        regressor=reg, func=np.log1p, inverse_func=np.expm1
    )


class BaselineConst:
    """Константная модель: медиана цены на train."""

    def fit(self, X, y):
        self.value_ = float(np.median(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.value_)


# ----------------------------- Метрики -----------------------------
def evaluate(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    mape = (
        float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
        if mask.any()
        else float("nan")
    )
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": mape,
        "r2": float(r2_score(y_true, y_pred)),
    }


# ----------------------------- Обучение -----------------------------
def train():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_data()
    X = df[FEATURE_COLS]
    y = df[TARGET_COL].astype("float64")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=PARAMS["test_size"], random_state=PARAMS["random_state"]
    )

    candidate_models = {
        "baseline_const": BaselineConst(),
        "ridge": build_ridge(PARAMS["alpha"], PARAMS["random_state"]),
        "linear": build_linear(PARAMS["random_state"]),
        "random_forest": build_random_forest(
            PARAMS["rf_n_estimators"], PARAMS["rf_max_depth"], PARAMS["random_state"]
        ),
    }

    results = []

    with mlflow.start_run(run_name="model_comparison") as parent_run:
        mlflow.log_params({
            "test_size": PARAMS["test_size"],
            "random_state": PARAMS["random_state"],
            "alpha": PARAMS["alpha"],
            "rf_n_estimators": PARAMS["rf_n_estimators"],
            "rf_max_depth": PARAMS["rf_max_depth"],
            "log_target": PARAMS["log_target"],
            "n_samples": len(df),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "features": ",".join(FEATURE_COLS),
            "models_compared": ",".join(candidate_models.keys()),
        })

        for name, model in candidate_models.items():
            model.fit(X_train, y_train)
            y_pred_train = model.predict(X_train)
            y_pred_test = model.predict(X_test)

            train_metrics = evaluate(y_train, y_pred_train)
            test_metrics = evaluate(y_test, y_pred_test)

            print(f"\n=== {name} ===")
            print("train:", train_metrics)
            print("test: ", test_metrics)

            results.append({
                "model": name,
                **{f"train_{k}": v for k, v in train_metrics.items()},
                **{f"test_{k}": v for k, v in test_metrics.items()},
            })

            with mlflow.start_run(run_name=name, nested=True):
                mlflow.log_params({
                    "model": name,
                    "alpha": PARAMS["alpha"] if name == "ridge" else None,
                    "rf_n_estimators": PARAMS["rf_n_estimators"] if name == "random_forest" else None,
                    "rf_max_depth": PARAMS["rf_max_depth"] if name == "random_forest" else None,
                })
                mlflow.log_metrics({f"train_{k}": v for k, v in train_metrics.items()})
                mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

        best = min(results, key=lambda r: r["test_mae"])
        print(f"\nЛучшая модель по test_mae: {best['model']} (MAE={best['test_mae']:.0f})")

        mlflow.log_metrics({
            "best_test_mae": best["test_mae"],
            "best_test_rmse": best["test_rmse"],
            "best_test_mape": best["test_mape"],
            "best_test_r2": best["test_r2"],
        })
        mlflow.set_tag("best_model", best["model"])

        results_df = pd.DataFrame(results)
        with tempfile.TemporaryDirectory() as tmp:
            cmp_path = os.path.join(tmp, "model_comparison.csv")
            results_df.to_csv(cmp_path, index=False)
            mlflow.log_artifact(cmp_path, artifact_path="comparison")

            pred_path = os.path.join(tmp, "test_predictions.csv")
            best_model = candidate_models[best["model"]]
            y_pred_best = best_model.predict(X_test)
            pd.DataFrame({
                **{c: X_test[c].values for c in FEATURE_COLS},
                "y_true": y_test.values,
                "y_pred": y_pred_best,
                "abs_error": np.abs(y_test.values - y_pred_best),
            }).to_csv(pred_path, index=False)
            mlflow.log_artifact(pred_path, artifact_path="predictions")

        best_model = candidate_models[best["model"]]
        model_info = mlflow.sklearn.log_model(
            sk_model=best_model,
            name="model",
            input_example=X_test.head(3),
            registered_model_name=REGISTERED_MODEL_NAME,
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        client = MlflowClient()
        version = model_info.registered_model_version
        client.set_registered_model_alias(
            name=REGISTERED_MODEL_NAME, alias=CHAMPION_TAG, version=version
        )
        client.set_model_version_tag(
            name=REGISTERED_MODEL_NAME, version=version, key="stage", value=CHAMPION_TAG
        )

        os.makedirs(MODELS_DIR, exist_ok=True)
        joblib.dump(best_model, CHAMPION_PATH)
        mlflow.log_artifact(CHAMPION_PATH, artifact_path="model_local")

        print(f"\nMLflow parent run_id: {parent_run.info.run_id}")
        print(f"Champion: {best['model']} → {REGISTERED_MODEL_NAME} v{version} (alias @{CHAMPION_TAG})")
        print(f"Локальная копия: {CHAMPION_PATH}")


if __name__ == "__main__":
    train()
