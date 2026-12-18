import argparse
import json
import os
import sqlite3
from datetime import datetime
from logging.config import dictConfig

import dotenv
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from flask_httpauth import HTTPTokenAuth

dictConfig(
    {
        "version": 1,
        "formatters": {
            "default": {
                "format": "[%(asctime)s] %(levelname)s in %(module)s: %(message)s",
            }
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "stream": "ext://sys.stdout",
                "formatter": "default",
            },
            "file": {
                "class": "logging.FileHandler",
                "filename": "service/flask.log",
                "encoding": "utf-8",
                "formatter": "default",
            },
        },
        "root": {"level": "DEBUG", "handlers": ["console", "file"]},
    }
)

app = Flask(__name__)

config = {
    **dotenv.dotenv_values(".env.example"),
    **{k: v for k, v in dotenv.dotenv_values(".env").items() if v is not None},
}

APP_TOKEN = config.get("APP_TOKEN") or "secret_token"
MODEL_NAME = config.get("MODEL_NAME", "baseline_const")
ORIGIN = config.get("ORIGIN", "http://localhost:5000")
PORT = int(config.get("PORT", 5000))

for key in (
    "MLFLOW_TRACKING_URI", "MLFLOW_MODEL_NAME", "CHAMPION_TAG", "CHAMPION_PATH",
    "QWEN_API_BASE", "QWEN_API_KEY", "QWEN_MODEL", "QWEN_TIMEOUT",
):
    if config.get(key) and not os.getenv(key):
        os.environ[key] = config[key]

cors = CORS(app, resources={r"/api/*": {"origins": ORIGIN}})

auth = HTTPTokenAuth(scheme="Bearer")
tokens = {APP_TOKEN: "user1"}


@auth.verify_token
def verify_token(token):
    if token in tokens:
        return tokens[token]


try:
    from . import predict as prediction_models
    from . import llm as llm_client
except ImportError:
    import predict as prediction_models
    import llm as llm_client

DB_PATH = "service/predictions.db"

app.config["model_name"] = MODEL_NAME
app.config["predictor"] = None


# ----------------------------- SQLite -----------------------------
def get_db_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_db_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                model TEXT NOT NULL,
                status TEXT NOT NULL,
                raw_input TEXT NOT NULL,
                features TEXT,
                prediction INTEGER,
                error TEXT
            )
            """
        )
        conn.commit()


def log_prediction(raw_input, features, output_price, status, error=None):
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO prediction_logs (timestamp, model, status, raw_input, features, prediction, error)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                app.config.get("model_name", MODEL_NAME),
                status,
                json.dumps(raw_input or {}, ensure_ascii=False),
                json.dumps(features, ensure_ascii=False) if features else None,
                output_price,
                error,
            ),
        )
        conn.commit()


def get_dashboard_data(limit: int = 100):
    with get_db_connection() as conn:
        stats_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) AS ok_count,
                AVG(CASE WHEN status = 'success' THEN prediction END) AS avg_price
            FROM prediction_logs
            """
        ).fetchone()

        rows = conn.execute(
            """
            SELECT id, timestamp, model, status, raw_input, features, prediction, error
            FROM prediction_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    records = []
    for r in rows:
        records.append({
            "id": r["id"],
            "timestamp": r["timestamp"],
            "model": r["model"],
            "status": r["status"],
            "raw_input": json.loads(r["raw_input"]) if r["raw_input"] else {},
            "features": json.loads(r["features"]) if r["features"] else None,
            "prediction": r["prediction"],
            "error": r["error"],
        })

    stats = {
        "total": stats_row["total"] or 0,
        "ok_count": stats_row["ok_count"] or 0,
        "avg_price": stats_row["avg_price"] or 0,
    }
    return records, stats


init_db()


# ----------------------------- Предиктор -----------------------------
def load_predictor(name):
    if name in prediction_models.MODELS:
        obj = prediction_models.MODELS[name]
        try:
            import inspect
            sig = inspect.signature(obj)
            required = [
                p for p in sig.parameters.values()
                if p.default is inspect.Parameter.empty
                and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
            ]
        except (TypeError, ValueError):
            required = []
        if not required:
            predictor = obj()
            if not callable(predictor):
                raise RuntimeError(f"Загрузчик модели '{name}' не вернул callable")
            return predictor
        return obj
    return joblib.load(name).predict


def _parse_features(data):
    total_meters = float(data["area"])
    floors_count = int(data["total_floors"])
    rooms = int(data["rooms"])
    floor = int(data["floor"])
    return {
        "total_meters": total_meters,
        "floors_count": floors_count,
        "rooms_1": rooms == 1,
        "rooms_2": rooms == 2,
        "rooms_3": rooms == 3,
        "first_floor": floor == 1,
        "last_floor": floor == floors_count,
        "floor": floor,
    }


# ----------------------------- Маршруты -----------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/numbers", methods=["POST"])
@auth.login_required
def process_numbers():
    if app.config["predictor"] is None:
        app.config["predictor"] = load_predictor(app.config["model_name"])

    data = request.get_json(silent=True) or {}
    app.logger.info(f"Request data: {data}")

    try:
        features = _parse_features(data)
    except (ValueError, KeyError, TypeError) as exc:
        log_prediction(raw_input=data, features=None, output_price=None,
                       status="error", error=str(exc))
        return {"status": "error", "data": "Ошибка парсинга данных"}, 400

    row = [features[name] for name in prediction_models.FEATURES]

    try:
        price = int(app.config["predictor"]([row])[0])
    except NotImplementedError as exc:
        app.logger.error(f"Model error: {exc}")
        log_prediction(raw_input=data, features=features, output_price=None,
                       status="error", error=str(exc))
        return {"status": "error", "data": str(exc)}, 501
    except Exception as exc:
        app.logger.exception(f"Unexpected model error: {exc}")
        log_prediction(raw_input=data, features=features, output_price=None,
                       status="error", error=str(exc))
        return {"status": "error", "data": "Внутренняя ошибка модели"}, 500

    app.logger.info(f"Prediction: {price} | Features: {features}")
    log_prediction(raw_input=data, features=features, output_price=price, status="success")
    return {"status": "success", "data": price, "features": features}


@app.route("/api/comment", methods=["POST"])
@auth.login_required
def comment():
    """Генерирует комментарий Qwen к предсказанию цены."""
    data = request.get_json(silent=True) or {}
    price = data.get("price")
    features = data.get("features")
    if price is None or not isinstance(features, dict):
        return {"status": "error", "data": "Нужны поля price и features"}, 400
    try:
        text = llm_client.generate_comment(features, int(price))
    except Exception as exc:
        app.logger.warning(f"LLM error: {exc}")
        return {"status": "error", "data": str(exc)}, 503
    return {"status": "success", "data": text}


def _load_demo_xy():
    path = "features/all_features.csv"
    if os.path.exists(path):
        try:
            df = pd.read_csv(path).dropna(subset=["area", "rooms", "floor", "total_floors", "price"])
            df = df[(df["price"] > 0) & (df["area"] > 0) & (df["total_floors"] >= 1)]
            if len(df) >= 5:
                X = [
                    [
                        float(r.area), int(r.total_floors),
                        int(r.rooms) == 1, int(r.rooms) == 2, int(r.rooms) == 3,
                        int(r.floor) == 1, int(r.floor) == int(r.total_floors),
                    ]
                    for r in df.itertuples()
                ]
                y = df["price"].astype(float).tolist()
                return X, y
        except Exception as exc:
            app.logger.warning(f"Не удалось загрузить реальные данные для метрик: {exc}")

    demo_X = [
        [40.0, 9, 1, 0, 0, False, False],
        [60.0, 12, 0, 1, 0, False, False],
        [80.0, 17, 0, 0, 1, False, True],
    ]
    demo_y = [9_500_000, 14_200_000, 21_000_000]
    return demo_X, demo_y


@app.route("/api/metrics", methods=["GET"])
@auth.login_required
def metrics():
    X, y = _load_demo_xy()
    results = prediction_models.compare_models(X, y)
    return jsonify({"status": "success", "data": results})


@app.route("/dashboard")
def dashboard():
    records, stats = get_dashboard_data(limit=100)
    return render_template(
        "dash.html",
        records=records,
        stats=stats,
        db_path=DB_PATH,
        active_model=app.config.get("model_name", MODEL_NAME),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m", "--model",
        help="Имя модели из service/predict.py или путь к сохранённой .pkl модели",
        default=MODEL_NAME,
    )
    args = parser.parse_args()

    app.config["model_name"] = args.model
    app.config["predictor"] = load_predictor(args.model)
    app.logger.info(f"Use model: {args.model}")
    app.run(debug=True, port=PORT)