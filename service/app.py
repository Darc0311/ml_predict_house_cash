import argparse
import os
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

# Пробрасываем MLflow-настройки в окружение, чтобы predict.py их видел
for key in ("MLFLOW_TRACKING_URI", "MLFLOW_MODEL_NAME", "CHAMPION_TAG", "CHAMPION_PATH"):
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
except ImportError:
    import predict as prediction_models


def load_predictor(name):
    """Возвращает готовый предиктор predict(X).

    Поддерживает два вида записей в MODELS:
      * функция-предиктор: def baseline_const(X): ...  (принимает X);
      * функция-загрузчик: def mlflow_champion(): ...  (без аргументов,
        возвращает предиктор) — её нужно вызвать.
    Также поддерживает путь к .pkl-файлу.
    """
    if name in prediction_models.MODELS:
        obj = prediction_models.MODELS[name]
        # Если это загрузчик без обязательных аргументов — вызываем его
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


app.config["predict"] = load_predictor(MODEL_NAME)
app.config["model_name"] = MODEL_NAME


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/numbers", methods=["POST"])
@auth.login_required
def process_numbers():
    data = request.get_json(silent=True) or {}
    app.logger.info(f"Request data: {data}")
    try:
        total_meters = float(data["area"])
        floors_count = int(data["total_floors"])
        rooms = int(data["rooms"])
        floor = int(data["floor"])
        rooms_1 = rooms == 1
        rooms_2 = rooms == 2
        rooms_3 = rooms == 3
        first_floor = floor == 1
        last_floor = floor == floors_count
    except (ValueError, KeyError, TypeError) as exc:
        app.logger.warning(f"Parse error: {exc}")
        return {"status": "error", "data": "Ошибка парсинга данных"}, 400

    features = {
        "total_meters": total_meters,
        "floors_count": floors_count,
        "rooms_1": rooms_1,
        "rooms_2": rooms_2,
        "rooms_3": rooms_3,
        "first_floor": first_floor,
        "last_floor": last_floor,
    }
    row = [features[name] for name in prediction_models.FEATURES]

    try:
        price = int(app.config["predict"]([row])[0])
    except NotImplementedError as exc:
        app.logger.error(f"Model error: {exc}")
        return {"status": "error", "data": str(exc)}, 501
    except Exception as exc:
        app.logger.exception(f"Unexpected model error: {exc}")
        return {"status": "error", "data": "Внутренняя ошибка модели"}, 500

    app.logger.info(f"Prediction: {price} | Features: {features}")
    return {"status": "success", "data": price}


def _load_demo_xy():
    path = "features/all_features.csv"
    if os.path.exists(path):
        try:
            df = pd.read_csv(path).dropna(subset=["area", "rooms", "floor", "total_floors", "price"])
            df = df[(df["price"] > 0) & (df["area"] > 0) & (df["total_floors"] >= 1)]
            if len(df) >= 5:
                X = [
                    [
                        float(r.area),
                        int(r.total_floors),
                        int(r.rooms) == 1,
                        int(r.rooms) == 2,
                        int(r.rooms) == 3,
                        int(r.floor) == 1,
                        int(r.floor) == int(r.total_floors),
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m", "--model",
        help="Имя модели из service/predict.py или путь к сохранённой .pkl модели",
        default=MODEL_NAME,
    )
    args = parser.parse_args()

    app.config["predict"] = load_predictor(args.model)
    app.config["model_name"] = args.model
    app.logger.info(f"Use model: {args.model}")
    app.run(debug=True, port=PORT)
    app.run(debug=True, port=PORT)