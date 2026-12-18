import argparse
import os
from logging.config import dictConfig

import dotenv
import joblib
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

# Конфиг: сначала .env.example (дефолты), поверх — .env (если есть)
config = {
    **dotenv.dotenv_values(".env.example"),
    **{k: v for k, v in dotenv.dotenv_values(".env").items() if v is not None},
}

# Токен по умолчанию — secret_token (если нигде не задан)
APP_TOKEN = config.get("APP_TOKEN") or "secret_token"
MODEL_NAME = config.get("MODEL_NAME", "baseline_const")
ORIGIN = config.get("ORIGIN", "http://localhost:5000")
PORT = int(config.get("PORT", 5000))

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
    """Возвращает predict(X) по имени модели из predict.py или пути к .pkl."""
    if name in prediction_models.MODELS:
        return prediction_models.MODELS[name]
    return joblib.load(name).predict


app.config["predict"] = load_predictor(MODEL_NAME)
app.config["model_name"] = MODEL_NAME


# ----------------------------- Маршруты -----------------------------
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
    except Exception as exc:  # noqa: BLE001
        app.logger.exception(f"Unexpected model error: {exc}")
        return {"status": "error", "data": "Внутренняя ошибка модели"}, 500

    app.logger.info(f"Prediction: {price} | Features: {features}")
    return {"status": "success", "data": price}


@app.route("/api/metrics", methods=["GET"])
@auth.login_required
def metrics():
    """Сравнение зарегистрированных моделей по MAE/RMSE/MAPE.

    На стадии 1 реального датасета обучения ещё нет, поэтому используется
    демонстрационная выборка (пример цен), чтобы показать механику сравнения.
    """
    demo_X = [
        [40.0, 9, 1, 0, 0, False, False],
        [60.0, 12, 0, 1, 0, False, False],
        [80.0, 17, 0, 0, 1, False, True],
    ]
    demo_y = [9_500_000, 14_200_000, 21_000_000]

    results = prediction_models.compare_models(demo_X, demo_y)
    return jsonify({"status": "success", "data": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m",
        "--model",
        help="Имя модели из service/predict.py или путь к сохранённой .pkl модели",
        default=MODEL_NAME,
    )
    args = parser.parse_args()

    app.config["predict"] = load_predictor(args.model)
    app.config["model_name"] = args.model
    app.logger.info(f"Use model: {args.model}")

    # При старте логируем сравнение моделей (если доступны метрики)
    try:
        demo_X = [[40.0, 9, 1, 0, 0, False, False]]
        demo_y = [9_500_000]
        for res in prediction_models.compare_models(demo_X, demo_y):
            app.logger.info(f"Model metrics: {res}")
    except Exception as exc:  # noqa: BLE001
        app.logger.warning(f"Metrics comparison skipped: {exc}")

    app.run(debug=True, port=PORT)