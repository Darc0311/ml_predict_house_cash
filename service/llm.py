"""Клиент Qwen через OpenAI-compatible API (/v1/chat/completions)."""

import logging
import os

import requests

logger = logging.getLogger(__name__)

QWEN_API_BASE = os.getenv("QWEN_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1").rstrip("/")
QWEN_API_KEY = os.getenv("QWEN_API_KEY", "")
QWEN_MODEL = os.getenv("QWEN_MODEL", "qwen2.5-7b-instruct")
QWEN_TIMEOUT = int(os.getenv("QWEN_TIMEOUT", "60"))


def build_prompt(features: dict, price: int) -> str:
    rooms = (
        int(features.get("rooms_1", 0))
        + 2 * int(features.get("rooms_2", 0))
        + 3 * int(features.get("rooms_3", 0))
    )
    return (
        "Ты — помощник риэлтора. Кратко (2–3 предложения, по-русски) "
        "прокомментируй предсказанную цену квартиры и объясни, какие параметры "
        "на неё повлияли. Без выдуманных фактов, только по данным.\n\n"
        f"Параметры квартиры: площадь {features.get('total_meters')} м², "
        f"комнат: {rooms}, "
        f"этаж {features.get('floor', '—')} из {features.get('floors_count')}, "
        f"первый этаж: {features.get('first_floor')}, последний этаж: {features.get('last_floor')}.\n"
        f"Предсказанная цена: {price} руб.\n\n"
        "Дай короткий комментарий."
    )


def generate_comment(features: dict, price: int) -> str:
    """Вызывает Qwen через OpenAI-compatible /chat/completions и возвращает текст."""
    if not QWEN_API_KEY:
        raise RuntimeError("QWEN_API_KEY не задан")

    url = f"{QWEN_API_BASE}/chat/completions"
    payload = {
        "model": QWEN_MODEL,
        "messages": [
            {"role": "system", "content": "Ты кратко комментируешь оценку стоимости квартиры."},
            {"role": "user", "content": build_prompt(features, price)},
        ],
        "temperature": 0.3,
        "max_tokens": 300,
    }
    headers = {
        "Authorization": f"Bearer {QWEN_API_KEY}",
        "Content-Type": "application/json",
    }
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=QWEN_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"].strip()
        if not text:
            raise RuntimeError("Qwen вернул пустой ответ")
        return text
    except Exception as exc:
        logger.warning("Qwen API error: %s", exc)
        raise RuntimeError(f"Не удалось получить комментарий от Qwen: {exc}") from exc
