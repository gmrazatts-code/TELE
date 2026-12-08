import logging
import os
import threading
from collections import defaultdict

from flask import Flask, jsonify
from openai import OpenAI
import telebot

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Render.com env vars (supports uppercase or lowercase keys)
BOT_TOKEN = os.environ.get("BOT_TOKEN") or os.environ.get("bot_token")
HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("hf_token")

if not BOT_TOKEN:
    raise RuntimeError(
        "Missing BOT_TOKEN environment variable. Add BOT_TOKEN in Render Environment settings."
    )

if not HF_TOKEN:
    raise RuntimeError(
        "Missing HF_TOKEN environment variable. Add HF_TOKEN in Render Environment settings."
    )

MODEL_ID = "openai/gpt-oss-120b:ovhcloud"
MAX_HISTORY_MESSAGES = 10
TELEGRAM_MAX_LENGTH = 4096

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=HF_TOKEN,
)

bot = telebot.TeleBot(BOT_TOKEN, parse_mode=None)
app = Flask(__name__)

chat_histories: dict[int, list[dict[str, str]]] = defaultdict(list)
history_lock = threading.Lock()

def split_message(text: str, limit: int = TELEGRAM_MAX_LENGTH) -> list[str]:
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    while text:
        if len(text) <= limit:
            chunks.append(text)
            break
        split_at = text.rfind("\n", 0, limit)
        if split_at == -1:
            split_at = text.rfind(" ", 0, limit)
        if split_at <= 0:
            split_at = limit
        chunks.append(text[:split_at].rstrip())
        text = text[split_at:].lstrip()
    return chunks


@app.route("/", methods=["GET"])
def home():
    return "Telegram bot is running.", 200


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": MODEL_ID}), 200


@bot.message_handler(commands=["start", "help"])
def handle_start(message):
    bot.reply_to(
        message,
        "Hello! Send me any message and I will reply using Hugging Face.\n"
        "Use /clear to reset our conversation history.",
    )


@bot.message_handler(commands=["clear"])
def handle_clear(message):
    with history_lock:
        chat_histories.pop(message.chat.id, None)
    bot.reply_to(message, "Conversation history cleared.")


@bot.message_handler(func=lambda message: bool(message.text))
def handle_message(message):
    chat_id = message.chat.id
    user_text = message.text.strip()
    if not user_text:
        return

    bot.send_chat_action(chat_id, "typing")

    with history_lock:
        history = chat_histories[chat_id]
        history.append({"role": "user", "content": user_text})
        recent_messages = list(history[-MAX_HISTORY_MESSAGES:])

    messages_payload = recent_messages

    try:
        chat_completion = client.chat.completions.create(
            model=MODEL_ID,
            messages=messages_payload,
        )
        reply_text = (
            chat_completion.choices[0].message.content
            or "I could not generate a response."
        ).strip()

        with history_lock:
            history = chat_histories[chat_id]
            history.append({"role": "assistant", "content": reply_text})
            if len(history) > MAX_HISTORY_MESSAGES:
                chat_histories[chat_id] = history[-MAX_HISTORY_MESSAGES:]

        for chunk in split_message(reply_text):
            bot.reply_to(message, chunk)
    except Exception as exc:
        logger.exception("Error generating completion for chat %s: %s", chat_id, exc)
        with history_lock:
            if chat_histories[chat_id] and chat_histories[chat_id][-1]["role"] == "user":
                chat_histories[chat_id].pop()
        bot.reply_to(
            message,
            "Sorry, I ran into an error reaching the AI model. Please try again shortly.",
        )


def run_bot() -> None:
    try:
        bot.remove_webhook()
    except Exception as exc:
        logger.warning("Could not remove webhook (continuing anyway): %s", exc)
    logger.info("Starting Telegram bot polling...")
    bot.infinity_polling(timeout=60, long_polling_timeout=60)


if __name__ == "__main__":
    bot_thread = threading.Thread(target=run_bot, daemon=True)
    bot_thread.start()

    port = int(os.environ.get("PORT", 10000))
    logger.info("Starting Flask server on 0.0.0.0:%s", port)
    app.run(host="0.0.0.0", port=port, use_reloader=False)
