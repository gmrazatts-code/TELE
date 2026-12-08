import logging
import os
import threading
from typing import Dict, List

from flask import Flask, jsonify
from openai import OpenAI
import telebot

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Environment variables (supports both uppercase and lowercase names on Render)
BOT_TOKEN = os.environ.get("BOT_TOKEN") or os.environ.get("bot_token")
HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("hf_token")
HF_MODEL = os.environ.get("HF_MODEL", "zai-org/GLM-5.3:together")
HF_BASE_URL = "https://router.huggingface.co/v1"
MAX_HISTORY_MESSAGES = 10
TELEGRAM_CHUNK_SIZE = 4000

app = Flask(__name__)

# Per-chat conversation memory (lightweight in-memory store)
chat_histories: Dict[int, List[Dict[str, str]]] = {}
history_lock = threading.Lock()


def create_hf_client(api_key: str) -> OpenAI:
    return OpenAI(
        base_url=HF_BASE_URL,
        api_key=api_key,
    )


def split_telegram_message(text: str, limit: int = TELEGRAM_CHUNK_SIZE) -> List[str]:
    if not text:
        return ["(Empty response)"]
    return [text[i : i + limit] for i in range(0, len(text), limit)]


@app.route("/", methods=["GET"])
def home():
    return "Telegram bot is running.", 200


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "model": HF_MODEL,
            "bot_token_configured": bool(BOT_TOKEN),
            "hf_token_configured": bool(HF_TOKEN),
        }
    ), 200


def create_bot(bot_token: str, hf_client: OpenAI) -> telebot.TeleBot:
    bot = telebot.TeleBot(bot_token, parse_mode=None)

    @bot.message_handler(commands=["start", "help"])
    def handle_start(message):
        with history_lock:
            chat_histories.pop(message.chat.id, None)
        bot.reply_to(
            message,
            "Hello! Send me any message and I will reply using Hugging Face.\n"
            "Use /clear to reset our conversation.",
        )

    @bot.message_handler(commands=["clear", "reset"])
    def handle_clear(message):
        with history_lock:
            chat_histories.pop(message.chat.id, None)
        bot.reply_to(message, "Conversation history cleared.")

    @bot.message_handler(func=lambda msg: True, content_types=["text"])
    def handle_message(message):
        user_text = (message.text or "").strip()
        if not user_text:
            return

        chat_id = message.chat.id
        bot.send_chat_action(chat_id, "typing")

        with history_lock:
            history = list(chat_histories.get(chat_id, []))
            history.append({"role": "user", "content": user_text})
            messages_payload = history[-MAX_HISTORY_MESSAGES:]

        try:
            chat_completion = hf_client.chat.completions.create(
                model=HF_MODEL,
                messages=messages_payload,
            )
            reply_text = (
                chat_completion.choices[0].message.content or ""
            ).strip() or "I could not generate a response."

            with history_lock:
                updated = messages_payload + [
                    {"role": "assistant", "content": reply_text}
                ]
                chat_histories[chat_id] = updated[-MAX_HISTORY_MESSAGES:]

            for chunk in split_telegram_message(reply_text):
                bot.reply_to(message, chunk)
        except Exception as exc:
            logger.exception("Error generating completion: %s", exc)
            bot.reply_to(
                message,
                "Sorry, something went wrong while contacting the model. Please try again.",
            )

    return bot


def start_bot_polling(bot: telebot.TeleBot) -> None:
    try:
        bot.remove_webhook()
    except Exception as exc:
        logger.warning("Could not remove webhook before polling: %s", exc)

    logger.info("Starting Telegram bot polling with model %s", HF_MODEL)
    bot.infinity_polling(timeout=60, long_polling_timeout=60, skip_pending=True)


def main() -> None:
    if not BOT_TOKEN:
        raise RuntimeError(
            "Missing Telegram bot token. Set BOT_TOKEN (or bot_token) in Render environment variables."
        )
    if not HF_TOKEN:
        raise RuntimeError(
            "Missing Hugging Face token. Set HF_TOKEN (or hf_token) in Render environment variables."
        )

    hf_client = create_hf_client(HF_TOKEN)
    bot = create_bot(BOT_TOKEN, hf_client)

    polling_thread = threading.Thread(
        target=start_bot_polling,
        args=(bot,),
        daemon=True,
    )
    polling_thread.start()

    port = int(os.environ.get("PORT", 10000))
    logger.info("Starting Flask web server on 0.0.0.0:%s", port)
    app.run(host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
