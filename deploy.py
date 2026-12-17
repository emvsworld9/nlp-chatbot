"""Run the Zain demo or mount its Flask app in a WSGI server."""

from flask import Flask, jsonify, render_template, request

from chatbot import Chatbot

MAX_MESSAGE = 300


def create_app(bot=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
    chatbot = bot if bot is not None else Chatbot()

    def error_for(message):
        if not isinstance(message, str) or not message.strip():
            return "Enter a message first."
        if len(message) > MAX_MESSAGE:
            return f"Keep the message to {MAX_MESSAGE} characters or fewer."
        return None

    @app.route("/", methods=["GET", "POST"])
    def home():
        if request.method == "GET":
            return render_template("home.html", max_message=MAX_MESSAGE)
        message = request.form.get("user", "")
        if error := error_for(message):
            return render_template("home.html", error=error, max_message=MAX_MESSAGE), 400
        intent, reply = chatbot.reply(message)
        return render_template(
            "home.html", message=message, reply=reply, intent=intent, max_message=MAX_MESSAGE
        )

    @app.post("/predict")
    def predict():
        if request.is_json:
            payload = request.get_json(silent=True)
            message = payload.get("message") if isinstance(payload, dict) else None
        else:
            message = request.form.get("message")
        if error := error_for(message):
            return jsonify(error=error), 400
        intent, reply = chatbot.reply(message)
        return jsonify(intent=intent, reply=reply)

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
