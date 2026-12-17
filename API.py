"""Legacy module entry point. The API and UI now use the same Flask app."""

from deploy import app

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
