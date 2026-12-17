"""Text preprocessing and inference shared by training and Flask."""

import hashlib
import json
import random
import re
from pathlib import Path

import keras
import numpy as np
from nltk.stem import PorterStemmer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "SaveModels" / "data.json"
MODEL = ROOT / "SaveModels" / "models" / "zain.keras"
LABELS = MODEL.with_name("labels.json")
VOCAB_SIZE = 1024
SEQUENCE_LENGTH = 15
STEMMER = PorterStemmer()


def clean_text(text):
    text = re.sub(r"[#@]\w*|https?://\S+", "", text.lower())
    text = re.sub(r"[^\w\s]|_", "", text)
    return " ".join(STEMMER.stem(word) for word in text.split())


def encode(text):
    tokens = clean_text(text).split()[:SEQUENCE_LENGTH]
    ids = [
        1 + int.from_bytes(hashlib.blake2s(token.encode(), digest_size=4).digest(), "big")
        % (VOCAB_SIZE - 1)
        for token in tokens
    ]
    return (0,) * (SEQUENCE_LENGTH - len(ids)) + tuple(ids)


def read_intents():
    return json.loads(DATA.read_text(encoding="utf-8"))["data"]


class Chatbot:
    def __init__(self):
        self.model = keras.models.load_model(MODEL, compile=False, safe_mode=True)
        self.labels = json.loads(LABELS.read_text(encoding="utf-8"))
        self.responses = {row["tag"]: row["responses"] for row in read_intents()}
        if len(self.labels) != self.model.output_shape[-1] or set(self.labels) != set(self.responses):
            raise ValueError("Model labels and the intent dataset do not match. Run train.py again.")

    def reply(self, text):
        row = encode(text)
        if not any(row):
            return None, "Try a short question about the college, for example: Is there a library?"
        features = np.asarray([row], dtype="int32")
        tag = self.labels[int(np.argmax(self.model(features, training=False).numpy()[0]))]
        return tag, random.choice(self.responses[tag])
