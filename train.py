"""Train and evaluate the original Zain intent classifier architecture."""

import argparse
import json
from collections import defaultdict

import keras
import numpy as np
import tensorflow as tf

from chatbot import LABELS, MODEL, ROOT, SEQUENCE_LENGTH, VOCAB_SIZE, encode, read_intents


def model_for(classes):
    return keras.Sequential([
        keras.Input(shape=(SEQUENCE_LENGTH,), dtype="int32"),
        keras.layers.Embedding(VOCAB_SIZE, 100),
        keras.layers.Dropout(0.3),
        keras.layers.Flatten(),
        keras.layers.Dense(32, activation="relu", kernel_regularizer=keras.regularizers.L2(0.001)),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation="relu", kernel_regularizer=keras.regularizers.L2(0.001)),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(classes, activation="softmax"),
    ])


def train(seed, epochs):
    keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    intents = read_intents()
    labels = sorted(intent["tag"] for intent in intents)
    label_ids = {tag: i for i, tag in enumerate(labels)}
    encoded = defaultdict(list)
    empty = 0
    for intent in intents:
        for pattern in intent["patterns"]:
            features = encode(pattern)
            if any(features):
                encoded[features].append(label_ids[intent["tag"]])
            else:
                empty += 1

    classes = defaultdict(list)
    conflict_rows = repeats = 0
    for features, targets in sorted(encoded.items()):
        if len(set(targets)) > 1:
            conflict_rows += len(targets)
            continue
        repeats += len(targets) - 1
        classes[targets[0]].append(features)

    # Split within each intent after removing identical encoded inputs. Keep at
    # least one train and one test example in every intent, even the rare ones.
    rng = np.random.default_rng(seed)
    x_train, x_test, y_train, y_test = [], [], [], []
    for i, tag in enumerate(labels):
        examples = np.array(classes[i], dtype="int32")
        if len(examples) < 2:
            raise ValueError(f"Not enough distinct examples for a split: {tag}")
        rng.shuffle(examples, axis=0)
        cutoff = min(len(examples) - 1, max(1, round(len(examples) * 0.2)))
        x_test.extend(examples[:cutoff]); y_test.extend([i] * cutoff)
        x_train.extend(examples[cutoff:]); y_train.extend([i] * (len(examples) - cutoff))
    assert not ({tuple(x) for x in x_train} & {tuple(x) for x in x_test})

    keras_model = model_for(len(labels))
    keras_model.compile(optimizer="adamw", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    dataset = (tf.data.Dataset.from_tensor_slices((np.array(x_train), np.array(y_train)))
               .shuffle(len(x_train), seed=seed).batch(32).with_options(options))
    keras_model.fit(dataset, epochs=epochs, verbose=0)
    train_predictions = np.argmax(keras_model(np.array(x_train), training=False), axis=1)
    test_predictions = np.argmax(keras_model(np.array(x_test), training=False), axis=1)
    train_hits = int(np.sum(train_predictions == y_train))
    test_hits = int(np.sum(test_predictions == y_test))
    metrics = {
        "seed": seed, "epochs": epochs, "intent_count": len(labels),
        "source_rows": sum(len(intent["patterns"]) for intent in intents),
        "empty_rows_excluded": empty, "conflicting_rows_excluded": conflict_rows,
        "same_label_duplicate_rows_excluded": repeats,
        "train_rows": len(y_train), "train_correct": train_hits,
        "train_accuracy": train_hits / len(y_train),
        "test_rows": len(y_test), "test_correct": test_hits,
        "test_accuracy": test_hits / len(y_test),
    }
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    keras_model.save(MODEL)
    LABELS.write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")
    (ROOT / "docs" / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=250)
    args = parser.parse_args()
    train(args.seed, args.epochs)
