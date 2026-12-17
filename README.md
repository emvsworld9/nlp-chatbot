# Zain · Campus FAQ chatbot

Zain is an English-language campus FAQ demo for a machine learning portfolio. A small neural network predicts one of **35 intents** from a short message and returns a canned reply. It does not generate answers, search the web, or represent Tanta University.

![Zain answers a library question in its Flask interface](docs/zain-demo.png)

## Run locally

Use Python 3.12. Tested on Python 3.12.16 on Linux, CPU only.

```sh
python -m venv .venv
source .venv/bin/activate     # On Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python deploy.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). Startup loads the included `.keras` model and JSON label list. It doesn't fit the model or download NLTK data. Flask's built-in server is for local demos only.

The JSON API uses the same model and also accepts form submissions with a `message` field:

```sh
curl http://127.0.0.1:5000/predict \
  -H 'Content-Type: application/json' \
  -d '{"message":"Is there a library?"}'
```

```json
{"intent":"library","reply":"Ask Student Affairs about library access and current opening hours."}
```

## Model and evaluation

| Split | Correct | Intent accuracy |
| --- | ---: | ---: |
| Training | 319 / 319 | 100.0% |
| Held out | 48 / 77 | 62.3% |

The split is seeded (`42`) with roughly 20% held out **within each intent**. Of 418 source patterns, one empty pattern, two examples with conflicting labels, and 19 repeated model inputs were excluded before splitting. No identical encoded input appears in both splits. The included model was trained only on the 319 training inputs, not refit on all the data. This is one split of a small curated dataset; similar paraphrases can still occur in both splits. The score measures intent labels, not whether the canned answers are factually current.

The notebook used Porter stemming, hashed tokens, 15-token inputs and an embedding with two dense layers and dropout. The script keeps that architecture, uses stable hashing with more buckets to reduce token collisions, and adds L2 regularization. The large training-to-test gap shows overfitting. Similar-looking messages can get different replies: for example, `Do you have sports facilities?` returns `sports`, but `What sports facilities are available?` returned `fees` in a smoke check. The classifier has no reliable out-of-scope detection. Use university sources for current admissions, schedules or other official information.

To reproduce training and run the smoke tests:

```sh
python train.py
python -m unittest discover -s tests -v
```

`train.py` regenerates the saved model, labels and [metrics](docs/metrics.json). Results can vary across hardware and TensorFlow builds.

## Repository layout

```text
chatbot.py                 Shared preprocessing and model inference
train.py                   Train, evaluate and export the classifier
deploy.py                  Flask site and POST /predict
API.py                     Legacy entry point for the same Flask app
SaveModels/data.json       Intent patterns and canned replies
SaveModels/models/         Saved model and JSON label mapping
templates/ and static/     Web interface
requirements.txt           Pinned direct dependencies
docs/                      Screenshot and measured metrics
tests/                     UI and API smoke tests
```
