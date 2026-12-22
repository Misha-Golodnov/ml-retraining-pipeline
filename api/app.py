import os

import mlflow
import mlflow.pyfunc

from flask import Flask
from mlflow.tracking import MlflowClient


import random
import pandas as pd

from flask import request, jsonify

import csv
import json

from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
from threading import Lock

BASE_DIR = Path(__file__).resolve().parent.parent

LOGS_DIR = BASE_DIR / "logs"

LOG_FILE = LOGS_DIR / "ab_predictions.csv"

LOGS_DIR.mkdir(exist_ok=True)

log_lock = Lock()

TRAFFIC_B = 0.5

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

MODEL_NAME = "adult-income-classifier"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

client = MlflowClient()

app = Flask(__name__)



def load_registered_model(stage: str):

    versions = client.get_latest_versions(
        MODEL_NAME,
        stages=[stage]
    )

    if not versions:

        if stage == "Production":
            raise ValueError(
                "Production model not found"
            )

        print(f"No model found in {stage}")

        return None, None

    version = versions[0].version

    model = mlflow.pyfunc.load_model(
        f"models:/{MODEL_NAME}/{version}"
    )

    print(
        f"Loaded {stage} model: version {version}"
    )

    return model, version


model_a, version_a = load_registered_model(
    "Production"
)

model_b, version_b = load_registered_model(
    "Staging"
)




def select_model():

    if model_b is not None:

        if random.random() < TRAFFIC_B:
            return model_b, version_b, "B"

    return model_a, version_a, "A"




@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    request_id = str(uuid4())

    input_data = pd.DataFrame([data])

    model, version, group = select_model()

    prediction = int(
        model.predict(input_data)[0]
    )

    log_prediction(
        request_id,
        group,
        version,
        data,
        prediction
    )

    return jsonify({
        "request_id": request_id,
        "group": group,
        "model_version": version,
        "prediction": prediction
    })

def log_prediction(
    request_id,
    group,
    version,
    data,
    prediction
):

    with log_lock:

        file_exists = LOG_FILE.exists()

        with open(
            LOG_FILE,
            "a",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            if not file_exists:
                writer.writerow([
                    "timestamp",
                    "request_id",
                    "group",
                    "model_version",
                    "input_data",
                    "prediction"
                ])

            writer.writerow([
                datetime.now(timezone.utc).isoformat(),
                request_id,
                group,
                version,
                json.dumps(data),
                prediction
            ])



@app.route("/traffic", methods=["GET", "POST"])
def traffic():

    global TRAFFIC_B

    if request.method == "POST":

        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "error": "Invalid JSON"
            }), 400

        traffic_b = data.get("traffic_b")

        if (
            not isinstance(traffic_b, (int, float))
            or isinstance(traffic_b, bool)
            or not 0 <= traffic_b <= 1
        ):
            return jsonify({
                "error": "traffic_b must be between 0 and 1"
            }), 400

        TRAFFIC_B = traffic_b

    effective_traffic_b = (
        TRAFFIC_B if model_b is not None else 0.0
    )

    return jsonify({
        "traffic_a": round(
            1 - effective_traffic_b, 4
        ),
        "traffic_b": effective_traffic_b,
        "configured_traffic_b": TRAFFIC_B,
        "ab_testing_enabled": model_b is not None
    })


@app.route("/reload", methods=["POST"])
def reload_models():

    global model_a, version_a
    global model_b, version_b

    new_model_a, new_version_a = (
        load_registered_model("Production")
    )

    new_model_b, new_version_b = (
        load_registered_model("Staging")
    )

    model_a, version_a = new_model_a, new_version_a
    model_b, version_b = new_model_b, new_version_b

    return jsonify({
        "production_version": version_a,
        "staging_version": version_b,
        "ab_testing_enabled": model_b is not None
    })


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5001,
        debug=False
    )



