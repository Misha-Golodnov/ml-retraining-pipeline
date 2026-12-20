from pathlib import Path

import mlflow
import mlflow.catboost
import mlflow.sklearn

from mlflow.tracking import MlflowClient
from catboost import CatBoostClassifier
from pycaret.classification import load_model

import pandas as pd

from sklearn.metrics import (
accuracy_score,
precision_score,
recall_score,
f1_score
)

from pycaret.classification import predict_model
from mlflow.models import infer_signature




BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

MLFOW_TRACKING_URI = "http://127.0.0.1:5000"

MODEL_NAME = "adult-income-classifier"
EXPERIMENT_NAME = "adult-income-registry"

DATA_DIR = BASE_DIR / "data"

MIN_F1 = 0.64
MIN_ACCURACY = 0.80

mlflow.set_tracking_uri(MLFOW_TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

client = MlflowClient()



def register_production_model():

    model = CatBoostClassifier()

    model.load_model(
        str(MODELS_DIR/ "catboost.cbm")
    )

    with mlflow.start_run(run_name="baseline-catboost"):

        mlflow.set_tag("model_role", "baseline")

        model_info = mlflow.catboost.log_model(
            cb_model=model,
            artifact_path="model"
        )

        registered_model = mlflow.register_model(
            model_uri = model_info.model_uri,
            name = MODEL_NAME,
        )

    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=registered_model.version,
        stage="Production",
        archive_existing_versions=True
    )

    print(
        f"Production model registered: "
        f"version {registered_model.version}"
    )

    return registered_model.version



def evaluate_candidate(model, data: pd.DataFrame) -> dict:

    y_true = data["class"]

    X = data.drop(columns=["class"])

    predictions = predict_model(
        model,
        data=X,
        verbose=False
    )

    y_pred = predictions["prediction_label"]

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }

    return metrics




def register_staging_model():

    model = load_model(
        str(MODELS_DIR / "best_model")
    )

    data = pd.read_csv(DATA_DIR / "retrain.csv")

    metrics = evaluate_candidate(model, data)

    print("Candidate metrics:", metrics)

    with mlflow.start_run(run_name="candidate_lightgbm"):

        mlflow.set_tag("model_role", "candidate")
        mlflow.set_tag("evaluation_dataset","retrain")

        mlflow.log_metrics(metrics)

        if (
            metrics["f1"] < MIN_F1
            or metrics["accuracy"] < MIN_ACCURACY
        ):
            print("Candidate rejected")
            return None

    X = data.drop(columns=["class"])
    input_example = X.head(5)

    signature = infer_signature(
        input_example,
        model.predict(input_example)
    )

    model_info = mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model",
        signature=signature,
        input_example=input_example
    )

    registered_model = mlflow.register_model(
        model_uri=model_info.model_uri,
        name=MODEL_NAME,
    )

    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=registered_model.version,
        stage="Staging",
        archive_existing_versions=True
    )

    print(
        f"Staging model registered: "
        f"version {registered_model.version}"
    )

    return registered_model.version



def main():
    register_staging_model()


if __name__ == "__main__":
    main()