from pathlib import Path

import mlflow

import mlflow.sklearn

from mlflow.tracking import MlflowClient
from pycaret.classification import load_model

import pandas as pd

import os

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
REPORTS_DIR = BASE_DIR / "reports"

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000")

MODEL_NAME = "adult-income-classifier"
EXPERIMENT_NAME = "adult-income-registry"

DATA_DIR = BASE_DIR / "data"

MIN_F1 = 0.64
MIN_ACCURACY = 0.80


def register_production_model():

    import mlflow.catboost
    from catboost import CatBoostClassifier

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    client = MlflowClient()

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



def get_candidate_metrics() -> dict:

    results = pd.read_csv(REPORTS_DIR / "automl_results.csv")

    best_result = results.iloc[0]

    return {
        "accuracy": float(best_result["Accuracy"]),
        "precision": float(best_result["Prec."]),
        "recall": float(best_result["Recall"]),
        "f1": float(best_result["F1"]),

    }






def register_staging_model():

    print("Environment URI:", os.getenv("MLFLOW_TRACKING_URI"))
    print("Configured URI:", MLFLOW_TRACKING_URI)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    print("Active MLflow URI:", mlflow.get_tracking_uri())

    mlflow.set_experiment(EXPERIMENT_NAME)

    client = MlflowClient()

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    client = MlflowClient()

    model = load_model(str(MODELS_DIR / "best_model"))

    data = pd.read_csv(DATA_DIR / "retrain.csv")

    metrics = get_candidate_metrics()

    with mlflow.start_run(run_name="candidate_model"):

        mlflow.set_tag("model_role", "candidate")

        mlflow.set_tag(
            "evaluation_dataset",
            "3-fold cross-validation"
        )

        mlflow.log_metrics(metrics)

        if (
            metrics["f1"] < MIN_F1
            or metrics["accuracy"] < MIN_ACCURACY
        ):
            print("Model rejected:", metrics)
            return None

        input_example = data.drop(
            columns=["class"]
        ).head(5)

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

        model_version = mlflow.register_model(
            model_uri=model_info.model_uri,
            name=MODEL_NAME
        )

    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=model_version.version,
        stage="Staging",
        archive_existing_versions=True
    )

    print("Staging model version:", model_version.version)

    return model_version.version



def promote_model(version):

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    client = MlflowClient()

    model_version = client.get_model_version(
        name=MODEL_NAME,
        version=str(version)
    )

    if model_version.current_stage == "Production":
        print(
            f"Model version {version} "
            f"is already in Production"
        )

        return

    if model_version.current_stage != "Staging":
        raise ValueError(
            "Model must be in Staging"
        )

    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=str(version),
        stage="Production",
        archive_existing_versions=True
    )

    print(
        f"Model version {version} "
        f"promoted to Production"
    )


def main():
    register_staging_model()


if __name__ == "__main__":
    main()