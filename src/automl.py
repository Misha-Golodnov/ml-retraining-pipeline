from pathlib import Path

import pandas as pd

import mlflow

import os

from pycaret.classification import (
    setup,
    compare_models,
    pull,
    finalize_model,
    save_model
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI","http://127.0.0.1:5000")

def train_model(data: pd.DataFrame):

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    setup(
        data=data,
        target = "class",
        session_id=42,
        train_size=0.8,
        fold=3,
        n_jobs=1,
        html=False,
        verbose=False,
        log_experiment = True,
        experiment_name = "adult-income-retraining",
        log_plots= False,
    )

    best_model = compare_models(
        include=[
            "lr",
            "dt",
            "rf",
            "gbc",
            "lightgbm"
        ],
        sort="F1",
        errors="raise"
    )

    results = pull()

    print(results)
    print("\nBest model:", type(best_model).__name__)

    results.to_csv(
        REPORTS_DIR / "automl_results.csv",
        index=False
    )

    final_model = finalize_model(best_model)

    save_model(final_model, str(MODELS_DIR / "best_model"))

    return final_model

def main():
    data = pd.read_csv(DATA_DIR / "retrain.csv")

    train_model(data)



if __name__ == "__main__":
    main()
