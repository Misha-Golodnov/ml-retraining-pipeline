from datetime import datetime
from pathlib import Path

import pandas as pd

from airflow import DAG
from airflow.operators.python import (
    PythonOperator,
    BranchPythonOperator
)
from airflow.operators.empty import EmptyOperator

from src.drift_detection import detect_drift

DATA_DIR = Path("/opt/airflow/project/data")

CURRENT_FILE = "hours_drift.csv"




def check_data_drift():

    reference = pd.read_csv(DATA_DIR / "reference.csv")

    current = pd.read_csv(DATA_DIR / CURRENT_FILE)

    result = detect_drift(reference, current)

    result["current_file"] = CURRENT_FILE

    print("Drift detection result:", result)



    return result



def choose_branch(ti):

    result = ti.xcom_pull(
        task_ids="detect_data_drift"
    )

    if result["drift_detected"]:
        return "prepare_data"

    return "no_retraining"




def prepare_retraining_data(ti):

    from src.prepare_data import prepare_data

    result = ti.xcom_pull(
        task_ids="detect_data_drift"
    )

    prepare_data(result["current_file"])


def retrain():

    from src.automl import train_model

    data = pd.read_csv(DATA_DIR / "retrain.csv")

    train_model(data)




def register_candidate():

    from src.model_registry import register_staging_model

    return register_staging_model()



with DAG(
    dag_id="ml_retraining_pipeline",
    description="Automatic Ml model retraining",
    start_date=datetime(2026, 12, 1),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    tags=["ml","retraining"]
) as dag:

    drift_task = PythonOperator(
        task_id="detect_data_drift",
        python_callable=check_data_drift
    )

    branch_task = BranchPythonOperator(
        task_id="check_drift",
        python_callable=choose_branch
    )

    no_retraining_task = EmptyOperator(
        task_id="no_retraining",
    )

    retraining_task = PythonOperator(
        task_id="retrain_model",
        python_callable=retrain
    )

    prepare_data_task = PythonOperator(
        task_id="prepare_data",
        python_callable=prepare_retraining_data
    )

    register_model_task = PythonOperator(
        task_id="register_model",
        python_callable=register_candidate
    )

    drift_task >> branch_task

    branch_task >> [
        no_retraining_task,
        prepare_data_task
    ]

    prepare_data_task >> retraining_task >> register_model_task
