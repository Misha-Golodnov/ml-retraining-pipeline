from pathlib import Path

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"

API_URL = "http://127.0.0.1:5001"



def simulate_ab_test():

    data = pd.read_csv(
        DATA_DIR / "ab_test.csv"
    )

    X = data.drop(columns=["class"])
    y = data["class"]

    results = []

    for i in range(len(data)):

        features = X.iloc[i].to_dict()

        response = requests.post(
            f"{API_URL}/predict",
            json=features,
            timeout=30
        )

        response.raise_for_status()

        result = response.json()

        results.append({
            "request_id": result["request_id"],
            "group": result["group"],
            "model_version": result["model_version"],
            "prediction": result["prediction"],
            "actual": int(y.iloc[i])
        })

        if (i + 1) % 100 == 0:
            print(f"Processed: {i + 1}/{len(data)}")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORTS_DIR / "ab_test_results.csv",
        index=False
    )

    print("A/B test completed")

    print(results_df["group"].value_counts())

    return results_df



if __name__ == "__main__":
    simulate_ab_test()