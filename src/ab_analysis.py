from pathlib import Path

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from scipy.stats import fisher_exact

import numpy as np


BASE_DIR = Path(__file__).resolve().parent.parent

REPORTS_DIR = BASE_DIR / "reports"

ALPHA = 0.05
MIN_F1 = 0.64
MIN_ACCURACY = 0.80



def calculate_metrics(data: pd.DataFrame) -> dict:

    y_true = data["actual"]
    y_pred = data["prediction"]

    return {
        "requests": len(data),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        )
    }



def calculate_significance(group_a, group_b):

    correct_a = int(
        (group_a["prediction"] == group_a["actual"]).sum()
    )

    correct_b = int(
        (group_b["prediction"] == group_b["actual"]).sum()
    )

    incorrect_a = len(group_a) - correct_a
    incorrect_b = len(group_b) - correct_b

    table = [
        [correct_a, incorrect_a],
        [correct_b, incorrect_b]
    ]

    _, p_value = fisher_exact(
        table,
        alternative="two-sided"
    )

    return float(p_value)



def calculate_f1_significance(
    group_a,
    group_b,
    n_permutations=10000
):

    observed_diff = (
        f1_score(
            group_b["actual"],
            group_b["prediction"],
            zero_division=0
        )
        -
        f1_score(
            group_a["actual"],
            group_a["prediction"],
            zero_division=0
        )
    )

    combined = pd.concat(
        [group_a, group_b],
        ignore_index=True
    )

    y_true = combined["actual"].to_numpy()
    y_pred = combined["prediction"].to_numpy()

    n_a = len(group_a)

    rng = np.random.default_rng(42)

    count = 0

    for _ in range(n_permutations):

        indices = rng.permutation(len(combined))

        indices_a = indices[:n_a]
        indices_b = indices[n_a:]

        f1_a = f1_score(
            y_true[indices_a],
            y_pred[indices_a],
            zero_division=0
        )

        f1_b = f1_score(
            y_true[indices_b],
            y_pred[indices_b],
            zero_division=0
        )

        if abs(f1_b - f1_a) >= abs(observed_diff):
            count += 1

    p_value = (
        (count + 1) / (n_permutations + 1)
    )

    return p_value



def should_promote(
    metrics_a,
    metrics_b,
    p_value_f1
):

    return (
        metrics_b["f1"] > metrics_a["f1"]
        and metrics_b["accuracy"] >= metrics_a["accuracy"]
        and metrics_b["f1"] >= MIN_F1
        and metrics_b["accuracy"] >= MIN_ACCURACY
        and p_value_f1 < ALPHA
    )




def analyze_ab_test():

    data = pd.read_csv(
        REPORTS_DIR / "ab_test_results.csv"
    )

    group_a = data[data["group"] == "A"]
    group_b = data[data["group"] == "B"]

    if group_a.empty or group_b.empty:
        raise ValueError("Both groups must contain data")

    metrics_a = calculate_metrics(group_a)
    metrics_b = calculate_metrics(group_b)

    results = pd.DataFrame(
        [metrics_a, metrics_b],
        index=["A", "B"]
    )

    results.index.name = "group"

    p_value = calculate_significance(
        group_a,
        group_b
    )

    p_value_f1 = calculate_f1_significance(
        group_a,
        group_b
    )

    print("A/B test metrics:")
    print(results.round(4))

    print(f"\nAccuracy p-value: {p_value:.6f}")

    print(
        "Accuracy statistically significant:",
        p_value < ALPHA
    )

    print(f"\nF1 p-value: {p_value_f1:.6f}")

    print(
        "F1 statistically significant:",
        p_value_f1 < ALPHA
    )

    results.to_csv(
        REPORTS_DIR / "ab_metrics.csv"
    )

    promote = should_promote(
        metrics_a, metrics_b, p_value_f1
    )

    print("Promote candidate:", promote)

    if promote:
        versions = group_b["model_version"].unique()

        if len(versions) != 1:
            raise ValueError(
                "Multiple candidate versions in A/B test"
            )

        from src.model_registry import promote_model

        promote_model(str(versions[0]))

    else:
        print("Current Production model retained")

    return metrics_a, metrics_b, p_value, p_value_f1







if __name__ == "__main__":
    analyze_ab_test()