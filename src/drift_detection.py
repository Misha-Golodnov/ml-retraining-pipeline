from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"

FEATURE = "hours-per-week"
THRESHOLD = 0.2

def calculate_psi(
        reference: pd.Series,
        current: pd.Series
) -> float:

    ref = reference.dropna()
    current = current.dropna()

    if reference.empty or current.empty:
        raise ValueError("Empty dataset")

    bins = [
        -np.inf,
        20,
        30,
        40,
        50,
        60,
        np.inf

    ]

    reference_counts = np.histogram(reference, bins=bins)[0]

    current_counts = np.histogram(current, bins=bins)[0]

    reference_counts = reference_counts + 0.5
    current_counts = current_counts + 0.5

    reference_ratio = (
        reference_counts / current_counts.sum()
    )

    current_ratio = (
        current_counts / current_counts.sum()
    )

    psi = np.sum(
        (current_ratio - reference_ratio)
        * np.log(current_ratio / reference_ratio)
    )

    return float(psi)



def detect_drift(
        reference: pd.DataFrame,
        current: pd.DataFrame,
        feature: str = FEATURE,
        threshold: float = THRESHOLD
) -> dict:

    psi = calculate_psi(
        reference[feature],
        current[feature]
    )

    return {
        "feature": feature,
        "psi": psi,
        "threshold": threshold,
        "drift_detected": psi > threshold
    }



def main():

    reference = pd.read_csv(
        DATA_DIR / "reference.csv"
    )

    current = pd.read_csv(
        DATA_DIR / "current.csv"
    )

    hours_drift = pd.read_csv(
        DATA_DIR / "hours_drift.csv"
    )

    normal_result = detect_drift(reference, current)

    drift_result = detect_drift(reference, hours_drift)

    print("Normal data:")
    print(normal_result)

    print("\nDrifted data:")
    print(drift_result)

if __name__ == "__main__":
    main()

