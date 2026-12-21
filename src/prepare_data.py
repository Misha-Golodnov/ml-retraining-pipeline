from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

def prepare_data(current_file: str):

    data = pd.read_csv(DATA_DIR / current_file)

    retrain, ab_test = train_test_split(data,
                                        test_size=0.2, random_state=42,
                                        stratify=data["class"])

    retrain.to_csv(DATA_DIR / "retrain.csv", index=False)

    ab_test.to_csv(DATA_DIR / "ab_test.csv", index=False)

    print("Retrain dataset:", retrain.shape)
    print("Ab test dataset:", ab_test.shape)

def main():
    data = pd.read_csv(DATA_DIR / "hours_drift.csv")

    retrain, ab_test = train_test_split(data, test_size=0.2, random_state=42, stratify=data["class"])

    retrain.to_csv(DATA_DIR / "retrain.csv", index=False)

    ab_test.to_csv(DATA_DIR / "ab_test.csv", index=False)

    print("Retrain dataset:", retrain.shape)
    print("Ab test dataset:", ab_test.shape)



if __name__ == "__main__":
    prepare_data("hours_drift.csv")
