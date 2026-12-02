"""
data_loader.py - OPERATION 1: getting the data.

The dataset is the Wisconsin Diagnostic Breast Cancer (WDBC) data. It ships
inside scikit-learn, so no internet or download is needed. We keep 6 easy to
understand measurements and save them as a normal CSV file in /data.
"""
import pandas as pd
from sklearn.datasets import load_breast_cancer

from src import config


def create_dataset_csv():
    """Build data/breast_cancer.csv from the dataset bundled with scikit-learn."""
    raw = load_breast_cancer(as_frame=True)
    df = raw.frame.copy()
    df.columns = [c.replace(" ", "_") for c in df.columns]
    # scikit-learn stores 0 = malignant, 1 = benign. We flip it so that
    # 1 = Malignant (the "positive" case we want to catch).
    df[config.TARGET] = 1 - df["target"]
    df = df[config.FEATURES + [config.TARGET]]

    config.DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(config.DATA_FILE, index=False)
    return df


def load_data():
    """Read the CSV file (creating it first if it does not exist yet)."""
    if not config.DATA_FILE.exists():
        print("  CSV file not found - creating it from the bundled dataset ...")
        create_dataset_csv()
    return pd.read_csv(config.DATA_FILE)


def create_sample_input(X_test, y_test, per_class=4):
    """Write input/patient_input.csv using unseen (test) rows, for the demo."""
    benign = X_test[y_test == 0].head(per_class)
    malignant = X_test[y_test == 1].head(per_class)
    sample = pd.concat([benign, malignant]).sample(frac=1, random_state=config.RANDOM_STATE)
    sample.insert(0, "patient_id", [f"P{i:03d}" for i in range(1, len(sample) + 1)])
    sample["actual_diagnosis"] = y_test.loc[sample.index].map(config.CLASS_NAMES)
    config.INPUT_DIR.mkdir(exist_ok=True)
    sample.round(5).to_csv(config.INPUT_FILE, index=False)
    return sample
