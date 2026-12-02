"""
preprocess.py - OPERATION 2: checking, cleaning and splitting the data.
"""
from sklearn.model_selection import train_test_split

from src import config


def check_data(df):
    """Return a small summary of the data quality."""
    counts = df[config.TARGET].value_counts().to_dict()
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "benign_count": int(counts.get(0, 0)),
        "malignant_count": int(counts.get(1, 0)),
    }


def clean_data(df):
    """Remove duplicate rows and rows with missing values."""
    return df.drop_duplicates().dropna().reset_index(drop=True)


def split_data(df):
    """Split into 80 % training data and 20 % testing data.

    stratify=y keeps the benign : malignant ratio the same in both parts.
    """
    X = df[config.FEATURES]
    y = df[config.TARGET]
    return train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )
