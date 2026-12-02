"""
train.py - OPERATION 4: training and saving the model.
"""
import joblib

from src import config


def train_all(models, X_train, y_train):
    """Fit every model on the training data."""
    for name, model in models.items():
        model.fit(X_train, y_train)
        print(f"  trained: {name}")
    return models


def select_best(comparison):
    """Pick the best model.

    In cancer screening a missed malignant tumour is the worst mistake, so we
    rank by Recall first and use F1-score to break ties.
    """
    ranked = comparison.sort_values(["recall", "f1"], ascending=False)
    return ranked.index[0]


def save_model(model, name):
    config.MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"name": name, "model": model, "features": config.FEATURES},
                config.MODEL_FILE)
