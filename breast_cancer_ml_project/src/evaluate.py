"""
evaluate.py - OPERATION 5: measuring how good the models are.

All numbers are calculated on the TEST data, which the models never saw
during training.
"""
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             classification_report)
from sklearn.model_selection import cross_val_score

from src import config


def compute_metrics(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }


def compare_models(models, X_train, y_train, X_test, y_test):
    """Return a table with one row per model."""
    rows = {}
    for name, model in models.items():
        row = compute_metrics(model, X_test, y_test)
        row["cv_accuracy"] = cross_val_score(
            model, X_train, y_train, cv=config.CV_FOLDS).mean()
        rows[name] = row
    return pd.DataFrame(rows).T


def confusion_and_report(model, X_test, y_test):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    text = classification_report(
        y_test, y_pred, target_names=[config.CLASS_NAMES[0], config.CLASS_NAMES[1]])
    return cm, text
