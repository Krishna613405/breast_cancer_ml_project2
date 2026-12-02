"""
models.py - OPERATION 3: defining the machine-learning models.

Three simple, well known classifiers are compared. Logistic Regression needs
scaled inputs, so it is wrapped in a Pipeline together with StandardScaler.
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src import config


def get_models():
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000)),
        ]),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=4, random_state=config.RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=config.RANDOM_STATE),
    }
