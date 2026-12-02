"""
visualize.py - OPERATION 6: drawing the graphs saved in /outputs.
Each function draws ONE graph and saves it as a PNG picture.
"""
import matplotlib
matplotlib.use("Agg")                    # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score

from src import config

BENIGN_COLOR = "#2F7FB8"
MALIGNANT_COLOR = "#D9534F"
DPI = 200


def _save(fig, filename):
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    path = config.OUTPUT_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_class_distribution(df):
    counts = df[config.TARGET].value_counts().sort_index()
    labels = [config.CLASS_NAMES[i] for i in counts.index]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    bars = ax.bar(labels, counts.values, color=[BENIGN_COLOR, MALIGNANT_COLOR], width=0.55)
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 5, str(value),
                ha="center", fontsize=12, fontweight="bold")
    ax.set_ylabel("Number of patients")
    ax.set_title("Class distribution of the dataset")
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, "01_class_distribution.png")


def plot_feature_distribution(df):
    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    for ax, feature in zip(axes.ravel(), config.FEATURES):
        data = [df[df[config.TARGET] == 0][feature], df[df[config.TARGET] == 1][feature]]
        box = ax.boxplot(data, patch_artist=True, widths=0.55,
                         tick_labels=["Benign", "Malignant"],
                         medianprops={"color": "black"})
        for patch, color in zip(box["boxes"], [BENIGN_COLOR, MALIGNANT_COLOR]):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        ax.set_title(feature.replace("_", " ").title(), fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Feature values for benign and malignant tumours", fontsize=13)
    return _save(fig, "02_feature_distribution.png")


def plot_correlation(df):
    corr = df[config.FEATURES].corr().values
    names = [f.replace("mean_", "") for f in config.FEATURES]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=40, ha="right")
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(corr[i, j]) > 0.6 else "black")
    fig.colorbar(image, ax=ax, fraction=0.046)
    ax.set_title("Correlation between the features")
    return _save(fig, "03_correlation_heatmap.png")


def plot_model_comparison(comparison):
    metrics = ["accuracy", "precision", "recall", "f1"]
    x = np.arange(len(comparison))
    width = 0.2
    colors = ["#4C78A8", "#72B7B2", "#D9534F", "#F2B134"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, metric in enumerate(metrics):
        ax.bar(x + (i - 1.5) * width, comparison[metric], width, label=metric.title(),
               color=colors[i])
    ax.set_xticks(x, comparison.index)
    ax.set_ylim(0.8, 1.02)
    ax.set_ylabel("Score (on test data)")
    ax.set_title("Comparison of the three models")
    ax.legend(ncol=4, loc="upper center", frameon=False, bbox_to_anchor=(0.5, -0.1))
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, "04_model_comparison.png")


def plot_confusion_matrix(cm, model_name):
    labels = [config.CLASS_NAMES[0], config.CLASS_NAMES[1]]
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted by the model")
    ax.set_ylabel("Actual diagnosis")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=20,
                    fontweight="bold", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title(f"Confusion matrix - {model_name}")
    return _save(fig, "05_confusion_matrix.png")


def plot_roc_curves(models, X_test, y_test):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, model in models.items():
        prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, prob)
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {roc_auc_score(y_test, prob):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Random guess")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curves")
    ax.legend(loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, "06_roc_curves.png")


def plot_feature_importance(rf_model):
    importance = rf_model.feature_importances_
    order = np.argsort(importance)
    names = [config.FEATURES[i].replace("_", " ").title() for i in order]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(names, importance[order], color="#4C78A8")
    for y, value in enumerate(importance[order]):
        ax.text(value + 0.005, y, f"{value:.2f}", va="center", fontsize=10)
    ax.set_xlabel("Importance (share of the decision)")
    ax.set_title("Which measurements matter most? (Random Forest)")
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, "07_feature_importance.png")
