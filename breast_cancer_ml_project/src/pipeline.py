"""
pipeline.py - runs the full training workflow by calling the other modules
in order. main.py only calls these functions, so main.py stays very small.
"""
import json

import pandas as pd

from src import config, data_loader, evaluate, preprocess, train, visualize
from src.models import get_models


def banner(text):
    print("\n" + "=" * 64)
    print(f"  {text}")
    print("=" * 64)


def run_training():
    # STEP 1 ------------------------------------------------------------
    banner("STEP 1 : LOAD THE DATA")
    df = data_loader.load_data()
    print(df.head().to_string(index=False))

    # STEP 2 ------------------------------------------------------------
    banner("STEP 2 : CHECK AND CLEAN THE DATA")
    summary = preprocess.check_data(df)
    for key, value in summary.items():
        print(f"  {key:<16}: {value}")
    df = preprocess.clean_data(df)
    print(f"  rows after cleaning: {len(df)}")

    # STEP 3 ------------------------------------------------------------
    banner("STEP 3 : SPLIT INTO TRAINING AND TEST DATA")
    X_train, X_test, y_train, y_test = preprocess.split_data(df)
    print(f"  training rows: {len(X_train)}   test rows: {len(X_test)}")

    # STEP 4 ------------------------------------------------------------
    banner("STEP 4 : TRAIN THE MODELS")
    models = train.train_all(get_models(), X_train, y_train)

    # STEP 5 ------------------------------------------------------------
    banner("STEP 5 : EVALUATE ON UNSEEN TEST DATA")
    comparison = evaluate.compare_models(models, X_train, y_train, X_test, y_test)
    print(comparison.round(3).to_string())
    best_name = train.select_best(comparison)
    best_model = models[best_name]
    cm, report_text = evaluate.confusion_and_report(best_model, X_test, y_test)
    print(f"\n  Best model (highest recall, then F1): {best_name}")
    print("\n  Confusion matrix  [rows = actual, columns = predicted]")
    print(pd.DataFrame(cm, index=["Benign", "Malignant"],
                       columns=["Benign", "Malignant"]).to_string())
    print("\n" + report_text)

    # STEP 6 ------------------------------------------------------------
    banner("STEP 6 : SAVE MODEL, GRAPHS AND RESULTS")
    train.save_model(best_model, best_name)
    print(f"  model saved   -> {config.MODEL_FILE.relative_to(config.BASE_DIR)}")

    paths = [
        visualize.plot_class_distribution(df),
        visualize.plot_feature_distribution(df),
        visualize.plot_correlation(df),
        visualize.plot_model_comparison(comparison),
        visualize.plot_confusion_matrix(cm, best_name),
        visualize.plot_roc_curves(models, X_test, y_test),
        visualize.plot_feature_importance(models["Random Forest"]),
    ]
    for path in paths:
        print(f"  graph saved   -> {path.relative_to(config.BASE_DIR)}")

    if not config.INPUT_FILE.exists():
        data_loader.create_sample_input(X_test, y_test)
        print(f"  sample input  -> {config.INPUT_FILE.relative_to(config.BASE_DIR)}")

    results = {
        "dataset": summary,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "comparison": comparison.round(4).to_dict(orient="index"),
        "best_model": best_name,
        "confusion_matrix": cm.tolist(),
        "feature_importance": dict(zip(config.FEATURES,
                                       models["Random Forest"].feature_importances_.round(4).tolist())),
    }
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    config.RESULTS_FILE.write_text(json.dumps(results, indent=2))
    print(f"  results saved -> {config.RESULTS_FILE.relative_to(config.BASE_DIR)}")
    print("\nTraining finished successfully.")


def show_summary():
    """Print the saved results without training again."""
    if not config.RESULTS_FILE.exists():
        print("No results yet. Run training first:  python main.py train")
        return
    results = json.loads(config.RESULTS_FILE.read_text())
    banner("SAVED RESULTS")
    print(pd.DataFrame(results["comparison"]).T.round(3).to_string())
    print(f"\n  Best model: {results['best_model']}")
