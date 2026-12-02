"""
predict.py - OPERATION 7: using the saved model on NEW patients.

Two ways to give input:
  1. type the 6 measurements on the keyboard (one patient)
  2. put many patients in input/patient_input.csv (batch)
"""
import joblib
import pandas as pd

from src import config

DISCLAIMER = "Note: this is a decision-support tool for learning, not a medical diagnosis."


def load_model():
    if not config.MODEL_FILE.exists():
        raise FileNotFoundError(
            "No trained model found. Run training first:  python main.py train")
    return joblib.load(config.MODEL_FILE)["model"]


def predict_one(model, values):
    """values: dict {feature_name: number}. Returns (label, malignant probability)."""
    row = pd.DataFrame([values], columns=config.FEATURES)
    probability = float(model.predict_proba(row)[0, 1])
    label = config.CLASS_NAMES[int(probability >= 0.5)]
    return label, probability


def ask_values_from_user():
    """Ask for the 6 measurements one by one, with simple checking."""
    print("\nEnter the 6 tumour measurements (from the lab report):\n")
    values = {}
    for name in config.FEATURES:
        description, low, high = config.FEATURE_INFO[name]
        while True:
            text = input(f"  {description}\n  usual range {low} to {high} > ").strip()
            try:
                number = float(text)
            except ValueError:
                print("  Please type a number, for example 14.5\n")
                continue
            if number < 0:
                print("  The value cannot be negative.\n")
                continue
            if not low <= number <= high:
                print("  Warning: outside the usual range, the result may be less reliable.")
            values[name] = number
            print()
            break
    return values


def show_result(label, probability):
    print("-" * 60)
    print(f"  PREDICTION           : {label.upper()}")
    print(f"  Chance of malignant  : {probability * 100:.1f} %")
    print(f"  Chance of benign     : {(1 - probability) * 100:.1f} %")
    print("-" * 60)
    print(f"  {DISCLAIMER}")


def run_typed_input():
    model = load_model()
    values = ask_values_from_user()
    label, probability = predict_one(model, values)
    show_result(label, probability)


def run_csv_input(path=None):
    """Predict for every row of the CSV file and save outputs/predictions.csv."""
    path = path or config.INPUT_FILE
    model = load_model()
    df = pd.read_csv(path)

    missing = [c for c in config.FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"The CSV file is missing these columns: {missing}")

    prob = model.predict_proba(df[config.FEATURES])[:, 1]
    result = df.copy()
    result["predicted_diagnosis"] = [config.CLASS_NAMES[int(p >= 0.5)] for p in prob]
    result["malignant_probability_%"] = (prob * 100).round(1)
    if "actual_diagnosis" in result.columns:
        result["correct"] = result["actual_diagnosis"] == result["predicted_diagnosis"]

    config.OUTPUT_DIR.mkdir(exist_ok=True)
    result.to_csv(config.PREDICTIONS_FILE, index=False)

    show_cols = [c for c in ["patient_id", "actual_diagnosis", "predicted_diagnosis",
                             "malignant_probability_%", "correct"]
                 if c in result.columns]
    print(f"\nRead {len(df)} patients from {path.name}\n")
    print(result[show_cols].to_string(index=False))
    if "correct" in result.columns:
        print(f"\nCorrect predictions: {int(result['correct'].sum())} of {len(result)}")
    print(f"\nFull results saved to: {config.PREDICTIONS_FILE.relative_to(config.BASE_DIR)}")
    print(f"\n{DISCLAIMER}")
    return result
