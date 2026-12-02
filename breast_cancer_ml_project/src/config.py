"""
config.py - central settings for the whole project.
Every other file imports its paths, feature names and constants from here,
so a change made in this one file is applied everywhere.
"""
from pathlib import Path

# ---------- Student / report details (edit if needed) ----------
PROJECT_TITLE = "Breast Tumour Diagnosis Support System"
PROJECT_SUBTITLE = "Classifying tumours as Benign or Malignant using Machine Learning"
STUDENT_NAME = "Krishna Arjariya"
ROLL_NO = "24I5030"
COLLEGE = "IET DAVV, Indore"
SUBJECT = "Machine Learning Lab"
SUBMITTED_TO = "Jayesh Yadav Sir"

# ---------- Folders and files ----------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
INPUT_DIR = BASE_DIR / "input"

DATA_FILE = DATA_DIR / "breast_cancer.csv"
MODEL_FILE = MODEL_DIR / "best_model.joblib"
INPUT_FILE = INPUT_DIR / "patient_input.csv"
PREDICTIONS_FILE = OUTPUT_DIR / "predictions.csv"
RESULTS_FILE = OUTPUT_DIR / "results.json"

# ---------- Data settings ----------
TARGET = "diagnosis"                      # 0 = Benign, 1 = Malignant
CLASS_NAMES = {0: "Benign", 1: "Malignant"}

# name: (what it means, usual minimum, usual maximum seen in the dataset)
FEATURE_INFO = {
    "mean_radius":     ("Mean radius (centre to edge of the cell nucleus)", 6.98, 28.11),
    "mean_texture":    ("Mean texture (variation of grey-scale values)", 9.71, 39.28),
    "mean_perimeter":  ("Mean perimeter (length of the nucleus boundary)", 43.79, 188.5),
    "mean_area":       ("Mean area (size of the nucleus)", 143.5, 2501.0),
    "mean_smoothness": ("Mean smoothness (local variation in radius)", 0.0526, 0.1634),
    "mean_concavity":  ("Mean concavity (depth of dents in the boundary)", 0.0, 0.4268),
}
FEATURES = list(FEATURE_INFO.keys())

# ---------- Model settings ----------
TEST_SIZE = 0.2          # 20 % of the data is kept aside for testing
RANDOM_STATE = 42        # makes every run give the same result
CV_FOLDS = 5
