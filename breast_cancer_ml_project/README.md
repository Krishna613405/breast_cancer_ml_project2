# Breast Tumour Diagnosis Support System
**Student:** Krishna Arjariya  |  **Roll No.:** 24I5030

A simple machine-learning project that predicts whether a breast tumour is
**Benign** or **Malignant** from six cell-nucleus measurements.
Data: Wisconsin Diagnostic Breast Cancer dataset (569 real patients, included in scikit-learn).
Models compared: Logistic Regression, Decision Tree, Random Forest.

> Educational project only - not a medical diagnosis tool.

## 1. Setup (once)
Open this folder in VS Code, open a terminal (Ctrl + `) and run:

    pip install -r requirements.txt

## 2. Run
    python main.py              # opens a simple menu (easiest for the viva)

| Menu option | Command | What it does |
|---|---|---|
| 1 | `python main.py train` | Loads data, trains 3 models, prints results, saves graphs + best model |
| 2 | `python main.py predict` | You type the 6 measurements of ONE patient |
| 3 | `python main.py predict-csv` | Predicts ALL patients listed in `input/patient_input.csv` |
| 4 | `python main.py summary` | Shows the saved results table |

## 3. How to give input
**A) Type the values** - menu option 2, then type six numbers.
Try these two:

| Feature | Benign example | Malignant example |
|---|---|---|
| mean_radius | 11.41 | 16.25 |
| mean_texture | 10.82 | 19.51 |
| mean_perimeter | 73.34 | 109.8 |
| mean_area | 403.3 | 815.8 |
| mean_smoothness | 0.09373 | 0.1026 |
| mean_concavity | 0.03512 | 0.2236 |

**B) CSV file** - edit `input/patient_input.csv` (one patient per row) and use menu option 3.
Required columns: `mean_radius, mean_texture, mean_perimeter, mean_area, mean_smoothness, mean_concavity`.
Optional columns: `patient_id`, `actual_diagnosis` (Benign / Malignant, used only to check the answer).
Results are saved in `outputs/predictions.csv`.

## 4. Folder guide
    main.py                  entry point (menu)
    src/config.py            settings, paths, student details
    src/data_loader.py       operation 1 - load data
    src/preprocess.py        operation 2 - check, clean, split
    src/models.py            operation 3 - the 3 models
    src/train.py             operation 4 - train, choose best, save
    src/evaluate.py          operation 5 - accuracy, recall, F1, ROC-AUC
    src/visualize.py         operation 6 - graphs
    src/predict.py           operation 7 - predict new patients
    src/pipeline.py          runs the steps in order
    data/                    breast_cancer.csv
    input/                   patient_input.csv
    models/                  best_model.joblib
    outputs/                 graphs (PNG), results.json, predictions.csv, console logs
    report/                  PDF project report + generate_report.py

## 5. Rebuild the PDF report (optional)
Change name / college / teacher in `src/config.py`, then:

    python main.py train
    python report/generate_report.py
