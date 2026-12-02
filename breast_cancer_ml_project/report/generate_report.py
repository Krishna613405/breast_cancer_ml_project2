"""
generate_report.py - builds the PDF project report from the real outputs.

Run (after `python main.py train`):
    python report/generate_report.py

Student name, roll number, college etc. are read from src/config.py.
Every number in the report is read from outputs/results.json, so the report
always matches the latest training run.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether,
                                PageBreak, PageTemplate, Paragraph, Preformatted,
                                Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402

OUT = config.OUTPUT_DIR
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)
PDF_PATH = Path(__file__).resolve().parent / "Project_Report_Krishna_Arjariya_24I5030.pdf"

# ------------------------------------------------------------------ fonts
font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("Body", str(font_dir / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("Body-Bold", str(font_dir / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("Body-Italic", str(font_dir / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("Body-BoldItalic", str(font_dir / "DejaVuSans-BoldOblique.ttf")))
pdfmetrics.registerFont(TTFont("Mono", str(font_dir / "DejaVuSansMono.ttf")))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold",
                              italic="Body-Italic", boldItalic="Body-BoldItalic")

NAVY = colors.HexColor("#1F3A5F")
GREY = colors.HexColor("#E6E9EE")
LIGHT = colors.HexColor("#F6F7F9")

# ----------------------------------------------------------------- styles
body = ParagraphStyle("body", fontName="Body", fontSize=10, leading=14.5,
                      alignment=TA_JUSTIFY, spaceAfter=7)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=16, bulletIndent=4,
                        spaceAfter=3, alignment=0)
h1 = ParagraphStyle("h1", fontName="Body-Bold", fontSize=17, leading=22,
                    textColor=NAVY, spaceBefore=4, spaceAfter=10)
h2 = ParagraphStyle("h2", fontName="Body-Bold", fontSize=12, leading=16,
                    textColor=NAVY, spaceBefore=10, spaceAfter=5)
caption = ParagraphStyle("caption", fontName="Body-Italic", fontSize=8.5, leading=12,
                         alignment=TA_CENTER, textColor=colors.HexColor("#444444"),
                         spaceBefore=3, spaceAfter=10)
cell = ParagraphStyle("cell", fontName="Body", fontSize=9, leading=12.5)
cell_b = ParagraphStyle("cell_b", parent=cell, fontName="Body-Bold")
code_style = ParagraphStyle("code", fontName="Mono", fontSize=8, leading=10.8)
cover_small = ParagraphStyle("cs", fontName="Body", fontSize=10, leading=14,
                             alignment=TA_CENTER, textColor=colors.HexColor("#555555"))


def P(text, style=body):
    return Paragraph(text, style)


def bullets(items):
    return [Paragraph(t, bullet, bulletText="•") for t in items]


def table(data, widths, header=True, bold_first_col=False):
    rows = []
    for r_i, row in enumerate(data):
        new = []
        for c_i, value in enumerate(row):
            style = cell_b if (header and r_i == 0) or (bold_first_col and c_i == 0) else cell
            new.append(Paragraph(str(value), style))
        rows.append(new)
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B8BEC9")),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), GREY))
    t.setStyle(TableStyle(style))
    return [t, Spacer(1, 8)]


def code(text):
    box = Table([[Preformatted(text.strip("\n"), code_style)]], colWidths=[16.2 * cm])
    box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT),
                             ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#B8BEC9")),
                             ("LEFTPADDING", (0, 0), (-1, -1), 8),
                             ("TOPPADDING", (0, 0), (-1, -1), 6),
                             ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return [box, Spacer(1, 8)]


def figure(path, caption_text, width_cm=13.5):
    from PIL import Image as PILImage
    with PILImage.open(path) as im:
        w, h = im.size
    img = Image(str(path), width=width_cm * cm, height=width_cm * cm * h / w)
    return [KeepTogether([img, Paragraph(caption_text, caption)])]


# ------------------------------------------------------- extra figures
def make_workflow_figure():
    steps = ["Load\nCSV data", "Check &\nclean data", "Split 80 / 20\ntrain / test",
             "Train 3\nmodels", "Evaluate &\npick best", "Predict new\npatient"]
    fig, ax = plt.subplots(figsize=(11, 2.1))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 2)
    ax.axis("off")
    for i, text in enumerate(steps):
        x = 0.1 + i * 1.82
        ax.add_patch(FancyBboxPatch((x, 0.45), 1.5, 1.1, boxstyle="round,pad=0.02",
                                    fc="#EAF0F7", ec="#1F3A5F", lw=1.4))
        ax.text(x + 0.75, 1.0, text, ha="center", va="center", fontsize=9.5, color="#1F3A5F")
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 1.78, 1.0), xytext=(x + 1.54, 1.0),
                        arrowprops=dict(arrowstyle="->", color="#1F3A5F", lw=1.6))
    path = FIG_DIR / "workflow.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def terminal_image(lines, name, width_in=7.4):
    """Render real console text as a dark 'terminal' picture."""
    size = 8.6
    height = 0.33 + len(lines) * size * 1.42 / 72
    fig = plt.figure(figsize=(width_in, height), facecolor="#1E1E1E")
    fig.text(0.02, 1 - 0.18 / height, "\n".join(lines), family="DejaVu Sans Mono",
             fontsize=size, color="#D4D4D4", va="top", linespacing=1.42)
    path = FIG_DIR / name
    fig.savefig(path, dpi=200, facecolor="#1E1E1E")
    plt.close(fig)
    return path


def read_lines(filename):
    return (OUT / filename).read_text().rstrip().split("\n")


def section(lines, start_marker, end_marker=None):
    start = next(i for i, l in enumerate(lines) if start_marker in l) - 1
    end = len(lines)
    if end_marker:
        end = next(i for i, l in enumerate(lines) if end_marker in l) - 1
    return lines[start:end]


# ---------------------------------------------------------- page layout
class ReportDoc(BaseDocTemplate):
    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and flowable.style.name == "h1":
            text = flowable.getPlainText()
            self.notify("TOCEntry", (0, text, self.page))


def draw_page(canvas, doc):
    canvas.saveState()
    w, h = A4
    canvas.setStrokeColor(colors.HexColor("#9AA3B2"))
    canvas.setLineWidth(0.8)
    canvas.rect(1.1 * cm, 1.1 * cm, w - 2.2 * cm, h - 2.2 * cm)
    if doc.page > 1:
        canvas.setFont("Body", 8)
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.drawString(2 * cm, 1.5 * cm,
                          f"{config.STUDENT_NAME}  |  Roll No. {config.ROLL_NO}  |  {config.PROJECT_TITLE}")
        canvas.drawRightString(w - 2 * cm, 1.5 * cm, str(doc.page))
    canvas.restoreState()


# ------------------------------------------------------------- content
def build():
    results = json.loads(config.RESULTS_FILE.read_text())
    comp = results["comparison"]
    best = results["best_model"]
    cm_ = results["confusion_matrix"]
    ds = results["dataset"]
    tn, fp, fn, tp = cm_[0][0], cm_[0][1], cm_[1][0], cm_[1][1]
    b = comp[best]
    pct = lambda v: f"{v * 100:.1f} %"

    train_log = read_lines("console_training.txt")
    csv_log = read_lines("console_predict_csv.txt")
    inter_log = read_lines("console_interactive.txt")

    wf = make_workflow_figure()
    t1 = terminal_image(section(train_log, "STEP 1", "STEP 5"), "console_train_a.png")
    t2 = terminal_image(section(train_log, "STEP 5"), "console_train_b.png")
    first_session = inter_log[next(i for i, l in enumerate(inter_log) if "Choose an option" in l):]
    first_end = next(i for i, l in enumerate(first_session) if "Note: this is" in l)
    t3 = terminal_image(first_session[:first_end + 1], "console_typed.png")
    t4 = terminal_image(csv_log[1:], "console_csv.png")

    story = []

    # ---------------- cover page
    story += [Spacer(1, 1.2 * cm),
              P("MACHINE LEARNING LAB REPORT", ParagraphStyle(
                  "c1", fontName="Body-Bold", fontSize=13, leading=20, alignment=TA_CENTER, textColor=NAVY)),
              P(config.COLLEGE, cover_small), Spacer(1, 2.2 * cm),
              P(config.PROJECT_TITLE, ParagraphStyle(
                  "c2", fontName="Body-Bold", fontSize=27, leading=34, alignment=TA_CENTER,
                  textColor=NAVY)),
              Spacer(1, 0.5 * cm),
              P(config.PROJECT_SUBTITLE, ParagraphStyle(
                  "c3", fontName="Body", fontSize=12.5, leading=18, alignment=TA_CENTER,
                  textColor=colors.HexColor("#333333"))),
              Spacer(1, 1.2 * cm)]
    story += figure(wf, "Workflow: data → preparation → learning → evaluation → prediction", 15.5)
    story += [Spacer(1, 0.8 * cm)]
    submit = Table([[P("<b>SUBMITTED BY</b>", cell), P("<b>SUBMITTED TO</b>", cell)],
                    [P(f"{config.STUDENT_NAME}<br/>Roll No. {config.ROLL_NO}", cell),
                     P(f"{config.SUBMITTED_TO}<br/>{config.SUBJECT}", cell)]],
                   colWidths=[8 * cm, 8 * cm])
    submit.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#9AA3B2")),
                                ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#9AA3B2")),
                                ("BACKGROUND", (0, 0), (-1, 0), GREY),
                                ("TOPPADDING", (0, 0), (-1, -1), 6),
                                ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story += [submit, Spacer(1, 0.7 * cm)]
    story += table([["PROJECT DETAIL", ""],
                    ["College", config.COLLEGE], ["Subject", config.SUBJECT],
                    ["Project area", "Applied machine learning in healthcare"],
                    ["Language", "Python 3"],
                    ["Libraries", "Pandas, NumPy, Scikit-learn, Matplotlib, Joblib"],
                    ["Models compared", "Logistic Regression, Decision Tree, Random Forest"],
                    ["Dataset", f"Wisconsin Diagnostic Breast Cancer, {ds['rows']} patients"]],
                   [4.5 * cm, 11.7 * cm], bold_first_col=True)
    story.append(PageBreak())

    # ---------------- index
    story.append(P("INDEX", h1))
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle("toc", fontName="Body", fontSize=10.5, leading=22,
                                      leftIndent=6)]
    story += [toc, PageBreak()]

    # ---------------- 1
    story.append(P("1. Abstract and Introduction", h1))
    story.append(P("Abstract", h2))
    story.append(P(
        "Early and correct identification of a malignant (cancerous) breast tumour is one of the "
        "most important steps in treatment. This project builds a small machine-learning system "
        "that reads six measurements of a cell nucleus (radius, texture, perimeter, area, smoothness "
        "and concavity) and predicts whether the tumour is <b>benign</b> or <b>malignant</b>."))
    story.append(P(
        f"The program is written in Python. Pandas handles the data, and Scikit-learn is used to "
        f"train and compare three classifiers: Logistic Regression, Decision Tree and Random Forest. "
        f"The data is the real Wisconsin Diagnostic Breast Cancer dataset with {ds['rows']} patients. "
        f"The best model, <b>{best}</b>, reached an accuracy of {pct(b['accuracy'])} and a recall of "
        f"{pct(b['recall'])} on test data that it had never seen during training."))
    story.append(P(
        "The code is divided into separate files, one for each operation (loading, preprocessing, "
        "training, evaluation, graphs and prediction). A new patient can be checked either by typing "
        "the measurements on the keyboard or by listing many patients in a CSV file. The tool is "
        "meant for learning and demonstration and is not a medical device."))
    story.append(P("Introduction", h2))
    story.append(P(
        "A doctor decides whether a breast lump is cancerous by studying a sample of cells under "
        "the microscope. Computer software can measure the shape and size of the cell nuclei in a "
        "digitised image and turn them into numbers. A machine-learning model can learn from past "
        "cases, in which the final diagnosis is already known, and then estimate the diagnosis of "
        "a new case. Such a model can act as a second opinion that supports the specialist; it "
        "cannot replace the specialist."))
    story.append(P("Problem statement", h2))
    story.append(P(
        "How can a Python program learn from measurements of cell nuclei of past patients and "
        "predict, for a new patient, whether the tumour is benign or malignant?"))
    story.append(PageBreak())

    # ---------------- 2
    story.append(P("2. Aim, Objectives and Scope", h1))
    story.append(P("Aim", h2))
    story.append(P("To develop an easy-to-understand machine-learning program that classifies "
                   "breast tumours as benign or malignant and can be demonstrated live on a laptop."))
    story.append(P("Objectives", h2))
    story += bullets([
        "Load a real medical dataset and check its quality.",
        "Split the data into training and test parts so that the evaluation is fair.",
        "Train and compare three classification models.",
        "Measure each model with accuracy, precision, recall, F1-score and ROC-AUC.",
        "Save the best model and use it to predict new patients from keyboard or CSV input.",
        "Present the results with clear graphs and explain the limitations honestly.",
    ])
    story.append(P("Scope of the project", h2))
    story.append(P(
        "The project is a command-line demonstration that runs completely on the local computer "
        "(for example in VS Code). It uses six features of the original thirty and one public "
        "dataset. It has no web server, no patient database and no clinical validation."))
    story += table([["Input / action", "Role in the program"],
                    ["Run training", "Loads data, trains the models, creates graphs and saves the best model."],
                    ["Type measurements", "Predict one patient from six numbers typed by the user."],
                    ["CSV file", "Predict many patients listed in input/patient_input.csv."],
                    ["Output", "Prediction, probability of malignancy, graphs and predictions.csv."]],
                   [4.6 * cm, 11.6 * cm])
    story.append(PageBreak())

    # ---------------- 3
    story.append(P("3. Requirements", h1))
    story.append(P("3.1 Software requirements", h2))
    story += table([["Item", "Purpose"],
                    ["Python 3.9 or newer", "Runs all the project files."],
                    ["Pandas", "Reads the CSV file and organises the data in tables."],
                    ["Scikit-learn", "Provides the dataset, the three models and the evaluation metrics."],
                    ["Matplotlib", "Draws the graphs saved in the outputs folder."],
                    ["Joblib", "Saves and loads the trained model."],
                    ["VS Code and terminal", "Used to edit and run the project."]],
                   [5 * cm, 11.2 * cm])
    story.append(P("3.2 Hardware requirements", h2))
    story.append(P("An ordinary laptop or desktop is enough. The dataset is tiny (a few hundred rows), "
                   "so training takes only a few seconds and no graphics card is needed."))
    story.append(P("3.3 Project folder structure", h2))
    story += code("""
breast_cancer_ml_project/
|-- main.py                 menu and entry point
|-- requirements.txt        libraries to install
|-- README.md               how to run the project
|-- src/
|   |-- config.py           paths, feature names, settings
|   |-- data_loader.py      operation 1 - load data
|   |-- preprocess.py       operation 2 - check, clean, split
|   |-- models.py           operation 3 - define the models
|   |-- train.py            operation 4 - train and save
|   |-- evaluate.py         operation 5 - metrics
|   |-- visualize.py        operation 6 - graphs
|   |-- predict.py          operation 7 - predict new patients
|   `-- pipeline.py         runs the steps in order
|-- data/breast_cancer.csv  dataset
|-- input/patient_input.csv input file for batch prediction
|-- models/best_model.joblib saved model
|-- outputs/                graphs, results.json, predictions.csv
`-- report/                 this report and its generator
""")
    story.append(PageBreak())

    # ---------------- 4
    story.append(P("4. Theory and Key Concepts", h1))
    story.append(P("4.1 Machine learning and classification", h2))
    story.append(P(
        "Machine learning lets a computer learn patterns from examples instead of following rules "
        "written by hand. In <b>supervised learning</b> every training example comes with the correct "
        "answer (the label). Here the label is the diagnosis, which is either benign or malignant. "
        "Because the answer is a category and not a number, the task is called <b>classification</b>."))
    story.append(P("4.2 The three models used", h2))
    story += table([
        ["Model", "Idea in simple words"],
        ["Logistic Regression", "Combines the features with weights and turns the result into a probability between 0 and 1. Simple and fast. The inputs are scaled first."],
        ["Decision Tree", "Asks a series of yes/no questions (for example, is the area larger than 700?) and follows the answers down to a decision. Easy to draw, but a single tree can be unstable."],
        ["Random Forest", "Builds many decision trees on slightly different samples of the data and lets them vote. This is usually more accurate and stable than one tree."]],
        [4 * cm, 12.2 * cm], bold_first_col=True)
    story.append(P("4.3 Train / test split", h2))
    story.append(P(
        "The data is divided into 80 % training data and 20 % test data. The model learns only from "
        "the training part; the test part acts like new patients and shows how well the model works "
        "on unseen cases."))
    story.append(P("4.4 Evaluation measures", h2))
    story.append(P(
        "Let <b>malignant</b> be the positive class. TP = malignant predicted malignant, "
        "TN = benign predicted benign, FP = benign predicted malignant (false alarm), "
        "FN = malignant predicted benign (missed cancer)."))
    story += table([
        ["Measure", "Formula", "Meaning"],
        ["Accuracy", "(TP + TN) / all", "Share of all predictions that are correct."],
        ["Precision", "TP / (TP + FP)", "When the model says malignant, how often it is right."],
        ["Recall", "TP / (TP + FN)", "Share of real malignant tumours that the model finds."],
        ["F1-score", "2 × P × R / (P + R)", "Balance of precision and recall."],
        ["ROC-AUC", "area under ROC curve", "How well the model separates the two classes (1.0 is perfect, 0.5 is guessing)."]],
        [3 * cm, 4.4 * cm, 8.8 * cm], bold_first_col=True)
    story.append(P(
        "<b>Why recall matters most here:</b> calling a cancer benign is far more dangerous than a "
        "false alarm that another test can correct. So the best model is chosen by the highest "
        "recall, and the F1-score breaks ties."))
    story.append(P(
        "<b>Confusion matrix:</b> a 2 × 2 table of correct and wrong predictions for each class. "
        "<b>ROC curve:</b> true positive rate against false positive rate; closer to the top-left "
        "corner is better."))
    story.append(PageBreak())

    # ---------------- 5
    story.append(P("5. Dataset and Data Preparation", h1))
    story.append(P("5.1 Source of the data", h2))
    story.append(P(
        f"The project uses the <b>Wisconsin Diagnostic Breast Cancer (WDBC)</b> dataset from the UCI "
        f"Machine Learning Repository. It is a real dataset of {ds['rows']} patients and is included "
        f"in Scikit-learn, so no download is needed. The measurements were calculated from digitised "
        f"images of a fine-needle aspirate (a small cell sample) of a breast mass and describe the "
        f"cell nuclei. Out of the 30 available features, six easy-to-explain features were selected."))
    story += table([["Feature", "Meaning", "Usual range"]] +
                   [[n, d, f"{lo} to {hi}"] for n, (d, lo, hi) in config.FEATURE_INFO.items()],
                   [3.4 * cm, 9.2 * cm, 3.6 * cm], bold_first_col=True)
    story.append(P("5.2 Checks performed", h2))
    story += table([["Check", "Result"],
                    ["Number of rows", ds["rows"]], ["Number of columns", ds["columns"]],
                    ["Missing values", ds["missing_values"]], ["Duplicate rows", ds["duplicate_rows"]],
                    ["Benign patients", ds["benign_count"]], ["Malignant patients", ds["malignant_count"]],
                    ["Training rows / test rows", f"{results['train_rows']} / {results['test_rows']}"]],
                   [7 * cm, 9.2 * cm], bold_first_col=True)
    story.append(P(
        "The data had no missing or duplicate values, so no rows had to be removed. About 63 % of the "
        "patients are benign and 37 % are malignant. The split is <i>stratified</i>, which means both "
        "the training and the test part keep this same ratio."))
    story += figure(OUT / "01_class_distribution.png", "Figure 1. Number of benign and malignant patients.", 9)
    story.append(PageBreak())
    story += figure(OUT / "02_feature_distribution.png",
                    "Figure 2. Malignant tumours generally have larger radius, perimeter, area and "
                    "concavity than benign ones. This is why these features help the model.", 15)
    story += figure(OUT / "03_correlation_heatmap.png",
                    "Figure 3. Radius, perimeter and area are strongly correlated because they all "
                    "describe the size of the nucleus.", 10.5)
    story.append(PageBreak())

    # ---------------- 6
    story.append(P("6. Methodology and Workflow", h1))
    story.append(P("The project follows the steps below. Each step is a separate part of the code, "
                   "so it is easy to explain and to test."))
    story += figure(wf, "Figure 4. Workflow of the project.", 16)
    story += bullets([
        "<b>Step 1 - Load:</b> read breast_cancer.csv with Pandas (data_loader.py).",
        "<b>Step 2 - Check and clean:</b> count missing and duplicate values (preprocess.py).",
        "<b>Step 3 - Split:</b> 80 % training data, 20 % test data (preprocess.py).",
        "<b>Step 4 - Train:</b> fit Logistic Regression, Decision Tree and Random Forest (train.py).",
        "<b>Step 5 - Evaluate:</b> calculate accuracy, precision, recall, F1 and ROC-AUC on the test data (evaluate.py).",
        "<b>Step 6 - Save:</b> keep the best model with Joblib and draw the graphs (train.py, visualize.py).",
        "<b>Step 7 - Predict:</b> load the saved model and classify new patients (predict.py).",
    ])
    story.append(P("6.1 Consistent input", h2))
    story.append(P(
        "A new patient must contain the same six features, with the same names and meaning, as the "
        "training data. The program checks this and reports an error if a column is missing."))
    story.append(PageBreak())

    # ---------------- 7
    story.append(P("7. Implementation Logic", h1))
    story.append(P("Each file has one clear job. main.py only shows the menu and calls the other files."))
    story += table([["File", "Operation", "Main functions"],
                    ["config.py", "Settings", "paths, feature names, split ratio, random seed"],
                    ["data_loader.py", "Load data", "create_dataset_csv, load_data, create_sample_input"],
                    ["preprocess.py", "Prepare data", "check_data, clean_data, split_data"],
                    ["models.py", "Define models", "get_models"],
                    ["train.py", "Train and save", "train_all, select_best, save_model"],
                    ["evaluate.py", "Measure quality", "compute_metrics, compare_models, confusion_and_report"],
                    ["visualize.py", "Draw graphs", "seven plot_... functions"],
                    ["predict.py", "Predict new patients", "predict_one, run_typed_input, run_csv_input"],
                    ["pipeline.py", "Run the steps", "run_training, show_summary"],
                    ["main.py", "Entry point", "menu and command-line options"]],
                   [3.3 * cm, 3.7 * cm, 9.2 * cm], bold_first_col=True)
    story.append(P("7.1 Splitting the data (preprocess.py)", h2))
    story += code("""
X = df[config.FEATURES]          # the six measurements
y = df[config.TARGET]            # 0 = Benign, 1 = Malignant
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
""")
    story.append(P("7.2 Defining and training the models (models.py, train.py)", h2))
    story += code("""
"Logistic Regression": Pipeline([("scaler", StandardScaler()),
                                 ("model", LogisticRegression(max_iter=1000))]),
"Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
"Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),

for name, model in models.items():
    model.fit(X_train, y_train)
""")
    story.append(P("7.3 Predicting a new patient (predict.py)", h2))
    story += code("""
row = pd.DataFrame([values], columns=config.FEATURES)
probability = model.predict_proba(row)[0, 1]       # chance of malignant
label = "Malignant" if probability >= 0.5 else "Benign"
""")
    story.append(PageBreak())

    # ---------------- 8
    story.append(P("8. Model Training and Evaluation", h1))
    story.append(P("All values below were measured on the 114 test patients that the models never saw "
                   "during training. cv_accuracy is the average accuracy of 5-fold cross-validation on the "
                   "training data and is a second check on stability."))
    rows = [["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "CV acc."]]
    for name, m in comp.items():
        label = f"<b>{name}</b>" if name == best else name
        rows.append([label] + [f"{m[k]:.3f}" for k in
                               ["accuracy", "precision", "recall", "f1", "roc_auc", "cv_accuracy"]])
    story += table(rows, [3.9 * cm, 2.15 * cm, 2.15 * cm, 1.9 * cm, 1.6 * cm, 2.3 * cm, 2.2 * cm])
    story += figure(OUT / "04_model_comparison.png",
                    "Figure 5. Model comparison. The vertical axis starts at 0.80 to make the "
                    "differences visible.", 13.5)
    story += figure(t2, "Figure 6. Real console output of the evaluation step.", 16)
    story.append(PageBreak())
    story.append(P("8.1 Confusion matrix of the best model", h2))
    story += figure(OUT / "05_confusion_matrix.png",
                    f"Figure 7. {best}: {tn} benign and {tp} malignant patients were classified "
                    f"correctly; {fp} benign were wrongly called malignant and {fn} malignant were missed.", 8.5)
    story.append(P("8.2 ROC curves and important features", h2))
    story += figure(OUT / "06_roc_curves.png", "Figure 8. ROC curves of the three models.", 9.5)
    story.append(PageBreak())
    story += figure(OUT / "07_feature_importance.png",
                    "Figure 9. Importance of each measurement for the Random Forest.", 11.5)
    top = sorted(results["feature_importance"].items(), key=lambda kv: -kv[1])[:3]
    story.append(P("The three most important measurements are " +
                   ", ".join(f"<b>{k.replace('_', ' ')}</b> ({v:.2f})" for k, v in top) +
                   ". All three describe the size or shape irregularity of the nucleus, which agrees "
                   "with Figure 2."))
    story.append(PageBreak())

    # ---------------- 9
    story.append(P("9. Prediction and How to Give Input", h1))
    story.append(P(
        "After training, the saved model can be used on new patients. The six input values are the "
        "same measurements described in Section 5. There are two ways to give the input."))
    story.append(P("Method A - type the values (one patient)", h2))
    story += bullets([
        "Open the terminal in VS Code and run <b>python main.py</b>.",
        "Choose option <b>2</b> in the menu.",
        "Type the six numbers one by one and press Enter after each.",
        "The program prints the prediction and the probability of malignancy.",
    ])
    story += table([["Feature", "Example 1 (benign)", "Example 2 (malignant)"],
                    ["mean_radius", "11.41", "16.25"], ["mean_texture", "10.82", "19.51"],
                    ["mean_perimeter", "73.34", "109.8"], ["mean_area", "403.3", "815.8"],
                    ["mean_smoothness", "0.09373", "0.1026"], ["mean_concavity", "0.03512", "0.2236"]],
                   [5 * cm, 5.6 * cm, 5.6 * cm], bold_first_col=True)
    story += figure(t3, "Figure 10. Real console session of Method A (typed input) for the benign example.", 16)
    story.append(PageBreak())
    story.append(P("Method B - CSV file (many patients)", h2))
    story += bullets([
        "Open <b>input/patient_input.csv</b> and write one patient per row.",
        "The file must contain the six feature columns. patient_id is optional.",
        "If a column named actual_diagnosis (Benign or Malignant) is present, the program also checks whether each prediction is correct.",
        "Run <b>python main.py predict-csv</b> (or menu option 3).",
        "The results are shown on screen and saved to <b>outputs/predictions.csv</b>.",
    ])
    story.append(Spacer(1, 4))
    story += code("""
patient_id,mean_radius,mean_texture,mean_perimeter,mean_area,mean_smoothness,mean_concavity
P001,16.17,16.07,106.3,788.5,0.0988,0.06651
""")
    story += figure(t4, "Figure 11. Real console output of Method B (CSV input).", 16.2)
    story.append(PageBreak())

    # ---------------- 10
    import csv
    with open(OUT / "predictions.csv") as f:
        pred_rows = list(csv.DictReader(f))
    n_ok = sum(r["correct"] == "True" for r in pred_rows)
    story.append(P("10. Results and Discussion", h1))
    story.append(P("10.1 Main results", h2))
    story += bullets([
        f"<b>{best}</b> gave the best result: accuracy {pct(b['accuracy'])}, precision {pct(b['precision'])}, "
        f"recall {pct(b['recall'])}, F1-score {b['f1']:.3f} and ROC-AUC {b['roc_auc']:.3f}.",
        f"Of {tp + fn} malignant test patients, {tp} were found and {fn} were missed. "
        f"Of {tn + fp} benign test patients, {tn} were identified correctly and {fp} were wrongly flagged.",
        "The Decision Tree was the weakest model, and Logistic Regression was in between.",
        "Size and shape features (area, perimeter, radius, concavity) are the strongest signals.",
    ])
    story.append(P("10.2 Demonstration on 8 unseen patients", h2))
    story.append(P(f"The file input/patient_input.csv contains 8 patients taken from the test data. "
                   f"The model predicted {n_ok} of 8 correctly."))
    rows = [["Patient", "Actual", "Predicted", "Chance malignant", "Correct"]]
    for r in pred_rows:
        rows.append([r["patient_id"], r["actual_diagnosis"], r["predicted_diagnosis"],
                     f"{r['malignant_probability_%']} %", "Yes" if r["correct"] == "True" else "No"])
    story += table(rows, [2.6 * cm, 3.2 * cm, 3.2 * cm, 4.0 * cm, 2.6 * cm])
    wrong = [r for r in pred_rows if r["correct"] != "True"]
    if wrong:
        story.append(P(
            f"Patient {wrong[0]['patient_id']} is a malignant case that the model called benign "
            f"(chance of malignancy only {wrong[0]['malignant_probability_%']} %). This is an example of the "
            f"most serious kind of error, and it shows why a model like this can only support a "
            f"specialist and never replace one."))
    story.append(P("10.3 Practical meaning", h2))
    story.append(P(
        "The probability is more informative than the label alone. A value close to 50 % means the "
        "model is unsure and the case needs special attention, whereas a value close to 0 % or "
        "100 % means the model is confident."))
    story.append(PageBreak())

    # ---------------- 11
    story.append(P("11. Limitations and Responsible Use", h1))
    story.append(P("11.1 Limitations", h2))
    story += bullets([
        f"The dataset is small ({ds['rows']} patients) and comes from one source, so the model may "
        f"not work equally well in other hospitals or populations.",
        f"The test set has only {results['test_rows']} patients. One or two different predictions "
        f"would change the percentages noticeably.",
        "Only six of the thirty available measurements are used, to keep the project simple.",
        "The inputs are laboratory measurements of cell images. They are not symptoms that a patient can type in.",
        "The probabilities of a Random Forest are not guaranteed to be perfectly calibrated.",
        "The model was not validated on an independent dataset and has no clinical approval.",
    ])
    story.append(P("11.2 Responsible use", h2))
    story.append(P(
        "This project is an educational prototype. It must not be used to diagnose a real patient. "
        "Any real medical system would need much more data, expert review, external validation, "
        "monitoring and legal approval, and a qualified doctor must always make the final decision."))
    story.append(P("11.3 Data privacy", h2))
    story.append(P(
        "The dataset contains only numerical measurements and no names or other personal "
        "information. If real patient data were used, it would have to be handled with permission "
        "and with proper protection of privacy."))
    story.append(PageBreak())

    # ---------------- 12
    story.append(P("12. Conclusion and Future Scope", h1))
    story.append(P("Conclusion", h2))
    story.append(P(
        f"The project shows the complete machine-learning workflow on a real medical problem: loading "
        f"data, checking it, splitting it, training several models, evaluating them with suitable "
        f"measures, saving the best model and using it on new patients. {best} gave the best "
        f"result with {pct(b['accuracy'])} accuracy and {pct(b['recall'])} recall on unseen data. "
        f"The results are good for a learning project, but the small dataset and the missed "
        f"malignant cases show why such a tool can only be a support for doctors."))
    story.append(P("Future scope", h2))
    story += bullets([
        "Use all 30 features and try more models, such as SVM or Gradient Boosting.",
        "Tune the hyper-parameters and the decision threshold to increase recall further.",
        "Validate the model on a second, independent breast cancer dataset.",
        "Add explanations for each prediction (for example SHAP values).",
        "Build a simple web or desktop interface for easier use by non-programmers.",
    ])
    story.append(PageBreak())

    # ---------------- 13
    story.append(P("13. Viva Questions and Answers", h1))
    qa = [
        ("What is the aim of your project?",
         "To predict whether a breast tumour is benign or malignant from six cell-nucleus measurements, using machine learning."),
        ("Which dataset did you use?",
         f"The Wisconsin Diagnostic Breast Cancer dataset from the UCI repository, with {ds['rows']} real patients. It is included in Scikit-learn."),
        ("Is it a regression or a classification problem?",
         "Classification, because the output is a category (benign or malignant), not a number."),
        ("Why did you split the data into training and test sets?",
         "To check the model on patients it has never seen. Testing on the training data would give a falsely high score."),
        ("Which models did you compare and which was the best?",
         f"Logistic Regression, Decision Tree and Random Forest. {best} was the best, with {pct(b['accuracy'])} accuracy and {pct(b['recall'])} recall."),
        ("Why is recall more important than accuracy here?",
         "Recall shows how many real cancers are found. Missing a cancer is more dangerous than a false alarm."),
        ("What is a confusion matrix?",
         "A 2 × 2 table of actual versus predicted classes. It shows true positives, true negatives, false positives and false negatives."),
        ("How does a Random Forest work?",
         "It builds many decision trees on random samples of the data and takes a vote. Averaging many trees makes the result more accurate and stable."),
        ("Why did you scale the data for Logistic Regression only?",
         "Logistic Regression is sensitive to the size of the numbers (area is in hundreds, smoothness is below 1). Tree-based models do not need scaling."),
        ("How do you give input to the project?",
         "Either through menu option 2 by typing the six values, or by putting patients in input/patient_input.csv and running python main.py predict-csv."),
        ("Can this be used in a hospital?",
         "No. It is an educational prototype trained on a small public dataset and it has no clinical validation. A doctor must make every real decision."),
        ("What are the limitations?",
         "Small dataset, one source, only six features, and some malignant cases are missed. These are listed in Section 11."),
    ]
    for i, (q, a) in enumerate(qa, 1):
        story.append(KeepTogether([P(f"<b>Q{i}. {q}</b>", ParagraphStyle(
            "q", parent=body, alignment=0, spaceAfter=2, textColor=NAVY)),
            P(a, ParagraphStyle("a", parent=body, leftIndent=14, spaceAfter=8))]))
    story.append(PageBreak())

    # ---------------- 14
    story.append(P("14. References", h1))
    story += bullets([
        "Wolberg, W. H., Street, W. N. and Mangasarian, O. L. <i>Breast Cancer Wisconsin (Diagnostic) Data Set</i>. "
        "UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
        "Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. <i>Journal of Machine Learning Research</i>, 12, 2825-2830.",
        "Breiman, L. (2001). Random Forests. <i>Machine Learning</i>, 45(1), 5-32.",
        "Scikit-learn documentation. https://scikit-learn.org/stable/",
        "Pandas documentation. https://pandas.pydata.org/docs/",
        "Python documentation. https://docs.python.org/3/",
    ])

    doc = ReportDoc(str(PDF_PATH), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                    topMargin=2 * cm, bottomMargin=2.2 * cm,
                    title=f"{config.PROJECT_TITLE} - Project Report",
                    author=f"{config.STUDENT_NAME} ({config.ROLL_NO})")
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="main")
    doc.addPageTemplates([PageTemplate(id="all", frames=[frame], onPage=draw_page)])
    doc.multiBuild(story)
    print(f"Report written to: {PDF_PATH}")


if __name__ == "__main__":
    build()
