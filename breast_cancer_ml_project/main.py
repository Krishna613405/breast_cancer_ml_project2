"""
main.py - the single entry point of the project.

Run it with no arguments for a simple menu:       python main.py
or directly:
    python main.py train        train the models, make graphs
    python main.py predict      type the measurements of one patient
    python main.py predict-csv  predict for all patients in input/patient_input.csv
    python main.py summary      show the saved results table
"""
import argparse

from src import pipeline, predict

MENU = """
==============================================================
   BREAST TUMOUR DIAGNOSIS SUPPORT SYSTEM  (Machine Learning)
==============================================================
   1. Train the models and create graphs
   2. Predict  - type the measurements of one patient
   3. Predict  - read many patients from input/patient_input.csv
   4. Show saved results summary
   5. Exit
"""

ACTIONS = {
    "1": pipeline.run_training,
    "2": predict.run_typed_input,
    "3": predict.run_csv_input,
    "4": pipeline.show_summary,
}


def run_menu():
    while True:
        print(MENU)
        choice = input("Choose an option (1-5): ").strip()
        if choice == "5":
            print("Goodbye!")
            break
        action = ACTIONS.get(choice)
        if action is None:
            print("Please choose a number from 1 to 5.")
            continue
        try:
            action()
        except (FileNotFoundError, ValueError) as error:
            print(f"\nError: {error}")


def main():
    parser = argparse.ArgumentParser(description="Breast tumour diagnosis support system")
    parser.add_argument("command", nargs="?",
                        choices=["train", "predict", "predict-csv", "summary"])
    args = parser.parse_args()

    if args.command is None:
        run_menu()
        return

    commands = {"train": pipeline.run_training, "predict": predict.run_typed_input,
                "predict-csv": predict.run_csv_input, "summary": pipeline.show_summary}
    try:
        commands[args.command]()
    except (FileNotFoundError, ValueError) as error:
        print(f"\nError: {error}")


if __name__ == "__main__":
    main()
