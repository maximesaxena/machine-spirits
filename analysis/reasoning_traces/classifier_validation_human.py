# Interactive CLI tool for manually labelling reasoning traces (fundamental / non-linear) for validation.
import pandas as pd
from pathlib import Path

CSV_PATH = Path(__file__).resolve().parents[2] / "analysis/stats/reasoning_traces/llm_classification_validation.csv"
TEXT_COL = "Agent reasoning"
NONLINEAR_COL = "Nonlinear classification"
FUNDAMENTAL_COL = "Fundamental classification"
def prompt_binary(question):
    """
    Ask a yes/no question and return 1 (yes) or 0 (no).
    """
    while True:
        ans = input(question + " [y/n]: ").strip().lower()
        if ans in ("y", "yes"):
            return 1
        elif ans in ("n", "no"):
            return 0
        else:
            print("Please enter 'y' or 'n'.")

def main():
    df = pd.read_csv(CSV_PATH)

    # Ensure columns exist
    for col in [NONLINEAR_COL, FUNDAMENTAL_COL]:
        if col not in df.columns:
            df[col] = pd.NA

    for idx, row in df.iterrows():
        # Skip already-labelled rows
        if pd.notna(row[NONLINEAR_COL]) and pd.notna(row[FUNDAMENTAL_COL]):
            continue

        print("\n" + "=" * 80)
        print(f"Row index: {idx}")
        print("-" * 80)
        print(row[TEXT_COL])
        print("=" * 80)

        # Allow quit
        quit_ans = input("Label this row? [Enter=yes, q=quit]: ").strip().lower()
        if quit_ans == "q":
            print("Exiting and saving progress.")
            break

        nonlinear = prompt_binary("Is the reasoning NONLINEAR?")
        fundamental = prompt_binary("Is the reasoning FUNDAMENTAL?")

        df.at[idx, NONLINEAR_COL] = nonlinear
        df.at[idx, FUNDAMENTAL_COL] = fundamental

        # Save after each annotation
        df.to_csv(CSV_PATH, index=False)
        print("Saved.\n")

    print("Done.")

if __name__ == "__main__":
    main()
