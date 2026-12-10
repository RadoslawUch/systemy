from pathlib import Path
import joblib
import pandas as pd

from database import get_history, init_db, save_prediction

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "wine.csv"
MODEL_PATH = BASE_DIR / "models" / "wine_model.joblib"

FEATURE_RANGES: dict[str, tuple[float, float]] = {
    "alcohol": (10.0, 16.0),
    "malic_acid": (0.5, 7.0),
    "ash": (1.0, 4.0),
    "alcalinity_of_ash": (8.0, 35.0),
    "magnesium": (60.0, 200.0),
    "total_phenols": (0.5, 5.0),
    "flavanoids": (0.2, 6.0),
    "nonflavanoid_phenols": (0.05, 1.0),
    "proanthocyanins": (0.2, 5.0),
    "color_intensity": (0.5, 15.0),
    "hue": (0.3, 2.5),
    "od280/od315_of_diluted_wines": (1.0, 5.0),
    "proline": (200.0, 2000.0),
}


def get_feature_names() -> list[str]:
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH, nrows=1)
        cols = [c for c in df.columns if c not in ("target", "target_name")]
        if cols:
            return cols
    return list(FEATURE_RANGES.keys())


def prompt_float(feature: str) -> float:
    min_val, max_val = FEATURE_RANGES.get(feature, (0.0, 10000.0))
    while True:
        raw = input(f"Enter {feature} [{min_val} .. {max_val}]: ").strip().replace(",", ".")
        try:
            value = float(raw)
        except ValueError:
            print("Invalid input. Please enter a numeric value.")
            continue

        if value < min_val or value > max_val:
            print(f"Value out of range ({min_val} to {max_val}). Try again.")
            continue

        return value


def run_prediction(model, feature_names: list[str]) -> None:
    values: dict[str, float] = {}
    for feature in feature_names:
        values[feature] = prompt_float(feature)

    sample_df = pd.DataFrame([values], columns=feature_names)
    pred_class = model.predict(sample_df)[0]
    result_str = f"class_{pred_class}"

    input_summary = "; ".join(f"{k}={v}" for k, v in values.items())
    save_prediction(input_summary, result_str)

    print(f"\nPredicted wine class: {result_str}")
    print("Prediction saved to database.")


def show_history(limit: int = 10) -> None:
    rows = get_history(limit=limit)
    if not rows:
        print("\nNo predictions in history yet.")
        return

    print(f"\n=== LAST {len(rows)} PREDICTIONS ===")
    for timestamp, input_data, result in rows:
        print(f"[{timestamp}] -> {result} | {input_data}")


def main() -> None:
    if not MODEL_PATH.exists():
        print(f"Model file not found at: {MODEL_PATH}")
        print("Run 'py train_models.py' first.")
        return

    init_db()
    model = joblib.load(MODEL_PATH)
    feature_names = get_feature_names()

    while True:
        print("\n=== WINE CLASSIFIER MENU ===")
        print("1. New prediction")
        print("2. View prediction history")
        print("3. Exit")
        choice = input("Select an option (1-3): ").strip()

        if choice == "1":
            run_prediction(model, feature_names)
        elif choice == "2":
            show_history(limit=10)
        elif choice == "3":
            print("Goodbye.")
            break
        else:
            print("Invalid option. Choose 1, 2, or 3.")


if __name__ == "__main__":
    main()