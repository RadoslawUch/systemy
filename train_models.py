from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
df = pd.read_csv(BASE_DIR / "data" / "wine.csv")

feature_cols = [c for c in df.columns if c not in ("target", "target_name")]
X = df[feature_cols]
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "LogisticRegression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, random_state=42)
    ),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "RandomForest": RandomForestClassifier(n_estimators=150, random_state=42),
}

best_name = None
best_model = None
best_f1 = -1.0

print("=== MODEL SUMMARY (test set) ===")
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred, average="macro", zero_division=0)
    rec = recall_score(y_test, pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, pred, average="macro", zero_division=0)

    print(
        f"\n{name}: Accuracy={acc:.3f} | Precision={prec:.3f} | "
        f"Recall={rec:.3f} | F1={f1:.3f}"
    )
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred, zero_division=0))

    if f1 > best_f1:
        best_f1 = f1
        best_name = name
        best_model = model

models_dir = BASE_DIR / "models"
models_dir.mkdir(exist_ok=True)
out_path = models_dir / "wine_model.joblib"
joblib.dump(best_model, out_path)
print(f"\nSaved best model ({best_name}, F1={best_f1:.3f}) to: {out_path}")