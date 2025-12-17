import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from joblib import dump
from config import PROCESSED_DIR, ARTIFACTS_DIR, RANDOM_STATE
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

def main():
    df = pd.read_csv(PROCESSED_DIR / "match_level.csv", low_memory=False)
    df.columns = [c.lower() for c in df.columns]

    # cible
    y = df["home_win"].astype(int)

    # features numériques (on évite les colonnes texte)
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # retirer label et ids
    for c in ["home_win"]:
        if c in num_cols: num_cols.remove(c)

    X = df[num_cols].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, n_jobs=None))
    ])

    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "report": classification_report(y_test, pred, output_dict=True),
        "num_features": num_cols,
    }

    dump(model, ARTIFACTS_DIR / "match_model.joblib")
    (ARTIFACTS_DIR / "match_meta.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("✅ Match model saved:", ARTIFACTS_DIR)
    print("ACC:", metrics["accuracy"], "AUC:", metrics["roc_auc"])

if __name__ == "__main__":
    main()
