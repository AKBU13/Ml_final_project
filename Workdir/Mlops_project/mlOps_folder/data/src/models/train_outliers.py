import json
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import IsolationForest
from joblib import dump
from config import PROCESSED_DIR, ARTIFACTS_DIR, RANDOM_STATE
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

def main():
    df = pd.read_csv(PROCESSED_DIR / "player_combine.csv", low_memory=False)
    df.columns = [c.lower() for c in df.columns]

    id_cols = [c for c in ["player_id", "person_id", "display_first_last", "first_name", "last_name", "position", "season"] if c in df.columns]

    # features numériques uniquement
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # enlever ids si présents
    for c in ["player_id", "person_id"]:
        if c in num_cols:
            num_cols.remove(c)

    X = df[num_cols].copy()

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", IsolationForest(
            n_estimators=300,
            contamination=0.02,  # 2% d’anomalies
            random_state=RANDOM_STATE
        ))
    ])

    pipe.fit(X)
    # plus c'est petit, plus c’est “anormal” (decision_function)
    score = pipe.named_steps["model"].decision_function(
        pipe.named_steps["scaler"].transform(
            pipe.named_steps["imputer"].transform(X)
        )
    )

    out = df[id_cols].copy() if id_cols else pd.DataFrame(index=df.index)
    out["anomaly_score"] = score
    out["is_outlier"] = (pipe.named_steps["model"].predict(
        pipe.named_steps["scaler"].transform(pipe.named_steps["imputer"].transform(X))
    ) == -1).astype(int)

    out = out.sort_values("anomaly_score")  # plus anormal en haut
    out.to_csv(ARTIFACTS_DIR / "outliers_players.csv", index=False)
    dump(pipe, ARTIFACTS_DIR / "outliers_model.joblib")

    meta = {"num_features": num_cols, "contamination": 0.02}
    (ARTIFACTS_DIR / "outliers_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("✅ Outliers model saved:", ARTIFACTS_DIR)

if __name__ == "__main__":
    main()
