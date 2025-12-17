import pandas as pd
import streamlit as st
from joblib import load
from config import PROCESSED_DIR, ARTIFACTS_DIR

st.set_page_config(page_title="NBA MLOps", layout="wide")
st.title("🏀 NBA Analytics — Outliers Joueurs & Prédiction Match")

tab1, tab2 = st.tabs(["🔎 Outliers Joueurs (Combine)", "🎯 Prédire issue match"])

# -------- Outliers --------
with tab1:
    st.subheader("Détection des joueurs atypiques (draft combine)")
    out_path = ARTIFACTS_DIR / "outliers_players.csv"
    if not out_path.exists():
        st.error("Lance d’abord: python -m src.models.train_outliers")
    else:
        out = pd.read_csv(out_path)
        st.dataframe(out.head(50), use_container_width=True)

# -------- Match prediction --------
with tab2:
    st.subheader("Prédiction W/L (Home Win)")
    model_path = ARTIFACTS_DIR / "match_model.joblib"
    meta_path = ARTIFACTS_DIR / "match_meta.json"

    if not model_path.exists():
        st.error("Lance d’abord: python -m src.models.train_match")
    else:
        df = pd.read_csv(PROCESSED_DIR / "match_level.csv", low_memory=False)
        df.columns = [c.lower() for c in df.columns]

        # choix d’un match historique pour démonstration
        st.caption("Choisis un match historique (on prédit Home Win à partir des stats home/away).")
        idx = st.number_input("Index du match (0 .. n-1)", min_value=0, max_value=len(df)-1, value=0)
        row = df.iloc[int(idx)]

        model = load(model_path)

        # features numériques utilisées (on enlève home_win)
        num_cols = df.select_dtypes(include=["number"]).columns.tolist()
        if "home_win" in num_cols:
            num_cols.remove("home_win")

        X = row[num_cols].to_frame().T
        proba = float(model.predict_proba(X)[0, 1])
        pred = "HOME WIN" if proba >= 0.5 else "HOME LOSE"

        c1, c2, c3 = st.columns(3)
        c1.metric("Prob(Home Win)", f"{proba:.3f}")
        c2.metric("Prédiction", pred)
        c3.metric("Vrai label (home_win)", int(row["home_win"]))

        with st.expander("Voir les features utilisées"):
            st.dataframe(X.T, use_container_width=True)
