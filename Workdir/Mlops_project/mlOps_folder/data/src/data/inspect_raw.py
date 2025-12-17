from pathlib import Path
import pandas as pd

def find_project_root(start: Path) -> Path:
    cur = start
    for _ in range(12):
        if (cur / "data" / "raw").exists():
            return cur
        cur = cur.parent
    raise FileNotFoundError("Impossible de trouver la racine du projet (dossier contenant data/raw).")

HERE = Path(__file__).resolve()
PROJECT_ROOT = find_project_root(HERE.parent)
RAW = PROJECT_ROOT / "data" / "raw"

def read_any(path: Path):
    if path.suffix.lower() == ".csv":
        # d'abord moteur C (rapide)
        try:
            return pd.read_csv(path, low_memory=False)
        except Exception:
            # fallback robuste pour fichiers cassés
            return pd.read_csv(
                path,
                low_memory=False,
                engine="python",
                on_bad_lines="skip"  # skip lignes problématiques
            )

    if path.suffix.lower() == ".txt":
        try:
            return pd.read_csv(path, sep="\t", low_memory=False, engine="python", on_bad_lines="skip")
        except Exception:
            return pd.read_csv(path, low_memory=False, engine="python", on_bad_lines="skip")

    raise ValueError(f"Format non supporté: {path}")

print("PROJECT_ROOT =", PROJECT_ROOT)
print("RAW =", RAW)

files = sorted([p for p in RAW.iterdir() if p.suffix.lower() in [".csv", ".txt"]])
print("FILES:", [p.name for p in files])

for p in files:
    try:
        df = read_any(p)
        print("\n===", p.name, df.shape, "===")
        print("COLUMNS:", df.columns.tolist()[:35])
        print(df.head(2))
    except Exception as e:
        print(f"\n!!! SKIP {p.name} -> {type(e).__name__}: {e}")
        continue
