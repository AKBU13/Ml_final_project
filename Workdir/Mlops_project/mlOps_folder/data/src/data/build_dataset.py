import pandas as pd
from pathlib import Path
from config import RAW_DIR, PROCESSED_DIR

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

def load(name: str) -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / name, low_memory=False)

def main():
    # -------------------------
    # A) MATCH DATASET (issue du match)
    # -------------------------
    game = load("game.csv")
    game.columns = [c.lower() for c in game.columns]

    # target
    game["home_win"] = (game["wl_home"].astype(str).str.upper() == "W").astype(int)

    # parse date
    game["game_date"] = pd.to_datetime(game["game_date"], errors="coerce")

    # merge other_stats (optionnel mais utile)
    other = load("other_stats.csv")
    other.columns = [c.lower() for c in other.columns]

    # join on game_id (et ids équipes si dispo)
    match_df = game.merge(
        other,
        on=["game_id", "team_id_home", "team_id_away"],
        how="left",
        suffixes=("", "_other"),
    )

    # colonnes utiles (garde large, on filtrera au training)
    match_df.to_csv(PROCESSED_DIR / "match_level.csv", index=False)

    # -------------------------
    # B) PLAYER OUTLIERS DATASET (draft combine)
    # -------------------------
    combine = load("draft_combine_stats.csv")
    combine.columns = [c.lower() for c in combine.columns]

    # mapping nom/position (si possible)
    cpi = load("common_player_info.csv")
    cpi.columns = [c.lower() for c in cpi.columns]

    # join player_id -> person_id
    if "player_id" in combine.columns and "person_id" in cpi.columns:
        players = combine.merge(
            cpi[["person_id", "display_first_last", "position", "height", "weight", "country", "from_year", "to_year"]],
            left_on="player_id",
            right_on="person_id",
            how="left",
        )
    else:
        players = combine.copy()

    players.to_csv(PROCESSED_DIR / "player_combine.csv", index=False)

    print("✅ OK: datasets générés")
    print(" -", (PROCESSED_DIR / "match_level.csv"))
    print(" -", (PROCESSED_DIR / "player_combine.csv"))
    print("Shapes:", match_df.shape, players.shape)

if __name__ == "__main__":
    main()
