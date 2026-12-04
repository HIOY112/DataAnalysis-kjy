import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.preprocessing import StandardScaler

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "kbo_games_2021_2025.csv"
OUT_PATH = sys.argv[2] if len(sys.argv) > 2 else "results.json"
WINDOW = 30

raw = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
out = {"raw_shape": list(raw.shape)}

df = raw.copy()
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values(["date", "game_id"]).reset_index(drop=True)
out["dup_ids"] = int(df["game_id"].duplicated().sum())
out["missing_before"] = {k: int(v) for k, v in df.isna().sum().items() if v > 0}
out["missing_total_before"] = int(df.isna().sum().sum())

for c in ["temp_c_first_pitch", "humidity_pct_first_pitch",
          "wind_ms_first_pitch", "cloud_tenths_first_pitch"]:
    df[c] = df[c].fillna(df[c].median())
out["missing_after"] = int(df.isna().sum().sum())

df["idx"] = df.index
home = pd.DataFrame({"idx": df["idx"], "team": df["home_team"], "win": df["home_win"],
                     "diff": df["home_score"] - df["away_score"]})
away = pd.DataFrame({"idx": df["idx"], "team": df["away_team"], "win": 1 - df["home_win"],
                     "diff": df["away_score"] - df["home_score"]})
long = pd.concat([home, away]).sort_values(["team", "idx"]).reset_index(drop=True)
grp = long.groupby("team")
long["wp"] = grp["win"].transform(lambda s: s.shift(1).rolling(WINDOW, min_periods=WINDOW).mean())
long["rd"] = grp["diff"].transform(lambda s: s.shift(1).rolling(WINDOW, min_periods=WINDOW).mean())

df = df.merge(long[["idx", "team", "wp", "rd"]].rename(
    columns={"team": "home_team", "wp": "home_wp", "rd": "home_rd"}), on=["idx", "home_team"])
df = df.merge(long[["idx", "team", "wp", "rd"]].rename(
    columns={"team": "away_team", "wp": "away_wp", "rd": "away_rd"}), on=["idx", "away_team"])
df["wp_diff"] = df["home_wp"] - df["away_wp"]
df["rd_diff"] = df["home_rd"] - df["away_rd"]

before = len(df)
df = df.dropna(subset=["wp_diff", "rd_diff"]).reset_index(drop=True)
out["rows_before_window"] = before
out["rows_after_window"] = len(df)
out["shape_after_window"] = list(df.shape)

features = ["wp_diff", "rd_diff", "occupancy_est", "temp_c_first_pitch",
            "rain_mm_3h_from_first_pitch", "dome", "weekday_holiday", "jamsil_derby"]
X = df[features]
y = df["home_win"]

train = df["season"] <= 2024
X_train, X_test = X[train], X[~train]
y_train, y_test = y[train], y[~train]
out["n_train"] = int(len(X_train))
out["n_test"] = int(len(X_test))
out["train_home_rate"] = float(y_train.mean())
out["test_home_rate"] = float(y_test.mean())
out["test_home_wins"] = int(y_test.sum())
out["test_away_wins"] = int((1 - y_test).sum())

scaler = StandardScaler().fit(X_train)
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(scaler.transform(X_train), y_train)
pred = model.predict(scaler.transform(X_test))
proba = model.predict_proba(scaler.transform(X_test))[:, 1]

tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
out["cm"] = {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}
out["acc"] = float(accuracy_score(y_test, pred))
out["prec"] = float(precision_score(y_test, pred))
out["rec"] = float(recall_score(y_test, pred))
out["f1"] = float(f1_score(y_test, pred))
out["train_acc"] = float(accuracy_score(y_train, model.predict(scaler.transform(X_train))))
out["baseline_home"] = float(max(y_test.mean(), 1 - y_test.mean()))
out["baseline_wp"] = float(accuracy_score(y_test, (X_test["wp_diff"] > 0).astype(int)))
out["coef"] = {f: float(c) for f, c in zip(features, model.coef_[0])}
out["odds"] = {f: float(np.exp(c)) for f, c in zip(features, model.coef_[0])}
out["intercept"] = float(model.intercept_[0])

base_feat = ["occupancy_est", "temp_c_first_pitch", "rain_mm_3h_from_first_pitch",
             "dome", "weekday_holiday", "jamsil_derby"]
sc2 = StandardScaler().fit(X_train[base_feat])
m2 = LogisticRegression(max_iter=1000, random_state=42).fit(sc2.transform(X_train[base_feat]), y_train)
out["acc_env_only"] = float(accuracy_score(y_test, m2.predict(sc2.transform(X_test[base_feat]))))

hi = proba >= 0.55
out["conf_hi_n"] = int(hi.sum())
out["conf_hi_acc"] = float(accuracy_score(y_test[hi], pred[hi])) if hi.sum() else None

out["describe"] = {
    "home_win_rate_all": float(raw["home_win"].mean()),
    "home_wins_all": int(raw["home_win"].sum()),
    "games_all": int(len(raw)),
    "seasons": sorted(int(s) for s in raw["season"].unique()),
    "mean_occupancy": float(raw["occupancy_est"].mean()),
}

with open(OUT_PATH, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=2))
