"""Extra data for the website (adds keys to outputs/web/data.json and site/data.json; no LIME, ~2 min).

  card_sizes   boxes on the scorecard for k = 1..15 features (for the size-vs-fidelity trade-off chart)
  card_hist    full holdout: per scorecard total -> applicants, defaulters (calculator reality check)
  gender       black-box SHAP for CODE_GENDER by gender, real default rates, and decline rates by gender
               for the black box and the scorecard at the 10% policy
"""
import json
import pickle
import sys
from importlib import import_module

import lightgbm as lgb
import numpy as np
import pandas as pd

from config import ID, MODEL_DIR, N_FOLDS, OUT_DIR, PROCESSED_DIR, SEED, TARGET

s3 = import_module("03_surrogate")
sys.modules["__main__"].Binner = s3.Binner
rng = np.random.default_rng(SEED)

feats = pd.read_parquet(PROCESSED_DIR / "features.parquet")
preds = pd.read_parquet(OUT_DIR / "blackbox_preds.parquet")
hold = feats[feats[ID].isin(preds.loc[preds.split == "holdout", ID])].merge(preds[[ID, "bb_prob"]], on=ID)
hold = hold.reset_index(drop=True)
with open(MODEL_DIR / "surrogates.pkl", "rb") as fh:
    sur = pickle.load(fh)
binners = sur["binners"]
feats6, _ = sur["cards"][6]
tab = pd.read_csv(OUT_DIR / "scorecard_6.csv")
base = json.loads((OUT_DIR / "scorecard_6_base.json").read_text())["base_points"]

# ---------------------------------------------------------------- card sizes for k = 1..15
card_sizes = []
for k in range(1, 16):
    fk, _ = sur["cards"][k]
    boxes = sum(len(binners[f].edges) + 1 + int(binners[f].has_missing) for f in fk)
    card_sizes.append({"k": k, "boxes": int(boxes), "features": k})

# ---------------------------------------------------------------- scorecard totals on the full holdout
hs = hold.copy()
for f in feats6:
    if "=" in f:
        b, lvl = f.split("=", 1)
        hs[f] = (hs[b].astype(str) == lvl).astype("float32")
pts = np.full(len(hs), base)
for f in feats6:
    p = tab[tab.feature == f]["points"].values
    oh = binners[f].transform(hs[f])
    pts = pts + p[np.where(oh.any(1), oh.argmax(1) + 1, 0)]
hold["card_points"] = pts
hist = hold.groupby("card_points")[TARGET].agg(["size", "sum"]).reset_index()
card_hist = [[int(r.card_points), int(r["size"]), int(r["sum"])] for _, r in hist.iterrows()]

# ---------------------------------------------------------------- gender
boosters = [lgb.Booster(model_file=str(MODEL_DIR / f"lgb_fold{k}.txt")) for k in range(N_FOLDS)]
cols = boosters[0].feature_name()
samp = hold.sample(5000, random_state=SEED + 7)
contrib = sum(b.predict(samp[cols], pred_contrib=True) for b in boosters) / N_FOLDS
gi = cols.index("CODE_GENDER")
g_shap = pd.DataFrame({"g": samp["CODE_GENDER"].astype(str).values, "shap": contrib[:, gi]})
cut_bb = hold["bb_prob"].quantile(0.90)
cut_card = np.quantile(hold["card_points"], 0.10)
gender = {"groups": {}}
for g in ["F", "M"]:
    m = hold["CODE_GENDER"].astype(str) == g
    allm = feats["CODE_GENDER"].astype(str) == g
    sv = g_shap[g_shap.g == g]["shap"].values
    pick = rng.choice(len(sv), min(1200, len(sv)), replace=False)
    gender["groups"][g] = {
        "n_all": int(allm.sum()), "default_rate": round(float(feats.loc[allm, TARGET].mean()), 4),
        "share": round(float(allm.mean()), 4),
        "mean_shap": round(float(sv.mean()), 4), "shap": [round(float(v), 3) for v in sv[pick]],
        "bb_mean_prob": round(float(hold.loc[m, "bb_prob"].mean()), 4),
        "bb_decline_rate": round(float((hold.loc[m, "bb_prob"] >= cut_bb).mean()), 4),
        "card_decline_rate": round(float((hold.loc[m, "card_points"] <= cut_card).mean()), 4),
        "card_mean_points": round(float(hold.loc[m, "card_points"].mean()), 1),
    }
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "shap"} for k, v in gender["groups"].items()}, indent=1))

for p in [OUT_DIR / "web" / "data.json", OUT_DIR.parent / "site" / "data.json"]:
    d = json.loads(p.read_text(encoding="utf-8"))
    d.update(card_sizes=card_sizes, card_hist=card_hist, gender=gender)
    p.write_text(json.dumps(d, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print("updated", p, f"{p.stat().st_size / 1024:.0f} KB")
print("card sizes", card_sizes)
