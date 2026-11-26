"""Export everything the interactive website needs, and add LIME.

Writes outputs/web/data.json with:
  meta          headline numbers
  sizes         model size / complexity counts (trees, leaves, splits, bins)
  curve         fidelity + accuracy curves (surrogate vs direct)
  card          6-feature scorecard (bins + points + numeric edges) and base points
  tree          depth-3 surrogate tree as nested JSON
  shap_imp      top-20 black-box mean |SHAP|
  dependence    per scorecard feature: (x, shap) sample + scorecard step contribution
  scatter       3,000 holdout applicants: bb prob, card points, tree prob, defaulted
  surfaces      2-D partial dependence of the black box over external score x bureau debt ratio,
                and the same grid for the depth-3 tree and the scorecard (3-D landscape)
  applicants    160 holdout applicants with SHAP top-6, LIME top-6 (two seeds), card lines, tree path
  lime_summary  agreement stats: LIME vs SHAP top-5 overlap, LIME seed-to-seed stability
"""
import json
import pickle
import sys
import time
from importlib import import_module

import lightgbm as lgb
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer

from config import ID, MODEL_DIR, N_FOLDS, OUT_DIR, PROCESSED_DIR, SEED, TARGET

s3 = import_module("03_surrogate")
sys.modules["__main__"].Binner = s3.Binner
WEB = OUT_DIR / "web"
WEB.mkdir(exist_ok=True)
rng = np.random.default_rng(SEED)

EXT_COLS = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def r(x, n=4):
    """Round for JSON; NaN (python or numpy float) -> None so the file stays valid JSON."""
    if x is None:
        return None
    x = float(x)
    return None if np.isnan(x) else round(x, n)


# ------------------------------------------------------------------ load
feats = pd.read_parquet(PROCESSED_DIR / "features.parquet")
preds = pd.read_parquet(OUT_DIR / "blackbox_preds.parquet")
hold = feats[feats[ID].isin(preds.loc[preds.split == "holdout", ID])].merge(preds[[ID, "bb_prob"]], on=ID)
hold = hold.reset_index(drop=True)
with open(MODEL_DIR / "surrogates.pkl", "rb") as fh:
    sur = pickle.load(fh)
X, binners, tree3 = sur["X"], sur["binners"], sur["trees"][3]
feats6, m6 = sur["cards"][6]
tab = pd.read_csv(OUT_DIR / "scorecard_6.csv")
meta6 = json.loads((OUT_DIR / "scorecard_6_base.json").read_text())
base = meta6["base_points"]
boosters = [lgb.Booster(model_file=str(MODEL_DIR / f"lgb_fold{k}.txt")) for k in range(N_FOLDS)]
COLS = boosters[0].feature_name()
CAT_COLS = [c for c in COLS if str(hold[c].dtype) == "category"]


def surrogate_frame(df):
    out = df.copy()
    for c in X:
        if "=" in c:
            b, lvl = c.split("=", 1)
            out[c] = (out[b].astype(str) == lvl).astype("float32")
    return out


def bb_logit(df):
    return np.mean([b.predict(df[COLS], raw_score=True) for b in boosters], axis=0)


def card_lines(df):
    """Points per scorecard line for each row -> (n, 6) int array."""
    out = np.zeros((len(df), len(feats6)), int)
    for j, f in enumerate(feats6):
        pts = tab[tab.feature == f]["points"].values
        oh = binners[f].transform(df[f])
        out[:, j] = pts[np.where(oh.any(1), oh.argmax(1) + 1, 0)]
    return out


hold_s = surrogate_frame(hold)
hold["card_points"] = base + card_lines(hold_s).sum(1)
hold["tree_prob"] = sigmoid(tree3.predict(hold_s[X].values.astype(np.float32)))
cut_bb = hold["bb_prob"].quantile(0.90)
cut_card = np.quantile(hold["card_points"], 0.10)
print(f"cut-offs: bb {cut_bb:.4f}  card {cut_card:.1f}")

data = {}

# ------------------------------------------------------------------ sizes
leaves = [t["num_leaves"] for b in boosters for t in b.dump_model()["tree_info"]]
data["sizes"] = {
    "black_box": {"models": N_FOLDS, "trees": len(leaves), "leaves": int(sum(leaves)),
                  "splits": int(sum(leaves) - len(leaves)), "features": len(COLS),
                  "features_used": len({n for b in boosters
                                        for n, v in zip(b.feature_name(), b.feature_importance("split")) if v > 0})},
    "tree3": {"leaves": int(tree3.get_n_leaves()), "splits": int(tree3.get_n_leaves() - 1),
              "features": len({X[i] for i in tree3.tree_.feature if i >= 0})},
    "tree8": {"leaves": int(sur["trees"][8].get_n_leaves()), "splits": int(sur["trees"][8].get_n_leaves() - 1),
              "features": len({X[i] for i in sur["trees"][8].tree_.feature if i >= 0})},
    "card6": {"lines": len(feats6), "bins": int(len(tab))},
}
print("sizes", data["sizes"])

# ------------------------------------------------------------------ curve, meta
curve = pd.read_csv(OUT_DIR / "surrogate_curve.csv")
data["curve"] = [{k: (r(v) if isinstance(v, (float, np.floating)) else v) for k, v in row.items()
                  if not (isinstance(v, float) and np.isnan(v))} for row in curve.to_dict("records")]
bbm = json.loads((OUT_DIR / "blackbox_metrics.json").read_text())
data["meta"] = {"n_applicants": int(len(feats)), "n_holdout": int(len(hold)),
                "default_rate": r(feats[TARGET].mean()), "bb": bbm,
                "printed_card": {k: r(v) for k, v in meta6["printed_card_metrics"].items()},
                "cut_bb": r(cut_bb), "cut_card": r(cut_card, 1), "base_points": base}

# ------------------------------------------------------------------ card
card = []
for f in feats6:
    ft = tab[tab.feature == f]
    b = binners[f]
    card.append({"feature": f, "edges": [r(e, 5) for e in b.edges], "has_missing": bool(b.has_missing),
                 "bins": ft["bin"].tolist(), "points": ft["points"].astype(int).tolist(),
                 "coef": [r(c, 5) for c in ft["logit_coef"]]})
data["card"] = {"base": base, "lines": card, "intercept": r(m6.intercept_, 5),
                "pdo": s3.PDO, "base_score": s3.BASE_SCORE, "base_odds": s3.BASE_ODDS}

# ------------------------------------------------------------------ tree
t = tree3.tree_
n_root = t.n_node_samples[0]


def node(i):
    d = {"id": int(i), "share": r(t.n_node_samples[i] / n_root), "logit": r(t.value[i][0][0]),
         "prob": r(sigmoid(t.value[i][0][0]))}
    if t.feature[i] >= 0:
        d.update(feature=X[t.feature[i]], threshold=r(t.threshold[i], 5),
                 missing_left=bool(t.missing_go_to_left[i]),
                 left=node(t.children_left[i]), right=node(t.children_right[i]))
    return d


data["tree"] = node(0)

# ------------------------------------------------------------------ SHAP (sample) + dependence
samp = hold.sample(6000, random_state=SEED)
contrib = sum(b.predict(samp[COLS], pred_contrib=True) for b in boosters) / N_FOLDS
shap = pd.DataFrame(contrib[:, :-1], columns=COLS, index=samp.index)
imp = shap.abs().mean().sort_values(ascending=False)
used = {f.split("=")[0] for f in feats6} | {X[i] for i in tree3.tree_.feature if i >= 0}
data["shap_imp"] = [{"feature": f, "value": r(v, 5), "in_card": f in {x.split('=')[0] for x in feats6},
                     "in_tree": f in {X[i] for i in tree3.tree_.feature if i >= 0}}
                    for f, v in imp.head(20).items()]
data["shap_share"] = {"top10": r(imp.head(10).sum() / imp.sum()),
                      "card6": r(imp[[f for f in imp.index if f in {x.split('=')[0] for x in feats6}]].sum() / imp.sum())}

samp_s = surrogate_frame(samp)
dep = []
for j, f in enumerate(feats6):
    base_f = f.split("=")[0]
    x = samp_s[f].values.astype(float)
    sv = shap[base_f].values
    pick = rng.choice(len(samp), 900, replace=False)
    oh = binners[f].transform(samp_s[f])
    coefs = np.array(card[j]["coef"], float)
    cc = coefs[np.where(oh.any(1), oh.argmax(1) + 1, 0)]
    shift = sv.mean() - cc.mean()
    dep.append({"feature": f, "points": [[r(x[i]), r(sv[i])] for i in pick if not np.isnan(x[i])],
                "step_shift": r(shift), "coef": card[j]["coef"], "edges": card[j]["edges"]})
data["dependence"] = dep

# ------------------------------------------------------------------ scatter
sc = hold.sample(3000, random_state=SEED + 1)
data["scatter"] = [[r(p), int(c), r(tp), int(y)] for p, c, tp, y in
                   zip(sc["bb_prob"], sc["card_points"], sc["tree_prob"], sc[TARGET])]
# full-holdout ranks so the site can recompute decline overlap at any policy exactly
data["policy_curve"] = []
bbp, cpt = hold["bb_prob"].values, hold["card_points"].values
tpp = hold["tree_prob"].values
for rate in np.arange(0.02, 0.41, 0.01):
    k = int(round(rate * len(hold)))
    bb_d = np.zeros(len(hold), bool); bb_d[np.argsort(-bbp)[:k]] = True
    cd_d = np.zeros(len(hold), bool); cd_d[np.argsort(cpt, kind="stable")[:k]] = True
    tr_d = np.zeros(len(hold), bool); tr_d[np.argsort(-tpp, kind="stable")[:k]] = True
    y = hold[TARGET].values.astype(bool)
    data["policy_curve"].append({"rate": r(rate, 2), "card_overlap": r((bb_d & cd_d).sum() / k),
                                 "tree_overlap": r((bb_d & tr_d).sum() / k),
                                 "bb_bad_caught": r((bb_d & y).sum() / y.sum()),
                                 "card_bad_caught": r((cd_d & y).sum() / y.sum()),
                                 "tree_bad_caught": r((tr_d & y).sum() / y.sum())})

# ------------------------------------------------------------------ 3-D surfaces
t0 = time.time()
ext_grid = np.round(np.linspace(0.08, 0.82, 22), 4)
debt_grid = np.round(np.linspace(0.0, 1.4, 22), 4)
pd_rows = hold.sample(500, random_state=SEED + 2).reset_index(drop=True)
pd_s = surrogate_frame(pd_rows)
other_card = (card_lines(pd_s)[:, [i for i, f in enumerate(feats6)
                                   if f not in ("EXT_SOURCE_MEAN", "BUREAU_DEBT_TO_CREDIT_MAX")]]).sum(1).mean()
bb_surf = np.zeros((len(ext_grid), len(debt_grid)))
tree_surf = np.zeros_like(bb_surf)
card_surf = np.zeros_like(bb_surf)
factor = s3.PDO / np.log(2)
for i, v in enumerate(ext_grid):
    df = pd_rows.copy()
    for c in EXT_COLS:
        df[c] = np.float32(v)
    df["EXT_SOURCE_MEAN"] = df["EXT_SOURCE_MIN"] = np.float32(v)
    df["EXT_SOURCE_STD"] = np.float32(0)
    df["EXT_SOURCE_PROD"] = np.float32(v ** 3)
    for j, d in enumerate(debt_grid):
        df["BUREAU_DEBT_TO_CREDIT_MAX"] = np.float32(d)
        bb_surf[i, j] = sigmoid(bb_logit(df)).mean()
        row = surrogate_frame(df.head(1))
        tree_surf[i, j] = sigmoid(tree3.predict(row[X].values.astype(np.float32))[0])
        pts = base + other_card + card_lines(row)[0][[feats6.index("EXT_SOURCE_MEAN"),
                                                      feats6.index("BUREAU_DEBT_TO_CREDIT_MAX")]].sum()
        card_surf[i, j] = sigmoid(-np.log(s3.BASE_ODDS) - (pts - s3.BASE_SCORE) / factor)
print(f"surfaces {time.time() - t0:.0f}s")
data["surfaces"] = {"ext": ext_grid.tolist(), "debt": debt_grid.tolist(),
                    "black_box": np.round(bb_surf, 4).tolist(), "tree": np.round(tree_surf, 4).tolist(),
                    "card": np.round(card_surf, 4).tolist(), "n_rows": len(pd_rows)}

# ------------------------------------------------------------------ applicants: SHAP + LIME + card + tree
bbd = hold["bb_prob"] >= cut_bb
cdd = hold["card_points"] <= cut_card
groups = {"both_decline": bbd & cdd, "bb_only": bbd & ~cdd, "card_only": ~bbd & cdd, "both_approve": ~bbd & ~cdd}
pick_idx = np.concatenate([rng.choice(np.where(m)[0], 40, replace=False) for m in groups.values()])
apps = hold.iloc[pick_idx].reset_index(drop=True)
apps_s = surrogate_frame(apps)
app_contrib = sum(b.predict(apps[COLS], pred_contrib=True) for b in boosters) / N_FOLDS

# LIME works on a numeric matrix: categories -> codes, NaN -> training median (documented limitation)
cat_maps = {c: list(hold[c].cat.categories) for c in CAT_COLS}


def to_numeric(df):
    out = df[COLS].copy()
    for c in CAT_COLS:
        out[c] = out[c].cat.codes.astype("float32").replace(-1, np.nan)
    return out.astype("float64")


train_num = to_numeric(feats[feats[ID].isin(preds.loc[preds.split == "dev", ID])].sample(5000, random_state=SEED))
medians = train_num.median()
train_num = train_num.fillna(medians)


def predict_fn(arr):
    df = pd.DataFrame(arr, columns=COLS)
    for c in CAT_COLS:
        codes = np.clip(np.round(df[c].values).astype(int), 0, len(cat_maps[c]) - 1)
        df[c] = pd.Categorical.from_codes(codes, categories=cat_maps[c])
    p = sigmoid(bb_logit(df))
    return np.c_[1 - p, p]


cat_idx = [COLS.index(c) for c in CAT_COLS]
explainers = [LimeTabularExplainer(train_num.values, feature_names=COLS, categorical_features=cat_idx,
                                   class_names=["repay", "default"], discretize_continuous=True,
                                   random_state=s) for s in (SEED, SEED + 100)]
app_num = to_numeric(apps).fillna(medians)

t0 = time.time()
app_out, lime_vs_shap, lime_stab = [], [], []
lines_all = card_lines(apps_s)
for i in range(len(apps)):
    row = apps.iloc[i]
    sv = pd.Series(app_contrib[i, :-1], index=COLS)
    shap_top = sv.reindex(sv.abs().sort_values(ascending=False).index).head(6)
    lime_runs = []
    for ex in explainers:
        e = ex.explain_instance(app_num.values[i], predict_fn, num_features=6, num_samples=2500)
        lime_runs.append([(COLS[k], lab, w) for (k, w), (lab, _) in zip(e.as_map()[1], e.as_list())])
    s5 = set(shap_top.index[:5])
    l5a = {f for f, _, _ in lime_runs[0][:5]}
    l5b = {f for f, _, _ in lime_runs[1][:5]}
    lime_vs_shap.append(len(s5 & l5a) / 5)
    lime_stab.append(len(l5a & l5b) / 5)
    # tree path
    tp, n = [], 0
    xr = apps_s.iloc[[i]]
    while t.feature[n] >= 0:
        f, th = X[t.feature[n]], t.threshold[n]
        v = xr[f].iloc[0]
        go_left = (v <= th) if pd.notna(v) else bool(t.missing_go_to_left[n])
        tp.append({"feature": f, "threshold": r(th, 4), "value": r(v), "left": bool(go_left)})
        n = t.children_left[n] if go_left else t.children_right[n]
    group = next(g for g, m in groups.items() if m.iloc[pick_idx[i]])

    def show(v):
        return str(v) if not isinstance(v, (float, np.floating)) else (None if np.isnan(v) else r(v))

    app_out.append({
        "id": int(row[ID]), "group": group, "defaulted": int(row[TARGET]),
        "bb_prob": r(row["bb_prob"]), "card_points": int(row["card_points"]), "tree_prob": r(row["tree_prob"]),
        "card_lines": [{"feature": f, "value": show(apps_s[f].iloc[i]), "points": int(lines_all[i, j]),
                        "max": int(max(card[j]["points"]))} for j, f in enumerate(feats6)],
        "shap": [{"feature": f, "value": show(row[f]), "shap": r(v)} for f, v in shap_top.items()],
        "lime": [[{"feature": f, "rule": lab, "weight": r(w, 5)} for f, lab, w in run] for run in lime_runs],
        "tree_path": tp, "tree_leaf_prob": r(sigmoid(t.value[n][0][0])),
    })
    if i % 20 == 0:
        print(f"  lime {i}/{len(apps)}  {time.time() - t0:.0f}s", flush=True)

data["applicants"] = app_out
data["lime_summary"] = {
    "n": len(apps), "num_samples": 2500, "num_features": 6,
    "lime_vs_shap_top5_overlap": r(np.mean(lime_vs_shap)),
    "lime_seed_stability_top5": r(np.mean(lime_stab)),
    "lime_vs_shap_hist": np.bincount((np.array(lime_vs_shap) * 5).round().astype(int), minlength=6).tolist(),
    "stability_hist": np.bincount((np.array(lime_stab) * 5).round().astype(int), minlength=6).tolist(),
}
print("lime summary", data["lime_summary"])

(WEB / "data.json").write_text(json.dumps(data, separators=(",", ":")))
print(f"wrote {WEB / 'data.json'}  {(WEB / 'data.json').stat().st_size / 1024:.0f} KB")
