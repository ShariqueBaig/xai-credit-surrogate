"""Model comparison and hyperparameter experiments.

Compares the interpretable baseline (logistic regression) with three black boxes
(Random Forest, XGBoost, LightGBM) on the same dev/holdout split used by
02_blackbox.py, after a systematic hyperparameter search.

Protocol
  tuning   : randomized grid, stratified 3-fold CV on a 40k sample of the DEV set
             (the holdout is never used for selection)
  final    : best config refit on the full 246k dev rows, scored on the 61.5k holdout
  LightGBM : the deployed 5-fold boosters from 02_blackbox.py (num_leaves=32,
             early stopping on 246k dev) are reused for the final row (identical
             holdout predictions)

Outputs
  outputs/tuning_runs.csv         every candidate: model, params, CV AUC mean/std, seconds
  outputs/model_comparison.csv    final holdout metrics per model
  outputs/model_details.json      best params, model size, notes
  outputs/figures/fig7_model_comparison.png
"""
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from config import HOLDOUT_FRAC, ID, MODEL_DIR, N_FOLDS, OUT_DIR, PROCESSED_DIR, SEED, TARGET

DECLINE_RATE = 0.10
TUNE_N = 40_000
TUNE_FOLDS = 3

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e6e5e1", "#fcfcfb"


# ------------------------------------------------------------------ data
def load_split():
    df = pd.read_parquet(PROCESSED_DIR / "features.parquet")
    dev_idx, hold_idx = train_test_split(
        df.index, test_size=HOLDOUT_FRAC, stratify=df[TARGET], random_state=SEED)
    df["split"] = "dev"
    df.loc[hold_idx, "split"] = "holdout"
    return df


def tree_matrix(df, feats, cats):
    """Numeric matrix for the tree models: categoricals as codes, NaN kept."""
    X = df[feats].copy()
    for c in cats:
        codes = X[c].cat.codes.astype("float32")
        X[c] = codes.where(codes >= 0)
    return X.astype("float32")


def logistic_matrix(dev, hold, feats, cats):
    """One-hot design matrix; imputation and scaling fitted on dev only."""
    d = pd.get_dummies(dev[feats], columns=cats, dummy_na=False, dtype="float32")
    h = pd.get_dummies(hold[feats], columns=cats, dummy_na=False, dtype="float32").reindex(
        columns=d.columns, fill_value=0.0)
    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    sc = StandardScaler()
    Xtr = sc.fit_transform(imp.fit_transform(d)).astype("float32")
    Xte = sc.transform(imp.transform(h)).astype("float32")
    return Xtr, Xte, list(d.columns)


# ------------------------------------------------------------------ metrics
def metric_row(y_true, p):
    y = y_true.astype(bool).values if hasattr(y_true, "values") else np.asarray(y_true, bool)
    p = np.asarray(p, float)
    k = int(round(DECLINE_RATE * len(p)))
    thr = np.sort(p)[::-1][k - 1]
    dec = p >= thr
    tp = (dec & y).sum()
    return {
        "holdout_auc": round(float(roc_auc_score(y, p)), 5),
        "holdout_logloss": round(float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))), 5),
        "holdout_brier": round(float(brier_score_loss(y, p)), 5),
        "recall_at_10pct": round(float(tp / y.sum()), 4),
        "precision_at_10pct": round(float(tp / dec.sum()), 4),
    }


def cv_auc(make, X, y, folds=TUNE_FOLDS):
    skf = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    aucs = []
    for tr, va in skf.split(X, y):
        m = make()
        m.fit(X[tr] if not hasattr(X, "iloc") else X.iloc[tr], y[tr] if not hasattr(y, "iloc") else y.iloc[tr])
        p = m.predict_proba(X[va] if not hasattr(X, "iloc") else X.iloc[va])[:, 1]
        aucs.append(roc_auc_score(y[va] if not hasattr(y, "iloc") else y.iloc[va], p))
    return float(np.mean(aucs)), float(np.std(aucs))


# ------------------------------------------------------------------ candidates
RF_GRID = [
    dict(n_estimators=150, max_depth=None, min_samples_leaf=5, max_features="sqrt"),
    dict(n_estimators=150, max_depth=None, min_samples_leaf=20, max_features="sqrt"),
    dict(n_estimators=150, max_depth=20, min_samples_leaf=10, max_features="sqrt"),
    dict(n_estimators=150, max_depth=20, min_samples_leaf=10, max_features=0.25),
]
XGB_GRID = [
    dict(max_depth=5, min_child_weight=1),
    dict(max_depth=5, min_child_weight=10),
    dict(max_depth=7, min_child_weight=1),
    dict(max_depth=7, min_child_weight=10),
]
LGB_GRID = [
    dict(num_leaves=31, colsample_bytree=0.3),
    dict(num_leaves=31, colsample_bytree=0.5),
    dict(num_leaves=63, colsample_bytree=0.3),
    dict(num_leaves=63, colsample_bytree=0.5),
]
LOGIT_GRID = [dict(C=0.01), dict(C=0.1), dict(C=1.0)]

LGB_BASE = dict(objective="binary", learning_rate=0.03, max_depth=8, min_child_samples=80,
                subsample=0.85, subsample_freq=1, reg_alpha=0.05, reg_lambda=0.1,
                min_split_gain=0.02, n_estimators=1200, n_jobs=-1, random_state=SEED,
                verbose=-1)
XGB_BASE = dict(n_estimators=700, learning_rate=0.04, subsample=0.85, colsample_bytree=0.35,
                reg_lambda=1.0, tree_method="hist", n_jobs=-1, random_state=SEED,
                eval_metric="auc")


def main():
    t_all = time.time()
    df = load_split()
    feats = [c for c in df.columns if c not in (ID, TARGET, "split")]
    cats = [c for c in feats if str(df[c].dtype) == "category"]
    dev, hold = df[df.split == "dev"], df[df.split == "holdout"]
    y_dev, y_hold = dev[TARGET].values, hold[TARGET].values
    print(f"dev {dev.shape}, holdout {hold.shape}, features {len(feats)}, categorical {len(cats)}", flush=True)

    X_dev = tree_matrix(dev, feats, cats)
    X_hold = tree_matrix(hold, feats, cats)
    Xl_dev, Xl_hold, logit_cols = logistic_matrix(dev, hold, feats, cats)
    print(f"logistic design matrix {Xl_dev.shape}", flush=True)

    # tuning sample (dev only)
    samp = dev.sample(TUNE_N, random_state=SEED)
    keep = samp.index
    Xs = X_dev.loc[keep]
    ys = samp[TARGET].values
    Xls_raw = pd.get_dummies(samp[feats], columns=cats, dummy_na=False, dtype="float32").reindex(
        columns=logit_cols, fill_value=0.0)
    print(f"tuning sample {Xs.shape}", flush=True)

    tuned = []
    log_path = OUT_DIR / "tuning_runs.csv"

    def record(model, params, mean, std, secs):
        tuned.append(dict(model=model, params=json.dumps(params, sort_keys=True),
                          cv_auc_mean=round(mean, 5), cv_auc_std=round(std, 5),
                          seconds=round(secs, 1)))
        pd.DataFrame(tuned).to_csv(log_path, index=False)
        print(f"  {model:12s} {params}  CV AUC {mean:.5f} +- {std:.5f}  {secs:.0f}s", flush=True)

    resume = "--skip-tuning" in sys.argv and log_path.exists()
    if resume:
        tuned = pd.read_csv(log_path).to_dict("records")
        print(f"resuming: {len(tuned)} candidates already recorded in {log_path.name}", flush=True)

    # ---- logistic (imputation and scaling fitted strictly inside each CV fold)
    for p in ([] if resume else LOGIT_GRID):
        t = time.time()
        mean, std = cv_auc(
            lambda p=p: Pipeline([
                ("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("sc", StandardScaler()),
                ("lr", LogisticRegression(**p, max_iter=300, solver="lbfgs", n_jobs=-1)),
            ]),
            Xls_raw, ys)
        record("logistic", p, mean, std, time.time() - t)

    # ---- random forest
    for p in ([] if resume else RF_GRID):
        t = time.time()
        mean, std = cv_auc(lambda p=p: RandomForestClassifier(**p, n_jobs=-1, random_state=SEED), Xs, ys)
        record("random_forest", p, mean, std, time.time() - t)

    # ---- xgboost
    for p in ([] if resume else XGB_GRID):
        t = time.time()
        mean, std = cv_auc(lambda p=p: XGBClassifier(**p, **XGB_BASE), Xs, ys)
        record("xgboost", p, mean, std, time.time() - t)

    # ---- lightgbm
    for p in ([] if resume else LGB_GRID):
        t = time.time()
        mean, std = cv_auc(lambda p=p: lgb.LGBMClassifier(**p, **LGB_BASE), Xs, ys)
        record("lightgbm", p, mean, std, time.time() - t)

    tuning = pd.DataFrame(tuned)
    best = {m: json.loads(g.sort_values("cv_auc_mean", ascending=False).iloc[0]["params"])
            for m, g in tuning.groupby("model")}
    print("best:", json.dumps(best, indent=2), flush=True)

    # ---------------------------------------------------------------- finals
    rows, details = [], {}
    y_hold_s = pd.Series(y_hold)

    # logistic
    t = time.time()
    lr = LogisticRegression(**best["logistic"], max_iter=400, solver="lbfgs", n_jobs=-1)
    lr.fit(Xl_dev, y_dev)
    p = lr.predict_proba(Xl_hold)[:, 1]
    secs = time.time() - t
    rows.append(dict(model="Logistic regression (interpretable baseline)", **metric_row(y_hold_s, p),
                     train_seconds=round(secs, 1), size=f"{Xl_dev.shape[1]} coefficients"))
    details["logistic"] = dict(params=best["logistic"], n_features_in=int(Xl_dev.shape[1]),
                               n_coefficients=int(Xl_dev.shape[1] + 1), train_seconds=round(secs, 1))
    print(f"logistic holdout AUC {rows[-1]['holdout_auc']:.5f}  {secs:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(OUT_DIR / "model_comparison.csv", index=False)

    # random forest
    t = time.time()
    rf = RandomForestClassifier(**{**best["random_forest"], "n_estimators": 250},
                                n_jobs=-1, random_state=SEED)
    rf.fit(X_dev, y_dev)
    p = rf.predict_proba(X_hold)[:, 1]
    secs = time.time() - t
    rows.append(dict(model="Random Forest", **metric_row(y_hold_s, p), train_seconds=round(secs, 1),
                     size=f"{rf.n_estimators} trees, {int(np.sum([e.tree_.node_count for e in rf.estimators_]))} nodes"))
    details["random_forest"] = dict(params=best["random_forest"], n_estimators=250,
                                    nodes=int(np.sum([e.tree_.node_count for e in rf.estimators_])),
                                    train_seconds=round(secs, 1))
    print(f"rf holdout AUC {rows[-1]['holdout_auc']:.5f}  {secs:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(OUT_DIR / "model_comparison.csv", index=False)

    # xgboost
    t = time.time()
    xg = XGBClassifier(**best["xgboost"], **XGB_BASE)
    xg.fit(X_dev, y_dev)
    p = xg.predict_proba(X_hold)[:, 1]
    secs = time.time() - t
    rows.append(dict(model="XGBoost", **metric_row(y_hold_s, p), train_seconds=round(secs, 1),
                     size=f"{XGB_BASE['n_estimators']} trees"))
    details["xgboost"] = dict(params=best["xgboost"], n_estimators=XGB_BASE["n_estimators"],
                              train_seconds=round(secs, 1))
    print(f"xgb holdout AUC {rows[-1]['holdout_auc']:.5f}  {secs:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(OUT_DIR / "model_comparison.csv", index=False)

    # lightgbm: reuse the saved 5-fold boosters from 02_blackbox.py
    boosters = [lgb.Booster(model_file=str(MODEL_DIR / f"lgb_fold{k}.txt")) for k in range(N_FOLDS)]
    cols = boosters[0].feature_name()
    p = np.mean([b.predict(hold[cols]) for b in boosters], axis=0)  # category dtype, as trained
    bbm = json.loads((OUT_DIR / "blackbox_metrics.json").read_text())
    n_trees = sum(len(b.dump_model()["tree_info"]) for b in boosters)
    rows.append(dict(model="LightGBM (deployed black box)", **metric_row(y_hold_s, p),
                     train_seconds=float(bbm["runtime_s"]),
                     size=f"{n_trees} trees across 5 folds"))
    details["lightgbm"] = dict(
                               params={k: v for k, v in LGB_BASE.items() if k != "n_estimators"},
                               num_leaves=32, colsample_bytree=0.3, early_stopping_rounds=200,
                               oof_cv_auc=float(bbm["oof_auc"]), fold_auc=bbm["fold_auc"],
                               n_trees=int(n_trees), train_seconds=float(bbm["runtime_s"]),
                               note="5-fold boosters from 02_blackbox.py, reused unchanged")
    print(f"lgbm holdout AUC {rows[-1]['holdout_auc']:.5f}", flush=True)
    comp = pd.DataFrame(rows)
    comp.to_csv(OUT_DIR / "model_comparison.csv", index=False)

    logit_auc = float(comp.iloc[0]["holdout_auc"])
    best_row = comp.sort_values("holdout_auc", ascending=False).iloc[0]
    summary = {
        "logistic_holdout_auc": logit_auc,
        "best_black_box": best_row["model"],
        "best_black_box_auc": float(best_row["holdout_auc"]),
        "auc_gain_over_logistic": round(float(best_row["holdout_auc"]) - logit_auc, 5),
        "lift_over_logistic_pct": round((float(best_row["holdout_auc"]) - 0.5) / (logit_auc - 0.5) * 100 - 100, 1),
        "tuning_candidates": int(len(tuning)),
        "tuning_protocol": f"{TUNE_FOLDS}-fold CV on {TUNE_N:,} dev rows; holdout untouched",
        "best_params": best,
        "deployed_model": "LightGBM",
        "deployed_reason": "chosen in 02_blackbox.py: best CV AUC per unit of compute, "
                           "native NaN handling, and exact TreeSHAP support for the explanation layer",
        "total_runtime_s": round(time.time() - t_all),
    }
    details["summary"] = summary
    (OUT_DIR / "model_details.json").write_text(json.dumps(details, indent=2), encoding="utf-8")

    # ---------------------------------------------------------------- figure
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                         "savefig.facecolor": SURFACE, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
                         "text.color": INK, "axes.grid": True, "grid.color": GRID,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    labels = ["Logistic\n(interpretable)", "Random Forest", "XGBoost", "LightGBM\n(deployed)"]
    aucs = comp["holdout_auc"].values
    colors = [ORANGE] + [BLUE] * 3
    bars = ax.barh(labels[::-1], aucs[::-1], color=colors[::-1], height=0.6)
    for b, v in zip(bars, aucs[::-1]):
        ax.text(v + 0.0015, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=9.5, color=INK2)
    ax.set_xlim(0.70, max(aucs) + 0.012)
    ax.set_xlabel("Holdout ROC AUC (61,502 applicants)")
    gain = float(best_row["holdout_auc"]) - logit_auc
    ax.set_title(f"Top black boxes buy +{gain:.3f} AUC over a full logistic regression")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figures" / "fig7_model_comparison.png", dpi=150)
    print(comp.to_string(), flush=True)
    print(f"done in {time.time() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
