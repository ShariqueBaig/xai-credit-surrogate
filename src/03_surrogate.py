"""Global surrogates of the LightGBM black box.

The surrogate's target is the black box's log-odds (logit of bb_prob), NOT the true label.
Trained on dev rows (black-box OOF predictions), evaluated on the untouched holdout.

Surrogate families
  1. Decision tree, depth 1..8                      -> fidelity vs. depth curve
  2. Points scorecard with k = 1..15 binned features -> fidelity vs. #features curve
  Baseline: the same tree / scorecard fitted directly on the true label ("direct").

Metrics (holdout)
  fidelity_r2        R^2 between surrogate logit and black-box logit
  fidelity_spearman  rank correlation with the black box
  decision_agreement share of applicants given the same accept/decline decision
                     when both models decline their riskiest DECLINE_RATE share
                     (inflated: two random models already agree ~82% at a 10% policy)
  decline_overlap    share of the black box's declines the surrogate also declines (headline)
  NB: fidelity_r2 is only meaningful for surrogate_* rows; direct_* models predict the true-label
      scale, so compare them with fidelity_spearman / decline_overlap instead.
  auc_true           AUC against the real default label (accuracy)
"""
import json
import pickle

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text

from config import ID, MODEL_DIR, OUT_DIR, PROCESSED_DIR, SEED, TARGET

DECLINE_RATE = 0.10       # policy: decline the riskiest 10% of applicants
MIN_LEAF = 0.005          # tree leaves hold >= 0.5% of applicants (~1,200 people)
N_CANDIDATES = 40         # scorecard forward selection pool (top black-box features)
MAX_CARD_FEATURES = 15
PDO, BASE_SCORE, BASE_ODDS = 20, 600, 50   # 600 points = 50:1 good:bad, +20 pts halves risk


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ---------------------------------------------------------------- data
def load():
    feats = pd.read_parquet(PROCESSED_DIR / "features.parquet")
    preds = pd.read_parquet(OUT_DIR / "blackbox_preds.parquet")
    df = feats.merge(preds[[ID, "split", "bb_prob"]], on=ID)
    df["bb_logit"] = logit(df["bb_prob"])

    # Surrogates need plain numeric inputs: one-hot categoricals (levels with >=1% share)
    cats = df.select_dtypes("category").columns
    dummies = []
    for c in cats:
        share = df[c].value_counts(normalize=True)
        for lvl in share[share >= 0.01].index:
            dummies.append((df[c] == lvl).astype("float32").rename(f"{c}={lvl}"))
    df = pd.concat([df.drop(columns=cats)] + dummies, axis=1)
    X_cols = [c for c in df.columns if c not in (ID, TARGET, "split", "bb_prob", "bb_logit")]
    return df[df.split == "dev"], df[df.split == "holdout"], X_cols


def evaluate(name, complexity, s_logit, hold):
    bb = hold["bb_logit"].values
    k = int(round(DECLINE_RATE * len(hold)))
    bb_decl = np.zeros(len(hold), bool); bb_decl[np.argsort(-bb)[:k]] = True
    s_decl = np.zeros(len(hold), bool); s_decl[np.argsort(-s_logit)[:k]] = True
    return dict(
        model=name, complexity=complexity,
        fidelity_r2=r2_score(bb, s_logit),
        fidelity_spearman=spearmanr(bb, s_logit).statistic,
        decision_agreement=(bb_decl == s_decl).mean(),
        decline_overlap=(bb_decl & s_decl).sum() / k,
        auc_true=roc_auc_score(hold[TARGET], s_logit),
    )


# ---------------------------------------------------------------- trees
def tree_curve(dev, hold, X):
    rows, trees = [], {}
    leaf = int(MIN_LEAF * len(dev))
    for d in range(1, 9):
        t = DecisionTreeRegressor(max_depth=d, min_samples_leaf=leaf, random_state=SEED)
        t.fit(dev[X], dev["bb_logit"])
        rows.append(evaluate("surrogate_tree", d, t.predict(hold[X]), hold) | {"n_leaves": t.get_n_leaves()})
        trees[d] = t
        direct = DecisionTreeClassifier(max_depth=d, min_samples_leaf=leaf, random_state=SEED)
        direct.fit(dev[X], dev[TARGET])
        rows.append(evaluate("direct_tree", d, logit(direct.predict_proba(hold[X])[:, 1]), hold)
                    | {"n_leaves": direct.get_n_leaves()})
    return rows, trees


# ---------------------------------------------------------------- scorecard
class Binner:
    """Supervised binning of one feature: <=5 intervals from a small tree on the bb logit,
    plus a separate 'missing' bin."""

    def __init__(self, col):
        self.col = col

    def fit(self, x, y):
        m = x.notna().values
        if x[m].nunique() <= 2:                       # binary / one-hot feature
            self.edges = np.array([0.5]) if set(x[m].unique()) <= {0, 1} else np.array([x[m].median()])
        else:
            # Monotone bins (scorecard convention): direction from the rank correlation with risk
            rho = spearmanr(x[m].values, y[m]).statistic
            t = DecisionTreeRegressor(max_leaf_nodes=5, min_samples_leaf=int(0.05 * m.sum()),
                                      monotonic_cst=[1 if rho >= 0 else -1],
                                      random_state=SEED).fit(x[m].values.reshape(-1, 1), y[m])
            self.edges = np.sort(t.tree_.threshold[t.tree_.feature >= 0])
        self.has_missing = (~m).mean() > 0.001
        return self

    def labels(self):
        e = self.edges
        labs = [f"< {e[0]:.4g}"] + [f"{e[i]:.4g} to < {e[i+1]:.4g}" for i in range(len(e) - 1)] + [f">= {e[-1]:.4g}"]
        return labs + (["missing"] if self.has_missing else [])

    def transform(self, x):
        idx = np.searchsorted(self.edges, x.values, side="right")
        n = len(self.edges) + 1
        if self.has_missing:
            idx = np.where(x.isna().values, n, idx)
        else:
            idx = np.where(x.isna().values, 0, idx)   # rare missing -> first bin
        out = np.zeros((len(x), n + self.has_missing), np.float32)
        out[np.arange(len(x)), idx] = 1
        return out[:, 1:]                             # drop first bin = reference (0 points)


def fit_card(feats, binners, dev, y, kind):
    Xd = np.hstack([binners[f].transform(dev[f]) for f in feats])
    if kind == "surrogate":
        return LinearRegression().fit(Xd, y)
    return LogisticRegression(C=1.0, max_iter=2000).fit(Xd, y)


def predict_card(model, feats, binners, df, kind):
    X = np.hstack([binners[f].transform(df[f]) for f in feats])
    return model.predict(X) if kind == "surrogate" else model.decision_function(X)


def forward_select(dev, hold, candidates, binners, kind):
    y = dev["bb_logit"].values if kind == "surrogate" else dev[TARGET].values
    # Selection uses a 50k sample of dev for speed; scoring on the full holdout.
    samp = dev.sample(min(50_000, len(dev)), random_state=SEED)
    ys = samp["bb_logit"].values if kind == "surrogate" else samp[TARGET].values
    chosen, rows, models = [], [], {}
    for k in range(1, MAX_CARD_FEATURES + 1):
        best, best_score = None, -np.inf
        for f in candidates:
            if f in chosen:
                continue
            m = fit_card(chosen + [f], binners, samp, ys, kind)
            p = predict_card(m, chosen + [f], binners, samp, kind)
            score = r2_score(ys, p) if kind == "surrogate" else roc_auc_score(ys, p)
            if score > best_score:
                best, best_score = f, score
        chosen.append(best)
        m = fit_card(chosen, binners, dev, y, kind)
        rows.append(evaluate(f"{kind}_scorecard", k, predict_card(m, chosen, binners, hold, kind), hold)
                    | {"added_feature": best})
        models[k] = (list(chosen), m)
        print(f"  {kind} card k={k:2d} +{best:40s} fidelity_r2={rows[-1]['fidelity_r2']:.3f} "
              f"auc_true={rows[-1]['auc_true']:.4f}")
    return rows, models


def points_table(feats, model, binners):
    """Turn the linear surrogate on log-odds into integer points (higher score = safer).

    score = BASE_SCORE + factor * (ref_logit - logit_hat), factor = PDO / ln 2.
    Each feature's raw points r = -factor * coef are shifted so its worst bin scores 0;
    the shifts are folded into the base points.
    """
    factor = PDO / np.log(2)
    ref_logit = -np.log(BASE_ODDS)
    rows, j = [], 0
    for f in feats:
        labs = binners[f].labels()
        coefs = np.r_[0.0, model.coef_[j:j + len(labs) - 1]]
        j += len(labs) - 1
        for lab, c in zip(labs, coefs):
            rows.append(dict(feature=f, bin=lab, logit_coef=c, raw_points=-factor * c))
    tab = pd.DataFrame(rows)
    mins = tab.groupby("feature")["raw_points"].transform("min")
    tab["points"] = (tab["raw_points"] - mins).round().astype(int)
    base = BASE_SCORE + factor * (ref_logit - model.intercept_) + tab.groupby("feature")["raw_points"].min().sum()
    return tab.drop(columns="raw_points"), int(round(base))


def score_points(df, feats, tab, base, binners):
    """Total integer score using only the printed points table (what a loan officer would do)."""
    total = np.full(len(df), base, float)
    for f in feats:
        pts = tab[tab.feature == f]["points"].values
        onehot = binners[f].transform(df[f])
        idx = np.where(onehot.any(1), onehot.argmax(1) + 1, 0)
        total += pts[idx]
    return total


def main():
    dev, hold, X = load()
    print(f"dev {dev.shape}, holdout {hold.shape}, surrogate inputs {len(X)}")

    tree_rows, trees = tree_curve(dev, hold, X)
    for r in tree_rows:
        print(f"  {r['model']:15s} depth={r['complexity']} leaves={r['n_leaves']:3d} "
              f"fid_r2={r['fidelity_r2']:.3f} agree={r['decision_agreement']:.3f} auc={r['auc_true']:.4f}")

    imp = pd.read_csv(OUT_DIR / "blackbox_importance.csv", index_col=0)["gain"]
    raw_cands = [f for f in imp.index if f in X][:N_CANDIDATES]
    # also allow any one-hot level of a top categorical
    cands = raw_cands + [c for c in X if "=" in c and c.split("=")[0] in imp.index[:N_CANDIDATES]]
    binners = {f: Binner(f).fit(dev[f], dev["bb_logit"]) for f in cands}

    card_rows, cards = forward_select(dev, hold, cands, binners, "surrogate")
    direct_rows, _ = forward_select(dev, hold, cands, binners, "direct")

    bb_row = evaluate("black_box_lightgbm", None, hold["bb_logit"].values, hold)
    curve = pd.DataFrame([bb_row] + tree_rows + card_rows + direct_rows)
    curve.to_csv(OUT_DIR / "surrogate_curve.csv", index=False)

    # Save chosen artefacts: depth-3 tree, 6-feature scorecard (good readability point)
    (OUT_DIR / "surrogate_tree_depth3.txt").write_text(
        export_text(trees[3], feature_names=X, decimals=3))
    feats6, m6 = cards[6]
    tab, base = points_table(feats6, m6, binners)
    tab.to_csv(OUT_DIR / "scorecard_6.csv", index=False)
    # Check: the rounded, printable card should behave like the fitted one (score is inverse risk)
    pts = score_points(hold, feats6, tab, base, binners)
    pts_logit = -np.log(BASE_ODDS) - (pts - BASE_SCORE) * np.log(2) / PDO   # back to log-odds
    card_check = evaluate("printed_scorecard_6", 6, pts_logit, hold)
    print("printed 6-feature card:", {k: round(v, 4) for k, v in card_check.items() if isinstance(v, float)})
    (OUT_DIR / "scorecard_6_base.json").write_text(json.dumps(
        {"base_points": base, "features": feats6,
         "printed_card_metrics": {k: float(v) for k, v in card_check.items() if isinstance(v, float)}},
        indent=2))
    with open(MODEL_DIR / "surrogates.pkl", "wb") as fh:
        pickle.dump({"trees": trees, "cards": cards, "binners": binners, "X": X}, fh)
    print(tab.to_string())
    print("base points", base)


if __name__ == "__main__":
    main()
