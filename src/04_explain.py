"""Explain and sanity-check: SHAP on the black box vs. what the surrogates use, figures,
and local (per-applicant) explanations.

Outputs (outputs/ and outputs/figures/):
  shap_importance.csv, local_explanations.md,
  fig1_fidelity_curve.png, fig2_accuracy_curve.png, fig3_shap_vs_surrogate.png,
  fig4_tree_depth3.png, fig5_scorecard_vs_shap.png
"""
import json
import pickle

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import plot_tree

from config import FIG_DIR, ID, MODEL_DIR, N_FOLDS, OUT_DIR, PROCESSED_DIR, SEED, TARGET

# Reference palette (dataviz skill): slot 1 blue, slot 2 orange, chrome inks.
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e6e5e1", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "lines.linewidth": 2,
})

N_SHAP = 20_000


def load():
    feats = pd.read_parquet(PROCESSED_DIR / "features.parquet")
    preds = pd.read_parquet(OUT_DIR / "blackbox_preds.parquet")
    hold_ids = preds.loc[preds.split == "holdout", ID]
    hold = feats[feats[ID].isin(hold_ids)].merge(preds[[ID, "bb_prob"]], on=ID)
    # surrogates.pkl was written by `python 03_surrogate.py`, so Binner is pickled as __main__.Binner
    import sys
    from importlib import import_module
    sys.modules["__main__"].Binner = import_module("03_surrogate").Binner
    with open(MODEL_DIR / "surrogates.pkl", "rb") as fh:
        sur = pickle.load(fh)
    return hold, sur


def shap_values(hold):
    """LightGBM's exact TreeSHAP (pred_contrib), averaged across the 5 fold models."""
    boosters = [lgb.Booster(model_file=str(MODEL_DIR / f"lgb_fold{k}.txt")) for k in range(N_FOLDS)]
    cols = boosters[0].feature_name()
    samp = hold.sample(min(N_SHAP, len(hold)), random_state=SEED)
    contrib = sum(b.predict(samp[cols], pred_contrib=True) for b in boosters) / N_FOLDS
    shap = pd.DataFrame(contrib[:, :-1], columns=cols, index=samp.index)
    return samp, shap


def surrogate_inputs(df, X):
    """Recreate the one-hot columns the surrogates were trained on."""
    out = df.copy()
    for c in X:
        if "=" in c:
            base, lvl = c.split("=", 1)
            out[c] = (out[base].astype(str) == lvl).astype("float32")
    return out


# ---------------------------------------------------------------- figures
def fig_curves(curve):
    bb = curve[curve.model == "black_box_lightgbm"].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, fam, xlab in [(axes[0], "tree", "Tree depth"), (axes[1], "scorecard", "Features on the scorecard")]:
        s = curve[curve.model == f"surrogate_{fam}"]
        ax.plot(s.complexity, s.fidelity_r2, color=BLUE, marker="o", ms=5, label="Fidelity R² (log-odds)")
        ax.plot(s.complexity, s.decline_overlap, color=ORANGE, marker="s", ms=5,
                label="Overlap of declined applicants (10% policy)")
        ax.set_xlabel(xlab); ax.set_ylim(0, 1.02)
        ax.set_title(f"Surrogate {fam}: fidelity to the black box", loc="left")
    axes[0].set_ylabel("Agreement with black box (holdout)")
    axes[1].legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig1_fidelity_curve.png", dpi=180); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, fam, xlab in [(axes[0], "tree", "Tree depth"), (axes[1], "scorecard", "Features on the scorecard")]:
        s = curve[curve.model == f"surrogate_{fam}"]
        d = curve[curve.model == f"direct_{fam}"]
        ax.axhline(bb.auc_true, color=MUTED, ls="--", lw=1.5)
        ax.text(s.complexity.max(), bb.auc_true + 0.004, f"black box {bb.auc_true:.3f}",
                ha="right", va="bottom", color=INK2, fontsize=9)
        ax.plot(s.complexity, s.auc_true, color=BLUE, marker="o", ms=5, label="Surrogate (learns the black box)")
        ax.plot(d.complexity, d.auc_true, color=ORANGE, marker="s", ms=5, label="Direct (learns true labels)")
        ax.set_xlabel(xlab); ax.set_title(f"{fam.capitalize()}: accuracy on real defaults", loc="left")
    axes[0].set_ylabel("ROC-AUC vs. true default (holdout)")
    axes[1].legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig2_accuracy_curve.png", dpi=180); plt.close(fig)


def fig_shap_bar(shap_imp, used):
    top = shap_imp.head(15)[::-1]
    colors = [BLUE if f in used else "#c9c8c3" for f in top.index]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.barh(top.index, top.values, color=colors, height=0.7)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean |SHAP| (log-odds), black box, holdout sample")
    ax.set_title("Black-box importance (blue = used by a surrogate)", loc="left")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig3_shap_vs_surrogate.png", dpi=180); plt.close(fig)


def fig_tree(tree, X):
    fig, ax = plt.subplots(figsize=(18, 7))
    anns = plot_tree(tree, feature_names=X, filled=False, impurity=False, proportion=True,
                     precision=2, fontsize=9, ax=ax, rounded=True)
    for a in anns:                      # add readable default probability under each log-odds value
        txt = a.get_text()
        if "value = " in txt:
            v = float(txt.split("value = ")[1].split("\n")[0])
            a.set_text(f"{txt}\np(default) = {100 / (1 + np.exp(-v)):.1f}%")
    ax.set_title("Depth-3 surrogate tree (value = black-box log-odds; p(default) shown below it)", loc="left")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig4_tree_depth3.png", dpi=160); plt.close(fig)


def fig_card_vs_shap(samp_x, shap, feats, model, binners):
    n = len(feats)
    ncol = 3
    fig, axes = plt.subplots(int(np.ceil(n / ncol)), ncol, figsize=(12, 3.3 * np.ceil(n / ncol)))
    j = 0
    for ax, f in zip(axes.flat, feats):
        k = binners[f].transform(samp_x[f]).shape[1]
        coefs = np.r_[0.0, model.coef_[j:j + k]]; j += k
        onehot = binners[f].transform(samp_x[f])
        idx = np.where(onehot.any(1), onehot.argmax(1) + 1, 0)
        card = coefs[idx]
        x = samp_x[f].values.astype(float)
        if f in shap.columns:
            sv = shap[f].values
        else:                                   # one-hot level of a categorical: SHAP lives on the base column
            sv = shap[f.split("=")[0]].values
        card = card - card.mean() + sv.mean()
        if set(np.unique(x[~np.isnan(x)])) <= {0.0, 1.0}:          # yes/no feature: strip plot
            rng = np.random.default_rng(SEED)
            for lvl in (0, 1):
                sel = x == lvl
                ax.scatter(lvl + rng.uniform(-0.15, 0.15, sel.sum()), sv[sel], s=4,
                           color="#c9c8c3", alpha=0.5, lw=0)
                ax.hlines(card[sel].mean(), lvl - 0.3, lvl + 0.3, color=BLUE, lw=2.5)
            ax.set_xticks([0, 1], ["no", "yes"]); ax.set_xlim(-0.6, 1.6)
            ax.set_title(f, loc="left", fontsize=9); ax.set_ylabel("log-odds of default", fontsize=8)
            continue
        m = ~np.isnan(x)
        lo, hi = np.nanpercentile(x, [1, 99])
        sel = m & (x >= lo) & (x <= hi)
        ax.scatter(x[sel], sv[sel], s=4, color="#c9c8c3", alpha=0.5, lw=0, label="Black-box SHAP")
        order = np.argsort(x[sel])
        ax.plot(x[sel][order], card[sel][order], color=BLUE, lw=2, drawstyle="steps-post",
                label="Scorecard contribution")
        ax.set_title(f, loc="left", fontsize=9)
        ax.set_ylabel("log-odds of default", fontsize=8)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    axes.flat[0].legend(frameon=False, fontsize=8, markerscale=3)
    fig.suptitle("Does the scorecard tell the same story as the black box? (holdout sample)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig5_scorecard_vs_shap.png", dpi=170); plt.close(fig)


# ---------------------------------------------------------------- local explanations
def local_md(samp, samp_x, shap, sur, feats6, tab, base):
    from importlib import import_module
    s3 = import_module("03_surrogate")
    binners, tree3 = sur["binners"], sur["trees"][3]
    X = sur["X"]
    pts = s3.score_points(samp_x, feats6, tab, base, binners)
    thr_bb = samp["bb_prob"].quantile(0.90)
    thr_pts = np.quantile(pts, 0.10)
    bb_decl = samp["bb_prob"].values >= thr_bb
    card_decl = pts <= thr_pts

    picks = {
        "Declined by both": np.where(bb_decl & card_decl)[0],
        "Declined by black box, approved by scorecard (disagreement)": np.where(bb_decl & ~card_decl)[0],
        "Approved by both": np.where(~bb_decl & ~card_decl)[0],
    }
    rng = np.random.default_rng(SEED)
    lines = ["# Local explanations: three holdout applicants\n",
             f"Policy: decline the riskiest 10%. Black-box cut-off p(default) >= {thr_bb:.3f}; "
             f"scorecard cut-off <= {thr_pts:.0f} points.\n"]
    for title, pool in picks.items():
        if len(pool) == 0:
            continue
        i = rng.choice(pool)
        row, rx = samp.iloc[i], samp_x.iloc[[i]]
        lines.append(f"\n## {title}\n")
        lines.append(f"- Applicant `{int(row[ID])}`, actually defaulted: **{'yes' if row[TARGET] == 1 else 'no'}**")
        lines.append(f"- Black box p(default) = **{row['bb_prob']:.3f}**; scorecard = **{pts[i]:.0f} points**\n")
        sv = shap.iloc[i].sort_values(key=np.abs, ascending=False).head(5)
        lines.append("**Black box, top SHAP reasons** (+ raises risk):\n")
        lines.append("| feature | value | SHAP (log-odds) |\n|---|---|---|")
        for f, v in sv.items():
            val = row[f]
            val = f"{float(val):.4g}" if isinstance(val, (float, np.floating)) else val
            lines.append(f"| {f} | {val} | {v:+.3f} |")
        lines.append("\n**Scorecard, points per line** (max = best possible on that line):\n")
        lines.append("| feature | value | bin | points | max |\n|---|---|---|---|---|")
        for f in feats6:
            ft = tab[tab.feature == f]
            oh = binners[f].transform(rx[f])
            b = int(oh.argmax(1)[0] + 1) if oh.any() else 0
            val = rx[f].iloc[0]
            lines.append(f"| {f} | {round(float(val), 4) if pd.notna(val) else 'missing'} | "
                         f"{ft['bin'].iloc[b]} | {ft['points'].iloc[b]} | {ft['points'].max()} |")
        # Tree path
        node_ids = tree3.decision_path(rx[X].values.astype(np.float32)).indices
        tr = tree3.tree_
        path = []
        for n in node_ids:
            if tr.feature[n] >= 0:
                f, t = X[tr.feature[n]], tr.threshold[n]
                v = rx[f].iloc[0]
                go_left = (v <= t) if pd.notna(v) else bool(tr.missing_go_to_left[n])
                path.append(f"{f} {'<=' if go_left else '>'} {t:.3g}")
        leaf_logit = tr.value[node_ids[-1]][0][0]
        lines.append(f"\n**Depth-3 tree path:** {'  →  '.join(path)}  ⇒ predicted p(default) "
                     f"{1 / (1 + np.exp(-leaf_logit)):.3f}\n")
    (OUT_DIR / "local_explanations.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    hold, sur = load()
    curve = pd.read_csv(OUT_DIR / "surrogate_curve.csv")
    fig_curves(curve)

    samp, shap = shap_values(hold)
    shap_imp = shap.abs().mean().sort_values(ascending=False)
    shap_imp.rename("mean_abs_shap").to_csv(OUT_DIR / "shap_importance.csv")

    meta = json.loads((OUT_DIR / "scorecard_6_base.json").read_text())
    feats6 = meta["features"]
    tree3 = sur["trees"][3]
    X = sur["X"]
    tree_feats = {X[i] for i in tree3.tree_.feature if i >= 0}
    used = {f.split("=")[0] for f in set(feats6) | tree_feats}
    fig_shap_bar(shap_imp, used)
    fig_tree(tree3, X)

    samp_x = surrogate_inputs(samp, X)
    _, m6 = sur["cards"][6]
    fig_card_vs_shap(samp_x, shap, feats6, m6, sur["binners"])

    tab = pd.read_csv(OUT_DIR / "scorecard_6.csv")
    local_md(samp, samp_x, shap, sur, feats6, tab, meta["base_points"])

    top10 = list(shap_imp.index[:10])
    summary = {
        "shap_top10": top10,
        "tree_depth3_features": sorted(tree_feats),
        "scorecard6_features": feats6,
        "share_of_total_abs_shap_in_top10": float(shap_imp.head(10).sum() / shap_imp.sum()),
        "share_of_total_abs_shap_in_surrogate_feats":
            float(shap_imp[[f for f in shap_imp.index if f in used]].sum() / shap_imp.sum()),
    }
    (OUT_DIR / "explain_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
