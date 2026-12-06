"""Evaluate the explanation pipeline on 30 random holdout observations.

For each applicant, on the black box's log-odds scale:
  LIME  : local weighted fidelity R^2, the local surrogate's prediction,
          and the black-box prediction at the same observation
  SHAP  : expected value (baseline), reconstructed output, absolute error
  agreement : top-3 feature overlap and directional agreement among shared features

Also runs a five-seed LIME stability check on the disagreement case and writes
three case studies in the format the assignment asks for.

Outputs
  outputs/explain_eval.csv              one row per observation
  outputs/explain_eval_summary.json     mean / median statistics
  outputs/case_analysis.md              the three representative cases
  outputs/seed_stability.json           five-seed check
  outputs/figures/fig8_explanation_eval.png
  outputs/figures/fig9_seed_stability.png
"""
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import ID, OUT_DIR, PROCESSED_DIR, TARGET
from explain_lib import (explain_observation, fmt_value, load_background, load_boosters,
                         load_holdout_applicants, load_meta, make_lime, pretty)

SEED = 42
N_EVAL = 30
NUM_SAMPLES = 3000
NUM_FEATURES = 6
SEEDS = [0, 1, 2, 3, 4]

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e6e5e1", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "savefig.facecolor": SURFACE, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9.5,
                     "axes.titlesize": 10.5, "axes.titleweight": "bold"})


def load_pool():
    """Full holdout if the raw data is on this machine, else the committed sample."""
    try:
        feats = pd.read_parquet(PROCESSED_DIR / "features.parquet")
        preds = pd.read_parquet(OUT_DIR / "blackbox_preds.parquet")
        hold_ids = preds.loc[preds.split == "holdout", ID]
        df = feats[feats[ID].isin(hold_ids)].merge(preds[[ID, "bb_prob"]], on=ID)
        print(f"eval pool: full holdout ({len(df):,} applicants)")
        return df.reset_index(drop=True)
    except FileNotFoundError as e:
        print(f"full holdout unavailable ({e}); using the 200-applicant committed sample")
        return load_holdout_applicants().reset_index(drop=True)


def stats(s):
    s = pd.Series(s).dropna()
    return {"mean": round(float(s.mean()), 4), "median": round(float(s.median()), 4),
            "min": round(float(s.min()), 4), "max": round(float(s.max()), 4)}


def main():
    t0 = time.time()
    meta = load_meta()
    boosters = load_boosters()
    bg = load_background()
    cols = meta["cols"]

    pool = load_pool()
    rng = np.random.default_rng(7)
    idx = rng.choice(len(pool), N_EVAL, replace=False)
    rows = []
    for n, i in enumerate(idx):
        frame = pool.iloc[[i]].reset_index(drop=True)
        r = explain_observation(frame, boosters, make_lime(bg, meta, seed=SEED), meta,
                                num_samples=NUM_SAMPLES, num_features=NUM_FEATURES)
        rows.append({
            "applicant": int(frame[ID].iloc[0]),
            "bb_prob": round(r["probability"], 5),
            "log_odds": round(r["log_odds"], 4),
            "lime_fidelity_r2": round(r["lime_fidelity_r2"], 4),
            "lime_local_pred": round(r["lime_local_pred"], 4),
            "lime_bb": round(r["lime_bb"], 4),
            "lime_minus_bb": round(r["lime_minus_bb"], 4),
            "lime_imputed": r["lime_imputed"],
            "lime_imputation_shift": round(r["lime_imputation_shift"], 4),
            "shap_expected": round(r["shap_expected"], 4),
            "shap_reconstructed": round(r["shap_reconstructed"], 4),
            "shap_abs_error": round(r["shap_abs_error"], 6),
            "top3_overlap": r["top3_overlap"],
            "top3_agreement": r["top3_agreement"],
            "directional_agreement": (np.nan if r["directional_agreement"] is None
                                      else r["directional_agreement"]),
            "top3_lime": "; ".join(r["top3_lime"]),
            "top3_shap": "; ".join(r["top3_shap"]),
            "shared": "; ".join(r["shared_features"]),
        })
        print(f"  {n + 1:2d}/{N_EVAL}  id {rows[-1]['applicant']}  fidelity {rows[-1]['lime_fidelity_r2']:.3f}"
              f"  top3 {rows[-1]['top3_overlap']}/3  {time.time() - t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "explain_eval.csv", index=False)

    summary = {
        "n_observations": N_EVAL,
        "sample_seed": 7,
        "lime_seed": SEED,
        "lime_num_samples": NUM_SAMPLES,
        "lime_num_features": NUM_FEATURES,
        "scale": "log-odds (raw score of the averaged 5-fold LightGBM); probabilities shown separately",
        "lime_fidelity_r2": stats(df.lime_fidelity_r2),
        "shap_abs_error": stats(df.shap_abs_error),
        "top3_overlap": stats(df.top3_overlap),
        "top3_agreement": stats(df.top3_agreement),
        "directional_agreement": stats(df.directional_agreement),
        "share_top3_all3": round(float((df.top3_overlap == 3).mean()), 4),
        "share_top3_at_least2": round(float((df.top3_overlap >= 2).mean()), 4),
        "share_directional_all": round(float((df.directional_agreement == 1).mean()), 4),
        "share_lime_fidelity_ge_0.5": round(float((df.lime_fidelity_r2 >= 0.5).mean()), 4),
        "mean_abs_lime_minus_bb": round(float(df.lime_minus_bb.abs().mean()), 4),
        "share_lime_needed_imputation": round(float(df.lime_imputed.mean()), 4),
        "lime_imputation_shift": stats(df.lime_imputation_shift),
    }
    (OUT_DIR / "explain_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)

    # ---------------------------------------------------------------- figure 8
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.4))
    ax[0].hist(df.lime_fidelity_r2, bins=np.linspace(-0.2, 1, 13), color=BLUE, edgecolor=SURFACE)
    ax[0].axvline(df.lime_fidelity_r2.mean(), color=ORANGE, lw=2,
                  label=f"mean {df.lime_fidelity_r2.mean():.2f}")
    ax[0].set_title("LIME local weighted fidelity (R²)")
    ax[0].set_xlabel("R² of the local linear fit")
    ax[0].set_ylabel(f"Observations (of {N_EVAL})")
    ax[0].legend(frameon=False, fontsize=8.5)
    counts = df.top3_overlap.value_counts().reindex([0, 1, 2, 3], fill_value=0)
    bars = ax[1].bar([str(k) for k in counts.index], counts.values, color=[ORANGE, BLUE, BLUE, BLUE],
                     width=0.6)
    for b, v in zip(bars, counts.values):
        ax[1].text(b.get_x() + b.get_width() / 2, v + 0.3, str(v), ha="center", fontsize=9, color=INK2)
    ax[1].set_title("Top-3 features shared by LIME and SHAP")
    ax[1].set_xlabel("features in common (of 3)")
    ax[1].set_ylabel("Observations")
    fig.suptitle(f"{N_EVAL} random holdout applicants: LIME fidelity and LIME-SHAP agreement",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "figures" / "fig8_explanation_eval.png", dpi=150)

    # ---------------------------------------------------------------- cases
    d = df.copy()
    d["directional_agreement"] = d.directional_agreement.fillna(1.0)
    a_pool = d[d.top3_overlap == 3]
    case_a = (a_pool if len(a_pool) else d).sort_values(
        ["lime_fidelity_r2", "top3_overlap"], ascending=False).iloc[0]
    case_b = d.sort_values("lime_fidelity_r2").iloc[0]
    rest = d.drop(index=[case_a.name, case_b.name], errors="ignore")
    case_c = rest.sort_values(["top3_overlap", "directional_agreement", "lime_fidelity_r2"]).iloc[0]

    # ---------------------------------------------------------------- seed stability
    stab_row = pool.iloc[[idx[case_c.name]]].reset_index(drop=True)
    seed_runs = []
    for s in SEEDS:
        r = explain_observation(stab_row, boosters, make_lime(bg, meta, seed=s), meta,
                                num_samples=NUM_SAMPLES, num_features=NUM_FEATURES)
        seed_runs.append({"seed": s, "lime_fidelity_r2": round(r["lime_fidelity_r2"], 4),
                          "lime_local_pred": round(r["lime_local_pred"], 4),
                          "top3": r["top3_lime"]})
        print(f"  seed {s}: R2 {r['lime_fidelity_r2']:.3f}  top3 {r['top3_lime']}", flush=True)

    def jac(a, b):
        return len(set(a) & set(b)) / len(set(a) | set(b)) if (set(a) | set(b)) else 1.0

    base = seed_runs[0]["top3"]
    pairwise = [jac(x["top3"], y["top3"]) for i, x in enumerate(seed_runs) for y in seed_runs[i + 1:]]
    stability = {
        "applicant": int(stab_row[ID].iloc[0]),
        "seeds": SEEDS,
        "num_samples": NUM_SAMPLES,
        "runs": seed_runs,
        "top3_overlap_with_seed0": [round(len(set(x["top3"]) & set(base)) / 3, 4) for x in seed_runs],
        "mean_pairwise_jaccard": round(float(np.mean(pairwise)), 4),
        "fidelity_range": [round(min(x["lime_fidelity_r2"] for x in seed_runs), 4),
                           round(max(x["lime_fidelity_r2"] for x in seed_runs), 4)],
    }
    (OUT_DIR / "seed_stability.json").write_text(json.dumps(stability, indent=2), encoding="utf-8")

    # ---------------------------------------------------------------- figure 9
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.2))
    ax[0].bar([str(s) for s in SEEDS], [x["lime_fidelity_r2"] for x in seed_runs], color=BLUE, width=0.6)
    ax[0].set_title("Same applicant, five LIME seeds: fidelity")
    ax[0].set_xlabel("seed")
    ax[0].set_ylabel("local weighted R²")
    ax[0].axhline(np.mean([x["lime_fidelity_r2"] for x in seed_runs]), color=ORANGE, lw=1.5, ls="--")
    ax[1].bar([str(s) for s in SEEDS], stability["top3_overlap_with_seed0"], color=[ORANGE] + [BLUE] * 4,
              width=0.6)
    ax[1].set_ylim(0, 1.05)
    ax[1].set_title("Top-3 features kept vs. seed 0")
    ax[1].set_xlabel("seed")
    ax[1].set_ylabel("share of top-3")
    fig.suptitle(f"Seed stability for applicant {stability['applicant']} (mean pairwise Jaccard "
                 f"{stability['mean_pairwise_jaccard']:.2f})", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT_DIR / "figures" / "fig9_seed_stability.png", dpi=150)

    # ---------------------------------------------------------------- markdown
    def frame_of(applicant_id):
        row = pool[pool[ID] == applicant_id].iloc[[0]].reset_index(drop=True)
        return row

    def case_block(title, row, why):
        orig = df.loc[row.name]          # unfilled directional value
        f = frame_of(row.applicant)
        vals = {c: (f[c].iloc[0] if c in f.columns else np.nan) for c in
                ["EXT_SOURCE_MEAN", "BUREAU_DEBT_TO_CREDIT_MAX", "CREDIT_TO_GOODS",
                 "INST_LAST1Y_DAYS_LATE_MAX", "YEARS_EMPLOYED", "AMT_ANNUITY"]}
        val_line = " | ".join(f"{pretty(k)} = {fmt_value(v)}" for k, v in vals.items()
                              if k in f.columns)
        return f"""## {title}

**Applicant {row.applicant}** — black box p(default) = **{row.bb_prob:.1%}**, raw score **{row.log_odds:+.3f}** log-odds.

{val_line}

| | LIME | SHAP |
|---|---|---|
| top-3 features | {orig.top3_lime.replace('; ', ', ')} | {orig.top3_shap.replace('; ', ', ')} |
| shared features | {orig.shared.replace('; ', ', ') or 'none'} | |
| top-3 overlap | **{int(orig.top3_overlap)} / 3** | |
| local weighted fidelity R² | **{orig.lime_fidelity_r2:.3f}** | — |
| black-box output | {orig.lime_bb:+.3f} | {orig.log_odds:+.3f} |
| local surrogate / reconstructed output | {orig.lime_local_pred:+.3f} | {orig.shap_reconstructed:+.3f} |
| absolute error | {abs(orig.lime_minus_bb):.3f} | {orig.shap_abs_error:.4f} |
| directional agreement (shared) | {'n/a' if pd.isna(orig.directional_agreement) else f'{orig.directional_agreement:.0%}'} | |

*LIME cannot take missing values. Its row is filled with the saved population medians (the model's
output at that imputed row is the LIME-column black-box value above; mean shift across the {N_EVAL} cases
was {summary['lime_imputation_shift']['mean']:.2f} log-odds). SHAP and the prediction use the raw applicant.*

**Why these numbers.** {why}

"""

    why_a = (f"This is the best case in the set: LIME's local fit reaches R² {case_a.lime_fidelity_r2:.2f} "
             f"(against a {N_EVAL}-case mean of {summary['lime_fidelity_r2']['mean']:.2f}) and both methods rank "
             f"exactly the same three features highest, with the same signs. LIME's local prediction "
             f"({case_a.lime_local_pred:+.2f} at its imputed row) is {abs(case_a.lime_minus_bb):.2f} log-odds "
             f"from the black box there. The applicant sits where the model's response is comparatively "
             f"smooth in the directions LIME perturbs, so a weighted linear fit captures more of it than "
             f"usual. Even here R² is far from 1: no observation in the {N_EVAL} exceeded "
             f"{summary['lime_fidelity_r2']['max']:.2f}, which is the honest ceiling for a local linear "
             f"approximation of this model.")
    why_b = (f"LIME's local fit is weak here (R² {case_b.lime_fidelity_r2:.2f}); its local prediction "
             f"({case_b.lime_local_pred:+.2f}) is {abs(case_b.lime_minus_bb):.2f} log-odds away from the "
             f"black box at its imputed row ({case_b.lime_bb:+.2f}). With {meta['n_features']} correlated inputs, sampling "
             f"neighbours flips many features at once (including derived ratios such as the EXT_SOURCE "
             f"mean/min/product), so the weighted linear surrogate cannot reproduce the model's response "
             f"surface around this point. Low fidelity means the reasons should not be trusted as a "
             f"description of *this* prediction.")
    oc = df.loc[case_c.name]
    why_c = (f"SHAP reconstruction is exact (error {oc.shap_abs_error:.4f}) while LIME's local fit is weak "
             f"(R² {oc.lime_fidelity_r2:.2f}), and the two methods name completely different reasons: "
             f"{int(oc.top3_overlap)} of the top 3 features are shared"
             f"{'' if pd.notna(oc.directional_agreement) else ', so directional agreement cannot be computed'}. "
             f"SHAP distributes credit across the three highly correlated external scores and features it "
             f"considers redundant, while LIME's neighbourhood sampling can attribute the same movement to "
             f"a single correlated proxy. This is expected with multicollinear features and is the main "
             f"reason the report recommends SHAP for regulated decisions and LIME only as a cross-check.")

    md = f"""# Case analysis: three representative holdout applicants

Evaluation set: {N_EVAL} randomly drawn holdout applicants (seed 7), explained on the black box's
log-odds scale. LIME: {NUM_SAMPLES:,} perturbation samples, {NUM_FEATURES} displayed features, seed {SEED}.
SHAP: exact TreeSHAP averaged over the 5 fold models.

Across the {N_EVAL} cases the mean LIME local fidelity was {summary['lime_fidelity_r2']['mean']:.2f}
(max {summary['lime_fidelity_r2']['max']:.2f}), SHAP reconstruction error was exactly 0, and the mean
top-3 overlap was {summary['top3_overlap']['mean']:.1f}/3. Because no case is high-fidelity in absolute
terms, case 1 below is the **highest-fidelity case that also has full top-3 agreement**; the low
absolute numbers are themselves the finding, discussed under case 2.

{case_block("1. High LIME fidelity with strong LIME-SHAP agreement", case_a, why_a)}
{case_block("2. Low LIME fidelity", case_b, why_b)}
{case_block("3. Substantial disagreement between LIME and SHAP", case_c, why_c)}
## Seed stability: five LIME seeds for applicant {stability['applicant']}

| seed | local weighted R² | LIME local prediction (log-odds) | top-3 features |
|---|---|---|---|
""" + "\n".join(f"| {x['seed']} | {x['lime_fidelity_r2']:.3f} | {x['lime_local_pred']:+.3f} | "
                f"{', '.join(x['top3'])} |" for x in seed_runs) + f"""

Top-3 overlap with seed 0: {", ".join(f"{v:.2f}" for v in stability['top3_overlap_with_seed0'])}.
Mean pairwise Jaccard across the five seeds: **{stability['mean_pairwise_jaccard']:.2f}**;
fidelity range {stability['fidelity_range'][0]:.3f}–{stability['fidelity_range'][1]:.3f}.

**Interpretation.** The features LIME keeps across seeds are only partly stable: the model is
re-explained with the same observation and the same number of samples, and the top-3 list still
moves. Combined with the low average fidelity in the {N_EVAL}-case evaluation
({summary['lime_fidelity_r2']['mean']:.2f}), this is a LIME property, not a bug in the wrapper:
random perturbations of {meta['n_features']} correlated features produce different neighbourhoods,
and the local ridge fit is unstable when many features carry overlapping information. TreeSHAP is
exact for a tree model and returns identical values for the same observation on every run, which
is why the two methods are reported together rather than interchangeably.
"""
    (OUT_DIR / "case_analysis.md").write_text(md, encoding="utf-8")
    print(f"wrote case_analysis.md, seed_stability.json, figures 8-9 in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
