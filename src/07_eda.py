"""Exploratory data analysis for the Home Credit assignment.

Uses the raw application table (for features as an applicant sees them) plus the
engineered matrix (for missingness after the 7-table join).

Outputs:
  outputs/eda_summary.json          headline EDA numbers used in the report
  outputs/figures/fig6_eda.png      four panels: class balance, missingness,
                                    EXT_SOURCE_2 by outcome, default rate by education
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import DATA_DIR, FIG_DIR, OUT_DIR, PROCESSED_DIR, TARGET

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e6e5e1", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9.5,
    "axes.titlesize": 10.5, "axes.titleweight": "bold",
})


def main():
    raw = pd.read_csv(DATA_DIR / "application_train.csv")
    feats = pd.read_parquet(PROCESSED_DIR / "features.parquet")
    print(f"raw {raw.shape}, engineered {feats.shape}")

    y = raw[TARGET]
    out = {
        "n_applicants": int(len(raw)),
        "n_raw_columns": int(raw.shape[1]),
        "n_engineered_features": int(feats.shape[1] - 2),
        "default_rate": round(float(y.mean()), 5),
        "n_defaults": int(y.sum()),
        "n_rows_dropped_gender_xna": int(307511 - feats.shape[0]),
    }

    # ---- missingness on the engineered matrix (top 15)
    miss = feats.drop(columns=[TARGET]).isna().mean().sort_values(ascending=False)
    out["top_missing_features"] = [{"feature": f, "share_missing": round(float(v), 4)}
                                   for f, v in miss.head(15).items()]
    out["features_over_50pct_missing"] = int((miss > 0.5).sum())
    out["mean_feature_missingness"] = round(float(miss.mean()), 4)

    # ---- key numeric distributions by outcome
    keys = ["EXT_SOURCE_2", "EXT_SOURCE_3", "AMT_CREDIT", "AMT_INCOME_TOTAL",
            "DAYS_BIRTH", "AMT_ANNUITY", "CREDIT_TO_GOODS"]
    out["key_numeric"] = {}
    for c in keys:
        if c in raw.columns:
            s = raw.groupby(TARGET)[c].median()
            out["key_numeric"][c] = {"median_repaid": round(float(s.get(0, np.nan)), 4),
                                     "median_defaulted": round(float(s.get(1, np.nan)), 4)}

    # ---- categorical default rates
    for c in ["CODE_GENDER", "NAME_EDUCATION_TYPE", "NAME_INCOME_TYPE"]:
        g = raw.groupby(c, observed=True)[TARGET].agg(["mean", "size"])
        out[f"default_by_{c}"] = {str(k): {"rate": round(float(r["mean"]), 4), "n": int(r["size"])}
                                  for k, r in g.iterrows()}

    # ---- strongest single-feature associations (point-biserial on a 60k sample)
    num = [c for c in raw.select_dtypes("number").columns if c not in ("SK_ID_CURR", TARGET)]
    samp = raw.sample(60_000, random_state=42)
    corr = samp[num].corrwith(samp[TARGET], method="spearman").abs().dropna().sort_values(ascending=False)
    out["top_spearman_with_target"] = [{"feature": f, "abs_spearman": round(float(v), 4)}
                                       for f, v in corr.head(15).items()]

    (OUT_DIR / "eda_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # ---------------------------------------------------------------- figure
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.4))

    # 1 class balance
    a = ax[0, 0]
    vals = y.value_counts().sort_index()
    bars = a.bar(["Repaid", "Defaulted"], vals.values, color=[BLUE, ORANGE], width=0.55)
    for b, v in zip(bars, vals.values):
        a.text(b.get_x() + b.get_width() / 2, v * 1.02, f"{v:,}\n({v / len(y):.1%})",
               ha="center", va="bottom", fontsize=9, color=INK2)
    a.set_ylim(0, vals.max() * 1.18)
    a.set_title("1. Class balance: 8.1% of applicants defaulted")
    a.set_ylabel("Applicants")

    # 2 missingness
    a = ax[0, 1]
    m = miss.head(15)[::-1]
    a.barh([f.replace("_", " ").title()[:34] for f in m.index], m.values * 100, color=BLUE, height=0.65)
    a.set_title("2. Most-missing engineered features")
    a.set_xlabel("% missing after the 7-table join")
    a.tick_params(axis="y", labelsize=7.5)

    # 3 EXT_SOURCE_2 by outcome
    a = ax[1, 0]
    bins = np.linspace(0, 1, 41)
    for tgt, col, lab in [(0, BLUE, "Repaid"), (1, ORANGE, "Defaulted")]:
        s = raw.loc[raw[TARGET] == tgt, "EXT_SOURCE_2"].dropna()
        a.hist(s, bins=bins, density=True, alpha=0.55, color=col, label=lab)
    a.set_title("3. External score 2 is shifted for defaulters")
    a.set_xlabel("EXT_SOURCE_2")
    a.set_ylabel("Density")
    a.legend(frameon=False, fontsize=8.5)

    # 4 default rate by education
    a = ax[1, 1]
    g = raw.groupby("NAME_EDUCATION_TYPE", observed=True)[TARGET].agg(["mean", "size"]).sort_values("mean")
    a.barh([i.replace("Higher education", "Higher").replace("Secondary / secondary special", "Secondary")
            for i in g.index], g["mean"] * 100, color=ORANGE, height=0.6)
    for i, (_, r) in enumerate(g.iterrows()):
        a.text(r["mean"] * 100 + 0.12, i, f"{r['mean']:.1%} (n={int(r['size']):,})", va="center", fontsize=8, color=INK2)
    a.set_title("4. Default rate by education")
    a.set_xlabel("% defaulted")
    a.set_xlim(0, g["mean"].max() * 135)

    fig.suptitle("Home Credit: 307,507 applicants, 7 tables, 8.07% default rate", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "fig6_eda.png", dpi=150)
    print(f"wrote {(FIG_DIR / 'fig6_eda.png')}")


if __name__ == "__main__":
    main()
