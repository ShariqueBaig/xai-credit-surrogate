"""Export the small artifacts the deployed Streamlit app needs.

The app must never see the 2.7 GB Kaggle download (and Streamlit Community
Cloud cannot see it either), so this script ships everything it needs:

  outputs/lime_background.parquet   1,500 dev applicants (feature values only,
                                    no labels) used as LIME's neighbourhood
  outputs/app_holdout.parquet       200 holdout applicants for the picker
  outputs/app_meta.json             feature list, category levels, medians,
                                    input form definition, decision cut-off

No model is added here: the app loads outputs/models/lgb_fold*.txt.
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from config import ID, N_FOLDS, MODEL_DIR, OUT_DIR, PROCESSED_DIR, SEED, TARGET

N_BACKGROUND = 1500
N_HOLDOUT = 200


def load():
    feats = pd.read_parquet(PROCESSED_DIR / "features.parquet")
    preds = pd.read_parquet(OUT_DIR / "blackbox_preds.parquet")
    boosters = [lgb.Booster(model_file=str(MODEL_DIR / f"lgb_fold{k}.txt")) for k in range(N_FOLDS)]
    cols = boosters[0].feature_name()
    df = feats.merge(preds[[ID, "split", "bb_prob"]], on=ID)
    return df, boosters, cols


def main():
    df, boosters, cols = load()
    dev = df[df.split == "dev"]
    hold = df[df.split == "holdout"]
    cat_cols = [c for c in cols if str(df[c].dtype) == "category"]
    cat_levels = {c: [str(v) for v in df[c].cat.categories] for c in cat_cols}

    num = [c for c in cols if c not in cat_cols]
    medians = {c: (float(dev[c].median()) if pd.notna(dev[c].median()) else 0.0) for c in num}
    modes = {}
    for c in cols:
        if c in cat_cols:
            modes[c] = float(int(pd.Series(dev[c].cat.codes[dev[c].cat.codes >= 0]).mode().iloc[0]))
        else:
            modes[c] = medians[c]

    # ---- LIME background: numeric codes, medians filled (feature values only)
    rng = np.random.default_rng(SEED)
    bg = dev.sample(N_BACKGROUND, random_state=SEED).reset_index(drop=True)
    bg_num = pd.DataFrame(index=bg.index)
    for c in cols:
        if c in cat_cols:
            bg_num[c] = bg[c].cat.codes.astype("float32").replace(-1, np.nan)
        else:
            bg_num[c] = bg[c].astype("float32")
    bg_num = bg_num.fillna(pd.Series(modes)).astype("float32")[cols]
    bg_num.to_parquet(OUT_DIR / "lime_background.parquet", index=False)

    # ---- holdout applicants for the picker (no labels: Kaggle rules)
    pick = hold.sample(N_HOLDOUT, random_state=SEED + 1).reset_index(drop=True)
    out = pick[[ID] + cols].copy()
    out["bb_prob"] = pick["bb_prob"].values
    out[cols] = out[cols].astype({c: "category" for c in cat_cols}) if cat_cols else out[cols]
    out.to_parquet(OUT_DIR / "app_holdout.parquet", index=False)

    # ---- input form: fields a user can edit by hand
    def field(f, label, lo, hi, step, unit="", allow_missing=False):
        return {"feature": f, "label": label, "min": float(lo), "max": float(hi),
                "step": float(step), "unit": unit, "allow_missing": allow_missing,
                "default": float(medians[f])}

    inputs = [
        field("EXT_SOURCE_1", "External credit score 1", 0, 1, 0.01,
              "0 = worst, 1 = best"),
        field("EXT_SOURCE_2", "External credit score 2", 0, 1, 0.01, "0 = worst, 1 = best"),
        field("EXT_SOURCE_3", "External credit score 3", 0, 1, 0.01, "0 = worst, 1 = best"),
        field("AMT_INCOME_TOTAL", "Annual income", 25_000, 2_000_000, 1_000, "currency units"),
        field("AMT_CREDIT", "Loan amount requested", 20_000, 5_000_000, 1_000, "currency units"),
        field("AMT_ANNUITY", "Monthly loan payment", 1_000, 200_000, 500, "currency units"),
        field("AMT_GOODS_PRICE", "Price of the goods financed", 20_000, 5_000_000, 1_000,
              "currency units"),
        field("AGE_YEARS", "Age", 18, 80, 1, "years"),
        field("YEARS_EMPLOYED", "Time in current job", 0, 45, 0.5, "years (0 = not employed)"),
        field("CNT_FAM_MEMBERS", "Family members", 1, 15, 1, "people"),
        field("BUREAU_DEBT_TO_CREDIT_MAX", "Highest debt-to-credit on bureau loans", 0, 1.5, 0.01,
              "1.0 = debt equals the credit limit", True),
        field("INST_LAST1Y_DAYS_LATE_MAX", "Worst days late in the last year", 0, 60, 1,
              "days", True),
    ]
    cats = {c: {"feature": c, "label": c.replace("NAME_", "").replace("_", " ").title(),
                "levels": cat_levels[c], "default": cat_levels[c][int(modes[c])]}
            for c in ("CODE_GENDER", "NAME_EDUCATION_TYPE", "NAME_INCOME_TYPE")
            if c in cat_cols}

    meta = json.loads((OUT_DIR / "web" / "data.json").read_text(encoding="utf-8"))["meta"]
    app_meta = {
        "cols": cols,
        "n_features": len(cols),
        "cat_cols": cat_cols,
        "cat_levels": cat_levels,
        "medians": medians,
        "modes": modes,
        "input_fields": inputs,
        "categorical_fields": cats,
        "cut_bb": meta["cut_bb"],
        "n_holdout": int(len(hold)),
        "n_applicants": int(len(df)),
        "model": {"holdout_auc": meta["bb"]["holdout_auc"], "fold_auc": meta["bb"]["fold_auc"],
                  "n_features": meta["bb"]["n_features"], "models": N_FOLDS},
        "background_rows": N_BACKGROUND,
    }
    (OUT_DIR / "app_meta.json").write_text(json.dumps(app_meta, indent=2), encoding="utf-8")

    print(f"background {bg_num.shape}  {bg_num.memory_usage(deep=True).sum() / 1e6:.1f} MB")
    print(f"holdout sample {out.shape}  cut-off {meta['cut_bb']:.4f}")
    print(f"input fields {len(inputs)} numeric + {len(cats)} categorical")


if __name__ == "__main__":
    main()
