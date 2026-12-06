"""Shared explanation layer: loads saved artifacts and explains one applicant.

Used by both the evaluation script (09_eval.py) and the Streamlit application
(streamlit_app.py), so the app and the report measure exactly the same things.

Everything here is inference only: the LightGBM boosters are loaded from
outputs/models/lgb_fold*.txt, the LIME background sample from
outputs/lime_background.parquet. Nothing is retrained.

Scale convention
  The black box is explained on its RAW SCORE (log-odds) everywhere:
  SHAP values, the SHAP baseline, the LIME local linear model and its
  local prediction are all in log-odds. Probabilities are shown as a
  separate, clearly labelled transformation (sigmoid).
"""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer

PROJECT_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_DIR / "outputs"
MODEL_DIR = OUT_DIR / "models"
N_FOLDS = 5


# ------------------------------------------------------------------ loading
def load_boosters():
    return [lgb.Booster(model_file=str(MODEL_DIR / f"lgb_fold{k}.txt")) for k in range(N_FOLDS)]


def load_meta():
    import json
    return json.loads((OUT_DIR / "app_meta.json").read_text(encoding="utf-8"))


def load_background():
    return pd.read_parquet(OUT_DIR / "lime_background.parquet")


def load_holdout_applicants():
    return pd.read_parquet(OUT_DIR / "app_holdout.parquet")


# ------------------------------------------------------------------ model calls
def bb_logit(boosters, frame, cols):
    """Average raw score (log-odds) over the 5 fold models."""
    return float(np.mean([b.predict(frame[cols], raw_score=True)[0] for b in boosters]))


def bb_prob(boosters, frame, cols):
    return float(1 / (1 + np.exp(-bb_logit(boosters, frame, cols))))


def shap_values(boosters, frame, cols):
    """Exact TreeSHAP via pred_contrib, averaged over folds.

    Returns (expected_value, contributions Series) in log-odds.
    """
    contrib = np.mean([b.predict(frame[cols], pred_contrib=True)[0] for b in boosters], axis=0)
    return float(contrib[-1]), pd.Series(contrib[:-1], index=cols)


# ------------------------------------------------------------------ row building
def numeric_from_frame(frame, cols, cat_cols, cat_levels):
    """Model frame -> numeric row in `cols` order (categories as integer codes)."""
    row = {}
    for c in cols:
        v = frame[c].iloc[0]
        if c in cat_cols:
            levels = cat_levels[c]
            row[c] = float(levels.index(str(v))) if str(v) in levels else np.nan
        else:
            row[c] = float(v) if pd.notna(v) else np.nan
    return pd.DataFrame([row])[cols]


def frame_from_numeric(numeric_row, cols, cat_cols, cat_levels):
    """Numeric row (codes) -> frame with proper dtypes for LightGBM."""
    out = {}
    for c in cols:
        v = numeric_row[c].iloc[0]
        if c in cat_cols:
            code = int(round(v)) if pd.notna(v) else -1
            code = min(max(code, -1), len(cat_levels[c]) - 1)
            out[c] = pd.Categorical.from_codes([code], categories=cat_levels[c])
        else:
            out[c] = [float(v) if pd.notna(v) else np.nan]
    return pd.DataFrame(out)[cols]


def frames_from_matrix(mat, cols, cat_cols, cat_levels):
    """Numeric matrix (codes) -> typed frame, batched (used inside LIME)."""
    out = pd.DataFrame(np.asarray(mat, float), columns=cols)
    for c in cat_cols:
        raw = out[c].values.astype(float)
        codes = np.where(np.isnan(raw), -1, np.round(raw)).astype(int)
        codes = np.clip(codes, -1, len(cat_levels[c]) - 1)
        out[c] = pd.Categorical.from_codes(codes, categories=cat_levels[c])
    return out[cols]


def build_numeric_row(values, meta):
    """Start from saved medians/modes, apply the user's values, and keep the
    engineered features internally consistent.

    `values` keys are feature names (see meta["input_fields"]); categorical
    features take the level string, numeric features take a number.
    """
    cols, cat_cols, cat_levels = meta["cols"], set(meta["cat_cols"]), meta["cat_levels"]
    row = {c: (meta["modes"][c] if c in cat_cols else meta["medians"][c]) for c in cols}

    for c, v in values.items():
        if c in cat_cols:
            row[c] = float(cat_levels[c].index(v))
        else:
            row[c] = float(v)

    # keep derived ratios consistent with the raw fields the user set
    def g(c, default=None):
        v = row.get(c, default)
        return float(v) if v is not None and not pd.isna(v) else default

    income, credit, annuity = g("AMT_INCOME_TOTAL"), g("AMT_CREDIT"), g("AMT_ANNUITY")
    goods, family = g("AMT_GOODS_PRICE"), g("CNT_FAM_MEMBERS", 2.0)
    age_years, emp_years = g("AGE_YEARS"), g("YEARS_EMPLOYED")
    if income and income > 0:
        if credit is not None:
            row["CREDIT_TO_INCOME"] = credit / income
        if annuity is not None:
            row["ANNUITY_TO_INCOME"] = annuity / income
        if family and family > 0:
            row["INCOME_PER_PERSON"] = income / family
    if credit is not None and annuity and annuity > 0:
        row["CREDIT_TERM_YEARS"] = credit / annuity / 12
    if goods and goods > 0 and credit is not None:
        row["CREDIT_TO_GOODS"] = credit / goods
    if age_years:
        row["AGE_YEARS"] = age_years
        row["DAYS_BIRTH"] = -age_years * 365.25
    if emp_years is not None:
        row["YEARS_EMPLOYED"] = emp_years
        row["DAYS_EMPLOYED"] = -emp_years * 365.25
    if age_years and emp_years is not None and age_years > 0:
        row["EMPLOYED_TO_AGE"] = emp_years / age_years
    ext = [g(f"EXT_SOURCE_{i}") for i in (1, 2, 3)]
    if all(e is not None for e in ext):
        arr = np.array(ext, float)
        row["EXT_SOURCE_1"], row["EXT_SOURCE_2"], row["EXT_SOURCE_3"] = arr
        row["EXT_SOURCE_MEAN"] = float(arr.mean())
        row["EXT_SOURCE_MIN"] = float(arr.min())
        row["EXT_SOURCE_STD"] = float(arr.std(ddof=1))
        row["EXT_SOURCE_PROD"] = float(arr.prod())
    return pd.DataFrame([row])[cols]


# ------------------------------------------------------------------ explanations
def make_lime(background, meta, seed=42):
    cat_idx = [meta["cols"].index(c) for c in meta["cat_cols"]]
    return LimeTabularExplainer(
        background.values.astype(np.float64), feature_names=meta["cols"],
        categorical_features=cat_idx, mode="regression", discretize_continuous=True,
        random_state=seed)


def lime_explain(explainer, numeric_row, boosters, meta, num_features=6, num_samples=3000):
    cols, cat_cols, cat_levels = meta["cols"], meta["cat_cols"], meta["cat_levels"]

    def predict_fn(arr):
        frame = frames_from_matrix(arr, cols, cat_cols, cat_levels)
        return np.mean([b.predict(frame[cols], raw_score=True) for b in boosters], axis=0)

    exp = explainer.explain_instance(numeric_row.values[0], predict_fn,
                                     num_features=num_features, num_samples=num_samples)
    pairs = exp.local_exp[1]          # label 1 = non-negated weights in regression mode
    rules = {cols[i]: cond for (i, _), (cond, _) in zip(pairs, exp.as_list(label=1))}
    named = sorted(((cols[i], float(w)) for i, w in pairs), key=lambda t: -abs(t[1]))
    return {
        "weights": named,
        "rules": rules,
        "fidelity_r2": float(exp.score),
        "local_pred": float(np.ravel(exp.local_pred)[0]),
        "intercept": float(exp.intercept[1]),
    }


def top_k(weights, k):
    return [f for f, _ in sorted(weights.items(), key=lambda t: -abs(t[1]))[:k]]


def agreement(lime_weights, shap_weights, k=3):
    lw, sw = dict(lime_weights), dict(shap_weights)
    l_top, s_top = top_k(lw, k), top_k(sw, k)
    shared = [f for f in l_top if f in s_top]
    same_dir = [f for f in shared if np.sign(lw[f]) == np.sign(sw[f])]
    return {
        "top3_lime": l_top,
        "top3_shap": s_top,
        "top3_overlap": len(shared),
        "top3_agreement": round(len(shared) / k, 4),
        "shared_features": shared,
        "directional_matches": len(same_dir),
        "directional_agreement": (round(len(same_dir) / len(shared), 4) if shared else None),
    }


def explain_observation(frame, boosters, explainer, meta, seed=42, num_samples=3000, num_features=6):
    """Full diagnostic bundle for one observation, all on the log-odds scale."""
    cols, cat_cols, cat_levels = meta["cols"], meta["cat_cols"], meta["cat_levels"]
    numeric = numeric_from_frame(frame, cols, cat_cols, cat_levels)
    raw = bb_logit(boosters, frame, cols)
    expected, contribs = shap_values(boosters, frame, cols)

    # LIME cannot take NaN on the explained row: fill them with the saved dev medians
    # (categories with their mode) and record the shift this causes at the observation.
    numeric_lime = numeric.fillna(pd.Series(meta["modes"]))[cols]
    lime = lime_explain(explainer, numeric_lime, boosters, meta,
                        num_features=num_features, num_samples=num_samples)
    lime_frame = frame_from_numeric(numeric_lime, cols, cat_cols, cat_levels)
    lime_bb = bb_logit(boosters, lime_frame, cols)

    recon = expected + float(contribs.sum())
    agr = agreement(dict(lime["weights"]), contribs.to_dict(), k=3)
    return {
        "probability": float(1 / (1 + np.exp(-raw))),
        "log_odds": raw,
        "shap_expected": expected,
        "shap_reconstructed": recon,
        "shap_abs_error": abs(recon - raw),
        "shap_top": [(f, float(contribs[f])) for f in top_k(contribs, 6)],
        "lime_top": lime["weights"][:6],
        "lime_rules": lime["rules"],
        "lime_fidelity_r2": lime["fidelity_r2"],
        "lime_local_pred": lime["local_pred"],
        "lime_bb": lime_bb,
        "lime_minus_bb": lime["local_pred"] - lime_bb,
        "lime_imputed": bool(numeric.isna().any(axis=1).iloc[0]),
        "lime_imputation_shift": abs(lime_bb - raw),
        "lime_intercept": lime["intercept"],
        **agr,
    }


# ------------------------------------------------------------------ presentation
PRETTY = {
    "EXT_SOURCE_MEAN": "external credit score (average of 3 bureaus)",
    "EXT_SOURCE_MIN": "worst external credit score",
    "EXT_SOURCE_2": "external credit score 2",
    "EXT_SOURCE_3": "external credit score 3",
    "BUREAU_DEBT_TO_CREDIT_MAX": "highest debt-to-credit ratio on bureau loans",
    "CREDIT_TO_GOODS": "loan amount relative to the price of the goods",
    "INST_LAST1Y_DAYS_LATE_MAX": "worst days late on an installment in the last year",
    "DAYS_EMPLOYED": "time in the current job",
    "AMT_ANNUITY": "monthly loan payment",
    "AMT_CREDIT": "loan amount",
    "AMT_INCOME_TOTAL": "income",
    "CODE_GENDER": "gender",
    "NAME_EDUCATION_TYPE": "education level",
    "EXT_SOURCE_1": "external credit score 1",
    "EXT_SOURCE_PROD": "combined (product) external score",
    "CREDIT_TERM_YEARS": "length of the loan",
    "PREV_DAYS_LAST_DUE_1ST_VERSION_MAX": "how recently a previous loan fell due",
    "PREV_IS_REFUSED_MEAN": "share of earlier applications that were refused",
    "ORGANIZATION_TYPE": "employer sector",
    "DAYS_ID_PUBLISH": "how recently their identity document was issued",
    "DAYS_BIRTH": "age",
    "AMT_GOODS_PRICE": "price of the goods financed",
    "CNT_FAM_MEMBERS": "household size",
    "BUREAU_AMT_CREDIT_SUM_MEAN": "average credit amount at the credit bureau",
    "BUREAU_DAYS_ENDDATE_FACT_MAX": "length of their credit history",
    "INST_LAST1Y_DAYS_LATE_MEAN": "average days late on installments this year",
    "INST_IS_LATE_MEAN": "share of installments paid late",
    "EXT_SOURCE_STD": "spread between their three external scores",
    "POS_SK_DPD_MAX": "worst overdue days on cash loans",
    "CC_UTILISATION_MEAN": "average credit-card utilisation",
    "AGE_YEARS": "age",
    "YEARS_EMPLOYED": "time in the current job",
}


def pretty(f):
    return PRETTY.get(f, f.replace("_", " ").lower())


def fmt_value(v):
    if v is None or pd.isna(v):
        return "missing"
    v = float(v)
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    if abs(v) >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


def plain_language(result, frame, cutoff):
    """A short, non-technical paragraph: what the model decided, why, and a caveat."""
    p = result["probability"]
    decision = "declined" if p >= cutoff else "approved"
    up = [f for f, w in result["shap_top"] if w > 0][:3]
    down = [f for f, w in result["shap_top"] if w < 0][:3]
    parts = [f"The model gives this applicant a {p:.0%} chance of default, so the application would be {decision} "
             f"(the bank declines above {cutoff:.0%})."]
    if up:
        parts.append("The estimate is pushed up most by " +
                     ", ".join(f"their {pretty(f)}" for f in up) + ".")
    if down:
        parts.append("It is pulled down most by " +
                     ", ".join(f"their {pretty(f)}" for f in down) + ".")
    parts.append(f"LIME's local model reconstructs the same score with R-squared "
                 f"{result['lime_fidelity_r2']:.2f}, and it names {result['top3_overlap']} of the "
                 f"same top-3 reasons as SHAP.")
    parts.append("These reasons describe how this particular model behaves, not why the applicant "
                 "will or will not default; some drivers (external bureau scores) are themselves "
                 "opaque, and the model can use proxies for protected attributes.")
    return " ".join(parts)
