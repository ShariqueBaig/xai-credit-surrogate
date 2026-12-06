"""Deployed application: predict and explain one loan applicant.

Loads the saved LightGBM folds and the saved LIME background sample. No model
is trained when a user requests a prediction.

Run locally:
    streamlit run streamlit_app.py
"""
import json
import re
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from explain_lib import (build_numeric_row, explain_observation, frame_from_numeric,  # noqa: E402
                         load_background, load_boosters, load_holdout_applicants, load_meta,
                         make_lime, plain_language, pretty)

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, SURFACE = "#141413", "#52514e", "#898781", "#e6e5e1", "#fcfcfb"

st.set_page_config(page_title="Explain a credit decision", page_icon="📄", layout="wide")


# ------------------------------------------------------------------ styling
def inject_css():
    st.markdown("""
    <style>
      div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e6e5e1;
        border-radius: 8px;
        padding: 12px 14px;
      }
      .shared-pill {
        display: inline-block;
        background: #eef4fc;
        color: #1f5fa8;
        border: 1px solid #cfe0f5;
        border-radius: 999px;
        padding: 3px 10px;
        margin: 2px 6px 2px 0;
        font-size: 0.86rem;
        font-weight: 500;
      }
      .muted-note {
        color: #52514e;
        font-size: 0.88rem;
      }
    </style>
    """, unsafe_allow_html=True)


# ------------------------------------------------------------------ artifacts
@st.cache_resource(show_spinner="Loading saved models and explainer data...")
def artifacts():
    meta = load_meta()
    boosters = load_boosters()
    background = load_background()
    pool = load_holdout_applicants()
    return meta, boosters, background, pool


@st.cache_resource(show_spinner=False)
def explainer_for(seed: int, _background, _meta):
    return make_lime(_background, _meta, seed=seed)


@st.cache_data(show_spinner="Computing SHAP and LIME for this applicant...")
def explain_holdout(applicant_id: int, seed: int, num_samples: int):
    meta, boosters, background, pool = artifacts()
    frame = pool[pool["SK_ID_CURR"] == applicant_id][meta["cols"]].reset_index(drop=True)
    result = explain_observation(frame, boosters, explainer_for(seed, background, meta), meta,
                                 num_samples=num_samples)
    return result, frame


@st.cache_data(show_spinner="Computing SHAP and LIME for this applicant...")
def explain_values(values: tuple, seed: int, num_samples: int):
    meta, boosters, background, _ = artifacts()
    numeric = build_numeric_row(dict(values), meta)
    frame = frame_from_numeric(numeric, meta["cols"], meta["cat_cols"], meta["cat_levels"])
    result = explain_observation(frame, boosters, explainer_for(seed, background, meta), meta,
                                 num_samples=num_samples)
    return result, frame


# ------------------------------------------------------------------ helpers
def format_feature_value(feat: str, frame: pd.DataFrame) -> str:
    if feat not in frame.columns:
        return "n/a"
    val = frame[feat].iloc[0]
    if pd.isna(val):
        return "missing"
    if isinstance(val, (str, pd.Categorical)) or str(frame[feat].dtype) == "category":
        return str(val)
    v = float(val)
    if feat in ("DAYS_BIRTH", "DAYS_EMPLOYED"):
        return f"{abs(v) / 365.25:.1f} yrs"
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    if abs(v) >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


def compact_lime_rule(feat: str, rule: str) -> str:
    if not rule:
        return ""
    if f"{feat}=" in rule:
        rhs = rule.split(f"{feat}=", 1)[1].strip()
        return f"= {rhs}"
    cleaned = re.sub(rf"\b{re.escape(feat)}\b", "", rule).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def bar_chart(items, title, xlabel, labels_override=None):
    if labels_override is None:
        feats = [textwrap.fill(pretty(f), 28) for f, _ in items][::-1]
    else:
        feats = [labels_override[f] for f, _ in items][::-1]
    vals = [w for _, w in items][::-1]
    fig, ax = plt.subplots(figsize=(5.8, 0.56 * len(items) + 1.0))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.barh(feats, vals, color=[ORANGE if v > 0 else BLUE for v in vals], height=0.58)
    ax.axvline(0, color=MUTED, lw=1)

    lo = min(0.0, min(vals))
    hi = max(0.0, max(vals))
    span = max(hi - lo, 0.2)
    ax.set_xlim(lo - 0.22 * span, hi + 0.22 * span)
    offset = 0.025 * span
    for i, v in enumerate(vals):
        ax.text(v + offset if v >= 0 else v - offset, i, f"{v:+.2f}",
                va="center", ha="left" if v >= 0 else "right",
                fontsize=8.2, color=INK2, fontweight="medium")

    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_title(title, fontsize=10.2, fontweight="bold", loc="left", color=INK)
    ax.tick_params(labelsize=8.2, colors=INK2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def render_applicant_profile(frame: pd.DataFrame):
    def get_num(col, fmt="{:.2f}", scale=1.0):
        if col not in frame.columns or pd.isna(frame[col].iloc[0]):
            return "Missing"
        return fmt.format(float(frame[col].iloc[0]) * scale)

    def get_cat(col):
        if col not in frame.columns or pd.isna(frame[col].iloc[0]):
            return "Missing"
        return str(frame[col].iloc[0])

    left = pd.DataFrame([
        ("External score 1 / 2 / 3",
         f"{get_num('EXT_SOURCE_1')} / {get_num('EXT_SOURCE_2')} / {get_num('EXT_SOURCE_3')}"),
        ("External score mean", get_num("EXT_SOURCE_MEAN")),
        ("Annual income", get_num("AMT_INCOME_TOTAL", "{:,.0f}")),
        ("Loan amount", get_num("AMT_CREDIT", "{:,.0f}")),
        ("Monthly payment", get_num("AMT_ANNUITY", "{:,.0f}")),
        ("Goods price", get_num("AMT_GOODS_PRICE", "{:,.0f}")),
    ], columns=["Profile field", "Value"])

    right = pd.DataFrame([
        ("Age / Job tenure",
         f"{get_num('AGE_YEARS', '{:.1f} yrs')} / {get_num('YEARS_EMPLOYED', '{:.1f} yrs')}"),
        ("Gender", get_cat("CODE_GENDER")),
        ("Education", get_cat("NAME_EDUCATION_TYPE")),
        ("Income type", get_cat("NAME_INCOME_TYPE")),
        ("Highest bureau debt/credit", get_num("BUREAU_DEBT_TO_CREDIT_MAX")),
        ("Worst days late (last 1y)", get_num("INST_LAST1Y_DAYS_LATE_MAX", "{:.0f} days")),
    ], columns=["Profile field", "Value"])

    with st.expander("Applicant profile (actual input values)", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            st.dataframe(left, hide_index=True, use_container_width=True)
        with c2:
            st.dataframe(right, hide_index=True, use_container_width=True)


def diagnostics(lime_fid, lime_bb, local_pred, expected, recon, err, raw, imputed):
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**LIME diagnostics** (log-odds scale)")
        st.dataframe(pd.DataFrame({
            "Quantity": ["Local weighted fidelity (R²)", "Black-box output (LIME's row)",
                         "Local surrogate output", "Absolute difference"],
            "Value": [f"{lime_fid:.3f}", f"{lime_bb:+.3f}", f"{local_pred:+.3f}",
                      f"{abs(local_pred - lime_bb):.3f}"],
        }), hide_index=True, use_container_width=True)
        if imputed:
            st.caption("LIME cannot handle missing values, so its row fills them with the saved "
                       "population medians; the black-box value above is at that imputed row.")
    with c2:
        st.markdown("**SHAP diagnostics** (log-odds scale)")
        st.dataframe(pd.DataFrame({
            "Quantity": ["Baseline / expected value", "Reconstructed output",
                         "Black-box output", "Absolute reconstruction error"],
            "Value": [f"{expected:+.3f}", f"{recon:+.3f}", f"{raw:+.3f}", f"{err:.6f}"],
        }), hide_index=True, use_container_width=True)
        st.caption("The baseline plus the SHAP values rebuilds the black-box score; the error above "
                   "should be 0 (TreeSHAP is exact).")


def render(result, frame, meta, note):
    p, cutoff = result["probability"], meta["cut_bb"]
    declined = p >= cutoff

    st.divider()
    if note:
        st.caption(note)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("P(default)", f"{p:.1%}")
    k2.metric("P(repay)", f"{1 - p:.1%}")
    k3.metric("Decision", "Declined" if declined else "Approved",
              help=f"The bank declines applicants above the 10% policy cut-off, p = {cutoff:.1%}.")
    k4.metric("Raw score", f"{result['log_odds']:+.3f}",
              help="Model output in log-odds. Probabilities are the sigmoid of this value.")

    render_applicant_profile(frame)

    diagnostics(result["lime_fidelity_r2"], result["lime_bb"], result["lime_local_pred"],
                result["shap_expected"], result["shap_reconstructed"], result["shap_abs_error"],
                result["log_odds"], result.get("lime_imputed", False))
    if result.get("lime_imputation_shift", 0) > 0.01:
        st.caption(f"Filling missing values for LIME moves the model output by "
                   f"{result['lime_imputation_shift']:.3f} log-odds; the prediction panel uses the "
                   "raw applicant.")

    st.caption("Both methods explain the same quantity: the black box's raw score in log-odds, "
               "averaged over the 5 saved fold models. **Orange** pushes toward default (+); "
               "**Blue** lowers default risk (−).")

    shap_labels = {
        f: f"{textwrap.fill(pretty(f), 26)}\n(val: {format_feature_value(f, frame)})"
        for f, _ in result["shap_top"]
    }
    lime_rules = result.get("lime_rules", {})
    lime_labels = {}
    for f, _ in result["lime_top"]:
        cond = compact_lime_rule(f, lime_rules.get(f, ""))
        base = textwrap.fill(pretty(f), 26)
        lime_labels[f] = f"{base}\n({cond})" if cond else base

    c1, c2 = st.columns(2)
    with c1:
        st.pyplot(bar_chart(result["shap_top"], "SHAP: push on the log-odds",
                            "SHAP value (log-odds)", labels_override=shap_labels))
        st.caption("Exact TreeSHAP. The values add up to the black-box output minus the baseline; "
                   "the reconstruction error above should be ~0.")
    with c2:
        st.pyplot(bar_chart(result["lime_top"], "LIME: local linear weights",
                            "LIME weight (log-odds)", labels_override=lime_labels))
        st.caption("Ridge fit to randomly perturbed neighbours, weighted by distance. "
                   f"Local weighted fidelity R² = {result['lime_fidelity_r2']:.3f}.")

    st.subheader("Agreement across methods")
    a1, a2 = st.columns(2)
    a1.metric("Top-3 agreement", f"{result['top3_agreement']:.2f}",
              delta=f"{result['top3_overlap']} of 3 shared", delta_color="off")
    if result["directional_agreement"] is None:
        a2.metric("Directional agreement", "n/a",
                  delta="no shared top-3 feature", delta_color="off")
    else:
        a2.metric("Directional agreement", f"{result['directional_agreement']:.0%}",
                  delta=f"{result['directional_matches']} of {len(result['shared_features'])} same sign",
                  delta_color="off")

    if result["shared_features"]:
        pills = "".join(f'<span class="shared-pill">{pretty(f)}</span>' for f in result["shared_features"])
        st.markdown(f"**Shared top-3 features:** {pills}", unsafe_allow_html=True)
    else:
        st.markdown("**Shared top-3 features:** None")

    top3_df = pd.DataFrame({
        "Rank": ["#1", "#2", "#3"],
        "LIME top-3": [pretty(f) for f in result["top3_lime"]],
        "SHAP top-3": [pretty(f) for f in result["top3_shap"]],
    })
    st.dataframe(top3_df, hide_index=True, use_container_width=True)

    st.subheader("In plain language")
    st.info(plain_language(result, frame, cutoff))

    with st.expander("Limitations of these explanations", expanded=True):
        st.markdown("""
- **They explain the model, not the world.** A reason says how this model formed its score; it is
  not a causal statement about why this applicant would or would not repay.
- **LIME is unstable here.** With 369 correlated features, rerunning LIME with another seed often
  changes its top reasons. Its local fidelity is a fit to random perturbations, not a guarantee.
- **SHAP is exact but not unique.** Correlated features (the three external scores, derived ratios)
  split or duplicate credit, so "the" important feature can shift between equivalent models.
- **Protected attributes and proxies.** Gender is among the black box's most important features,
  and correlated features (such as employment or income patterns) can act as proxies even if
  gender were excluded.
- **Unlisted inputs are fixed.** In manual entry, fields not shown are held at their population
  median, so the result describes an applicant with that profile, not a full real application.
- **Scale matters.** Everything here is log-odds; a +0.2 change is not "20% more risk".
""")


def main():
    inject_css()
    meta, boosters, background, pool = artifacts()
    st.title("Explain a credit decision")
    st.markdown(
        "One applicant, one prediction, two local explanations. The black box is a 5-fold LightGBM "
        f"trained on {meta['n_applicants']:,} Home Credit applicants (holdout AUC "
        f"{meta['model']['holdout_auc']:.3f}, {meta['model']['n_features']} features). "
        "The deployed app loads the saved models and LIME background sample; it never retrains. "
        "[GitHub repository](https://github.com/ShariqueBaig/xai-credit-surrogate) · "
        "[Extra global-surrogate study](https://shariquebaig.github.io/xai-credit-surrogate/)")

    with st.sidebar:
        st.header("Observation")
        mode = st.radio("Where does the applicant come from?",
                        ["Pick a held-out applicant", "Enter an applicant by hand"])
        with st.expander("LIME settings", expanded=False):
            seed = st.select_slider("LIME random seed", options=[0, 1, 2, 3, 42, 100, 142], value=42,
                                    help="Rerun LIME with a different seed to see how stable the reasons are.")
            num_samples = st.slider("LIME perturbation samples", 500, 5000, 3000, step=500)
        st.caption("A held-out applicant is one the model never saw in training.")

    if mode == "Pick a held-out applicant":
        sorted_pool = pool.sort_values("bb_prob", ascending=False)
        ids = [int(i) for i in sorted_pool["SK_ID_CURR"].tolist()]
        probs = {int(r["SK_ID_CURR"]): float(r["bb_prob"]) for _, r in sorted_pool.iterrows()}
        cutoff = meta["cut_bb"]
        chosen = st.selectbox(
            "Applicant ID (held-out set, highest risk first)",
            ids,
            index=0,
            format_func=lambda i: (
                f"Applicant {i} — risk {probs[i]:.1%} "
                f"({'Declined' if probs[i] >= cutoff else 'Approved'})"
            ),
        )
        result, frame = explain_holdout(chosen, seed, num_samples)
        note = (f"Held-out applicant {chosen}: not used in training, tuning or in the surrogate fit. "
                f"LIME seed {seed}, {num_samples:,} samples.")
        render(result, frame, meta, note)

    else:
        fields = {f["feature"]: f for f in meta["input_fields"]}
        cats = meta["categorical_fields"]
        with st.form("manual_applicant"):
            st.markdown("**Credit history**")
            c1, c2, c3 = st.columns(3)
            ext = {}
            for col, f in zip((c1, c2, c3), ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")):
                cfg = fields[f]
                ext[f] = col.number_input(cfg["label"], min_value=cfg["min"], max_value=cfg["max"],
                                          value=float(cfg["default"]), step=cfg["step"],
                                          help=cfg["unit"], format="%.2f")
            st.markdown("**Loan and income**")
            c1, c2, c3 = st.columns(3)
            income = c1.number_input(fields["AMT_INCOME_TOTAL"]["label"], 25_000, 2_000_000,
                                     int(fields["AMT_INCOME_TOTAL"]["default"]), step=1_000)
            credit = c2.number_input(fields["AMT_CREDIT"]["label"], 20_000, 5_000_000,
                                     int(fields["AMT_CREDIT"]["default"]), step=1_000)
            annuity = c3.number_input(fields["AMT_ANNUITY"]["label"], 1_000, 200_000,
                                      int(fields["AMT_ANNUITY"]["default"]), step=500)
            c1, c2, c3 = st.columns(3)
            goods = c1.number_input(fields["AMT_GOODS_PRICE"]["label"], 20_000, 5_000_000,
                                    int(fields["AMT_GOODS_PRICE"]["default"]), step=1_000)
            family = c2.number_input(fields["CNT_FAM_MEMBERS"]["label"], 1, 15,
                                     int(fields["CNT_FAM_MEMBERS"]["default"]))
            age = c3.number_input(fields["AGE_YEARS"]["label"], 18, 80,
                                  int(round(fields["AGE_YEARS"]["default"])))
            st.markdown("**Employment and repayment history**")
            c1, c2 = st.columns(2)
            years_emp = c1.number_input(fields["YEARS_EMPLOYED"]["label"], 0.0, 45.0,
                                        float(round(fields["YEARS_EMPLOYED"]["default"] * 2) / 2),
                                        step=0.5)
            no_bureau = c2.checkbox(
                "No bureau loans (debt ratio unknown)",
                help="When checked, the debt ratio input is ignored and treated as missing (NaN).",
            )
            c1, c2 = st.columns(2)
            debt = c1.number_input(fields["BUREAU_DEBT_TO_CREDIT_MAX"]["label"], 0.0, 1.5,
                                   float(round(fields["BUREAU_DEBT_TO_CREDIT_MAX"]["default"], 2)),
                                   step=0.01)
            no_inst = c2.checkbox(
                "No installment history (days late unknown)",
                help="When checked, the days-late input is ignored and treated as missing (NaN).",
            )
            days_late = st.number_input(fields["INST_LAST1Y_DAYS_LATE_MAX"]["label"], 0, 60,
                                        int(round(fields["INST_LAST1Y_DAYS_LATE_MAX"]["default"])),
                                        step=1)
            st.markdown("**Profile**")
            c1, c2, c3 = st.columns(3)
            gender = c1.selectbox(
                cats["CODE_GENDER"]["label"], cats["CODE_GENDER"]["levels"],
                index=cats["CODE_GENDER"]["levels"].index(cats["CODE_GENDER"]["default"]),
            )
            edu = c2.selectbox(
                cats["NAME_EDUCATION_TYPE"]["label"], cats["NAME_EDUCATION_TYPE"]["levels"],
                index=cats["NAME_EDUCATION_TYPE"]["levels"].index(cats["NAME_EDUCATION_TYPE"]["default"]),
            )
            inc_type = c3.selectbox(
                cats["NAME_INCOME_TYPE"]["label"], cats["NAME_INCOME_TYPE"]["levels"],
                index=cats["NAME_INCOME_TYPE"]["levels"].index(cats["NAME_INCOME_TYPE"]["default"]),
            )
            submitted = st.form_submit_button("Explain this applicant", type="primary")

        if submitted:
            errors = []
            if income <= 0:
                errors.append("Income must be positive.")
            if credit <= 0 or annuity <= 0 or goods <= 0:
                errors.append("Loan amount, monthly payment and goods price must be positive.")
            if annuity > credit:
                errors.append("The monthly payment cannot exceed the loan amount.")
            if years_emp > max(age - 16, 0):
                errors.append("Time in the current job cannot exceed working age (age minus 16).")
            if credit > goods * 1.6:
                errors.append("Loan amount is implausibly large relative to the goods price "
                              "(more than 160%); check the values.")
            for f, v in ext.items():
                if not 0.0 <= v <= 1.0:
                    errors.append(f"{fields[f]['label']} must be between 0 and 1.")
            if errors:
                st.error("Please fix the following:\n\n" + "\n".join(f"- {e}" for e in errors))
            else:
                values = {
                    **ext,
                    "AMT_INCOME_TOTAL": income, "AMT_CREDIT": credit, "AMT_ANNUITY": annuity,
                    "AMT_GOODS_PRICE": goods, "CNT_FAM_MEMBERS": family, "AGE_YEARS": age,
                    "YEARS_EMPLOYED": years_emp,
                    "BUREAU_DEBT_TO_CREDIT_MAX": np.nan if no_bureau else debt,
                    "INST_LAST1Y_DAYS_LATE_MAX": np.nan if no_inst else days_late,
                    "CODE_GENDER": gender, "NAME_EDUCATION_TYPE": edu, "NAME_INCOME_TYPE": inc_type,
                }
                result, frame = explain_values(tuple(sorted(values.items(), key=lambda t: t[0])),
                                               seed, num_samples)
                note = ("Hand-entered applicant. Fields not shown on this form are held at their "
                        "population median; derived ratios (credit/income, ext-source mean/min/std, "
                        f"age and tenure in days) are recomputed. LIME seed {seed}, {num_samples:,} samples.")
                render(result, frame, meta, note)
        else:
            st.info("Adjust the fields above and press **Explain this applicant**.")

    # ---------------------------------------------------------------- validation record
    summary_path = ROOT / "outputs" / "explain_eval_summary.json"
    if summary_path.exists():
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        with st.expander(f"How this pipeline was validated ({s['n_observations']} random holdout applicants)"):
            st.dataframe(pd.DataFrame({
                "Metric": ["LIME local fidelity R²", "SHAP absolute reconstruction error",
                           "Top-3 features in common", "Top-3 agreement (count / 3)",
                           "Directional agreement (shared)"],
                "Mean": [s["lime_fidelity_r2"]["mean"], s["shap_abs_error"]["mean"],
                         s["top3_overlap"]["mean"], s["top3_agreement"]["mean"],
                         s["directional_agreement"]["mean"]],
                "Median": [s["lime_fidelity_r2"]["median"], s["shap_abs_error"]["median"],
                           s["top3_overlap"]["median"], s["top3_agreement"]["median"],
                           s["directional_agreement"]["median"]],
            }), hide_index=True, use_container_width=True)
            st.caption("All on the log-odds scale. Full results: outputs/explain_eval.csv and "
                       "outputs/case_analysis.md in the repository.")

    st.divider()
    st.caption("Artifacts: outputs/models/lgb_fold0-4.txt and outputs/lime_background.parquet. "
               "The app performs inference only; it never retrains. Predictions are model output, "
               "not financial advice.")


if __name__ == "__main__":
    main()
