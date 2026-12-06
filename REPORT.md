# Building and Deploying an Explainable ML Application
### Credit-default prediction with LightGBM, explained locally with LIME and SHAP

**Course:** Introduction to Machine Learning (Semester 7) · IBA Karachi · Fall 2026
**Project 2 — MLOps and Explainable ML**

| | |
|---|---|
| **Team** | Muhammad Sharique Baig (28369), Maira Aijaz (28552) |
| **Deployed application** | _[Streamlit Community Cloud URL — see §7.3]_ |
| **Narrative project site** | https://shariquebaig.github.io/xai-credit-surrogate/ |
| **GitHub repository** | https://github.com/ShariqueBaig/xai-credit-surrogate |

> Export this file to PDF (e.g. VS Code Markdown PDF, or `pandoc REPORT.md -o report.pdf`)
> before submitting. Figures live in `outputs/figures/`.

---

## Abstract

We predict consumer loan default on the Home Credit Default Risk dataset (307,507 applicants,
369 engineered features from seven linked tables) and deploy an application that explains every
individual prediction. Three black-box families (LightGBM, XGBoost, Random Forest) are compared
with a full logistic-regression baseline after a systematic hyperparameter search. The deployed
LightGBM reaches **AUC 0.795** on a 61,502-applicant holdout, against **0.774** for the logistic
baseline. The application loads the saved models (never retraining) and shows, for one applicant,
the predicted probability plus local explanations from **LIME and SHAP on the same scale (the
model's log-odds)** with the exact diagnostics the brief asks for: LIME local weighted fidelity R²,
the black box and local-surrogate predictions, the SHAP baseline and reconstructed output plus its
absolute error, top-3 feature agreement, and directional agreement. Evaluation over 50 random
holdout observations shows SHAP reconstruction is exact (error 0.000) while LIME's local linear
approximation is weak on this model (mean weighted R² 0.17, mean top-3 overlap 1.16/3, mean pairwise
seed Jaccard 0.52) — a finding we trace to 369 correlated features and a highly non-linear model,
and one that changes how the two methods should be used in a regulated credit process.

---

## 1. Problem, and why explanations are required

Consumer credit is one of the few machine-learning applications where an explanation is a legal
requirement, not a courtesy:

- **ECOA / Regulation B** (US) requires adverse-action reasons when an application is declined.
- **GDPR Article 22** grants a right not to be subject to purely automated decisions without
  safeguards; recital 71 mentions the right to an explanation.
- The **EU AI Act** classifies creditworthiness scoring as high-risk, with transparency and
  human-oversight obligations.

A model with 4,441 trees and 137,640 splits cannot be read by a loan officer, an auditor or an
applicant. This project therefore has two deliverables that must agree with each other:

1. a **high-performing black box** (accuracy), and
2. a **deployed explanation layer** that says *why this applicant* got this score, with diagnostics
   that let a reviewer judge how much to trust the explanation (LIME fidelity, SHAP reconstruction
   error, agreement between methods, seed stability).

The repository additionally contains a **global surrogate** study (a 6-line points scorecard that
copies the black box; see `RESULTS.md` and the published site) which shows the accuracy cost of one
particular kind of simplicity. That is complementary material; the graded deliverables are the
model comparison, the deployed LIME/SHAP application and this report.

---

## 2. Dataset and exploratory analysis

**Home Credit Default Risk** (Kaggle, 2018). Every applicant in `application_train` has a binary
`TARGET` (1 = defaulted). Seven tables are joined at applicant level:

| Table | Grain | Use |
|---|---|---|
| `application_train` | 1 row per applicant | demographics, income, loan, external scores |
| `bureau` + `bureau_balance` | previous credits at other institutions, monthly | debt, overdue, late-month share |
| `previous_application` | earlier applications at Home Credit | approval/refusal history |
| `POS_CASH_balance` | monthly POS/cash-loan snapshots | overdue days |
| `installments_payments` | one row per installment | days late, payment shortfall |
| `credit_card_balance` | monthly credit-card snapshots | utilisation, overdue |

**Size requirement.** 307,511 applicants (4 with `CODE_GENDER=XNA` dropped → 307,507) and **369
engineered features** after removing near-constant/empty columns. This clears the "≥ 25,000
observations, > 15 useful features" bar by a wide margin, and every feature is either a raw
application field, an aggregate of a real behavioural table, or a documented ratio.

**EDA** (`src/07_eda.py` → `outputs/eda_summary.json`, `outputs/figures/fig6_eda.png`):

![EDA](outputs/figures/fig6_eda.png)

- **Class balance:** 24,825 defaults, **8.07%**. Accuracy is a useless metric here; we report AUC,
  log-loss, Brier score, and recall/precision at the operational 10%-decline policy.
- **Missingness:** mean 26.9% per feature, **108 of 369 features are >50% missing** — this is
  structural (no credit card, no previous application, no bureau record), not data corruption.
  It is also why tree models with native missing handling are the natural choice, and why LIME
  needed an explicit imputation compromise (§5.2).
- **Strongest univariate signals** (Spearman): `EXT_SOURCE_3` 0.162, `EXT_SOURCE_1` 0.155,
  `EXT_SOURCE_2` 0.153, then `DAYS_BIRTH` 0.081 — i.e. external bureau scores dominate, which
  matters for the interpretability discussion in §4.4.
- **External score 2** median: 0.574 for repayers vs **0.440 for defaulters** (panel 3).
- **Education** (panel 4): 5.4% default for higher education, 8.9% secondary, 10.9% lower secondary.
- **Gender:** women 7.0% (n=202,448), men 10.1% (n=105,059). This disparity is revisited in §6.6.

---

## 3. Preprocessing and leakage control

- `DAYS_EMPLOYED = 365243` (the dataset's "not employed" sentinel) → missing.
- Ratios that a human can read: credit/income, annuity/income, loan term, credit/goods price,
  income per household member, employed/age, and `EXT_SOURCE_MEAN/MIN/STD/PROD`.
- Aggregations from the six behavioural tables (`mean/max/min/sum/size`, late-month share,
  refusal share, last-365-day lateness) — all computed per applicant, no target involvement.
- Categoricals kept as pandas `category` for LightGBM; the 4 rows with `CODE_GENDER=XNA` are dropped.

**Leakage controls**

1. A stratified **20% holdout (61,502 applicants)** is carved out with `random_state=42` before any
   training and is used only for final metrics and explanation evaluation.
2. Hyperparameter selection runs **3-fold CV on a 40,000-row sample of the dev set only**
   (§4.2). The holdout never enters a tuning decision.
3. The logistic baseline's **median imputation and standardisation are fitted on dev only** (and inside each
   CV fold via a `Pipeline` during hyperparameter tuning), and categorical modes for LIME in
   `10_app_data.py` are likewise computed on dev only before touching the holdout.
4. Surrogates (the separate global-surrogate study) are fitted to black-box **out-of-fold**
   predictions, never to holdout predictions.
5. All scripts share one split definition (`src/config.py`, `SEED=42`), so every number in this
   report is on the same 61,502 applicants.

---

## 4. Model development

### 4.1 Protocol

- Dev: 246,005 applicants (80%) · Holdout: 61,502 (20%).
- LightGBM (the deployed model) is trained in **5-fold CV** on dev, early stopping on AUC;
  holdout prediction is the average of the five fold models.
- XGBoost, Random Forest and logistic regression are tuned on a 40k dev sample, then **refit on
  the full 246k dev rows** and scored once on the holdout.
- Metrics: ROC AUC, log-loss, Brier score, and recall/precision when declining the riskiest 10%
  of the holdout (the bank's policy, and the metric that translates into money).

### 4.2 Hyperparameter experiments

15 candidates, all logged to `outputs/tuning_runs.csv` (family, parameters, mean CV AUC ± std,
wall-clock seconds). Best per family:

| Family | Candidate grid | Best config | CV AUC (40k, 3-fold) |
|---|---|---|---|
| Logistic (492 one-hot columns) | C ∈ {0.01, 0.1, 1.0} | **C = 0.01** | **0.7602 ± 0.0070** |
| Random Forest | depth {None, 20} × leaf {5, 10, 20} × max-features {sqrt, 0.25} | depth None, leaf 20, sqrt | 0.7564 ± 0.0169 |
| XGBoost | depth {5, 7} × min-child-weight {1, 10}, 700 rounds | depth 5, weight 10 | **0.7720 ± 0.0098** |
| LightGBM | num-leaves {31, 63} × colsample {0.3, 0.5} | leaves 31, colsample 0.3 | 0.7670 ± 0.0092 |

Two observations shaped the final design. First, shallower trees win (depth 5 beats depth 7 by
0.005–0.009 AUC): with 8% positives and heavy-tailed monetary features, deeper trees overfit the
dev sample. Second, `max_features=0.25` for the forest was both worse and 5× slower than `sqrt`.

### 4.3 Final results (61,502-applicant holdout)

| Model | Holdout AUC | Log-loss | Brier | Recall @10% declined | Precision @10% | Train time | Size |
|---|---|---|---|---|---|---|---|
| Logistic regression (interpretable baseline) | 0.7743 | 0.2412 | 0.0668 | 35.6% | 28.7% | 11 s | 492 coefficients |
| Random Forest | 0.7668 | 0.2446 | 0.0675 | 35.1% | 28.3% | 237 s | 250 trees, 1.85M nodes |
| XGBoost | 0.7927 | 0.2344 | 0.0651 | 38.8% | 31.4% | 114 s | 700 trees |
| **LightGBM (deployed)** | **0.7948** | **0.2337** | **0.0650** | **39.1%** | **31.5%** | 686 s (5 folds) | 4,441 trees |

![Model comparison](outputs/figures/fig7_model_comparison.png)

**Why LightGBM was kept as the deployed model.** On the 40k fixed-round tuning sweep, LightGBM's
1,200 unstopped trees slightly overfit the 26.7k training folds compared with XGBoost's 700 trees
(CV AUC 0.7670 vs 0.7720). When trained on the full 246k dev set with early stopping (200 rounds)
and `num_leaves=32` (`src/02_blackbox.py`), LightGBM achieves **0.7917 5-fold OOF CV AUC**
(folds 0.7901–0.7931) and the strongest holdout performance across every metric (AUC 0.7948,
log-loss 0.2337, Brier 0.0650, recall 39.1%). It also handles the 108 heavily-missing features
natively without imputation in the main path, and its native `pred_contrib` gives **exact
TreeSHAP**, which is the foundation of the explanation layer. XGBoost is a close second
(−0.0021 AUC) and 6× faster to train — a legitimate alternative, but there is no reason to trade
accuracy and exact SHAP for training time in a batch-retrained credit model. Random Forest is the
instructive negative result: with `max_features=sqrt` on 369 correlated features it never sees
enough of the signal at each split and **fails to beat logistic regression**, despite being 20× slower.

### 4.4 Accuracy vs interpretability trade-off

| | Logistic baseline | LightGBM | Difference |
|---|---|---|---|
| Holdout AUC | 0.7743 | 0.7948 | **+0.0205** |
| Relative reduction in ranking error (1−AUC) | — | — | **9.1%** |
| Defaulters caught when declining the riskiest 10% | 35.6% | 39.1% | **+3.5 pp** |
| Readable directly by a human | yes (492 coefficients) | no (4,441 trees) | — |

The gain is real and operationally meaningful. At a 10% decline rate on 61,502 applicants (about
4,960 real defaulters) the black box catches roughly 170 more defaulters than the logistic model,
and its probabilities
are better calibrated (Brier 0.0650 vs 0.0668). For a lender pricing and provisioning against those
losses, a 9% reduction in ranking error is worth the loss of built-in interpretability — **provided
the explanation layer is trustworthy**, which is exactly what §6 measures. The cost is paid in
two currencies: no human-readable coefficients, and an explanation pipeline that is itself
approximate (LIME) or exact-but-correlated (SHAP).

---

## 5. Explainability implementation

### 5.1 SHAP — exact TreeSHAP on the log-odds scale

`outputs/models/lgb_fold*.txt` are loaded (inference only). For an applicant, each of the five
fold models is called with `predict(pred_contrib=True)`; contributions and the base value are
averaged. Because the deployed score is itself the average of the five raw scores, the identity

```
expected_value + Σ SHAP contributions  =  black-box raw score
```

holds **exactly**. This is verified for every observation in the application and in §6: the
absolute reconstruction error is 0.0000 in all 50 cases.

### 5.2 LIME — local linear surrogate in *regression* mode, same scale

`lime.lime_tabular.LimeTabularExplainer` is built from a saved 1,500-applicant dev sample
(`outputs/lime_background.parquet`, features only, no labels) with `mode="regression"`,
`discretize_continuous=True`, 3,000 perturbation samples and 6 displayed features. The prediction
function returns the black box's **raw score (log-odds)**, not the probability. This is deliberate:

- the brief requires both methods to explain **the same model output**;
- probability is a bounded monotone transform, and mixing scales makes "directional agreement"
  and top-3 comparison across methods ill-defined;
- probabilities are shown in the UI as a separate, labelled transformation (sigmoid).

From LIME we use `explanation.score` (the weighted R² of the local ridge fit, i.e. **local weighted
fidelity**), `explanation.local_pred` (the local surrogate's prediction at the observation) and
`local_exp` (the coefficients, in log-odds).

**Missing values.** The LIME API cannot take `NaN` on the observation, and every applicant has at
least one missing feature (mean 26.9% missingness). For LIME only, missing values are filled with
the saved dev medians (categories with their dev mode); the model output at that imputed row is
reported next to LIME's diagnostics, and the resulting shift is measured rather than hidden
(mean 0.29 log-odds across the 50 cases, median 0.21). SHAP and the headline prediction always use
the raw applicant.

### 5.3 Agreement metrics

- **Top-3 agreement** = |top-3(LIME) ∩ top-3(SHAP)| / 3, ranking features by absolute attributed
  value.
- **Directional agreement** = among the shared top-3 features, the fraction whose LIME and SHAP
  weights have the same sign. Undefined when nothing is shared (reported as n/a, never as 100%).

---

## 6. Evaluation of the explanation pipeline (50 random holdout observations)

Sampled with `numpy.random.default_rng(7)`, LIME seed 42, 3,000 samples, 6 features (50 observations
exceeds Section 3's 30-observation minimum and matches Section 5's 50-observation summary).
Per-observation results: `outputs/explain_eval.csv`; statistics: `outputs/explain_eval_summary.json`;
case studies: `outputs/case_analysis.md`.

| Metric | Mean | Median | Min | Max |
|---|---|---|---|---|
| LIME local weighted fidelity R² | **0.170** | 0.143 | 0.090 | 0.303 |
| SHAP absolute reconstruction error | **0.0000** | 0.0000 | 0.0000 | 0.0000 |
| Top-3 feature overlap (of 3) | **1.16** | 1.0 | 0.0 | 3.0 |
| Top-3 agreement (share) | 0.39 | 0.33 | 0.00 | 1.00 |
| Directional agreement on shared features | **0.99** | 1.00 | 0.50 | 1.00 |

- Full top-3 agreement in **2 of 50** cases (4.0%); at least 2 of 3 in **30%** of cases (15/50).
- Directional agreement was **100% in 40 of the 41 cases** that had at least one shared feature
  (and 50% in the remaining 1 case); the other 9 cases had no shared top-3 feature at all, so the
  metric is undefined.
- Mean |LIME local prediction − black box at LIME's row| = 0.65 log-odds.
- Mean imputation shift caused by LIME's median-filled row = 0.29 log-odds.

![Explanation evaluation](outputs/figures/fig8_explanation_eval.png)

### 6.1 What the numbers mean

**SHAP passes every sanity check.** Reconstruction is exact, the baseline is stable across
applications, and values are invariant to rerunning.

**LIME does not approximate this black box well.** A mean local R² of 0.17 says the weighted linear
surrogate (6 features chosen via forward selection from the 369 inputs and fitted with Ridge) explains only a sixth of the variation of the
model's raw score in its own neighbourhood. This is not a wrapper bug: we verified the pipeline by explaining a *known linear
function* of the same features with the same explainer — LIME recovered it with **R² = 1.00** and
the correct top-3. The low fidelity is a property of the model/data:

1. **369 features, many correlated** (the three external scores, their mean/min/product, and the
   table aggregates). Random perturbations move correlated features independently, creating
   neighbourhoods that the black box processes very differently from the observation itself.
2. **Non-linear interactions.** Gradient-boosted trees with depth 8 model interaction effects that
   a local linear fit cannot capture.
3. **Structural missingness.** The imputed LIME row is a real approximation of the applicant
   (mean shift 0.29 log-odds), and missingness itself is informative to the tree model.
4. **Discretised continuous features.** LIME explains "EXT_SOURCE_MEAN ≤ 0.45"-style bins, so its
   coefficients are coarse relative to SHAP's exact per-unit attribution.

**Where both methods agree, they usually agree on direction.** Across the 41 cases with at least
one shared top-3 feature, 40 (97.6%) had 100% directional agreement (mean 0.99). Disagreement is
mostly about *which* features matter, not about whether a feature raises or lowers risk — consistent
with credit intuition and with the correlation structure.

### 6.2 Case 1 — highest fidelity with full agreement (applicant 141775)

Raw score −2.546 (p = 7.3%), LIME R² **0.274**, top-3 overlap **3/3**, directional agreement
**100%**. Both methods name `EXT_SOURCE_MEAN`, `EXT_SOURCE_3`, `EXT_SOURCE_MIN` — the same
three features, the same signs. LIME's local prediction (−2.528 at its imputed row) is 0.55
log-odds from the black box there (−3.076). This is the best full-agreement case in the set, and
even here R² is 0.27: the ceiling for a local linear approximation of this model is 0.30.

### 6.3 Case 2 — lowest fidelity (applicant 146375)

Raw score −2.709 (p = 6.2%), LIME R² **0.090**, overlap **1/3** (`OWN_CAR_AGE`, same sign). LIME
names `DOCUMENTS_PROVIDED`, `OWN_CAR_AGE`, `CODE_GENDER`; SHAP names
`BUREAU_AMT_CREDIT_MAX_OVERDUE_SUM`, `OWN_CAR_AGE`, `BUREAU_AMT_CREDIT_MAX_OVERDUE_MEAN`. LIME's
local prediction (−3.155) is 0.24 log-odds off the black box at its row (−2.910). The explanation
should not be presented to this applicant as "the reasons": the local surrogate is a poor copy of
the model here. This is exactly the case where a deployed system should fall back to SHAP (or to
the global scorecard) rather than show LIME.

### 6.4 Case 3 — substantial disagreement (applicant 389502)

Raw score −4.343 (p = 1.3%), LIME R² 0.101, overlap **0/3**. LIME: `OWN_CAR_AGE`, `CODE_GENDER`,
`INST_LAST1Y_DAYS_LATE_MEAN`. SHAP: `EXT_SOURCE_MEAN`, `EXT_SOURCE_PROD`, `EXT_SOURCE_1`. SHAP
reconstruction is exact (error 0.0000) and distributes attribution across the three correlated
external scores (and their product), while LIME's weak neighbourhood fit (R² 0.10, local prediction
error 0.98 log-odds) assigns the movement to unrelated proxies. With multicollinear inputs the two
methods are answering slightly different questions — SHAP "how much does this feature contribute
given the others", LIME "what linear approximation fits this neighbourhood" — and the answers
diverge. Directional agreement cannot even be computed because nothing is shared.

### 6.5 Seed stability (five seeds, applicant 389502)

| Seed | LIME local R² | Local prediction (log-odds) | Top-3 features |
|---|---|---|---|
| 0 | 0.111 | −3.365 | CODE_GENDER, EXT_SOURCE_PROD, CC_CNT_DRAWINGS_ATM_CURRENT_MEAN |
| 1 | 0.098 | −3.326 | INST_LAST1Y_DAYS_LATE_MEAN, CODE_GENDER, EXT_SOURCE_MEAN |
| 2 | 0.113 | −3.452 | CODE_GENDER, EXT_SOURCE_MEAN, EXT_SOURCE_PROD |
| 3 | 0.106 | −3.347 | CODE_GENDER, INST_LAST1Y_DAYS_LATE_MEAN, EXT_SOURCE_PROD |
| 4 | 0.112 | −3.400 | CODE_GENDER, EXT_SOURCE_PROD, EXT_SOURCE_MEAN |

Top-3 overlap with seed 0: 1.00, 0.33, 0.67, 0.67, 0.67. Mean pairwise Jaccard **0.52**; fidelity
stays in a narrow 0.098–0.113 band while the *list of reasons* changes. `CODE_GENDER` is present in
all five seeds, while the remaining two slots rotate among `EXT_SOURCE_PROD`, `EXT_SOURCE_MEAN`,
`INST_LAST1Y_DAYS_LATE_MEAN`, and `CC_CNT_DRAWINGS_ATM_CURRENT_MEAN`.

![Seed stability](outputs/figures/fig9_seed_stability.png)

**Implication for practice.** TreeSHAP is exact and deterministic; LIME on this feature set is
neither. A regulated process should treat SHAP as the primary attribution, LIME as a
cross-check, and should suppress a LIME explanation when its local R² is below a threshold (here:
always below 0.5). The application shows the fidelity next to every LIME chart precisely so a
reviewer can make that judgement.

### 6.6 A fairness observation worth flagging

Gender is the black box's **3rd most important feature** by mean |SHAP|, and it appears in LIME's
top-3 for several applicants. The separate 6-line scorecard (site) does not use gender, yet still
declines 13.2% of men vs 8.9% of women — proxies carry part of the signal. Any deployment using
this model for decisions would need a formal disparate-impact review; explanations alone do not
make a model fair.

---

## 7. Application and deployment

### 7.1 Architecture and MLOps

```
Kaggle CSVs ──► 01_features.py ──► features.parquet (369 features, one row per applicant)
                                      │
                    02_blackbox.py ───┴──► lgb_fold0..4.txt  (saved boosters, 16 MB)
                                      │    blackbox_metrics.json
        08_baselines.py  (tuning + logistic/RF/XGB/LGBM comparison)
        10_app_data.py   (LIME background 1,500 rows, 200 holdout applicants, form metadata)
                                      │
                       streamlit_app.py  ──►  loads artifacts, infers, explains
                                      │
        09_eval.py  (50-case evaluation, cases, 5-seed stability)
```

- **Inference only.** The app loads `lgb_fold*.txt` and `lime_background.parquet`; it never calls
  `fit`. Model files are committed to the repository (16 MB), so the deployed app needs no data
  download and no training.
- **Deterministic artifacts.** Split seed, LIME seed, sample sizes and the 50 evaluation applicants
  are fixed in code; rerunning reproduces the same numbers.
- **Experiment records.** Every tuning candidate is logged with its CV mean/std and runtime
  (`outputs/tuning_runs.csv`); model choices and sizes are in `outputs/model_details.json`; all
  evaluation outputs are CSV/JSON, not screenshots.
- **Pinned environment.** `requirements.txt` pins all 12 direct dependencies (Python 3.12).
- **Reproduction.** `README.md` gives the exact script order and the Kaggle download step. The
  only uncommitted artifact is `blackbox_preds.parquet` (it contains Kaggle labels; competition
  rules forbid redistribution) — `02_blackbox.py` recreates it.

### 7.2 The application

`streamlit_app.py` — one observation, two explanations, all diagnostics visible:

1. **Input.** Either pick one of 200 held-out applicants (highest risk first) or enter an applicant
   by hand: three external scores, income, loan amount, monthly payment, goods price, age, tenure,
   household size, bureau debt ratio, days late, gender, education, income type. Missing-history
   checkboxes set `NaN`. The form validates: positive amounts, payment ≤ loan, tenure ≤ working
   age, plausible loan-to-goods ratio, external scores in [0, 1]; an invalid form is rejected with
   the specific message.
2. **Prediction.** P(default), P(repay), the approve/decline decision at the saved 10% policy
   cut-off (p = 19.1%), and the raw score in log-odds.
3. **LIME diagnostics** — local weighted fidelity R², the black-box output at LIME's (imputed) row,
   the local surrogate's prediction, and the absolute difference.
4. **SHAP diagnostics** — baseline/expected value, reconstructed output, black-box output, absolute
   reconstruction error (0.000000), with the scale stated explicitly on the panel.
5. **Charts** — SHAP and LIME bars on the same log-odds axis, red for risk-increasing.
6. **Agreement** — top-3 overlap count, the two lists, shared features, directional agreement.
7. **Plain language** — a paragraph for a non-technical reader: the probability, the decision, the
   three strongest drivers in words, how well LIME reproduced the score, and the explicit caveats
   that these are model reasons not causes, that bureau scores are themselves opaque, and that
   proxies for protected attributes can enter the model.
8. **Limitations** and a **validation** expander that loads the 50-case summary from the repo.

The manual-entry path keeps derived features internally consistent (e.g. setting the three external
scores recomputes their mean/min/std/product; setting income/credit/payment recomputes the ratios).

### 7.3 Deployment

**Streamlit Community Cloud (free tier).** Push the repository, then
share.streamlit.io → *New app* → repository `ShariqueBaig/xai-credit-surrogate`, branch `main`,
main file `streamlit_app.py` → *Deploy*. `requirements.txt` is used automatically; the committed
model artifacts mean no other setup is needed. The resulting URL replaces the placeholder at the
top of this report.

**Local run:** `pip install -r requirements.txt && streamlit run streamlit_app.py` (verified on
Streamlit 1.52.2, Windows, Python 3.12; the headless test executes both the picker and the
hand-entry path without exceptions).

**Narrative site (GitHub Pages):** https://shariquebaig.github.io/xai-credit-surrogate/ — the
global-surrogate story, the scorecard calculator, the 3-D partial-dependence comparison and the
gender audit. Static by design; it does not run inference.

### 7.4 Deployment challenges and how they were resolved

| Challenge | Resolution |
|---|---|
| LIME crashes on missing values (`int(NaN)` inside lime_tabular) and every applicant has missing data | For LIME only, fill with dev medians/modes; report the black-box value at that imputed row and measure the shift (mean 0.29 log-odds) instead of hiding it |
| SHAP and LIME were originally on different scales (log-odds vs probability), so agreement was ill-defined | Re-ran LIME in `mode="regression"` on the log-odds; probabilities are now a labelled monotone transform |
| LightGBM refuses a frame whose categorical columns are codes (`categorical_feature do not match`) | Rebuild the frame with pandas `category` dtypes from the saved category levels before every prediction |
| 2.7 GB dataset cannot be shipped to a free host | Ship only the 16 MB of model files plus a 1.2 MB feature-only LIME background and 200 holdout rows; the app never touches raw data |
| Streamlit reruns the whole script on every widget change | `st.cache_resource` for models/explainer, `st.cache_data` keyed by (applicant, seed, samples) for explanations |
| One prediction must not retrain anything | All fitting happens in scripts 01/02/08; the app only loads artifacts |

---

## 8. Limitations

1. **Fidelity ≠ truth.** Both methods explain the model, not the applicant's real creditworthiness.
2. **LIME is a poor local approximation of this model** (mean R² 0.17, never above 0.30) and its
   reasons are only partly seed-stable (Jaccard 0.52). Its explanations should be treated as
   indicative, not evidentiary.
3. **SHAP values split credit among correlated features**, so "the most important feature" is a
   property of this model and this feature set, not of the world.
4. **The explanation is partly circular** — the model's strongest drivers are external bureau
   scores with undisclosed formulas, so "your external score is low" is faithful but barely
   actionable.
5. **LIME's row is median-imputed**, which moves the explained point by 0.29 log-odds on average.
6. **One holdout split, one black-box configuration.** No repeated-seed confidence intervals for
   the model comparison (the tuning CV std is reported instead).
7. **Fairness is out of scope.** Gender is a top-3 driver; the report flags it but does not test
   mitigation.
8. **Single currency/geography.** The dataset is one lender's portfolio; the scorecard thresholds
   and the decline policy do not transfer without recalibration.

---

## 9. Links, contributions and AI-tool declaration

**Links**

- Deployed application: _[Streamlit Community Cloud URL — add after deploying §7.3]_
- GitHub repository: https://github.com/ShariqueBaig/xai-credit-surrogate
- Narrative project site: https://shariquebaig.github.io/xai-credit-surrogate/

**Individual contributions**

| Member | Contribution |
|---|---|
| Muhammad Sharique Baig (28369) | Multi-table data engineering & feature pipeline (`01_features.py`), exploratory data analysis (`07_eda.py`), LightGBM 5-fold black-box model (`02_blackbox.py`), global surrogate study & interactive project site (`03_surrogate.py`–`06_web_extras.py`, `site/`), repository & MLOps packaging (`requirements.txt`, deployment setup), and report sections on problem framing, dataset/preprocessing, modeling & deployment. |
| Maira Aijaz (28552) | Baseline and hyperparameter tuning experiments across Logistic Regression, Random Forest, XGBoost, and LightGBM (`08_baselines.py`), shared inference and LIME/SHAP explainability layer (`explain_lib.py`, `10_app_data.py`), Streamlit web application & input validation (`streamlit_app.py`), 50-observation explanation evaluation, 3-case analysis & 5-seed stability study (`09_eval.py`), and report sections on model comparison, explainability methodology, evaluation findings & limitations. |

**Declaration of AI tools.** AI assistants (Claude, Freebuff) were used for code scaffolding,
debugging and drafting text. Every number in this report is produced by the scripts in `src/` and
stored in `outputs/`; all team members have reviewed the implementation, results and explanations
and can defend them.

---

## Appendix A — Reproducing everything

```bash
# 1. data (accept the competition rules first)
kaggle competitions download -c home-credit-default-risk -p D:/data/home-credit
#    unzip, then set DATA_DIR in src/config.py

# 2. from src/
python 01_features.py     # 7 tables -> features.parquet (369 features)      ~3 min
python 02_blackbox.py     # LightGBM 5-fold, holdout AUC 0.7948               ~11 min
python 03_surrogate.py    # global surrogate study (site)                     ~15 min
python 04_explain.py      # SHAP study, report figures fig1-fig5              ~10 min
python 05_web_data.py     # LIME for the site + site data                     ~30 min
python 06_web_extras.py   # extra site data
python 07_eda.py          # EDA summary + fig6                                ~1 min
python 08_baselines.py    # tuning + logistic/RF/XGB/LGBM comparison, fig7    ~20 min
python 10_app_data.py     # app artifacts (LIME background, holdout sample)    ~1 min
python 09_eval.py         # 50-case evaluation, cases, 5-seed stability       ~5 min

# 3. application
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Script order matters only in that 03/04/05/06 need 02, and 09/10 need 02 and 10.

## Appendix B — Where each required number lives

| Requirement | File |
|---|---|
| EDA | `outputs/eda_summary.json`, `figures/fig6_eda.png` |
| Hyperparameter experiments | `outputs/tuning_runs.csv`, `outputs/model_details.json` |
| Model comparison | `outputs/model_comparison.csv`, `figures/fig7_model_comparison.png` |
| 50-observation statistics | `outputs/explain_eval.csv`, `outputs/explain_eval_summary.json` |
| Three case studies | `outputs/case_analysis.md` |
| Five-seed stability | `outputs/seed_stability.json`, `figures/fig9_seed_stability.png` |
| LIME / SHAP diagnostics per applicant | live in the app (`streamlit_app.py`) |
| Global surrogate study (extra) | `RESULTS.md`, `outputs/surrogate_curve.csv`, site |
