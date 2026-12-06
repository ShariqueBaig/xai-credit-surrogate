# Results: explaining a credit-default black box with a simple surrogate

All numbers are on the **20% holdout** (61,502 applicants never used for training).
Sources: `outputs/blackbox_metrics.json`, `outputs/surrogate_curve.csv`, `outputs/scorecard_6_base.json`,
`outputs/explain_summary.json`, `outputs/local_explanations.md`, figures in `outputs/figures/`.

> Part I below is the global-surrogate study shown on the project site. Part II (after
> "assignment deliverables") holds the Project 2 material: model comparison with tuning, the
> deployed LIME/SHAP app, and the 50-observation explanation evaluation. Report: `REPORT.md`.

## 1. The black box
LightGBM on **369 features** built from 7 tables (application, credit bureau, bureau monthly balances,
previous applications, POS loans, installment payments, credit cards); 307,507 applicants, 8.07% defaulted.

| | AUC |
|---|---|
| 5-fold CV (out-of-fold) | 0.7917 (folds 0.7901-0.7931) |
| **Holdout** | **0.7948** |

That is in line with strong single models on this competition (winners ~0.806 with large ensembles).

## 2. The simple surrogates
Both surrogates learn the black box's predicted log-odds, not the true default label.

| Model | Size | Fidelity R² | Rank corr. | Black-box declines also declined* | AUC on real defaults |
|---|---|---|---|---|---|
| Black box (LightGBM) | 369 features, ~4,400 trees | 1 | 1 | 100% | **0.795** |
| Surrogate tree, depth 2 | 4 rules | 0.49 | 0.70 | 46% | 0.703 |
| **Surrogate tree, depth 3** | **8 rules, 4 features** | 0.54 | 0.72 | 50% | 0.715 |
| Surrogate tree, depth 8 | 119 rules | 0.66 | 0.81 | 58% | 0.741 |
| **Surrogate scorecard, 6 features (printed integer points)** | **6 lines, 30 bins** | **0.67** | **0.81** | **59%** | **0.743** |
| Surrogate scorecard, 15 features | 15 lines | 0.79 | 0.89 | 68% | 0.761 |

\*Policy: decline the riskiest 10% of applicants. Plain "same decision" agreement is 90-93% for all models, but
two random models already agree ~82% at a 10% decline rate, so the overlap of declined applicants is the honest metric.

**Headline:** a **6-line points scorecard** reproduces the black box's ranking with rank correlation 0.81
and keeps **82% of its predictive lift over random** ((0.743-0.5)/(0.795-0.5)), while a loan officer can
score an applicant by hand. Rounding to integer points cost nothing (fitted card AUC 0.7430, printed card 0.7427).

### The 6-feature scorecard (start at 484 points, add the points for each line; higher = safer)
| Line | Range | Points |
|---|---|---|
| External credit score (mean of 3 bureaus) | < 0.33 / 0.33-0.47 / 0.47-0.59 / 0.59-0.68 / ≥ 0.68 | 0 / 21 / 38 / 51 / 62 |
| Highest debt-to-credit ratio on bureau loans | < 0.70 / 0.70-0.90 / 0.90-0.94 / 0.94-1.01 / ≥ 1.01 / no bureau loans | 22 / 19 / 15 / 9 / 0 / 10 |
| Loan amount ÷ price of goods | < 1.10 / 1.10-1.16 / 1.16-1.21 / 1.21-1.32 / ≥ 1.32 | 15 / 12 / 6 / 3 / 0 |
| Worst days-late on an installment in the last year | 0 / 1 / 2-4 / 5-7 / ≥ 8 / no history | 23 / 18 / 13 / 8 / 0 / 18 |
| Time in current job | > 18.6 yrs / 10.8-18.6 / 5.9-10.8 / 3.4-5.9 / < 3.4 / not employed (pensioner) | 18 / 13 / 8 / 4 / 0 / 13 |
| Higher education | yes / no | 11 / 0 |

Scale: 600 points = 50:1 good:bad odds; every +20 points halves the odds of default.
Decline cut-off at the 10% policy ≈ 536 points. (Days in the code are converted to years here: −6788 days ≈ 18.6 yrs.)

### The depth-3 tree (fig4)
Five of its seven splits use the **external credit scores** (EXT_SOURCE mean/min/product); the other two
use the bureau debt-to-credit ratio. Leaf default risk ranges from 1.2% to 23.3%.

## 3. Findings for the discussion

1. **Simplicity is cheap at first, then expensive.** Fidelity rises steeply up to ~6 features or depth 3 and
   then flattens (fig1); each extra scorecard line after 6 buys only ~+0.014 of R² (0.667 → 0.789 over 9 more lines). The black box spreads its
   importance across a long tail: the top 10 features hold only **29%** of total |SHAP|, the 6 scorecard features
   only **13%** (features used by either surrogate together: 18%). That long tail is exactly what no small surrogate can copy.
2. **Learning from the black box helps simple trees.** At every depth the surrogate tree beats a tree of the same
   size trained on the true labels (depth 3: AUC 0.715 vs 0.708; rank corr. 0.72 vs 0.70) because the black box's
   smooth risk scores are a less noisy target than 0/1 outcomes (a form of knowledge distillation).
   For the linear scorecard the gain is negligible (0.743 vs 0.741): a linear model already extracts that signal.
3. **Same story, different volume (fig5).** For all 6 scorecard features the direction of the effect matches
   the black box's SHAP values (lower external score, higher debt ratio, larger loan-to-price, recent late
   payments and short employment all raise risk). The scorecard's steps are *taller* than the SHAP spread because
   each line also absorbs the effect of correlated features it left out. One shape difference: the black box's
   late-payment effect **saturates after ~9 days late**, the scorecard keeps it flat at its maximum from 8 days.
4. **A simple explanation can hide a sensitive feature.** In the black box, **CODE_GENDER is the 3rd most
   important feature** by mean |SHAP|; the 6-feature scorecard does not use it (gender only enters at line 14).
   So an auditor who reads only the surrogate would miss that the deployed model leans on gender, which is
   prohibited in credit decisions in many jurisdictions. This is the key limitation of global surrogates:
   *they explain an approximation, and what the approximation drops can be what matters most.*
5. **The explanation is partly circular.** The black box (and especially the tree) mostly defers to
   EXT_SOURCE_1/2/3, which are themselves scores from external bureaus with undisclosed formulas.
   "Declined because your external score is low" is faithful but not very actionable.

## 4. Local explanations (outputs/local_explanations.md)
- **Declined by both** (applicant 177690, did *not* default): black box 33.1%; scorecard 523 points,
  losing most points on 10 days late on an installment (0/23), job < 3.4 yrs (0/18) and a middling external score
  (21/62). The depth-3 tree would give only 6.8%, so the tree alone would have approved this applicant.
- **Disagreement** (applicant 263666, black box declined at 21.3%, cut-off 19.4%; scorecard 537 = 1 point above the
  cut-off): the black box puts extra weight on the low *minimum* and 3rd external score (EXT_SOURCE_MIN, EXT_SOURCE_3),
  which the scorecard does not contain. A borderline case: the surrogate's reasons are right, its weights are not.
- **Approved by both** (applicant 121742): 595 points; full points for no late payments and low debt.

## 4a. Gender by group (`src/06_web_extras.py`)
| Holdout, 10% decline policy | Women | Men |
|---|---|---|
| Share of applicants | 65.8% | 34.2% |
| Really defaulted (all 307,507) | 7.0% | 10.1% |
| Black-box mean SHAP for CODE_GENDER (5,000 holdout) | -0.08 | +0.15 |
| Black-box mean predicted risk | 6.9% | 9.9% |
| Declined by black box | 7.6% | 14.6% |
| Declined by 6-line scorecard (no gender input) | 8.9% | 13.2% |

Dropping gender from the surrogate does not remove the gap: proxies (employment etc.) carry part of it.

Calibration check of the printed scorecard: e.g. 560-569 points band, 7,790 holdout applicants, 7.8% defaulted vs the card's 6.7% at 563 points.

## 4b. LIME (added later, `src/05_web_data.py`)
160 holdout applicants (40 per agree/disagree group), lime 0.2.0.1, 2,500 samples, 6 features, run twice (seeds 42, 142).
Missing values filled with dev-set medians for LIME only.
- LIME vs SHAP, top-5 features in common: **2.7 / 5** on average (histogram 0..5: 0,17,45,63,33,2).
- LIME vs itself with a new seed: **3.9 / 5** (histogram: 0,0,1,41,91,27). TreeSHAP is exact, so 5/5.
- Takeaway: with 369 correlated features LIME's perturbations give unstable, only half-SHAP-consistent reasons.

## 5. Limitations
- Fidelity ≠ truth: the surrogate explains the model, not why people default (no causality).
- The root of the tree shows 4.9% average risk vs. the 8.1% default rate because the tree averages log-odds;
  rankings, not calibrated probabilities, are what the surrogate is judged on.
- Single holdout split and one black-box configuration; no repeated-seed confidence intervals yet.

---

# Part II: assignment deliverables (deployed app, model comparison, LIME/SHAP evaluation)

The sections above document the global-surrogate study shown on the project site. Sections 6-8
below are the graded Project 2 deliverables: model comparison with tuning, the LIME/SHAP
application, and the 50-observation evaluation of the explanation pipeline. The full narrative is
in `REPORT.md`.

## 6. Model comparison and hyperparameter experiments

Protocol: 15 candidates, stratified 3-fold CV on a 40,000-row sample of the **dev** set only; best
config refit on all 246,005 dev rows; one scoring on the 61,502 holdout. Records:
`outputs/tuning_runs.csv`, `outputs/model_details.json`, `outputs/model_comparison.csv`.

Best CV AUC per family: logistic (C=0.01) **0.7602 ± 0.0070**, Random Forest (leaf 20) 0.7564 ±
0.0169, XGBoost (depth 5, min-child-weight 10) **0.7720 ± 0.0098**, LightGBM (31 leaves, colsample
0.3) 0.7670 ± 0.0092.

| Model | AUC | Log-loss | Brier | Recall @10% | Precision @10% | Train s | Size |
|---|---|---|---|---|---|---|---|
| Logistic regression | 0.7743 | 0.2412 | 0.0668 | 35.6% | 28.7% | 11 | 492 coefficients |
| Random Forest | 0.7668 | 0.2446 | 0.0675 | 35.1% | 28.3% | 237 | 250 trees, 1.85M nodes |
| XGBoost | 0.7927 | 0.2344 | 0.0651 | 38.8% | 31.4% | 114 | 700 trees |
| **LightGBM (deployed)** | **0.7948** | **0.2337** | **0.0650** | **39.1%** | **31.5%** | 686 | 4,441 trees (5 folds) |

Reading: the black box buys **+0.0205 AUC** and **+3.5 pp recall** at the 10% policy over a full
logistic regression (a 9.1% reduction in ranking error), which justifies losing built-in
interpretability. Random Forest never beats logistic regression here (its `sqrt` feature sampling
is too weak for 369 correlated inputs). XGBoost is within 0.0021 AUC at 6x less training time, so
the choice of LightGBM rests on the last 0.002 AUC plus native NaN handling and exact TreeSHAP.

## 7. Explanation pipeline on 50 random holdout observations

Scale: the black box's **log-odds** for both methods. LIME is run in `mode="regression"` with
3,000 samples, 6 displayed features, seed 42; SHAP is exact TreeSHAP averaged over the 5 folds.
Per-row results `outputs/explain_eval.csv`; statistics `outputs/explain_eval_summary.json`.

| Metric | Mean | Median | Min | Max |
|---|---|---|---|---|
| LIME local weighted fidelity R² | 0.170 | 0.143 | 0.090 | 0.303 |
| SHAP absolute reconstruction error | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Top-3 overlap (of 3) | 1.16 | 1.0 | 0.0 | 3.0 |
| Directional agreement (shared) | 0.99 | 1.00 | 0.50 | 1.00 |

- Full top-3 agreement in 2/50 cases; at least 2/3 in 30% (15/50); directional agreement was 100%
  in 40 of 41 cases with at least one shared feature and 50% in 1 case (the other 9 shared nothing,
  so it is undefined).
- Mean |LIME local prediction - black box| = 0.65 log-odds; mean shift caused by LIME's
  median-imputed row = 0.29 log-odds.
- LIME's fidelity is genuinely low, not a wrapper bug: explaining a known linear function with the
  same explainer gives R² = 1.00 and the correct top-3.

Fig 8: `outputs/figures/fig8_explanation_eval.png`.

### 7a. Cases and seed stability

`outputs/case_analysis.md` contains the three required cases: applicant 141775 (LIME R² 0.274,
top-3 3/3, all directions agree), applicant 146375 (lowest fidelity, R² 0.090, 1/3 overlap), and
applicant 389502 (0/3 overlap, LIME names `OWN_CAR_AGE`/`CODE_GENDER`/`INST_LAST1Y_DAYS_LATE_MEAN`
while SHAP names `EXT_SOURCE_MEAN`/`EXT_SOURCE_PROD`/`EXT_SOURCE_1`).

Five-seed check on applicant 389502 (`outputs/seed_stability.json`): fidelity 0.098-0.113, top-3
overlap with seed 0 of 1.00/0.33/0.67/0.67/0.67, mean pairwise Jaccard **0.52**. `CODE_GENDER`
persists across all five seeds; the other two slots rotate. Fig 9: `outputs/figures/fig9_seed_stability.png`.

## 8. Application and MLOps

`streamlit_app.py` loads `outputs/models/lgb_fold*.txt` (16 MB) and
`outputs/lime_background.parquet` (1.2 MB, features only) and never retrains. It accepts either one
of 200 held-out applicants or a hand-entered applicant (validated: positive amounts, payment <=
loan, tenure <= working age, external scores in [0,1]), and shows probability + decision, LIME
diagnostics (weighted R², black box at LIME's row, local prediction, absolute difference), SHAP
diagnostics (baseline, reconstructed output, absolute error, scale), both charts, top-3 and
directional agreement, a plain-language paragraph and the limitations list.

Reproduction order, pinned dependencies (`requirements.txt`) and the Streamlit Community Cloud
deployment steps are in `README.md`. The app was verified headlessly with Streamlit's `AppTest`
(both input paths run without exceptions).
