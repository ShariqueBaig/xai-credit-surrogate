# Case analysis: three representative holdout applicants

Evaluation set: 50 randomly drawn holdout applicants (seed 7), explained on the black box's
log-odds scale. LIME: 3,000 perturbation samples, 6 displayed features, seed 42.
SHAP: exact TreeSHAP averaged over the 5 fold models.

Across the 50 cases the mean LIME local fidelity was 0.17
(max 0.30), SHAP reconstruction error was exactly 0, and the mean
top-3 overlap was 1.2/3. Because no case is high-fidelity in absolute
terms, case 1 below is the **highest-fidelity case that also has full top-3 agreement**; the low
absolute numbers are themselves the finding, discussed under case 2.

## 1. High LIME fidelity with strong LIME-SHAP agreement

**Applicant 141775** — black box p(default) = **7.3%**, raw score **-2.546** log-odds.

external credit score (average of 3 bureaus) = 0.34 | highest debt-to-credit ratio on bureau loans = 0.00 | loan amount relative to the price of the goods = 1.20 | worst days late on an installment in the last year = 4.00 | time in the current job = 13.2 | monthly loan payment = 20,282

| | LIME | SHAP |
|---|---|---|
| top-3 features | EXT_SOURCE_MEAN, EXT_SOURCE_3, EXT_SOURCE_MIN | EXT_SOURCE_MEAN, EXT_SOURCE_3, EXT_SOURCE_MIN |
| shared features | EXT_SOURCE_MEAN, EXT_SOURCE_3, EXT_SOURCE_MIN | |
| top-3 overlap | **3 / 3** | |
| local weighted fidelity R² | **0.274** | — |
| black-box output | -3.076 | -2.546 |
| local surrogate / reconstructed output | -2.528 | -2.546 |
| absolute error | 0.549 | 0.0000 |
| directional agreement (shared) | 100% | |

*LIME cannot take missing values. Its row is filled with the saved population medians (the model's
output at that imputed row is the LIME-column black-box value above; mean shift across the 50 cases
was 0.29 log-odds). SHAP and the prediction use the raw applicant.*

**Why these numbers.** This is the best case in the set: LIME's local fit reaches R² 0.27 (against a 50-case mean of 0.17) and both methods rank exactly the same three features highest, with the same signs. LIME's local prediction (-2.53 at its imputed row) is 0.55 log-odds from the black box there. The applicant sits where the model's response is comparatively smooth in the directions LIME perturbs, so a weighted linear fit captures more of it than usual. Even here R² is far from 1: no observation in the 50 exceeded 0.30, which is the honest ceiling for a local linear approximation of this model.


## 2. Low LIME fidelity

**Applicant 146375** — black box p(default) = **6.2%**, raw score **-2.709** log-odds.

external credit score (average of 3 bureaus) = 0.53 | highest debt-to-credit ratio on bureau loans = 0.00 | loan amount relative to the price of the goods = 1.07 | worst days late on an installment in the last year = missing | time in the current job = 13.4 | monthly loan payment = 25,960

| | LIME | SHAP |
|---|---|---|
| top-3 features | DOCUMENTS_PROVIDED, OWN_CAR_AGE, CODE_GENDER | BUREAU_AMT_CREDIT_MAX_OVERDUE_SUM, OWN_CAR_AGE, BUREAU_AMT_CREDIT_MAX_OVERDUE_MEAN |
| shared features | OWN_CAR_AGE | |
| top-3 overlap | **1 / 3** | |
| local weighted fidelity R² | **0.090** | — |
| black-box output | -2.910 | -2.709 |
| local surrogate / reconstructed output | -3.155 | -2.709 |
| absolute error | 0.245 | 0.0000 |
| directional agreement (shared) | 100% | |

*LIME cannot take missing values. Its row is filled with the saved population medians (the model's
output at that imputed row is the LIME-column black-box value above; mean shift across the 50 cases
was 0.29 log-odds). SHAP and the prediction use the raw applicant.*

**Why these numbers.** LIME's local fit is weak here (R² 0.09); its local prediction (-3.15) is 0.24 log-odds away from the black box at its imputed row (-2.91). With 369 correlated inputs, sampling neighbours flips many features at once (including derived ratios such as the EXT_SOURCE mean/min/product), so the weighted linear surrogate cannot reproduce the model's response surface around this point. Low fidelity means the reasons should not be trusted as a description of *this* prediction.


## 3. Substantial disagreement between LIME and SHAP

**Applicant 389502** — black box p(default) = **1.3%**, raw score **-4.343** log-odds.

external credit score (average of 3 bureaus) = 0.62 | highest debt-to-credit ratio on bureau loans = 0.66 | loan amount relative to the price of the goods = 1.16 | worst days late on an installment in the last year = 0.00 | time in the current job = 0.94 | monthly loan payment = 28,832

| | LIME | SHAP |
|---|---|---|
| top-3 features | OWN_CAR_AGE, CODE_GENDER, INST_LAST1Y_DAYS_LATE_MEAN | EXT_SOURCE_MEAN, EXT_SOURCE_PROD, EXT_SOURCE_1 |
| shared features | none | |
| top-3 overlap | **0 / 3** | |
| local weighted fidelity R² | **0.101** | — |
| black-box output | -4.298 | -4.343 |
| local surrogate / reconstructed output | -3.317 | -4.343 |
| absolute error | 0.981 | 0.0000 |
| directional agreement (shared) | n/a | |

*LIME cannot take missing values. Its row is filled with the saved population medians (the model's
output at that imputed row is the LIME-column black-box value above; mean shift across the 50 cases
was 0.29 log-odds). SHAP and the prediction use the raw applicant.*

**Why these numbers.** SHAP reconstruction is exact (error 0.0000) while LIME's local fit is weak (R² 0.10), and the two methods name completely different reasons: 0 of the top 3 features are shared, so directional agreement cannot be computed. SHAP distributes credit across the three highly correlated external scores and features it considers redundant, while LIME's neighbourhood sampling can attribute the same movement to a single correlated proxy. This is expected with multicollinear features and is the main reason the report recommends SHAP for regulated decisions and LIME only as a cross-check.


## Seed stability: five LIME seeds for applicant 389502

| seed | local weighted R² | LIME local prediction (log-odds) | top-3 features |
|---|---|---|---|
| 0 | 0.111 | -3.365 | CODE_GENDER, EXT_SOURCE_PROD, CC_CNT_DRAWINGS_ATM_CURRENT_MEAN |
| 1 | 0.098 | -3.326 | INST_LAST1Y_DAYS_LATE_MEAN, CODE_GENDER, EXT_SOURCE_MEAN |
| 2 | 0.113 | -3.452 | CODE_GENDER, EXT_SOURCE_MEAN, EXT_SOURCE_PROD |
| 3 | 0.106 | -3.347 | CODE_GENDER, INST_LAST1Y_DAYS_LATE_MEAN, EXT_SOURCE_PROD |
| 4 | 0.112 | -3.400 | CODE_GENDER, EXT_SOURCE_PROD, EXT_SOURCE_MEAN |

Top-3 overlap with seed 0: 1.00, 0.33, 0.67, 0.67, 0.67.
Mean pairwise Jaccard across the five seeds: **0.52**;
fidelity range 0.098–0.113.

**Interpretation.** The features LIME keeps across seeds are only partly stable: the model is
re-explained with the same observation and the same number of samples, and the top-3 list still
moves. Combined with the low average fidelity in the 50-case evaluation
(0.17), this is a LIME property, not a bug in the wrapper:
random perturbations of 369 correlated features produce different neighbourhoods,
and the local ridge fit is unstable when many features carry overlapping information. TreeSHAP is
exact for a tree model and returns identical values for the same observation on every run, which
is why the two methods are reported together rather than interchangeably.
