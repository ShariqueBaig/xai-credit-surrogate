# Case analysis: three representative holdout applicants

Evaluation set: 30 randomly drawn holdout applicants (seed 7), explained on the black box's
log-odds scale. LIME: 3,000 perturbation samples, 6 displayed features, seed 42.
SHAP: exact TreeSHAP averaged over the 5 fold models.

Across the 30 cases the mean LIME local fidelity was 0.17
(max 0.30), SHAP reconstruction error was exactly 0, and the mean
top-3 overlap was 1.2/3. Because no case is high-fidelity in absolute
terms, case 1 below is the **highest-fidelity case that also has full top-3 agreement**; the low
absolute numbers are themselves the finding, discussed under case 2.

## 1. High LIME fidelity with strong LIME-SHAP agreement

**Applicant 322158** — black box p(default) = **14.6%**, raw score **-1.768** log-odds.

external credit score (average of 3 bureaus) = 0.38 | highest debt-to-credit ratio on bureau loans = missing | loan amount relative to the price of the goods = 1.26 | worst days late on an installment in the last year = 0.00 | time in the current job = 1.33 | monthly loan payment = 22,936

| | LIME | SHAP |
|---|---|---|
| top-3 features | EXT_SOURCE_MEAN, EXT_SOURCE_MIN, CREDIT_TO_GOODS | EXT_SOURCE_MIN, EXT_SOURCE_MEAN, CREDIT_TO_GOODS |
| shared features | EXT_SOURCE_MEAN, EXT_SOURCE_MIN, CREDIT_TO_GOODS | |
| top-3 overlap | **3 / 3** | |
| local weighted fidelity R² | **0.262** | — |
| black-box output | -2.522 | -1.768 |
| local surrogate / reconstructed output | -2.379 | -1.768 |
| absolute error | 0.143 | 0.0000 |
| directional agreement (shared) | 100% | |

*LIME cannot take missing values. Its row is filled with the saved population medians (the model's
output at that imputed row is the LIME-column black-box value above; mean shift across the 30 cases
was 0.29 log-odds). SHAP and the prediction use the raw applicant.*

**Why these numbers.** This is the best case in the set: LIME's local fit reaches R² 0.26 (against a 30-case mean of 0.17) and both methods rank exactly the same three features highest, with the same signs. LIME's local prediction (-2.38 at its imputed row) is 0.14 log-odds from the black box there. The applicant sits where the model's response is comparatively smooth in the directions LIME perturbs, so a weighted linear fit captures more of it than usual. Even here R² is far from 1: no observation in the 30 exceeded 0.30, which is the honest ceiling for a local linear approximation of this model.


## 2. Low LIME fidelity

**Applicant 389595** — black box p(default) = **3.7%**, raw score **-3.248** log-odds.

external credit score (average of 3 bureaus) = 0.47 | highest debt-to-credit ratio on bureau loans = missing | loan amount relative to the price of the goods = 1.00 | worst days late on an installment in the last year = 3.00 | time in the current job = 0.55 | monthly loan payment = 28,890

| | LIME | SHAP |
|---|---|---|
| top-3 features | DOCUMENTS_PROVIDED, OWN_CAR_AGE, CODE_GENDER | NAME_FAMILY_STATUS, CREDIT_TO_GOODS, CC_UTILISATION_MAX |
| shared features | none | |
| top-3 overlap | **0 / 3** | |
| local weighted fidelity R² | **0.093** | — |
| black-box output | -3.550 | -3.248 |
| local surrogate / reconstructed output | -3.133 | -3.248 |
| absolute error | 0.417 | 0.0000 |
| directional agreement (shared) | n/a | |

*LIME cannot take missing values. Its row is filled with the saved population medians (the model's
output at that imputed row is the LIME-column black-box value above; mean shift across the 30 cases
was 0.29 log-odds). SHAP and the prediction use the raw applicant.*

**Why these numbers.** LIME's local fit is weak here (R² 0.09); its local prediction (-3.13) is 0.42 log-odds away from the black box at its imputed row (-3.55). With 369 correlated inputs, sampling neighbours flips many features at once (including derived ratios such as the EXT_SOURCE mean/min/product), so the weighted linear surrogate cannot reproduce the model's response surface around this point. Low fidelity means the reasons should not be trusted as a description of *this* prediction.


## 3. Substantial disagreement between LIME and SHAP

**Applicant 269583** — black box p(default) = **2.4%**, raw score **-3.719** log-odds.

external credit score (average of 3 bureaus) = 0.61 | highest debt-to-credit ratio on bureau loans = 0.00 | loan amount relative to the price of the goods = 1.15 | worst days late on an installment in the last year = 2.00 | time in the current job = 2.31 | monthly loan payment = 41,692

| | LIME | SHAP |
|---|---|---|
| top-3 features | OWN_CAR_AGE, AMT_ANNUITY, CODE_GENDER | EXT_SOURCE_MEAN, EXT_SOURCE_PROD, EXT_SOURCE_1 |
| shared features | none | |
| top-3 overlap | **0 / 3** | |
| local weighted fidelity R² | **0.109** | — |
| black-box output | -3.769 | -3.719 |
| local surrogate / reconstructed output | -2.914 | -3.719 |
| absolute error | 0.855 | 0.0000 |
| directional agreement (shared) | n/a | |

*LIME cannot take missing values. Its row is filled with the saved population medians (the model's
output at that imputed row is the LIME-column black-box value above; mean shift across the 30 cases
was 0.29 log-odds). SHAP and the prediction use the raw applicant.*

**Why these numbers.** SHAP reconstruction is exact (error 0.0000) while LIME's local fit is weak (R² 0.11), and the two methods name completely different reasons: 0 of the top 3 features are shared, so directional agreement cannot be computed. SHAP distributes credit across the three highly correlated external scores and features it considers redundant, while LIME's neighbourhood sampling can attribute the same movement to a single correlated proxy. This is expected with multicollinear features and is the main reason the report recommends SHAP for regulated decisions and LIME only as a cross-check.


## Seed stability: five LIME seeds for applicant 269583

| seed | local weighted R² | LIME local prediction (log-odds) | top-3 features |
|---|---|---|---|
| 0 | 0.122 | -3.291 | CODE_GENDER, EXT_SOURCE_PROD, AMT_ANNUITY |
| 1 | 0.102 | -2.916 | INST_LAST1Y_DAYS_LATE_MEAN, CODE_GENDER, AMT_ANNUITY |
| 2 | 0.123 | -3.003 | CODE_GENDER, AMT_ANNUITY, EXT_SOURCE_PROD |
| 3 | 0.117 | -3.059 | CODE_GENDER, AMT_ANNUITY, INST_LAST1Y_DAYS_LATE_MEAN |
| 4 | 0.125 | -3.335 | CODE_GENDER, EXT_SOURCE_PROD, EXT_SOURCE_MEAN |

Top-3 overlap with seed 0: 1.00, 0.67, 1.00, 0.67, 0.67.
Mean pairwise Jaccard across the five seeds: **0.54**;
fidelity range 0.102–0.125.

**Interpretation.** The features LIME keeps across seeds are only partly stable: the model is
re-explained with the same observation and the same number of samples, and the top-3 list still
moves. Combined with the low average fidelity in the 30-case evaluation
(0.17), this is a LIME property, not a bug in the wrapper:
random perturbations of 369 correlated features produce different neighbourhoods,
and the local ridge fit is unstable when many features carry overlapping information. TreeSHAP is
exact for a tree model and returns identical values for the same observation on every run, which
is why the two methods are reported together rather than interchangeably.
