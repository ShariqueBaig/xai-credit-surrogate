# Local explanations: three holdout applicants

Policy: decline the riskiest 10%. Black-box cut-off p(default) >= 0.194; scorecard cut-off <= 536 points.


## Declined by both

- Applicant `177690`, actually defaulted: **no**
- Black box p(default) = **0.331**; scorecard = **523 points**

**Black box, top SHAP reasons** (+ raises risk):

| feature | value | SHAP (log-odds) |
|---|---|---|
| EXT_SOURCE_MEAN | 0.4096 | +0.225 |
| AMT_ANNUITY | 3.655e+04 | +0.137 |
| DAYS_ID_PUBLISH | -66 | +0.135 |
| INST_LAST1Y_DAYS_LATE_MEAN | 1.667 | +0.128 |
| BUREAU_DAYS_ENDDATE_FACT_MAX | -50 | -0.125 |

**Scorecard, points per line** (max = best possible on that line):

| feature | value | bin | points | max |
|---|---|---|---|---|
| EXT_SOURCE_MEAN | 0.4096 | 0.3345 to < 0.4733 | 21 | 62 |
| BUREAU_DEBT_TO_CREDIT_MAX | 0.9071 | 0.8996 to < 0.9426 | 15 | 22 |
| CREDIT_TO_GOODS | 1.2112 | 1.211 to < 1.317 | 3 | 15 |
| INST_LAST1Y_DAYS_LATE_MAX | 10.0 | >= 7.5 | 0 | 23 |
| DAYS_EMPLOYED | -392.0 | >= -1226 | 0 | 18 |
| NAME_EDUCATION_TYPE=Higher education | 0.0 | < 0.5 | 0 | 11 |

**Depth-3 tree path:** EXT_SOURCE_MEAN <= 0.473  →  EXT_SOURCE_MEAN > 0.335  →  BUREAU_DEBT_TO_CREDIT_MAX <= 0.932  ⇒ predicted p(default) 0.068


## Declined by black box, approved by scorecard (disagreement)

- Applicant `263666`, actually defaulted: **no**
- Black box p(default) = **0.213**; scorecard = **537 points**

**Black box, top SHAP reasons** (+ raises risk):

| feature | value | SHAP (log-odds) |
|---|---|---|
| EXT_SOURCE_MEAN | 0.2664 | +0.479 |
| NAME_EDUCATION_TYPE | Higher education | -0.177 |
| EXT_SOURCE_MIN | 0.245 | +0.173 |
| EXT_SOURCE_3 | 0.2896 | +0.157 |
| BUREAU_AMT_CREDIT_SUM_MEAN | 2.025e+06 | -0.123 |

**Scorecard, points per line** (max = best possible on that line):

| feature | value | bin | points | max |
|---|---|---|---|---|
| EXT_SOURCE_MEAN | 0.2664 | < 0.3345 | 0 | 62 |
| BUREAU_DEBT_TO_CREDIT_MAX | 0.9607 | 0.9426 to < 1.013 | 9 | 22 |
| CREDIT_TO_GOODS | 1.0 | < 1.099 | 15 | 15 |
| INST_LAST1Y_DAYS_LATE_MAX | missing | missing | 18 | 23 |
| DAYS_EMPLOYED | -1160.0 | >= -1226 | 0 | 18 |
| NAME_EDUCATION_TYPE=Higher education | 1.0 | >= 0.5 | 11 | 11 |

**Depth-3 tree path:** EXT_SOURCE_MEAN <= 0.473  →  EXT_SOURCE_MEAN <= 0.335  →  EXT_SOURCE_MIN > 0.125  ⇒ predicted p(default) 0.148


## Approved by both

- Applicant `121742`, actually defaulted: **no**
- Black box p(default) = **0.059**; scorecard = **595 points**

**Black box, top SHAP reasons** (+ raises risk):

| feature | value | SHAP (log-odds) |
|---|---|---|
| PREV_DAYS_LAST_DUE_1ST_VERSION_MAX | 573 | +0.211 |
| EXT_SOURCE_3 | 0.2432 | +0.156 |
| EXT_SOURCE_MIN | 0.2432 | +0.129 |
| AMT_ANNUITY | 1.292e+04 | -0.120 |
| CREDIT_TO_GOODS | 1 | -0.101 |

**Scorecard, points per line** (max = best possible on that line):

| feature | value | bin | points | max |
|---|---|---|---|---|
| EXT_SOURCE_MEAN | 0.5042 | 0.4733 to < 0.5907 | 38 | 62 |
| BUREAU_DEBT_TO_CREDIT_MAX | 0.0 | < 0.6976 | 22 | 22 |
| CREDIT_TO_GOODS | 1.0 | < 1.099 | 15 | 15 |
| INST_LAST1Y_DAYS_LATE_MAX | 0.0 | < 0.5 | 23 | 23 |
| DAYS_EMPLOYED | missing | missing | 13 | 18 |
| NAME_EDUCATION_TYPE=Higher education | 0.0 | < 0.5 | 0 | 11 |

**Depth-3 tree path:** EXT_SOURCE_MEAN > 0.473  →  EXT_SOURCE_MEAN <= 0.591  →  BUREAU_DEBT_TO_CREDIT_MAX <= 0.934  ⇒ predicted p(default) 0.036
