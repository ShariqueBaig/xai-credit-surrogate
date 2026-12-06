# Six Lines vs the Black Box — and a LIME/SHAP explanation app

Explainable AI project (IML, IBA Karachi, Fall 2026). Two connected deliverables on the same
Home Credit credit-default model:

1. **Assignment app** (`streamlit_app.py`): one applicant → predicted probability + local **LIME**
   and **SHAP** explanations on the same log-odds scale, with LIME local fidelity, SHAP
   reconstruction error, top-3 and directional agreement, and a plain-language summary.
2. **Global surrogate study** (the site): a 6-line points scorecard trained to copy the same black
   box, showing how much accuracy simplicity costs.

**Links**

| | |
|---|---|
| Deployed app | https://xai-credit-surrogate-dbqgu37k7wkshy4xdzww3s.streamlit.app/ |
| Narrative site | https://shariquebaig.github.io/xai-credit-surrogate/ |
| Report | [REPORT.md](REPORT.md) · full numbers in [RESULTS.md](RESULTS.md) and `outputs/` |

## Model results (61,502-applicant holdout)

| Model | AUC | Log-loss | Brier | Recall @ 10% decline | Train time |
|---|---|---|---|---|---|
| Logistic regression (interpretable baseline) | 0.7743 | 0.2412 | 0.0668 | 35.6% | 11 s |
| Random Forest (250 trees) | 0.7668 | 0.2446 | 0.0675 | 35.1% | 237 s |
| XGBoost (700 trees) | 0.7927 | 0.2344 | 0.0651 | 38.8% | 114 s |
| **LightGBM (deployed)** | **0.7948** | **0.2337** | **0.0650** | **39.1%** | 686 s |

Hyperparameter search: 15 candidates, 3-fold CV on a 40k dev sample (`outputs/tuning_runs.csv`).
The black box buys +0.0205 AUC and +3.5 pp recall at the policy cut-off over a full logistic
regression — a 9% reduction in ranking error.

## Explanation evaluation (50 random holdout applicants, log-odds scale)

| Metric | Mean | Median | Range |
|---|---|---|---|
| LIME local weighted fidelity R² | 0.170 | 0.143 | 0.090 – 0.303 |
| SHAP absolute reconstruction error | 0.0000 | 0.0000 | exact |
| Top-3 LIME∩SHAP features (of 3) | 1.16 | 1.0 | 0 – 3 |
| Directional agreement (shared features) | 0.99 | 1.00 | 0.50 – 1.00 |

Five LIME seeds on one applicant: mean pairwise Jaccard **0.52**; fidelity stays at 0.098–0.113 while
the top-3 list changes. TreeSHAP is exact and deterministic; LIME is a weak local approximation of
this 369-feature, 4,441-tree model — the app shows both and labels the fidelity so a reader can
judge. Details: `outputs/case_analysis.md`, `outputs/explain_eval.csv`.

### The 6-line surrogate (extra study, on the site)

| | Holdout AUC | Rank corr. with black box | Black-box declines also declined (10%) |
|---|---|---|---|
| LightGBM black box (369 features, 137,640 splits) | 0.795 | 1 | 100% |
| 6-line scorecard surrogate (30 point boxes) | 0.743 | 0.81 | 59% |
| Depth-3 tree surrogate (7 splits) | 0.715 | 0.72 | 50% |

Full discussion: [RESULTS.md](RESULTS.md).

## Data

[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) (Kaggle).
The raw data is not in this repository; download it with the Kaggle CLI after accepting the rules:

```
kaggle competitions download -c home-credit-default-risk
```

Then set `DATA_DIR` in `src/config.py` to the unzipped folder. `outputs/blackbox_preds.parquet`
is not committed (it contains the real labels for every applicant; competition rules forbid
redistribution) — `02_blackbox.py` recreates it.

## Run the app

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The app loads `outputs/models/lgb_fold*.txt` and `outputs/lime_background.parquet`; it never
retrains. Streamlit Community Cloud: push the repo, then share.streamlit.io → New app → repo,
branch `main`, file `streamlit_app.py` → Deploy. `requirements.txt` pins everything.

## Reproduce the analysis

From `src/`, in order (about an hour on a 12-core laptop, most of it the surrogate/site scripts):

```
python 01_features.py     # 7 tables -> one row per applicant, 369 features
python 02_blackbox.py     # LightGBM, 5-fold CV, 20% holdout
python 03_surrogate.py    # surrogate trees (depth 1-8) and scorecards (1-15 features)
python 04_explain.py      # SHAP, report figures, local explanations
python 05_web_data.py     # LIME + data for the narrative site
python 06_web_extras.py   # trade-off, calibration and gender data for the site
python 07_eda.py          # EDA summary + fig6
python 08_baselines.py    # tuning log + logistic/RF/XGB/LightGBM comparison, fig7
python 10_app_data.py     # app artifacts: LIME background, holdout sample, form metadata
python 09_eval.py         # 50-case evaluation, case studies, five-seed stability
```

Python 3.12 with the versions pinned in `requirements.txt` (lightgbm 4.7, scikit-learn 1.7,
xgboost 3.3, shap 0.52, lime 0.2.0.1, streamlit 1.52, pandas 2.3).

## Layout

```
streamlit_app.py        deployed app (inference only)
REPORT.md               assignment report
RESULTS.md              all measured numbers (surrogate study + assignment results)
src/
  config.py             paths, seed, holdout fraction, folds
  01_features.py        7 tables -> features.parquet
  02_blackbox.py        LightGBM 5-fold -> saved boosters + predictions
  03_surrogate.py       global surrogate trees/scorecards
  04_explain.py         TreeSHAP study, figures 1-5
  05_web_data.py        LIME + site data
  06_web_extras.py      site extras
  07_eda.py             EDA + fig6
  08_baselines.py       tuning + model comparison + fig7
  09_eval.py            50-observation explanation evaluation + cases + seeds
  10_app_data.py        app artifacts
  explain_lib.py        shared inference/explanation layer used by app and 09
outputs/                metrics, figures, models, evaluation records, app artifacts
site/                   narrative site (GitHub Pages)
```
