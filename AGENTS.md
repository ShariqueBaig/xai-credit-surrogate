# XAI Assignment: Simple Surrogate for a Complex Credit-Risk Model

> **For any agent / future session: read this whole file first, then continue from "Current status".**
> Keep this file up to date: after any run, update "Current status" and append to the "Run log"
> (never delete old entries; add a "Correction:" line instead). Quote real numbers from output;
> write `not recorded` rather than guessing.

## 1. The assignment (from the student)
- Course: IML (Sem 7, IBA Karachi). Assignment on **Explainable AI (XAI)**.
- Task: take a **big, complex, practical problem**, build a high-performing black-box model,
  then build a **simple XAI surrogate model** that explains it. *The simpler the surrogate, the better.*
- Freedom to pick any dataset. Student has Google AI Pro, so Colab / Kaggle notebooks are available for
  heavy training (local machine also works: 12 cores, 16 GB RAM, Windows, Python 3.12).

## 2. Decisions made so far (and why)
| Decision | Choice | Reason |
|---|---|---|
| Dataset (current) | **Home Credit Default Risk** (Kaggle competition `home-credit-default-risk`) | "Safest" option: real data, 307k applicants, 7 linked tables, credit scoring is the textbook regulated use-case needing explanations (ECOA/Reg B adverse-action reasons, GDPR Art. 22, EU AI Act lists credit scoring as high-risk). |
| Black box | LightGBM, ~500 engineered features, 5-fold CV | Gradient boosting is state of the art for tabular data. Expected AUC ~0.79 single model (Kaggle winners ~0.806 with big stacks; ceiling is the data, not the model). |
| Surrogate target | Black-box **log-odds**, not true labels | That is what makes it a *global surrogate* (it explains the model, not the world). |
| Surrogates | (a) decision tree depth 1-8, (b) points **scorecard** k = 1-15 binned features | Scorecard is how banks actually deploy explainable credit models; tree gives readable rules. |
| Baseline | Same tree / scorecard trained **directly** on true labels | Shows what the surrogate adds/loses vs. just training a simple model. |
| Evaluation | 20% stratified **holdout** never touched in training | Fidelity + accuracy measured on unseen applicants. |

### Options considered for later ("then let's see")
- **PTB-XL ECG** (PhysioNet, 21.8k 12-lead ECGs): neural net (1-D ResNet/InceptionTime) clearly beats
  hand features (~0.93 macro-AUC). Surrogate = shallow tree on cardiologist features (HR, RR irregularity,
  QRS width, QT, ST elevation) via `neurokit2` (PTB-XL+ may ship them precomputed; verify).
  This is the recommended "neural net" version (professor's point: NNs win on large unstructured data;
  on tabular data GBMs usually still win, cf. Grinsztajn et al. 2022).
- **Jigsaw toxicity**: fine-tuned BERT black box, ~20-word sparse logistic surrogate.
- PhysioNet 2019 Sepsis, IEEE-CIS Fraud (features anonymised: weak explanations), NASA C-MAPSS.
- The student's own Kaggle readmission competition (`../Kaggle competition/`): fallback, but data is synthetic.

## 3. Layout
```
XAI Assignment/
  AGENTS.md            <- this file (CLAUDE.md just imports it)
  REPORT.md            <- full Project 2 report (model comparison, app, 50-case evaluation)
  requirements.txt     <- pinned dependencies (Python 3.12)
  streamlit_app.py     <- the deployed app (inference only; loads saved artifacts)
  src/
    config.py          paths, seed=42, holdout 20%, 5 folds
    01_features.py     7 tables -> PROCESSED_DIR/features.parquet (one row per applicant, with TARGET)
    02_blackbox.py     LightGBM 5-fold -> outputs/blackbox_preds.parquet, blackbox_metrics.json, models/lgb_fold*.txt
    03_surrogate.py    trees + scorecards -> outputs/surrogate_curve.csv, scorecard_6.csv, surrogate_tree_depth3.txt, models/surrogates.pkl
    04_explain.py      TreeSHAP + figures + local explanations -> outputs/figures/fig1..fig5, shap_importance.csv, local_explanations.md, explain_summary.json
    05_web_data.py     LIME for the site + outputs/web/data.json
    06_web_extras.py   trade-off, calibration, gender data for the site
    07_eda.py          EDA summary + fig6_eda.png
    08_baselines.py    tuning log + logistic/RF/XGB/LightGBM comparison, fig7 (use --skip-tuning to reuse the log)
    09_eval.py         50-observation LIME/SHAP evaluation, 3 cases, 5-seed stability (fig8, fig9)
    10_app_data.py     app artifacts: lime_background.parquet, app_holdout.parquet, app_meta.json
    explain_lib.py     shared inference/explanation layer (used by 09_eval.py and streamlit_app.py)
  outputs/             small results (figures, csv, models, evaluation records, logs)
```
- **Raw data is OUTSIDE OneDrive**: `D:\data\home-credit\` (2.7 GB CSVs) and `D:\data\home-credit\processed\`.
  On a new machine / Colab / Kaggle: change `DATA_DIR` in `src/config.py`
  (on Kaggle: `/kaggle/input/home-credit-default-risk`, and set PROCESSED_DIR to `/kaggle/working`).
- Download: `kaggle competitions download -c home-credit-default-risk -p D:\data\home-credit` then unzip.
  (Competition rules were accepted on the student's Kaggle account on 2026-11-26.)
- Run order (from `src/`): `python 01_features.py && python 02_blackbox.py && python 03_surrogate.py && python 04_explain.py`

## 4. Method details worth remembering
- Feature engineering: DAYS_EMPLOYED 365243 -> NaN; ratios (CREDIT_TO_INCOME, ANNUITY_TO_INCOME,
  CREDIT_TERM_YEARS, AGE_YEARS, EXT_SOURCE mean/min/std/prod); bureau + bureau_balance (late-month share),
  previous apps (refused/approved splits), POS, installments (DAYS_LATE, PAYMENT_RATIO, last-1-year),
  credit card (utilisation). Readable names on purpose, so surrogate rules read like English.
- Surrogate metrics (holdout): `fidelity_r2` (vs black-box log-odds), `fidelity_spearman`,
  `decision_agreement` and `decline_overlap` at a **10% decline policy**, `auc_true` (vs real default).
- Scorecard: each feature binned (<=5 bins from a small tree on bb log-odds + a "missing" bin), forward
  selection from the top-40 black-box features (selection on 50k dev sample), linear regression on
  bb log-odds, converted to integer points: 600 pts = 50:1 good:bad odds, +20 pts (PDO) halves the odds of default,
  worst bin of each feature = 0 points. `printed_card_metrics` checks the rounded card still works.
- SHAP: LightGBM native TreeSHAP (`pred_contrib=True`) averaged over the 5 fold models on 20k holdout rows.
- Figures use the dataviz reference palette: blue `#2a78d6` (surrogate), orange `#eb6834` (direct/second), muted gray for reference lines.

## 5. Planned report structure
1. Problem & why XAI is required here (regulation, adverse-action reasons).
2. Data + black box (CV AUC, holdout AUC).
3. Global surrogate: fidelity-vs-complexity curves (fig1), accuracy curves vs. direct models (fig2),
   the chosen simple model (depth-3 tree fig4 and 6-feature scorecard table).
4. Sanity check vs SHAP (fig3, fig5): do surrogate and black box tell the same story? Where do they differ?
5. Local explanations: declined, disagreement case, approved (local_explanations.md).
6. Limitations: fidelity ≠ truth; surrogate explains the model, not causality; where fidelity is low.

## 6. Current status
- [x] Environment checked (kaggle CLI 2.2.5, lightgbm 4.7.0, sklearn 1.7.2, shap 0.52.0, pandas 2.3.3).
- [x] Data downloaded and unzipped to `D:\data\home-credit\` (2026-11-26).
- [x] All four scripts written (not yet run end to end; expect small bugs on first run).
- [x] `01_features.py`: 307,507 applicants x 369 features (4 CODE_GENDER=XNA rows dropped), 176 s.
- [x] `02_blackbox.py`: OOF AUC 0.79171, **holdout AUC 0.79477**, 686 s.
- [x] `03_surrogate.py`: done (smoke-tested on fake preds first; added monotone binning,
      headline fidelity metric switched to `decline_overlap`).
- [x] `04_explain.py`: done (fixed: Binner pickled as `__main__.Binner`, registered before unpickling).
- [x] **`RESULTS.md`**: all numbers + findings + scorecard table in plain English. Use it as the report source.
- [x] Final report written as a Claude Doc (2026-11-26): https://claude.ai/artifact/Rii2NJicf2ZNij451JRm9u
      (9 sections + reproducibility, 5 figures embedded; exportable to Word/PDF). Edit that doc, don't recreate it.
- [x] **LIME added** (2026-11-26) in `src/05_web_data.py` (~30 min run; writes `outputs/web/data.json`, 511 KB).
      LIME vs SHAP top-5 overlap 2.7/5; LIME seed stability 3.9/5. Added to RESULTS.md and the report (section 6.4).
- [x] **Interactive website** published: https://claude.ai/artifact/H7yTohqdDBLkAVvYNqofSB
      Source `site/index.html` + `site/data.json` (copy of outputs/web/data.json). d3 7.8.5 + three.js 0.147 (jsDelivr).
      Sections: size dot-field, fidelity slider, 3D partial-dependence landscape (black box surface vs surrogate blocks),
      scorecard calculator + depth-3 tree path, disagreement scatter with policy slider, SHAP importance/dependence,
      per-applicant scorecard/SHAP/LIME, findings. Republish by publishing the same file path (keeps the URL).
      Local preview: `python -m http.server 8765 --directory "XAI Assignment/site"` (launch.json in IML/.claude).
      SOURCE OF TRUTH = `site/artifact.html` (published to the artifact URL above with `url`; it fetches data.json,
      which browsers block from file://). `site/index.html` is GENERATED by `python site/build_standalone.py`
      (data embedded as window.SITE_DATA, ~584 KB) so it opens by double-click. Edit artifact.html, then rebuild
      index.html and republish artifact.html. Never hand-edit index.html.
      Black box size: 5 models, 4,441 trees, 142,081 leaves, 137,640 splits.
- [x] **Site v2** (2026-11-26): added (1) pipeline flow diagram, (2) size-vs-fidelity trade-off chart, (3) log-scale size
      ladder + time-to-read (replaced the dot field), (4) 3D "where they differ" mode + camera presets, (5) calculator
      reality check (real default rate per 10-point band), (6) gender section (SHAP by gender + decline rates),
      (7) finding-stating chart titles + source lines, (8) hover definitions for terms, (9) presenter mode
      (Present button, arrow keys, Esc). Checked light/dark and 375px phone (no horizontal overflow).
      Extra data from `src/06_web_extras.py` (keys card_sizes, card_hist, gender in data.json; run after 05).
- [x] **GitHub** (2026-11-26): public repo https://github.com/ShariqueBaig/xai-credit-surrogate (branch main).
      **Live site (GitHub Pages, main / root):** https://shariquebaig.github.io/xai-credit-surrogate/ (root index.html
      redirects to site/). To update the live site: edit site/artifact.html, run `python site/build_standalone.py`,
      commit and push; Pages rebuilds in ~30 s. Also republish artifact.html to the claude.ai artifact if wanted.
      `outputs/blackbox_preds.parquet` is git-ignored on purpose (all Kaggle labels; competition rules forbid
      redistribution).
- [x] **Phone layout** (2026-11-26): below 640px every chart draws its own narrower layout (`ph()` /
      `layoutHooks` in site/artifact.html redraw on crossing the breakpoint); the tree draws left-to-right, the flow
      diagram stacks vertically, tooltips work by tap (auto-hide 3.5 s), the 3D view scrolls with one finger and
      rotates with two, presenter mode shows Back/Next buttons. Desktop rendering is unchanged by design (the
      student is happy with it). Known desktop-only label overlaps left as they were: flow-diagram edge labels
      "join + aggregate" / "learn to copy", dependence-chart rotated y title vs the -0.5 tick.
- [ ] Optional next: repeated seeds for confidence intervals; "fairness" variant without CODE_GENDER;
      then the neural-net version (PTB-XL ECG) if the student wants it.

- [x] **Project 2 deliverables** (2026-11-29): EDA (`07_eda.py`, fig6); 15-candidate tuning log and
      four-model comparison (`08_baselines.py`, fig7): logistic 0.7743, RF 0.7668, XGB 0.7927,
      LightGBM 0.7948 holdout AUC; app artifacts (`10_app_data.py`); shared `explain_lib.py`;
      `streamlit_app.py` (LIME and SHAP both on log-odds, LIME fidelity, SHAP baseline/reconstruction/
      error, top-3 and directional agreement, plain language, limitations); 50-case evaluation
      (`09_eval.py`, fig8/fig9) + `case_analysis.md`. `REPORT.md` + README + requirements written.
      App run headlessly with Streamlit AppTest: both input paths, no exceptions.
- [ ] **Deploy the app to Streamlit Community Cloud** (needs the student's GitHub login):
      share.streamlit.io -> New app -> repo ShariqueBaig/xai-credit-surrogate, branch main,
      file streamlit_app.py -> Deploy. Then paste the URL into REPORT.md and README.md.
- [ ] Fill team names / roll numbers / contribution split in REPORT.md §9, export to PDF, submit.

### Key results (holdout)
- Black box AUC 0.7948. 6-feature printed scorecard: fidelity R² 0.667, rank corr 0.812, decline overlap 59.3%,
  AUC 0.743. Depth-3 tree: R² 0.538, overlap 49.6%, AUC 0.715.
- Surrogate trees beat same-size trees trained on true labels at every depth; scorecards ~equal.
- CODE_GENDER is #3 by black-box mean |SHAP| but absent from the 6-feature card (main "surrogate hides it" finding).
- Top-10 features hold only 29% of total |SHAP|; 6 card features ~18% -> long tail limits fidelity.
- Model comparison (2026-11-29): logistic 0.7743 / RF 0.7668 / XGBoost 0.7927 / LightGBM 0.7948.
  Black box buys +0.0205 AUC and +3.5 pp recall at the 10% policy; RF never beats logistic.
- 50-case explanation evaluation (log-odds): LIME fidelity R² 0.170 mean (0.090-0.303), SHAP
  reconstruction error exactly 0; top-3 overlap 1.16/3 (full 3/3 in 2 cases); directional agreement
  98.8% across shared cases (100% in 40/41). LIME 5-seed mean pairwise Jaccard 0.52.

## 7. Run log
| ID | Date | What | Result |
|---|---|---|---|
| R01 | 2026-11-26 | Project set up, data downloaded, scripts written | first download failed (rules not accepted); OK after acceptance |
| R02 | 2026-11-26 | `01_features.py` | (307507, 371) parquet incl. ID+TARGET; default rate 8.073% |
| R03 | 2026-11-26 | `02_blackbox.py` LightGBM lr 0.03, 32 leaves, colsample 0.3, early stop 200 | fold AUC 0.7901/0.7930/0.7931/0.7912/0.7913; OOF 0.79171; holdout 0.79477; iters 685-1187 |
| R04 | 2026-11-26 | `03_surrogate.py` (432 surrogate inputs after one-hot) | see `outputs/surrogate_curve.csv`; 6-card features: EXT_SOURCE_MEAN, BUREAU_DEBT_TO_CREDIT_MAX, CREDIT_TO_GOODS, INST_LAST1Y_DAYS_LATE_MAX, DAYS_EMPLOYED, NAME_EDUCATION_TYPE=Higher education; base 484 pts |
| R09 | 2026-11-29 | `07_eda.py` | 307,511 rows, 369 features, 8.07% default; 108 features >50% missing; fig6 written |
| R10 | 2026-11-29 | `08_baselines.py` (15 candidates) | holdout: logistic 0.77432, RF 0.76683, XGB 0.79266, LGBM 0.79477; fig7; tuning log R²... see `outputs/tuning_runs.csv` |
| R11 | 2026-11-29 | `10_app_data.py`, `explain_lib.py`, `streamlit_app.py` | LIME background 1,500 rows (2.2 MB), 200 holdout rows, form metadata; AppTest clean on both input paths |
| R12 | 2026-11-29 | `09_eval.py` (30 obs, seed 7) | LIME R² 0.173 (0.093-0.304), SHAP err 0.0000, top3 1.2/3, directional 100% of shared; 5-seed Jaccard 0.54; cases in `outputs/case_analysis.md` |
| R08 | 2026-11-26 | `06_web_extras.py` + site v2 | gender: default F 7.0% / M 10.1%; bb declines F 7.6% / M 14.6%; card declines F 8.9% / M 13.2%; mean SHAP F -0.08 / M +0.15 |
| R07 | 2026-11-26 | `05_web_data.py`: LIME (160 apps x 2 seeds), PD surfaces 22x22, site data | LIME-SHAP 2.7/5, LIME stability 3.9/5; first JSON had NaN (fixed helper `r()`, cleaned file); site published |
| R06 | 2026-11-26 | Report written as Claude Doc from RESULTS.md | link in Current status |
| R05 | 2026-11-26 | `04_explain.py` (TreeSHAP 20k holdout rows, 5 folds averaged) | SHAP top3: EXT_SOURCE_MEAN, EXT_SOURCE_MIN, CODE_GENDER; figures fig1-fig5 checked visually and fixed (titles, binary strip plot, leaf probabilities) |
