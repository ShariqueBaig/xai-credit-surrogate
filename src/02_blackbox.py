"""Train the black-box model: LightGBM on ~500 engineered features, 5-fold CV.

- 20% of application_train is held out and never touched during training/tuning.
- On the 80% "dev" set we get out-of-fold (OOF) predictions.
- On the holdout we average the 5 fold models.

Outputs:
  outputs/blackbox_preds.parquet   SK_ID_CURR, TARGET, split, bb_prob
  outputs/blackbox_metrics.json
  outputs/models/lgb_fold{k}.txt
"""
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from config import (HOLDOUT_FRAC, ID, MODEL_DIR, N_FOLDS, OUT_DIR, PROCESSED_DIR,
                    SEED, TARGET)

PARAMS = dict(
    objective="binary", learning_rate=0.03, num_leaves=32, max_depth=8,
    min_child_samples=80, subsample=0.85, subsample_freq=1, colsample_bytree=0.3,
    reg_alpha=0.05, reg_lambda=0.1, min_split_gain=0.02,
    n_estimators=10000, n_jobs=-1, random_state=SEED, verbose=-1,
)


def load_split():
    df = pd.read_parquet(PROCESSED_DIR / "features.parquet")
    dev_idx, hold_idx = train_test_split(
        df.index, test_size=HOLDOUT_FRAC, stratify=df[TARGET], random_state=SEED)
    df["split"] = "dev"
    df.loc[hold_idx, "split"] = "holdout"
    return df


def main():
    t0 = time.time()
    df = load_split()
    feats = [c for c in df.columns if c not in (ID, TARGET, "split")]
    dev, hold = df[df.split == "dev"], df[df.split == "holdout"]
    print(f"dev {dev.shape}, holdout {hold.shape}, features {len(feats)}, "
          f"default rate {df[TARGET].mean():.3%}")

    oof = np.zeros(len(dev))
    hold_pred = np.zeros(len(hold))
    fold_auc, importances = [], pd.Series(0.0, index=feats)
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    for k, (tr, va) in enumerate(skf.split(dev, dev[TARGET])):
        t = time.time()
        m = lgb.LGBMClassifier(**PARAMS)
        m.fit(dev[feats].iloc[tr], dev[TARGET].iloc[tr],
              eval_set=[(dev[feats].iloc[va], dev[TARGET].iloc[va])], eval_metric="auc",
              callbacks=[lgb.early_stopping(200, verbose=False)])
        oof[va] = m.predict_proba(dev[feats].iloc[va])[:, 1]
        hold_pred += m.predict_proba(hold[feats])[:, 1] / N_FOLDS
        fold_auc.append(roc_auc_score(dev[TARGET].iloc[va], oof[va]))
        importances += pd.Series(m.booster_.feature_importance("gain"), index=feats)
        m.booster_.save_model(str(MODEL_DIR / f"lgb_fold{k}.txt"))
        print(f"  fold {k}: AUC {fold_auc[-1]:.4f}  iters {m.best_iteration_}  {time.time() - t:.0f}s")

    metrics = {
        "n_features": len(feats),
        "fold_auc": [round(a, 5) for a in fold_auc],
        "oof_auc": round(roc_auc_score(dev[TARGET], oof), 5),
        "holdout_auc": round(roc_auc_score(hold[TARGET], hold_pred), 5),
        "runtime_s": round(time.time() - t0),
    }
    print(json.dumps(metrics, indent=2))
    (OUT_DIR / "blackbox_metrics.json").write_text(json.dumps(metrics, indent=2))

    preds = pd.concat([
        dev[[ID, TARGET, "split"]].assign(bb_prob=oof),
        hold[[ID, TARGET, "split"]].assign(bb_prob=hold_pred),
    ])
    preds.to_parquet(OUT_DIR / "blackbox_preds.parquet", index=False)
    (importances / N_FOLDS).sort_values(ascending=False).rename("gain").to_csv(
        OUT_DIR / "blackbox_importance.csv")


if __name__ == "__main__":
    main()
