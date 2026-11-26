"""Build one-row-per-applicant feature matrix from the 7 Home Credit tables.

Output: PROCESSED_DIR / features.parquet  (application_train rows only, with TARGET)
"""
import gc
import time

import numpy as np
import pandas as pd

from config import DATA_DIR, PROCESSED_DIR, ID, TARGET


def read(name, **kw):
    t = time.time()
    df = pd.read_csv(DATA_DIR / f"{name}.csv", **kw)
    for c in df.select_dtypes("float64").columns:
        df[c] = df[c].astype("float32")
    print(f"  read {name:28s} {df.shape}  {time.time() - t:.1f}s")
    return df


def agg(df, by, spec, prefix):
    out = df.groupby(by).agg(spec)
    out.columns = [f"{prefix}_{c}_{s}".upper() for c, s in out.columns]
    return out


def numeric_spec(df, skip, stats=("mean", "max", "min", "sum")):
    cols = [c for c in df.select_dtypes("number").columns if c not in skip]
    return {c: list(stats) for c in cols}


# ---------------------------------------------------------------- application
def application():
    df = read("application_train")
    df = df[df["CODE_GENDER"] != "XNA"]
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)

    # Human-readable engineered ratios (also good surrogate candidates)
    df["AGE_YEARS"] = -df["DAYS_BIRTH"] / 365.25
    df["YEARS_EMPLOYED"] = -df["DAYS_EMPLOYED"] / 365.25
    df["CREDIT_TO_INCOME"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
    df["ANNUITY_TO_INCOME"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]
    df["CREDIT_TERM_YEARS"] = df["AMT_CREDIT"] / df["AMT_ANNUITY"] / 12
    df["CREDIT_TO_GOODS"] = df["AMT_CREDIT"] / df["AMT_GOODS_PRICE"]
    df["INCOME_PER_PERSON"] = df["AMT_INCOME_TOTAL"] / df["CNT_FAM_MEMBERS"]
    df["EMPLOYED_TO_AGE"] = df["DAYS_EMPLOYED"] / df["DAYS_BIRTH"]
    ext = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    df["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
    df["EXT_SOURCE_MIN"] = ext.min(axis=1)
    df["EXT_SOURCE_STD"] = ext.std(axis=1)
    df["EXT_SOURCE_PROD"] = ext.prod(axis=1, min_count=3)
    doc_cols = [c for c in df.columns if c.startswith("FLAG_DOCUMENT_")]
    df["DOCUMENTS_PROVIDED"] = df[doc_cols].sum(axis=1)
    df["N_MISSING_APP"] = df.isna().sum(axis=1)

    for c in df.select_dtypes("object").columns:
        df[c] = df[c].astype("category")
    return df


# --------------------------------------------------------------------- bureau
def bureau():
    b = read("bureau")
    bb = read("bureau_balance")
    # Monthly status: 'C' closed, 'X' unknown, '0' on time, '1'..'5' increasing DPD buckets
    bb["LATE"] = bb["STATUS"].isin(list("12345")).astype("int8")
    bb["LATE_60P"] = bb["STATUS"].isin(list("2345")).astype("int8")
    bba = bb.groupby("SK_ID_BUREAU").agg(
        BB_MONTHS=("MONTHS_BALANCE", "size"),
        BB_LATE_SHARE=("LATE", "mean"),
        BB_LATE_60P_ANY=("LATE_60P", "max"),
    )
    b = b.join(bba, on="SK_ID_BUREAU")
    del bb, bba; gc.collect()

    b["DEBT_TO_CREDIT"] = b["AMT_CREDIT_SUM_DEBT"] / b["AMT_CREDIT_SUM"].replace(0, np.nan)
    b["OVERDUE_TO_CREDIT"] = b["AMT_CREDIT_SUM_OVERDUE"] / b["AMT_CREDIT_SUM"].replace(0, np.nan)
    b["IS_ACTIVE"] = (b["CREDIT_ACTIVE"] == "Active").astype("int8")
    b["IS_BAD_DEBT"] = (b["CREDIT_ACTIVE"] == "Bad debt").astype("int8")
    b["IS_CREDIT_CARD"] = (b["CREDIT_TYPE"] == "Credit card").astype("int8")

    skip = {ID, "SK_ID_BUREAU"}
    spec = numeric_spec(b, skip, ("mean", "max", "sum"))
    out = agg(b, ID, spec, "BUREAU")
    out["BUREAU_COUNT"] = b.groupby(ID).size()

    act = b[b["IS_ACTIVE"] == 1]
    act_spec = {c: ["mean", "sum"] for c in
                ["AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM_OVERDUE",
                 "DEBT_TO_CREDIT", "DAYS_CREDIT", "CREDIT_DAY_OVERDUE"]}
    out = out.join(agg(act, ID, act_spec, "BUREAU_ACTIVE"))
    out["BUREAU_ACTIVE_COUNT"] = act.groupby(ID).size()
    return out


# ------------------------------------------------------- previous applications
def previous():
    p = read("previous_application")
    for c in ["DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE", "DAYS_LAST_DUE_1ST_VERSION",
              "DAYS_LAST_DUE", "DAYS_TERMINATION"]:
        p[c] = p[c].replace(365243, np.nan)
    p["APP_TO_CREDIT"] = p["AMT_APPLICATION"] / p["AMT_CREDIT"].replace(0, np.nan)
    p["IS_REFUSED"] = (p["NAME_CONTRACT_STATUS"] == "Refused").astype("int8")
    p["IS_APPROVED"] = (p["NAME_CONTRACT_STATUS"] == "Approved").astype("int8")

    skip = {ID, "SK_ID_PREV"}
    out = agg(p, ID, numeric_spec(p, skip, ("mean", "max", "min")), "PREV")
    out["PREV_COUNT"] = p.groupby(ID).size()
    out["PREV_REFUSED_COUNT"] = p.groupby(ID)["IS_REFUSED"].sum()

    for status, name in [("Approved", "APPROVED"), ("Refused", "REFUSED")]:
        sub = p[p["NAME_CONTRACT_STATUS"] == status]
        spec = {c: ["mean", "max"] for c in
                ["AMT_CREDIT", "AMT_ANNUITY", "APP_TO_CREDIT", "DAYS_DECISION", "CNT_PAYMENT"]}
        out = out.join(agg(sub, ID, spec, f"PREV_{name}"))
    return out


# ------------------------------------------------------------------ POS cash
def pos_cash():
    pc = read("POS_CASH_balance")
    pc["LATE"] = (pc["SK_DPD"] > 0).astype("int8")
    spec = {"MONTHS_BALANCE": ["min", "size"], "SK_DPD": ["max", "mean"],
            "SK_DPD_DEF": ["max", "mean"], "LATE": ["mean"],
            "CNT_INSTALMENT_FUTURE": ["mean"]}
    return agg(pc, ID, spec, "POS")


# -------------------------------------------------------------- installments
def installments():
    ins = read("installments_payments")
    ins["PAYMENT_RATIO"] = ins["AMT_PAYMENT"] / ins["AMT_INSTALMENT"].replace(0, np.nan)
    ins["PAYMENT_SHORTFALL"] = ins["AMT_INSTALMENT"] - ins["AMT_PAYMENT"]
    ins["DAYS_LATE"] = (ins["DAYS_ENTRY_PAYMENT"] - ins["DAYS_INSTALMENT"]).clip(lower=0)
    ins["DAYS_EARLY"] = (ins["DAYS_INSTALMENT"] - ins["DAYS_ENTRY_PAYMENT"]).clip(lower=0)
    ins["IS_LATE"] = (ins["DAYS_LATE"] > 0).astype("int8")
    spec = {"NUM_INSTALMENT_VERSION": ["nunique"],
            "DAYS_LATE": ["max", "mean", "sum"], "DAYS_EARLY": ["max", "mean"],
            "IS_LATE": ["mean", "sum"],
            "PAYMENT_RATIO": ["min", "mean"], "PAYMENT_SHORTFALL": ["max", "mean", "sum"],
            "AMT_INSTALMENT": ["max", "mean", "sum"], "AMT_PAYMENT": ["min", "mean", "sum"],
            "DAYS_ENTRY_PAYMENT": ["max", "mean"]}
    out = agg(ins, ID, spec, "INST")
    out["INST_COUNT"] = ins.groupby(ID).size()
    # Recent behaviour: last 365 days
    rec = ins[ins["DAYS_INSTALMENT"] > -365]
    out = out.join(agg(rec, ID, {"IS_LATE": ["mean"], "DAYS_LATE": ["max", "mean"],
                                 "PAYMENT_RATIO": ["mean"]}, "INST_LAST1Y"))
    return out


# --------------------------------------------------------------- credit card
def credit_card():
    cc = read("credit_card_balance")
    cc["UTILISATION"] = cc["AMT_BALANCE"] / cc["AMT_CREDIT_LIMIT_ACTUAL"].replace(0, np.nan)
    cc["LATE"] = (cc["SK_DPD"] > 0).astype("int8")
    skip = {ID, "SK_ID_PREV"}
    out = agg(cc, ID, numeric_spec(cc, skip, ("mean", "max")), "CC")
    out["CC_COUNT"] = cc.groupby(ID).size()
    return out


def main():
    t0 = time.time()
    df = application()
    for fn in (bureau, previous, pos_cash, installments, credit_card):
        part = fn()
        df = df.join(part, on=ID)
        print(f"  joined {fn.__name__:14s} -> {df.shape}")
        del part; gc.collect()

    df = df.replace([np.inf, -np.inf], np.nan)
    # Drop near-constant / almost-empty columns
    keep = [c for c in df.columns
            if c in (ID, TARGET) or (df[c].notna().mean() > 0.02 and df[c].nunique(dropna=True) > 1)]
    df = df[keep]
    df.to_parquet(PROCESSED_DIR / "features.parquet", index=False)
    print(f"saved features.parquet {df.shape} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
