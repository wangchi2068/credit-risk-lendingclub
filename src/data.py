# -*- coding: utf-8 -*-
"""数据加载、清洗、打标、时间切分。"""
import re
import warnings

import numpy as np
import pandas as pd

import config as C

warnings.filterwarnings("ignore")

# 只保留放款时点已知的申请维度字段
NUM_COLS = [
    "loan_amnt", "annual_inc", "dti", "delinq_2yrs", "inq_last_6mths",
    "open_acc", "pub_rec", "revol_bal", "revol_util", "total_acc",
    "emp_length_num", "credit_hist_months", "pub_rec_bankruptcies",
    "tax_liens", "acc_now_delinq", "chargeoff_within_12_mths",
    "collections_12_mths_ex_med",
    "lti", "installment_to_inc", "revol_bal_to_inc", "open_acc_ratio",
]
CAT_COLS = ["term", "home_ownership", "verification_status", "purpose",
            "addr_state", "initial_list_status", "application_type"]


def _pct(s):
    return pd.to_numeric(s.astype(str).str.replace("%", "", regex=False), errors="coerce")


def _emp_len(v):
    if pd.isna(v):
        return np.nan
    v = str(v).strip()
    if v in ("n/a", ""):
        return np.nan
    if v.startswith("<"):
        return 0.0
    m = re.match(r"(\d+)", v)
    return float(m.group(1)) if m else np.nan


def load_raw(path=None):
    path = path or C.RAW
    # LendingClub 原始文件首行是免责声明，末尾两行是统计脚注
    df = pd.read_csv(path, skiprows=1, skipfooter=2, engine="python")
    return df


def clean(df, keep_policy=False):
    """keep_policy=True 时保留 LendingClub 自己拒绝、由外部渠道撮合的贷款，用于拒绝推断。"""
    df = df.copy()
    n0 = len(df)

    # ---- 打标
    ls = df["loan_status"].astype(str).str.strip()
    policy = ls.str.startswith("Does not meet the credit policy")
    base = ls.isin(["Fully Paid", "Charged Off"])
    keep = (base | policy) if keep_policy else base
    df, ls, policy = df.loc[keep].copy(), ls.loc[keep], policy.loc[keep]
    drop_cur = n0 - len(df)
    df["bad"] = ls.str.endswith("Charged Off").astype(int)
    df["policy_reject"] = policy.astype(int).values

    # ---- 时间
    df["issue_dt"] = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    df = df.dropna(subset=["issue_dt"])
    df["issue_year"] = df["issue_dt"].dt.year

    # ---- 数值字段
    df["int_rate"] = _pct(df["int_rate"])
    df["revol_util"] = _pct(df["revol_util"])
    df["term"] = df["term"].astype(str).str.strip()
    df["emp_length_num"] = df["emp_length"].map(_emp_len)

    d = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y", errors="coerce")
    df["credit_hist_months"] = ((df["issue_dt"] - d).dt.days / 30.44).round()

    for c in ["mort_acc", "pub_rec_bankruptcies", "tax_liens",
              "acc_now_delinq", "chargeoff_within_12_mths",
              "collections_12_mths_ex_med"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # ---- 极端值收缩（保留业务信息，不丢样本）
    df["annual_inc"] = df["annual_inc"].clip(upper=df["annual_inc"].quantile(0.999))
    df["revol_bal"] = df["revol_bal"].clip(upper=df["revol_bal"].quantile(0.999))
    df["dti"] = df["dti"].clip(upper=100)

    # ---- 派生比率特征（风控里通常比绝对值更有区分度）
    inc = df["annual_inc"].replace(0, np.nan)
    df["lti"] = (df["loan_amnt"] / inc).clip(upper=3)
    df["installment_to_inc"] = (df["installment"] / (inc / 12)).clip(upper=3)
    df["revol_bal_to_inc"] = (df["revol_bal"] / inc).clip(upper=5)
    df["open_acc_ratio"] = (df["open_acc"] / df["total_acc"].replace(0, np.nan)).clip(0, 1)

    for c in CAT_COLS:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip().replace({"nan": "MISSING"})

    meta = {"n_raw": n0, "n_unmatured_or_other": int(drop_cur), "n_labeled": len(df),
            "bad_rate": round(float(df["bad"].mean()), 4)}
    if keep_policy:
        meta["n_policy_reject"] = int(df["policy_reject"].sum())
    return df, meta


def split(df):
    dt = df["issue_dt"]
    tr = df[dt <= pd.Timestamp(C.TRAIN_END)]
    va = df[(dt >= pd.Timestamp(C.VALID_RANGE[0])) & (dt <= pd.Timestamp(C.VALID_RANGE[1]))]
    te = df[(dt >= pd.Timestamp(C.TEST_RANGE[0])) & (dt <= pd.Timestamp(C.TEST_RANGE[1]))]
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)


def feature_cols(df, with_pricing=False):
    cols = [c for c in NUM_COLS + CAT_COLS if c in df.columns]
    if with_pricing:
        cols += [c for c in C.PRICING_COLS if c in df.columns]
    return cols
