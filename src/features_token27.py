"""Ortak, %100 sızıntısız GPT-2 27 Sayı Token Parçası Nested 5-Kat TE üreticisi [D3.2].
Her model ailesi (LGBM, XGB, CatBoost, LogReg, NN, Pseudo-Label) aynı katlar üzerinde bunu çağırır.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

EXACT7 = [
    "merchant_risk_score", "velocity_score", "customer_age",
    "amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"
]
FLOAT6 = [
    "merchant_risk_score", "velocity_score", "amount_usd",
    "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"
]


def safe_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def snap_to_orig(vals: np.ndarray, orig_sorted: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(orig_sorted, vals)
    idx_r = np.clip(idx, 0, len(orig_sorted) - 1)
    idx_l = np.clip(idx - 1, 0, len(orig_sorted) - 1)
    choose_l = np.abs(vals - orig_sorted[idx_l]) <= np.abs(vals - orig_sorted[idx_r])
    return np.where(choose_l, orig_sorted[idx_l], orig_sorted[idx_r])


def build_token27_keys(df: pd.DataFrame, orig: pd.DataFrame) -> pd.DataFrame:
    """27 GPT-2 sayı token parçası anahtarı (exact7 + int6 + frac6 + snap4 + div10/100)."""
    out = pd.DataFrame(index=df.index)
    for c in EXACT7:
        out[c] = df[c].astype(str)
    for c in FLOAT6:
        parts = df[c].astype(str).str.split(".", n=1, expand=True)
        out[f"int_{c}"] = parts[0]
        out[f"frac_{c}"] = parts[1].fillna("0")
    for c in ("amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km"):
        orig_vals = np.sort(orig[c].dropna().unique())
        out[f"snap_{c}"] = pd.Series(snap_to_orig(df[c].values, orig_vals), index=df.index).astype(str)
    for c in ("amount_usd", "account_balance_usd"):
        out[f"div10_{c}"] = (np.floor(df[c].values / 10.0)).astype(np.int64).astype(str)
        out[f"div100_{c}"] = (np.floor(df[c].values / 100.0)).astype(np.int64).astype(str)
    return out


def compute_fold_nested_te(
    k_tr: pd.DataFrame, k_te: pd.DataFrame, y: np.ndarray,
    tr_i: np.ndarray, va_i: np.ndarray,
    smooth: float = 20.0, seed: int = 42, as_logit: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tek bir dış kat (tr_i, va_i) için sızıntısız iç 5-kat Nested TE hesaplar."""
    y_tr = y[tr_i]
    prior = float(y_tr.mean())
    inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    inner_splits = list(inner_skf.split(tr_i, y_tr))

    tr_d, va_d, te_d = {}, {}, {}
    for col in k_tr.columns:
        s_tr = k_tr[col].iloc[tr_i].values
        s_va = k_tr[col].iloc[va_i].values
        s_te = k_te[col].values

        oof_cnt = np.zeros(len(tr_i), dtype=np.float64)
        oof_sum = np.zeros(len(tr_i), dtype=np.float64)
        for itr, iva in inner_splits:
            st = pd.DataFrame({"k": s_tr[itr], "y": y_tr[itr]}).groupby("k")["y"].agg(["count", "sum"])
            oof_cnt[iva] = pd.Series(s_tr[iva]).map(st["count"]).fillna(0.0).values
            oof_sum[iva] = pd.Series(s_tr[iva]).map(st["sum"]).fillna(0.0).values

        st_full = pd.DataFrame({"k": s_tr, "y": y_tr}).groupby("k")["y"].agg(["count", "sum"])
        va_cnt = pd.Series(s_va).map(st_full["count"]).fillna(0.0).values
        va_sum = pd.Series(s_va).map(st_full["sum"]).fillna(0.0).values
        te_cnt = pd.Series(s_te).map(st_full["count"]).fillna(0.0).values
        te_sum = pd.Series(s_te).map(st_full["sum"]).fillna(0.0).values

        v_tr = (oof_sum + smooth * prior) / (oof_cnt + smooth)
        v_va = (va_sum + smooth * prior) / (va_cnt + smooth)
        v_te = (te_sum + smooth * prior) / (te_cnt + smooth)
        if as_logit:
            v_tr, v_va, v_te = safe_logit(v_tr), safe_logit(v_va), safe_logit(v_te)
        prefix = "lte_" if as_logit else "te_"
        tr_d[f"{prefix}{col}"] = v_tr.astype(np.float32)
        va_d[f"{prefix}{col}"] = v_va.astype(np.float32)
        te_d[f"{prefix}{col}"] = v_te.astype(np.float32)

    return pd.DataFrame(tr_d), pd.DataFrame(va_d), pd.DataFrame(te_d)
