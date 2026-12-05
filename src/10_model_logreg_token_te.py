"""Adım 4+5+8: Güçlendirilmiş Doğrusal Model — GPT-2 Token Parçaları Logit-TE + Spline + OHE Lojistik Regresyon!
Hedef: Ham LogReg'i (0.941780) Token-TE ile 0.9495-0.9505+ bandına çekip LGBM ile Logit+L2 Stacker çeşitliliği sağlamak [FE §17.4][D3.2][D4].
"""
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder, SplineTransformer, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from utils import (
    DATA_DIR, FOLDS_DIR, OOF_DIR, PREDS_DIR, seed_everything, eval_binary,
    save_oof_and_preds, save_submission
)

EXACT7 = [
    "merchant_risk_score", "velocity_score", "customer_age",
    "amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"
]
FLOAT6 = [
    "merchant_risk_score", "velocity_score", "amount_usd",
    "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"
]


def snap_to_orig(vals: np.ndarray, orig_sorted: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(orig_sorted, vals)
    idx_r = np.clip(idx, 0, len(orig_sorted) - 1)
    idx_l = np.clip(idx - 1, 0, len(orig_sorted) - 1)
    choose_l = np.abs(vals - orig_sorted[idx_l]) <= np.abs(vals - orig_sorted[idx_r])
    return np.where(choose_l, orig_sorted[idx_l], orig_sorted[idx_r])


def build_token_keys(df: pd.DataFrame, orig: pd.DataFrame) -> pd.DataFrame:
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


def safe_logit(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_c / (1.0 - p_c))


def main():
    t0 = time.time()
    seed_everything(42)
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    orig = pd.read_csv(DATA_DIR / "credit_card_fraud_2026.csv")
    folds = np.load(FOLDS_DIR / "folds.npy")

    y = train["is_fraud"].astype(int).values
    features = [c for c in train.columns if c not in ("id", "is_fraud")]
    cat_cols = [c for c in features if train[c].dtype == "object"]
    bool_cols = [c for c in features if train[c].dtype == "bool"]
    skew_cols = [
        "amount_usd", "account_balance_usd", "hours_since_last_txn",
        "distance_from_home_km", "cvv_retry_count", "prior_disputes"
    ]
    other_num = [c for c in features if c not in cat_cols and c not in bool_cols and c not in skew_cols]

    k_tr = build_token_keys(train, orig)
    k_te = build_token_keys(test, orig)
    key_names = list(k_tr.columns)

    X_base = train[features].copy()
    Xt_base = test[features].copy()
    for c in bool_cols:
        X_base[c] = X_base[c].astype(np.float32)
        Xt_base[c] = Xt_base[c].astype(np.float32)

    smooth = 20.0
    oof = np.zeros(len(train), dtype=np.float64)
    preds = np.zeros(len(test), dtype=np.float64)

    for k in range(5):
        tr_i = np.where(folds != k)[0]
        va_i = np.where(folds == k)[0]
        y_tr = y[tr_i]
        prior = float(y_tr.mean())

        inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42 + k)
        inner_splits = list(inner_skf.split(tr_i, y_tr))

        tr_te, va_te, te_te = {}, {}, {}
        for col in key_names:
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

            # Doğrusal model için LOGIT(TE) = doğal log-odds ölçeği! [FE §9.3][D4]
            tr_te[f"lte_{col}"] = safe_logit((oof_sum + smooth * prior) / (oof_cnt + smooth)).astype(np.float32)
            va_te[f"lte_{col}"] = safe_logit((va_sum + smooth * prior) / (va_cnt + smooth)).astype(np.float32)
            te_te[f"lte_{col}"] = safe_logit((te_sum + smooth * prior) / (te_cnt + smooth)).astype(np.float32)

        te_cols = list(tr_te.keys())
        X_fit = pd.concat([X_base.iloc[tr_i].reset_index(drop=True), pd.DataFrame(tr_te)], axis=1)
        X_val = pd.concat([X_base.iloc[va_i].reset_index(drop=True), pd.DataFrame(va_te)], axis=1)
        X_tst = pd.concat([Xt_base.reset_index(drop=True), pd.DataFrame(te_te)], axis=1)

        # Sayısallara B-Spline (doğrusal olmayan ana etkiler! [FE §17.4]) + Logit-TE'ye StandardScaler + OHE
        pre = ColumnTransformer([
            ("skew_sp", Pipeline([
                ("log1p", FunctionTransformer(lambda a: np.log1p(np.maximum(a, 0)))),
                ("sp", SplineTransformer(n_knots=8, degree=3, include_bias=False)),
                ("sc", StandardScaler()),
            ]), skew_cols),
            ("num_sp", Pipeline([
                ("sp", SplineTransformer(n_knots=8, degree=3, include_bias=False)),
                ("sc", StandardScaler()),
            ]), other_num),
            ("lte", StandardScaler(), te_cols),
            ("bools", "passthrough", bool_cols),
            ("cats", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), cat_cols),
        ])

        pipe = Pipeline([
            ("pre", pre),
            ("clf", LogisticRegression(C=0.2, max_iter=500, solver="lbfgs")),
        ])
        pipe.fit(X_fit, y_tr)
        oof[va_i] = pipe.predict_proba(X_val)[:, 1]
        preds += pipe.predict_proba(X_tst)[:, 1] / 5.0
        print(f"  Kat {k}: AUC = {eval_binary(y[va_i], oof[va_i])['auc']:.6f}")

    m = eval_binary(y, oof)
    print(f"\n--> LogReg + Spline + Logit(Token-TE) 5-Fold OOF AUC = {m['auc']:.6f} (ham LogReg 0.941780'den {m['auc']-0.941780:+.6f}!!) | AP = {m['ap']:.6f} | {time.time()-t0:.1f} sn")
    save_oof_and_preds("logreg_spline_token_te_v1", oof, preds)

    # Şampiyon LGBM (0.950360) ile korelasyon ve Logit + L2 LogReg Stacking testi! [D4]
    lgb_oof = np.load(OOF_DIR / "train_oof_lgb_r4_gpt2_token_parts_d2.npy")
    lgb_pred = np.load(PREDS_DIR / "test_preds_lgb_r4_gpt2_token_parts_d2.npy")
    corr = float(np.corrcoef(oof, lgb_oof)[0, 1])
    print(f"\nŞampiyon LGBM vs Güçlü LogReg OOF korelasyonu: {corr:.5f}")

    # Deotte 2026 Stacker: Logit + L2 LogReg (aynı 5 kat!)
    Xo = np.column_stack([safe_logit(lgb_oof), safe_logit(oof)])
    Xt = np.column_stack([safe_logit(lgb_pred), safe_logit(preds)])
    st_oof = np.zeros(len(y))
    st_pred = np.zeros(len(test))
    for k in range(5):
        tr_i = folds != k
        va_i = folds == k
        sc = StandardScaler().fit(Xo[tr_i])
        meta = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(Xo[tr_i]), y[tr_i])
        st_oof[va_i] = meta.predict_proba(sc.transform(Xo[va_i]))[:, 1]
        st_pred += meta.predict_proba(sc.transform(Xt))[:, 1] / 5.0
    m_st = eval_binary(y, st_oof)
    print(f"2-Model Logit+L2 Stack (LGBM 0.950360 + LogReg {m['auc']:.6f}) -> OOF AUC = {m_st['auc']:.6f} ({m_st['auc']-0.950360:+.6f}) | AP = {m_st['ap']:.6f}")


if __name__ == "__main__":
    main()
