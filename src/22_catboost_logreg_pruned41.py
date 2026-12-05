"""Adım 7B: Kazanan Budanmış 41 Özellik (pruned41) Üzerinde CatBoost (2-seed) ve Spline-LogReg Yükseltmesi.
Amaç: Damıtma v2 Öğretmen havuzundaki tüm yerel model ailelerini pruned41 kalitesine çıkarmak!
"""
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.preprocessing import SplineTransformer, StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from utils import (
    DATA_DIR, FOLDS_DIR, seed_everything, eval_binary, save_oof_and_preds
)
from features_token27 import build_token27_keys, compute_fold_nested_te

DROP_BOT10 = {
    "time_of_day_hour", "te_frac_velocity_score", "day_of_week",
    "distance_from_home_km", "te_div100_account_balance_usd", "te_int_distance_from_home_km",
    "card_age_months", "account_balance_usd",
    "te_frac_merchant_risk_score", "te_account_balance_usd",
    "lte_int_distance_from_home_km", "lte_div100_account_balance_usd",
    "lte_frac_velocity_score", "lte_frac_merchant_risk_score", "lte_account_balance_usd",
}


def main():
    seed_everything(42)
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    orig = pd.read_csv(DATA_DIR / "credit_card_fraud_2026.csv")
    folds = np.load(FOLDS_DIR / "folds.npy")
    y = train["is_fraud"].astype(int).values

    all_raw = [c for c in train.columns if c not in ("id", "is_fraud")]
    raw_keep = [c for c in all_raw if c not in DROP_BOT10]
    cat_cols = [c for c in raw_keep if train[c].dtype == "object"]
    bool_cols = [c for c in raw_keep if train[c].dtype == "bool"]
    num_cols = [c for c in raw_keep if c not in cat_cols and c not in bool_cols]

    k_tr = build_token27_keys(train, orig)
    k_te = build_token27_keys(test, orig)

    # -------------------------------------------------------------------------
    # 1) Spline + Logit-TE Lojistik Regresyon (pruned41)
    # -------------------------------------------------------------------------
    print("=== 1) Spline + Logit-TE LogReg (pruned41) ===", flush=True)
    t0 = time.time()
    oof_lr = np.zeros(len(y), dtype=np.float64)
    pred_lr = np.zeros(len(test), dtype=np.float64)

    skew_cols = [c for c in ("amount_usd", "hours_since_last_txn", "cvv_retry_count", "prior_disputes") if c in num_cols]
    X_num_tr = train[num_cols].astype(np.float32).copy()
    X_num_te = test[num_cols].astype(np.float32).copy()
    for c in skew_cols:
        X_num_tr[c] = np.log1p(np.maximum(X_num_tr[c].values, 0.0))
        X_num_te[c] = np.log1p(np.maximum(X_num_te[c].values, 0.0))
    X_bool_tr = train[bool_cols].astype(np.float32).values
    X_bool_te = test[bool_cols].astype(np.float32).values

    for k in range(5):
        tr_i = np.where(folds != k)[0]
        va_i = np.where(folds == k)[0]
        tr_te, va_te, te_te = compute_fold_nested_te(k_tr, k_te, y, tr_i, va_i, smooth=20.0, seed=42 + k, as_logit=True)
        keep_te = [c for c in tr_te.columns if c not in DROP_BOT10]

        sp = SplineTransformer(n_knots=8, degree=3, include_bias=False).fit(X_num_tr.iloc[tr_i].values)
        sn_tr = sp.transform(X_num_tr.iloc[tr_i].values)
        sn_va = sp.transform(X_num_tr.iloc[va_i].values)
        sn_te = sp.transform(X_num_te.values)

        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(train[cat_cols].iloc[tr_i])
        c_tr = ohe.transform(train[cat_cols].iloc[tr_i])
        c_va = ohe.transform(train[cat_cols].iloc[va_i])
        c_te = ohe.transform(test[cat_cols])

        X_tr_m = np.hstack([sn_tr, tr_te[keep_te].values, X_bool_tr[tr_i], c_tr])
        X_va_m = np.hstack([sn_va, va_te[keep_te].values, X_bool_tr[va_i], c_va])
        X_te_m = np.hstack([sn_te, te_te[keep_te].values, X_bool_te, c_te])

        sc = StandardScaler().fit(X_tr_m)
        clf = LogisticRegression(C=0.5, max_iter=500, solver="lbfgs")
        clf.fit(sc.transform(X_tr_m), y[tr_i])
        oof_lr[va_i] = clf.predict_proba(sc.transform(X_va_m))[:, 1]
        pred_lr += clf.predict_proba(sc.transform(X_te_m))[:, 1] / 5.0
        print(f"  LogReg-p41 Kat {k}: AUC={roc_auc_score(y[va_i], oof_lr[va_i]):.6f}", flush=True)

    mlr = eval_binary(y, oof_lr)
    print(f"--> [logreg_s7_pruned41] OOF AUC={mlr['auc']:.6f} | AP={mlr['ap']:.6f} | {time.time()-t0:.1f}s", flush=True)
    save_oof_and_preds("logreg_s7_pruned41", oof_lr, pred_lr)

    # -------------------------------------------------------------------------
    # 2) CatBoost Symmetric Trees (depth=3, pruned41, 2-seed/kat)
    # -------------------------------------------------------------------------
    print("\n=== 2) CatBoost Symmetric Trees (depth=3, pruned41, 2-seed) ===", flush=True)
    t1 = time.time()
    X_cb_base = train[raw_keep].copy()
    Xt_cb_base = test[raw_keep].copy()
    for c in cat_cols:
        X_cb_base[c] = X_cb_base[c].astype(str)
        Xt_cb_base[c] = Xt_cb_base[c].astype(str)
    for c in bool_cols:
        X_cb_base[c] = X_cb_base[c].astype(np.int8)
        Xt_cb_base[c] = Xt_cb_base[c].astype(np.int8)

    oof_cb = np.zeros(len(y), dtype=np.float64)
    pred_cb = np.zeros(len(test), dtype=np.float64)
    SEEDS_CB = [42, 2026]

    for k in range(5):
        tk = time.time()
        tr_i = np.where(folds != k)[0]
        va_i = np.where(folds == k)[0]
        tr_te, va_te, te_te = compute_fold_nested_te(k_tr, k_te, y, tr_i, va_i, smooth=20.0, seed=42 + k, as_logit=False)
        keep_te = [c for c in tr_te.columns if c not in DROP_BOT10]

        X_tr_f = pd.concat([X_cb_base.iloc[tr_i].reset_index(drop=True), tr_te[keep_te]], axis=1)
        X_va_f = pd.concat([X_cb_base.iloc[va_i].reset_index(drop=True), va_te[keep_te]], axis=1)
        X_te_f = pd.concat([Xt_cb_base.reset_index(drop=True), te_te[keep_te]], axis=1)

        tr_pool = Pool(X_tr_f, y[tr_i], cat_features=cat_cols)
        va_pool = Pool(X_va_f, y[va_i], cat_features=cat_cols)
        te_pool = Pool(X_te_f, cat_features=cat_cols)

        for s in SEEDS_CB:
            cb = CatBoostClassifier(
                loss_function="Logloss",
                eval_metric="AUC",
                iterations=6000,
                learning_rate=0.04,
                depth=3,
                l2_leaf_reg=5.0,
                random_strength=1.0,
                subsample=0.8,
                bootstrap_type="Bernoulli",
                random_seed=s + k,
                thread_count=-1,
                verbose=False,
            )
            cb.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=200, verbose=False)
            oof_cb[va_i] += cb.predict_proba(va_pool)[:, 1] / len(SEEDS_CB)
            pred_cb += cb.predict_proba(te_pool)[:, 1] / (5.0 * len(SEEDS_CB))
        print(f"  CatBoost-p41 Kat {k}: AUC={roc_auc_score(y[va_i], oof_cb[va_i]):.6f} | {time.time()-tk:.1f}s", flush=True)

    mcb = eval_binary(y, oof_cb)
    print(f"--> [cat_s7_pruned41_d3] OOF AUC={mcb['auc']:.6f} | AP={mcb['ap']:.6f} | {time.time()-t1:.1f}s", flush=True)
    save_oof_and_preds("cat_s7_pruned41_d3", oof_cb, pred_cb)


if __name__ == "__main__":
    main()
