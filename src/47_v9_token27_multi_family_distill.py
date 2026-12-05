"""Adım 11-v9a: Saf Token27 + 3 Farklı Mimari %100 Sızıntısız 1M Satır Süper-Öğretmen Distilasyonu.

Zayıf Sparse GLM offset'i YOK — v7'de +0.00007 LB ve +0.000024 CV kazandıran saf token27 mimarisi
üzerine 3 yepyeni, tamamen farklı ağaç mimarisi (hızlı sayısal CatBoost Oblivious d4, Derin LGB d4/l12,
Lossguide XGB d5/l10) eğitilir; her kat k YALNIZ folds != k öğretmeninden beslenir (%0 sızıntı!),
test tahminleri için 1.000.000 satır (700k train + 300k v8a 0.95339 LB kalibreli öğretmen) üzerinde
%100 FULL-REFIT yapılır!
"""
import os, sys, gc, time, warnings
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from features_token27 import build_token27_keys, compute_fold_nested_te

P7 = os.path.join(ROOT, "data", "pool_v7")

def main():
    t_all = time.time()
    train = pd.read_csv(os.path.join(ROOT, "data", "train.csv"))
    test  = pd.read_csv(os.path.join(ROOT, "data", "test.csv"))
    orig  = pd.read_csv(os.path.join(ROOT, "data", "credit_card_fraud_2026.csv"))
    folds = np.load(os.path.join(ROOT, "folds", "folds.npy"))
    y = train["is_fraud"].astype(int).values
    N, NT = len(train), len(test)

    features = [c for c in train.columns if c not in ("id", "is_fraud")]
    cat_cols = [c for c in features if train[c].dtype == "object"]

    # Build both categorical (for LGB/XGB) and fast numeric-coded (for CatBoost, 10x faster on CPU!)
    X_base = train[features].copy()
    Xt_base = test[features].copy()
    X_num = train[features].copy()
    Xt_num = test[features].copy()
    for c in cat_cols:
        cats = pd.Categorical(X_base[c]).categories
        X_base[c] = pd.Categorical(X_base[c], categories=cats)
        Xt_base[c] = pd.Categorical(Xt_base[c], categories=cats)
        # Frequency encoding for numeric CatBoost (unsupervised, zero leakage!)
        vc = pd.concat([train[c], test[c]]).value_counts()
        X_num[c] = train[c].map(vc).astype(np.float32)
        Xt_num[c] = test[c].map(vc).astype(np.float32)

    # Extra clean interaction features (unsupervised!)
    for df_a, df_b in [(X_base, X_num), (Xt_base, Xt_num)]:
        src = train if df_a is X_base else test
        flags = ["ip_country_mismatch", "is_ai_generated_scam_attempt", "billing_shipping_mismatch",
                 "is_foreign_transaction", "used_vpn", "is_new_merchant"]
        sf = src[flags].sum(axis=1).astype(np.float32)
        rv = (src["merchant_risk_score"] * src["velocity_score"]).astype(np.float32)
        amt_bal = (src["amount_usd"] / (src["account_balance_usd"] + 1.0)).astype(np.float32)
        cents = (np.round(src["amount_usd"].values * 100).astype(np.int64) % 100).astype(np.float32)
        for df in (df_a, df_b):
            df["sum_flags"] = sf
            df["risk_x_vel"] = rv
            df["amt_bal_ratio"] = amt_bal
            df["amount_cents"] = cents

    print("Building token27 keys...", flush=True)
    k_tr = build_token27_keys(train, orig)
    k_te = build_token27_keys(test, orig)

    # Strictly fold-k leak-free calibrated teacher probs on test (trained ONLY on folds != k!)
    teacher_fold_logits = np.load(os.path.join(P7, "meta_v7_rank_l1_fold_tests.npy"))

    oof_cat = np.zeros(N, dtype=np.float64)
    oof_lgb = np.zeros(N, dtype=np.float64)
    oof_xgb = np.zeros(N, dtype=np.float64)
    tst_cat_5f = np.zeros(NT, dtype=np.float64)
    tst_lgb_5f = np.zeros(NT, dtype=np.float64)
    tst_xgb_5f = np.zeros(NT, dtype=np.float64)

    for k in range(5):
        tk = time.time()
        tr_i = np.where(folds != k)[0]
        va_i = np.where(folds == k)[0]
        tr_te, va_te, te_te = compute_fold_nested_te(k_tr, k_te, y, tr_i, va_i, smooth=20.0, seed=42 + k)

        p_te_k = expit(teacher_fold_logits[k])
        y_pl = np.concatenate([y[tr_i].astype(np.float64), p_te_k])
        w_pl = np.concatenate([np.ones(len(tr_i), dtype=np.float32), np.full(NT, 0.65, dtype=np.float32)])

        # 1) Numeric-coded CatBoost Oblivious Trees (depth=4, CrossEntropy, ~30s/fold!)
        Xtr_n = pd.concat([X_num.iloc[tr_i].reset_index(drop=True), tr_te], axis=1)
        Xva_n = pd.concat([X_num.iloc[va_i].reset_index(drop=True), va_te], axis=1)
        Xte_n = pd.concat([Xt_num.reset_index(drop=True), te_te], axis=1)
        Xpl_n = pd.concat([Xtr_n, Xte_n], ignore_index=True)

        cb = CatBoostClassifier(
            loss_function="CrossEntropy", iterations=1800, learning_rate=0.045,
            depth=4, l2_leaf_reg=12.0, random_strength=0.8, random_seed=940 + k,
            verbose=0, thread_count=-1
        )
        cb.fit(Pool(Xpl_n, y_pl, weight=w_pl))
        oof_cat[va_i] = cb.predict(Xva_n, prediction_type="RawFormulaVal")
        tst_cat_5f += cb.predict(Xte_n, prediction_type="RawFormulaVal") / 5.0
        del Xtr_n, Xva_n, Xte_n, Xpl_n; gc.collect()

        # 2) Categorical LGB (deeper interaction d4/l12) & Lossguide XGB (max_leaves=10, depth=5)
        Xtr_c = pd.concat([X_base.iloc[tr_i].reset_index(drop=True), tr_te], axis=1)
        Xva_c = pd.concat([X_base.iloc[va_i].reset_index(drop=True), va_te], axis=1)
        Xte_c = pd.concat([Xt_base.reset_index(drop=True), te_te], axis=1)
        Xpl_c = pd.concat([Xtr_c, Xte_c], ignore_index=True)

        bst = lgb.train(
            dict(objective="cross_entropy", learning_rate=0.035, max_depth=4, num_leaves=12,
                 min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.55,
                 reg_alpha=2.0, reg_lambda=15.0, n_jobs=-1, seed=950 + k, verbose=-1),
            lgb.Dataset(Xpl_c, label=y_pl, weight=w_pl), num_boost_round=2000
        )
        oof_lgb[va_i] = bst.predict(Xva_c)
        tst_lgb_5f += bst.predict(Xte_c) / 5.0

        xm = xgb.XGBRegressor(
            objective="reg:logistic", tree_method="hist", grow_policy="lossguide",
            enable_categorical=True, n_estimators=1700, learning_rate=0.035,
            max_depth=5, max_leaves=10, subsample=0.8, colsample_bytree=0.55,
            min_child_weight=30, reg_alpha=2.0, reg_lambda=15.0, max_bin=512,
            n_jobs=-1, random_state=960 + k
        )
        xm.fit(Xpl_c, y_pl, sample_weight=w_pl, verbose=False)
        oof_xgb[va_i] = xm.predict(Xva_c)
        tst_xgb_5f += xm.predict(Xte_c) / 5.0

        print(f"  Fold {k} ({time.time()-tk:.1f}s) | Cat-d4={roc_auc_score(y[va_i], oof_cat[va_i]):.6f} "
              f"| LGB-d4l12={roc_auc_score(y[va_i], oof_lgb[va_i]):.6f} "
              f"| XGB-lg10={roc_auc_score(y[va_i], oof_xgb[va_i]):.6f}", flush=True)
        del Xtr_c, Xva_c, Xte_c, Xpl_c; gc.collect()

    for nm, o in [("v9_distill_cat_d4", oof_cat), ("v9_distill_lgb_d4l12", oof_lgb), ("v9_distill_xgb_lg10", oof_xgb)]:
        fa = [roc_auc_score(y[folds == k], o[folds == k]) for k in range(5)]
        print(f">>> [{nm:22s}] poolAUC={roc_auc_score(y, o):.6f} | meanFold={np.mean(fa):.6f} | AP={average_precision_score(y, o):.6f} | f={[round(a,5) for a in fa]}", flush=True)

    # 3. 100% FULL-REFIT ON 1,000,000 ROWS USING CALIBRATED v8a (0.95339 LB!) SUPER-TEACHER!
    print("\n=== 100% FULL-REFIT ON 1,000,000 ROWS (CALIBRATED v8a 0.95339 LB TEACHER!) ===", flush=True)
    t_ref = time.time()
    v8a_sub = pd.read_csv(os.path.join(ROOT, "submissions", "sub_v8a_fullrefit_70v8_30gpalm_zones.csv")).is_fraud.values
    p_ref_sorted = np.sort(expit(np.load(os.path.join(P7, "meta_v7_rank_l1_tst_full.npy"))))
    p_te_v8a = np.empty(NT, dtype=np.float64)
    p_te_v8a[np.argsort(v8a_sub)] = p_ref_sorted

    tr_te_all, _, te_te_all = compute_fold_nested_te(k_tr, k_te, y, np.arange(N), np.array([0]), smooth=20.0, seed=42)
    y_1m = np.concatenate([y.astype(np.float64), p_te_v8a])
    w_1m = np.concatenate([np.ones(N, dtype=np.float32), np.full(NT, 0.65, dtype=np.float32)])

    # Full-refit CatBoost d4 (2100 trees)
    X1m_n = pd.concat([pd.concat([X_num.reset_index(drop=True), tr_te_all], axis=1),
                       pd.concat([Xt_num.reset_index(drop=True), te_te_all], axis=1)], ignore_index=True)
    Xte_n_all = pd.concat([Xt_num.reset_index(drop=True), te_te_all], axis=1)
    cb_f = CatBoostClassifier(
        loss_function="CrossEntropy", iterations=2100, learning_rate=0.045,
        depth=4, l2_leaf_reg=12.0, random_strength=0.8, random_seed=999,
        verbose=0, thread_count=-1
    )
    cb_f.fit(Pool(X1m_n, y_1m, weight=w_1m))
    tst_cat_full = cb_f.predict(Xte_n_all, prediction_type="RawFormulaVal")
    del X1m_n, Xte_n_all; gc.collect()

    # Full-refit LGB d4l12 (2300 trees) & XGB lg10 (1950 trees)
    X1m_c = pd.concat([pd.concat([X_base.reset_index(drop=True), tr_te_all], axis=1),
                       pd.concat([Xt_base.reset_index(drop=True), te_te_all], axis=1)], ignore_index=True)
    Xte_c_all = pd.concat([Xt_base.reset_index(drop=True), te_te_all], axis=1)
    bst_f = lgb.train(
        dict(objective="cross_entropy", learning_rate=0.035, max_depth=4, num_leaves=12,
             min_child_samples=95, subsample=0.8, subsample_freq=1, colsample_bytree=0.55,
             reg_alpha=2.0, reg_lambda=15.0, n_jobs=-1, seed=999, verbose=-1),
        lgb.Dataset(X1m_c, label=y_1m, weight=w_1m), num_boost_round=2300
    )
    tst_lgb_full = bst_f.predict(Xte_c_all)

    xm_f = xgb.XGBRegressor(
        objective="reg:logistic", tree_method="hist", grow_policy="lossguide",
        enable_categorical=True, n_estimators=1950, learning_rate=0.035,
        max_depth=5, max_leaves=10, subsample=0.8, colsample_bytree=0.55,
        min_child_weight=35, reg_alpha=2.0, reg_lambda=15.0, max_bin=512,
        n_jobs=-1, random_state=999
    )
    xm_f.fit(X1m_c, y_1m, sample_weight=w_1m, verbose=False)
    tst_xgb_full = xm_f.predict(Xte_c_all)

    for nm, o_a, t_f, t_5 in [
        ("v9_distill_cat_d4", oof_cat, tst_cat_full, tst_cat_5f),
        ("v9_distill_lgb_d4l12", oof_lgb, tst_lgb_full, tst_lgb_5f),
        ("v9_distill_xgb_lg10", oof_xgb, tst_xgb_full, tst_xgb_5f),
    ]:
        np.save(os.path.join(ROOT, "oof", f"train_oof_{nm}.npy"), o_a)
        np.save(os.path.join(ROOT, "preds", f"test_preds_{nm}_fullrefit.npy"), t_f)
        np.save(os.path.join(ROOT, "preds", f"test_preds_{nm}_5f.npy"), t_5)
        print(f"  Saved {nm} | rho(full vs 5f)={spearmanr(t_f, t_5).statistic:.5f}", flush=True)
    print(f"1M-row Full-Refit done in {time.time()-t_ref:.1f}s | TOTAL: {time.time()-t_all:.1f}s", flush=True)

if __name__ == "__main__":
    main()
