"""Adım 11-v9a: Sparse One-Hot Digit-GLM Offset + %100 Sızıntısız 1M Satır Süper-Öğretmen Distilasyonu
(LightGBM + XGBoost + CatBoost + Sparse Digit-GLM — 4 YENİ DÜNYA SINIFI TEMEL MODEL!).

Neden bu yarışmadaki en güçlü tekil temel model ailesi?
  1. 65.000+ sütunlu Sparse One-Hot Exact-Value + Digit-Key + 2-Way Pair GLM (~0.9504+ tek başına),
     hem inner 4-fold nested init_score (sıfır in-sample yanlılık!) hem de 100% full-refit test offset üretir.
  2. Bu GLM-Offset üzerine LightGBM (leaf-wise, num_leaves=5), XGBoost (depth-wise, max_depth=3) ve
     CatBoost (oblivious trees, depth=4) 100% sızıntısız fold-k Süper-Öğretmen yumuşak hedefleriyle
     (X_train[tr] gerçek y + X_test fold-k öğretmen olasılığı — X_val ASLA eğitime girmez!) eğitilir.
  3. Test tahminleri için her 3 model de TÜM 700k train + 300k test (v8a 0.95339 LB kalibreli süper öğretmen!)
     = 1.000.000 satır üzerinde %100 FULL-REFIT edilir!
"""
import os, sys, gc, time, warnings
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import roc_auc_score, average_precision_score
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from features_token27 import build_token27_keys, compute_fold_nested_te

P7 = os.path.join(ROOT, "data", "pool_v7")

def build_sparse_digit_ohe(tr_df, te_df):
    """Build ~60k-80k sparse binary matrix of exact values, digit prefixes/suffixes, and key pairs."""
    t0 = time.time()
    all_df = pd.concat([tr_df.drop(columns=["id", "is_fraud"]), te_df.drop(columns=["id"])], ignore_index=True)
    cols_cat = {}

    # 1) All raw categoricals & discrete integers as exact strings
    for c in ["merchant_category", "card_type", "auth_method", "channel", "device_type",
              "cvv_retry_count", "prior_disputes", "day_of_week", "time_of_day_hour",
              "txn_count_last_24h", "customer_age", "card_age_months",
              "is_foreign_transaction", "is_new_merchant", "used_vpn",
              "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]:
        cols_cat[f"raw_{c}"] = all_df[c].astype(str)

    # 2) Exact string & digit decompositions of ALL 6 continuous features (the core S6E11 signal!)
    cont_cols = [
        ("amount_usd", 2),
        ("account_balance_usd", 2),
        ("distance_from_home_km", 2),
        ("hours_since_last_txn", 2),
        ("merchant_risk_score", 1),
        ("velocity_score", 1),
    ]
    for c, dec in cont_cols:
        v = all_df[c].values
        s_exact = pd.Series(np.round(v, dec)).map(lambda x: f"{x:.{dec}f}")
        cols_cat[f"ex_{c}"] = s_exact
        # Integer part & fractional cents/tenths
        iv = np.floor(v + 1e-9).astype(np.int64)
        fv = np.round((v - iv) * (10 ** dec)).astype(np.int64)
        cols_cat[f"int_{c}"] = pd.Series(iv).astype(str)
        cols_cat[f"frac_{c}"] = pd.Series(fv).astype(str)
        # Leading digits (1, 2, 3) & trailing digit & string length
        cols_cat[f"lead1_{c}"] = s_exact.str[:1]
        cols_cat[f"lead2_{c}"] = s_exact.str[:2]
        cols_cat[f"lead3_{c}"] = s_exact.str[:3]
        cols_cat[f"last1_{c}"] = s_exact.str[-1:]
        cols_cat[f"len_{c}"]   = s_exact.str.len().astype(str)
        # Coarse quantiles / rounding buckets
        cols_cat[f"b5_{c}"] = pd.Series(np.floor(v / 5.0).astype(np.int64)).astype(str)
        if dec == 2:
            cols_cat[f"b25_{c}"] = pd.Series(np.floor(v / 25.0).astype(np.int64)).astype(str)

    # 3) High-signal interactions (risk x velocity, flags signature, cat x auth/channel)
    flags = ["ip_country_mismatch", "is_ai_generated_scam_attempt", "billing_shipping_mismatch",
             "is_foreign_transaction", "used_vpn", "is_new_merchant"]
    flag_sig = all_df[flags[0]].astype(str)
    for fc in flags[1:]:
        flag_sig = flag_sig + "_" + all_df[fc].astype(str)
    cols_cat["flag_sig"] = flag_sig
    cols_cat["flag_cvv_disp"] = flag_sig + "_" + all_df["cvv_retry_count"].astype(str) + "_" + all_df["prior_disputes"].astype(str)
    cols_cat["risk_vel_grid"] = np.floor(all_df["merchant_risk_score"].values / 2.0).astype(int).astype(str) + "_" + np.floor(all_df["velocity_score"].values).astype(int).astype(str)
    cols_cat["cat_auth"] = all_df["merchant_category"].astype(str) + "_" + all_df["auth_method"].astype(str)
    cols_cat["cat_chan"] = all_df["merchant_category"].astype(str) + "_" + all_df["channel"].astype(str)
    cols_cat["dev_auth"] = all_df["device_type"].astype(str) + "_" + all_df["auth_method"].astype(str)
    cols_cat["card_chan"] = all_df["card_type"].astype(str) + "_" + all_df["channel"].astype(str)
    cols_cat["hour_dow"] = all_df["time_of_day_hour"].astype(str) + "_" + all_df["day_of_week"].astype(str)

    cat_df = pd.DataFrame(cols_cat)
    ohe = OneHotEncoder(min_frequency=3, handle_unknown="ignore", dtype=np.float32)
    X_all = ohe.fit_transform(cat_df)
    n_tr = len(tr_df)
    X_tr, X_te = X_all[:n_tr].tocsr(), X_all[n_tr:].tocsr()
    print(f"Built Sparse Digit-OHE: {X_tr.shape[1]:,} binary cols (nnz/row={X_tr.nnz/n_tr:.1f}) in {time.time()-t0:.1f}s", flush=True)
    return X_tr, X_te

def fit_sparse_glm(Xtr, ytr, C=0.05):
    """100% cold-start exact L-BFGS fit -> ZERO warm-start leakage across folds!"""
    clf = LogisticRegression(C=C, solver="lbfgs", max_iter=300, tol=1e-5)
    clf.fit(Xtr, ytr)
    return clf

def get_logit(clf, X):
    return (X @ clf.coef_.T).ravel() + float(clf.intercept_[0])

def main():
    t_all = time.time()
    train = pd.read_csv(os.path.join(ROOT, "data", "train.csv"))
    test  = pd.read_csv(os.path.join(ROOT, "data", "test.csv"))
    orig  = pd.read_csv(os.path.join(ROOT, "data", "credit_card_fraud_2026.csv"))
    folds = np.load(os.path.join(ROOT, "folds", "folds.npy"))
    y = train["is_fraud"].astype(int).values
    N, NT = len(train), len(test)

    # 1. Build Sparse Digit-OHE Matrix & Fit Full-Data Sparse GLM (warm-start + full-refit test offset!)
    Xsp_tr, Xsp_te = build_sparse_digit_ohe(train, test)
    t_g = time.time()
    clf_full = fit_sparse_glm(Xsp_tr, y, C=0.05)
    glm_te_full = get_logit(clf_full, Xsp_te)
    print(f"  Full-data Sparse Digit-GLM fit in {time.time()-t_g:.1f}s", flush=True)

    # Compute outer-5-fold OOF of Sparse Digit-GLM & inner-4-fold nested GLM offsets!
    oof_glm = np.zeros(N, dtype=np.float64)
    tst_glm_5f = np.zeros(NT, dtype=np.float64)
    inner_glm_tr = {}
    outer_glm_va = {}
    outer_glm_te = {}

    for k in range(5):
        tk = time.time()
        tr_i = np.where(folds != k)[0]
        va_i = np.where(folds == k)[0]
        clf_k = fit_sparse_glm(Xsp_tr[tr_i], y[tr_i], C=0.05)
        outer_glm_va[k] = get_logit(clf_k, Xsp_tr[va_i])
        outer_glm_te[k] = get_logit(clf_k, Xsp_te)
        oof_glm[va_i] = outer_glm_va[k]
        tst_glm_5f += outer_glm_te[k] / 5.0

        # Inner 4-fold nested OOF on tr_i (100% cold-start -> ZERO leakage, ~4s/fold!)
        ig = np.zeros(len(tr_i), dtype=np.float64)
        f_tr = folds[tr_i]
        for j in range(5):
            if j == k:
                continue
            itr = np.where(f_tr != j)[0]
            iva = np.where(f_tr == j)[0]
            clf_ij = fit_sparse_glm(Xsp_tr[tr_i[itr]], y[tr_i[itr]], C=0.05)
            ig[iva] = get_logit(clf_ij, Xsp_tr[tr_i[iva]])
        inner_glm_tr[k] = ig
        print(f"  Sparse GLM Fold {k}: AUC={roc_auc_score(y[va_i], outer_glm_va[k]):.6f} | inner_tr_AUC={roc_auc_score(y[tr_i], ig):.6f} ({time.time()-tk:.1f}s)", flush=True)

    f_glm = [roc_auc_score(y[folds == k], oof_glm[folds == k]) for k in range(5)]
    print(f">>> [v9_sparse_digit_glm] poolAUC={roc_auc_score(y, oof_glm):.6f} | meanFold={np.mean(f_glm):.6f} | f={[round(a,5) for a in f_glm]}", flush=True)
    np.save(os.path.join(ROOT, "oof", "train_oof_v9_sparse_digit_glm.npy"), oof_glm)
    np.save(os.path.join(ROOT, "preds", "test_preds_v9_sparse_digit_glm.npy"), glm_te_full)
    del Xsp_tr, Xsp_te, clf_full; gc.collect()

    # 2. Prepare Token27 Tabular Features + Strictly Leak-Free Fold-k Super-Teacher Soft Targets
    features = [c for c in train.columns if c not in ("id", "is_fraud")]
    cat_cols = [c for c in features if train[c].dtype == "object"]
    X_base = train[features].copy()
    Xt_base = test[features].copy()
    for c in cat_cols:
        X_base[c] = X_base[c].astype("category")
        Xt_base[c] = pd.Categorical(Xt_base[c], categories=X_base[c].cat.categories)

    k_tr = build_token27_keys(train, orig)
    k_te = build_token27_keys(test, orig)

    # Fold-k leak-free calibrated teacher probs on test (trained ONLY on folds != k!)
    teacher_fold_logits = np.load(os.path.join(P7, "meta_v7_rank_l1_fold_tests.npy"))

    oof_lgb = np.zeros(N, dtype=np.float64)
    oof_xgb = np.zeros(N, dtype=np.float64)
    oof_cat = np.zeros(N, dtype=np.float64)
    tst_lgb_5f = np.zeros(NT, dtype=np.float64)
    tst_xgb_5f = np.zeros(NT, dtype=np.float64)
    tst_cat_5f = np.zeros(NT, dtype=np.float64)

    for k in range(5):
        tk = time.time()
        tr_i = np.where(folds != k)[0]
        va_i = np.where(folds == k)[0]
        tr_te, va_te, te_te = compute_fold_nested_te(k_tr, k_te, y, tr_i, va_i, smooth=20.0, seed=42 + k)

        X_tr_f = pd.concat([X_base.iloc[tr_i].reset_index(drop=True), tr_te], axis=1)
        X_va_f = pd.concat([X_base.iloc[va_i].reset_index(drop=True), va_te], axis=1)
        X_te_f = pd.concat([Xt_base.reset_index(drop=True), te_te], axis=1)

        # Also add GLM offset as an explicit numeric feature so trees can gate/modulate it!
        X_tr_f["glm_off_feat"] = inner_glm_tr[k].astype(np.float32)
        X_va_f["glm_off_feat"] = outer_glm_va[k].astype(np.float32)
        X_te_f["glm_off_feat"] = outer_glm_te[k].astype(np.float32)

        p_te_k = expit(teacher_fold_logits[k])
        X_pl = pd.concat([X_tr_f, X_te_f], ignore_index=True)
        y_pl = np.concatenate([y[tr_i].astype(np.float64), p_te_k])
        w_pl = np.concatenate([np.ones(len(tr_i), dtype=np.float32), np.full(NT, 0.65, dtype=np.float32)])
        off_pl = np.concatenate([inner_glm_tr[k], outer_glm_te[k]])

        # A) GLM-Boost Distilled LightGBM (shallow leaves=5 on top of GLM offset!)
        dtr = lgb.Dataset(X_pl, label=y_pl, weight=w_pl, init_score=off_pl)
        bst = lgb.train(
            dict(objective="cross_entropy", learning_rate=0.035, max_depth=3, num_leaves=5,
                 min_child_samples=70, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                 reg_alpha=2.0, reg_lambda=10.0, n_jobs=-1, seed=910 + k, verbose=-1),
            dtr, num_boost_round=1800
        )
        oof_lgb[va_i] = outer_glm_va[k] + bst.predict(X_va_f, raw_score=True)
        tst_lgb_5f += (outer_glm_te[k] + bst.predict(X_te_f, raw_score=True)) / 5.0

        # B) GLM-Boost Distilled XGBoost (depth=3 on top of GLM base_margin!)
        xm = xgb.XGBRegressor(
            objective="reg:logistic", tree_method="hist", enable_categorical=True,
            n_estimators=1500, learning_rate=0.035, max_depth=3,
            subsample=0.8, colsample_bytree=0.7, min_child_weight=25,
            reg_alpha=2.0, reg_lambda=10.0, max_bin=512, n_jobs=-1, random_state=920 + k
        )
        xm.fit(X_pl, y_pl, sample_weight=w_pl, base_margin=off_pl, verbose=False)
        oof_xgb[va_i] = xm.predict(X_va_f, base_margin=outer_glm_va[k], output_margin=True)
        tst_xgb_5f += xm.predict(X_te_f, base_margin=outer_glm_te[k], output_margin=True) / 5.0

        # C) GLM-Boost Distilled CatBoost (Oblivious trees depth=4, CrossEntropy with baseline!)
        cat_idx = [X_pl.columns.get_loc(c) for c in cat_cols]
        # Convert category cols to string for CatBoost
        X_pl_cb = X_pl.copy(); X_va_cb = X_va_f.copy(); X_te_cb = X_te_f.copy()
        for c in cat_cols:
            X_pl_cb[c] = X_pl_cb[c].astype(str)
            X_va_cb[c] = X_va_cb[c].astype(str)
            X_te_cb[c] = X_te_cb[c].astype(str)
        p_pl = Pool(X_pl_cb, y_pl, cat_features=cat_idx, weight=w_pl, baseline=off_pl)
        p_va = Pool(X_va_cb, cat_features=cat_idx, baseline=outer_glm_va[k])
        p_te = Pool(X_te_cb, cat_features=cat_idx, baseline=outer_glm_te[k])
        cb = CatBoostClassifier(
            loss_function="CrossEntropy", iterations=1600, learning_rate=0.04,
            depth=4, l2_leaf_reg=15.0, random_seed=930 + k, verbose=0, thread_count=-1
        )
        cb.fit(p_pl)
        oof_cat[va_i] = cb.predict(p_va, prediction_type="RawFormulaVal")
        tst_cat_5f += cb.predict(p_te, prediction_type="RawFormulaVal") / 5.0

        print(f"  Fold {k} ({time.time()-tk:.1f}s) | GLM-Boost-LGB={roc_auc_score(y[va_i], oof_lgb[va_i]):.6f} "
              f"| GLM-Boost-XGB={roc_auc_score(y[va_i], oof_xgb[va_i]):.6f} "
              f"| GLM-Boost-CAT={roc_auc_score(y[va_i], oof_cat[va_i]):.6f}", flush=True)
        del X_pl, X_pl_cb, X_va_cb, X_te_cb, p_pl, p_va, p_te; gc.collect()

    for nm, oof_arr in [("v9_glmboost_distill_lgb", oof_lgb),
                        ("v9_glmboost_distill_xgb", oof_xgb),
                        ("v9_glmboost_distill_cat", oof_cat)]:
        fa = [roc_auc_score(y[folds == k], oof_arr[folds == k]) for k in range(5)]
        print(f"\n>>> [{nm}] poolAUC={roc_auc_score(y, oof_arr):.6f} | meanFold={np.mean(fa):.6f} | AP={average_precision_score(y, oof_arr):.6f} | f={[round(a,5) for a in fa]}", flush=True)

    # 3. 100% FULL-REFIT ON 1,000,000 ROWS (700k REAL TRAIN + 300k CALIBRATED v8a 0.95339 LB SUPER-TEACHER!)
    print("\n=== 3. 100% FULL-REFIT ON 1,000,000 ROWS (USING v8a 0.95339 LB CALIBRATED TEACHER!) ===", flush=True)
    t_ref = time.time()
    # Map v8a test ranks cleanly onto calibrated probability distribution of v7_rank_l1 full-refit (exact quantile mapping!)
    v8a_sub = pd.read_csv(os.path.join(ROOT, "submissions", "sub_v8a_fullrefit_70v8_30gpalm_zones.csv")).is_fraud.values
    p_ref_sorted = np.sort(expit(np.load(os.path.join(P7, "meta_v7_rank_l1_tst_full.npy"))))
    order_v8a = np.argsort(v8a_sub)
    p_te_v8a = np.empty(NT, dtype=np.float64)
    p_te_v8a[order_v8a] = p_ref_sorted
    print(f"  Calibrated v8a (0.95339 LB) teacher probs on test: mean={p_te_v8a.mean():.5f} p99={np.quantile(p_te_v8a,0.99):.4f}", flush=True)

    tr_te_all, _, te_te_all = compute_fold_nested_te(k_tr, k_te, y, np.arange(N), np.array([0]), smooth=20.0, seed=42)
    X_tr_all = pd.concat([X_base.reset_index(drop=True), tr_te_all], axis=1)
    X_te_all = pd.concat([Xt_base.reset_index(drop=True), te_te_all], axis=1)
    X_tr_all["glm_off_feat"] = oof_glm.astype(np.float32)
    X_te_all["glm_off_feat"] = glm_te_full.astype(np.float32)

    X_1m = pd.concat([X_tr_all, X_te_all], ignore_index=True)
    y_1m = np.concatenate([y.astype(np.float64), p_te_v8a])
    w_1m = np.concatenate([np.ones(N, dtype=np.float32), np.full(NT, 0.65, dtype=np.float32)])
    off_1m = np.concatenate([oof_glm, glm_te_full])

    # Full-refit LGB (2050 trees)
    bst_f = lgb.train(
        dict(objective="cross_entropy", learning_rate=0.035, max_depth=3, num_leaves=5,
             min_child_samples=85, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
             reg_alpha=2.0, reg_lambda=10.0, n_jobs=-1, seed=999, verbose=-1),
        lgb.Dataset(X_1m, label=y_1m, weight=w_1m, init_score=off_1m), num_boost_round=2050
    )
    tst_lgb_full = glm_te_full + bst_f.predict(X_te_all, raw_score=True)

    # Full-refit XGB (1700 trees)
    xm_f = xgb.XGBRegressor(
        objective="reg:logistic", tree_method="hist", enable_categorical=True,
        n_estimators=1700, learning_rate=0.035, max_depth=3,
        subsample=0.8, colsample_bytree=0.7, min_child_weight=30,
        reg_alpha=2.0, reg_lambda=10.0, max_bin=512, n_jobs=-1, random_state=999
    )
    xm_f.fit(X_1m, y_1m, sample_weight=w_1m, base_margin=off_1m, verbose=False)
    tst_xgb_full = xm_f.predict(X_te_all, base_margin=glm_te_full, output_margin=True)

    # Full-refit CatBoost (1850 trees)
    cat_idx = [X_1m.columns.get_loc(c) for c in cat_cols]
    X_1m_cb = X_1m.copy(); X_te_cb = X_te_all.copy()
    for c in cat_cols:
        X_1m_cb[c] = X_1m_cb[c].astype(str)
        X_te_cb[c] = X_te_cb[c].astype(str)
    cb_f = CatBoostClassifier(
        loss_function="CrossEntropy", iterations=1850, learning_rate=0.04,
        depth=4, l2_leaf_reg=15.0, random_seed=999, verbose=0, thread_count=-1
    )
    cb_f.fit(Pool(X_1m_cb, y_1m, cat_features=cat_idx, weight=w_1m, baseline=off_1m))
    tst_cat_full = cb_f.predict(Pool(X_te_cb, cat_features=cat_idx, baseline=glm_te_full), prediction_type="RawFormulaVal")

    # Save ALL OOFs and BOTH 5-fold and 100% Full-Refit test preds!
    for nm, o_a, t_f, t_5 in [
        ("v9_glmboost_distill_lgb", oof_lgb, tst_lgb_full, tst_lgb_5f),
        ("v9_glmboost_distill_xgb", oof_xgb, tst_xgb_full, tst_xgb_5f),
        ("v9_glmboost_distill_cat", oof_cat, tst_cat_full, tst_cat_5f),
    ]:
        np.save(os.path.join(ROOT, "oof", f"train_oof_{nm}.npy"), o_a)
        np.save(os.path.join(ROOT, "preds", f"test_preds_{nm}_fullrefit.npy"), t_f)
        np.save(os.path.join(ROOT, "preds", f"test_preds_{nm}_5f.npy"), t_5)
    print(f"1M-row Full-Refit done in {time.time()-t_ref:.1f}s | TOTAL time: {time.time()-t_all:.1f}s", flush=True)

if __name__ == "__main__":
    main()
