"""Hat 2 (Yerel 5-Kat full51):
  A) %100 Sızdırmasız 5x5 Nested Base Margin (Spline-LogReg init_score -> Sığ LGBM) [D5]
  B) full51 6-Aile Öğretmen ile Damıtma Pseudo-Ağırlık Taraması (w = 0.25 vs 0.50 vs 0.85)
"""
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import SplineTransformer, StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from utils import (
    DATA_DIR, FOLDS_DIR, OOF_DIR, PREDS_DIR,
    seed_everything, eval_binary, save_oof_and_preds
)
from features_token27 import build_token27_keys, compute_fold_nested_te, safe_logit


def fit_spline_lr_margin(X_num_tr, X_bool_tr, X_cat_tr, y_tr, X_num_ev, X_bool_ev, X_cat_ev, te_tr, te_ev):
    sp = SplineTransformer(n_knots=8, degree=3, include_bias=False).fit(X_num_tr)
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(X_cat_tr)
    M_tr = np.hstack([sp.transform(X_num_tr), te_tr, X_bool_tr, ohe.transform(X_cat_tr)])
    M_ev = np.hstack([sp.transform(X_num_ev), te_ev, X_bool_ev, ohe.transform(X_cat_ev)])
    sc = StandardScaler().fit(M_tr)
    clf = LogisticRegression(C=0.5, max_iter=400, solver="lbfgs")
    clf.fit(sc.transform(M_tr), y_tr)
    return safe_logit(clf.predict_proba(sc.transform(M_ev))[:, 1])


def main():
    seed_everything(42)
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    orig = pd.read_csv(DATA_DIR / "credit_card_fraud_2026.csv")
    folds = np.load(FOLDS_DIR / "folds.npy")
    y = train["is_fraud"].astype(int).values

    features = [c for c in train.columns if c not in ("id", "is_fraud")]
    cat_cols = [c for c in features if train[c].dtype == "object"]
    bool_cols = [c for c in features if train[c].dtype == "bool"]
    num_cols = [c for c in features if c not in cat_cols and c not in bool_cols]

    X_base = train[features].copy()
    Xt_base = test[features].copy()
    for c in cat_cols:
        X_base[c] = X_base[c].astype("category")
        Xt_base[c] = pd.Categorical(Xt_base[c], categories=X_base[c].cat.categories)

    skew_cols = ["amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km", "cvv_retry_count", "prior_disputes"]
    X_num_all = train[num_cols].astype(np.float32).copy()
    Xt_num_all = test[num_cols].astype(np.float32).copy()
    for c in skew_cols:
        X_num_all[c] = np.log1p(np.maximum(X_num_all[c].values, 0.0))
        Xt_num_all[c] = np.log1p(np.maximum(Xt_num_all[c].values, 0.0))
    X_bool_all = train[bool_cols].astype(np.float32).values
    Xt_bool_all = test[bool_cols].astype(np.float32).values

    print("1) full51 27 Token TE hazırlanıyor...", flush=True)
    k_tr = build_token27_keys(train, orig)
    k_te = build_token27_keys(test, orig)

    # =========================================================================
    # DENEY A: %100 SIZINTISIZ 5x5 NESTED BASE MARGIN (LogReg -> LGBM) [D5]
    # =========================================================================
    print("\n=== DENEY A: %100 SIZINTISIZ 5x5 NESTED BASE MARGIN (full51) ===", flush=True)
    t0 = time.time()
    oof_bm = np.zeros(len(y), dtype=np.float64)
    pred_bm = np.zeros(len(test), dtype=np.float64)
    folds_cache = {}

    for k in range(5):
        tk = time.time()
        tr_i = np.where(folds != k)[0]
        va_i = np.where(folds == k)[0]

        tr_te, va_te, te_te = compute_fold_nested_te(k_tr, k_te, y, tr_i, va_i, smooth=20.0, seed=42 + k)
        X_tr_f = pd.concat([X_base.iloc[tr_i].reset_index(drop=True), tr_te], axis=1)
        X_va_f = pd.concat([X_base.iloc[va_i].reset_index(drop=True), va_te], axis=1)
        X_te_f = pd.concat([Xt_base.reset_index(drop=True), te_te], axis=1)
        if k in (0, 4):
            folds_cache[k] = (tr_i, va_i, X_tr_f, X_va_f, X_te_f)

        # İç 5-kat LogReg OOF margin (y[va_i] HİÇ görülmez!)
        tr_lte = safe_logit(tr_te.values)
        va_lte = safe_logit(va_te.values)
        te_lte = safe_logit(te_te.values)

        inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=142 + k)
        tr_margin = np.zeros(len(tr_i), dtype=np.float64)
        for itr, iva in inner_skf.split(tr_i, y[tr_i]):
            g_itr, g_iva = tr_i[itr], tr_i[iva]
            tr_margin[iva] = fit_spline_lr_margin(
                X_num_all.iloc[g_itr].values, X_bool_all[g_itr], train[cat_cols].iloc[g_itr], y[g_itr],
                X_num_all.iloc[g_iva].values, X_bool_all[g_iva], train[cat_cols].iloc[g_iva],
                tr_lte[itr], tr_lte[iva],
            )
        # Dış va & test margin: tüm tr_i ile fit
        sp = SplineTransformer(n_knots=8, degree=3, include_bias=False).fit(X_num_all.iloc[tr_i].values)
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(train[cat_cols].iloc[tr_i])
        M_tr = np.hstack([sp.transform(X_num_all.iloc[tr_i].values), tr_lte, X_bool_all[tr_i], ohe.transform(train[cat_cols].iloc[tr_i])])
        M_va = np.hstack([sp.transform(X_num_all.iloc[va_i].values), va_lte, X_bool_all[va_i], ohe.transform(train[cat_cols].iloc[va_i])])
        M_te = np.hstack([sp.transform(Xt_num_all.values), te_lte, Xt_bool_all, ohe.transform(test[cat_cols])])
        sc = StandardScaler().fit(M_tr)
        clf = LogisticRegression(C=0.5, max_iter=400, solver="lbfgs").fit(sc.transform(M_tr), y[tr_i])
        va_margin = safe_logit(clf.predict_proba(sc.transform(M_va))[:, 1])
        te_margin = safe_logit(clf.predict_proba(sc.transform(M_te))[:, 1])

        dtr = lgb.Dataset(X_tr_f, label=y[tr_i], init_score=tr_margin)
        dva = lgb.Dataset(X_va_f, label=y[va_i], init_score=va_margin, reference=dtr)
        bst = lgb.train(
            dict(
                objective="binary", metric="auc", learning_rate=0.03,
                max_depth=2, num_leaves=4, min_child_samples=80,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                reg_lambda=5.0, n_jobs=-1, seed=42 + k, verbose=-1,
            ),
            dtr, num_boost_round=3000, valid_sets=[dva],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        va_z = va_margin + bst.predict(X_va_f, raw_score=True, num_iteration=bst.best_iteration)
        te_z = te_margin + bst.predict(X_te_f, raw_score=True, num_iteration=bst.best_iteration)
        oof_bm[va_i] = 1.0 / (1.0 + np.exp(-np.clip(va_z, -30, 30)))
        pred_bm += (1.0 / (1.0 + np.exp(-np.clip(te_z, -30, 30)))) / 5.0
        print(f"  Nested-BM Kat {k}: AUC={roc_auc_score(y[va_i], oof_bm[va_i]):.6f} | best_iter={bst.best_iteration} | {time.time()-tk:.1f}s", flush=True)

    mbm = eval_binary(y, oof_bm)
    lgb_ref = np.load(OOF_DIR / "train_oof_lgb_r4_gpt2_token_parts_d2.npy")
    r_bm = np.corrcoef(safe_logit(lgb_ref), safe_logit(oof_bm))[0, 1]
    print(f"--> [lgb_full51_nested_basemargin_v1] OOF AUC={mbm['auc']:.6f} | AP={mbm['ap']:.6f} | r_vs_lgb={r_bm:.5f} | {time.time()-t0:.1f}s", flush=True)
    save_oof_and_preds("lgb_full51_nested_basemargin_v1", oof_bm, pred_bm)

    # =========================================================================
    # DENEY B: full51 DAMITMA PSEUDO-AĞIRLIK TARAMASI (w = 0.25, 0.50, 0.85 — Kat 0+4)
    # =========================================================================
    print("\n=== DENEY B: full51 DAMITMA AĞIRLIK TARAMASI (w = 0.25, 0.50, 0.85 — Kat 0+4) ===", flush=True)
    teacher_names = [
        "lgb_r4_gpt2_token_parts_d2",
        "xgb_token27_d2",
        "cat_token27_d3",
        "cat_token27_d4",
        "logreg_spline_token_te_v1",
        "tabm_pruned41_v2",
        "realmlp_pruned41_v2",
    ]
    z_to = np.mean([safe_logit(np.load(OOF_DIR / f"train_oof_{n}.npy")) for n in teacher_names], axis=0)
    z_tp = np.mean([safe_logit(np.load(PREDS_DIR / f"test_preds_{n}.npy")) for n in teacher_names], axis=0)
    p_to = 1.0 / (1.0 + np.exp(-np.clip(z_to, -30, 30)))
    p_tp = 1.0 / (1.0 + np.exp(-np.clip(z_tp, -30, 30)))
    print(f"7-Model Karma Öğretmen OOF: {eval_binary(y, p_to)}", flush=True)

    for w_pseudo in [0.25, 0.50, 0.85]:
        t_w = time.time()
        aucs_l, aucs_x = [], []
        for k in (0, 4):
            tr_i, va_i, X_tr_f, X_va_f, X_te_f = folds_cache[k]
            X_pl = pd.concat([X_tr_f, X_va_f, X_te_f], ignore_index=True)
            y_pl = np.concatenate([y[tr_i].astype(np.float64), p_to[va_i], p_tp])
            w_pl = np.concatenate([np.ones(len(tr_i), dtype=np.float32), np.full(len(va_i) + len(test), w_pseudo, dtype=np.float32)])

            dtrain = lgb.Dataset(X_pl, label=y_pl, weight=w_pl)
            bst = lgb.train(
                dict(objective="cross_entropy", learning_rate=0.04, max_depth=2, num_leaves=4,
                     min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                     n_jobs=-1, seed=42 + k, verbose=-1),
                dtrain, num_boost_round=2500,
            )
            aucs_l.append(roc_auc_score(y[va_i], bst.predict(X_va_f)))

            xm = xgb.XGBRegressor(
                objective="reg:logistic", tree_method="hist", enable_categorical=True,
                n_estimators=2200, learning_rate=0.04, max_depth=2,
                subsample=0.8, colsample_bytree=0.8, min_child_weight=15.0, reg_lambda=3.0,
                max_bin=512, n_jobs=-1, random_state=42 + k,
            )
            xm.fit(X_pl, y_pl, sample_weight=w_pl, verbose=False)
            aucs_x.append(roc_auc_score(y[va_i], xm.predict(X_va_f)))

        print(f"  w_pseudo={w_pseudo:.2f} | 2-Fold LGBM-PL={np.mean(aucs_l):.6f} | XGB-PL={np.mean(aucs_x):.6f} | {time.time()-t_w:.1f}s", flush=True)


if __name__ == "__main__":
    main()
