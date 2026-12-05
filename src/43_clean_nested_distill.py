"""Adım 9-v7c: %100 Sızıntısız, Kat-İçi Nested Super-Teacher Bilgi Damıtma (LightGBM + XGBoost).

Eski 16_pseudo_label_distill.py'deki İKİ kusuru tamamen giderir:
  1. Öğretmen artık zayıf 0.9508 değil, 5 GPT-2 LM + TabPFN + RealMLP + TabM + EBM + 10-fold GLM-Boost
     içeren 0.9528+ gücündeki v7 Super-Teacher!
  2. Her kat k için 300.000 test satırına verilen yumuşak hedef `p_te_k`, YALNIZ `folds != k` üzerinde
     eğitilmiş kat-k öğretmeninden (meta_v7_rank_l1_fold_tests.npy[k]) gelir -> y[va_k] HİÇBİR aşamada
     görülmez (%0.000000 sızıntı!).
  3. X_val[k] eğitim setine ASLA eklenmez (transductive val ezberi yok!). Yalnız X_train[tr] (gerçek y, w=1.0)
     + X_test (p_te_k yumuşak olasılık, w=0.65) ile eğitilir -> test dağılımına adapte sıfır-sızıntılı modeller!
"""
import os, sys, time, warnings
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from scipy.special import expit
from sklearn.metrics import roc_auc_score, average_precision_score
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

    # Strictly fold-nested calibrated log-odds teacher predictions on test: shape (5, NT)
    # Row k was trained ONLY on folds != k!
    teacher_fold_logits = np.load(os.path.join(P7, "meta_v7_rank_l1_fold_tests.npy"))
    assert teacher_fold_logits.shape == (5, NT), f"Bad shape: {teacher_fold_logits.shape}"
    teacher_oof = np.load(os.path.join(P7, "meta_v7_rank_l1_oof.npy"))
    print(f"Loaded strictly fold-nested v7 Super-Teacher | OOF AUC={roc_auc_score(y, teacher_oof):.6f} | AP={average_precision_score(y, teacher_oof):.6f}", flush=True)
    for k in range(5):
        pk = expit(teacher_fold_logits[k])
        print(f"  Fold-{k} leak-free test teacher prob: mean={pk.mean():.5f} std={pk.std():.5f} p99={np.quantile(pk,0.99):.4f}", flush=True)

    X_base = train[features].copy()
    Xt_base = test[features].copy()
    for c in cat_cols:
        X_base[c] = X_base[c].astype("category")
        Xt_base[c] = pd.Categorical(Xt_base[c], categories=X_base[c].cat.categories)

    print("Building token27 keys...", flush=True)
    k_tr = build_token27_keys(train, orig)
    k_te = build_token27_keys(test, orig)

    oof_lgb = np.zeros(N, dtype=np.float64)
    tst_lgb = np.zeros(NT, dtype=np.float64)
    oof_xgb = np.zeros(N, dtype=np.float64)
    tst_xgb = np.zeros(NT, dtype=np.float64)

    for k in range(5):
        tk = time.time()
        tr_i = np.where(folds != k)[0]
        va_i = np.where(folds == k)[0]

        tr_te, va_te, te_te = compute_fold_nested_te(k_tr, k_te, y, tr_i, va_i, smooth=20.0, seed=42 + k)
        X_tr_f = pd.concat([X_base.iloc[tr_i].reset_index(drop=True), tr_te], axis=1)
        X_va_f = pd.concat([X_base.iloc[va_i].reset_index(drop=True), va_te], axis=1)
        X_te_f = pd.concat([Xt_base.reset_index(drop=True), te_te], axis=1)

        # Leak-free semi-supervised training set: ONLY X_train[tr] (true y) + X_test (fold-k teacher soft prob)!
        # X_va_f is NEVER in training!
        p_te_k = expit(teacher_fold_logits[k])
        X_pl = pd.concat([X_tr_f, X_te_f], ignore_index=True)
        y_pl = np.concatenate([y[tr_i].astype(np.float64), p_te_k])
        w_pl = np.concatenate([np.ones(len(tr_i), dtype=np.float32), np.full(NT, 0.65, dtype=np.float32)])

        # Student 1: LightGBM (depth=3, num_leaves=6, cross_entropy on soft probabilities)
        dtr = lgb.Dataset(X_pl, label=y_pl, weight=w_pl)
        bst = lgb.train(
            dict(objective="cross_entropy", learning_rate=0.04, max_depth=3, num_leaves=6,
                 min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
                 reg_alpha=1.0, reg_lambda=5.0, n_jobs=-1, seed=700 + k, verbose=-1),
            dtr, num_boost_round=2200
        )
        oof_lgb[va_i] = bst.predict(X_va_f)
        tst_lgb += bst.predict(X_te_f) / 5.0

        # Student 2: XGBoost (depth=3, reg:logistic on soft probabilities)
        xm = xgb.XGBRegressor(
            objective="reg:logistic", tree_method="hist", enable_categorical=True,
            n_estimators=1800, learning_rate=0.04, max_depth=3,
            subsample=0.8, colsample_bytree=0.75, min_child_weight=20,
            reg_alpha=1.0, reg_lambda=5.0, max_bin=512, n_jobs=-1, random_state=800 + k
        )
        xm.fit(X_pl, y_pl, sample_weight=w_pl, verbose=False)
        oof_xgb[va_i] = xm.predict(X_va_f)
        tst_xgb += xm.predict(X_te_f) / 5.0

        al = roc_auc_score(y[va_i], oof_lgb[va_i])
        ax = roc_auc_score(y[va_i], oof_xgb[va_i])
        print(f"  Fold {k} ({time.time()-tk:.1f}s) | CleanDistill-LGB AUC={al:.6f} | CleanDistill-XGB AUC={ax:.6f}", flush=True)

    f_l = [roc_auc_score(y[folds == k], oof_lgb[folds == k]) for k in range(5)]
    f_x = [roc_auc_score(y[folds == k], oof_xgb[folds == k]) for k in range(5)]
    print(f"\n>>> [v7_clean_distill_lgb_d3] poolAUC={roc_auc_score(y, oof_lgb):.6f} | meanFold={np.mean(f_l):.6f} | AP={average_precision_score(y, oof_lgb):.6f} | f={[round(a,5) for a in f_l]}", flush=True)
    print(f">>> [v7_clean_distill_xgb_d3] poolAUC={roc_auc_score(y, oof_xgb):.6f} | meanFold={np.mean(f_x):.6f} | AP={average_precision_score(y, oof_xgb):.6f} | f={[round(a,5) for a in f_x]}", flush=True)

    np.save(os.path.join(ROOT, "oof", "train_oof_v7_clean_distill_lgb_d3.npy"), oof_lgb)
    np.save(os.path.join(ROOT, "preds", "test_preds_v7_clean_distill_lgb_d3.npy"), tst_lgb)
    np.save(os.path.join(ROOT, "oof", "train_oof_v7_clean_distill_xgb_d3.npy"), oof_xgb)
    np.save(os.path.join(ROOT, "preds", "test_preds_v7_clean_distill_xgb_d3.npy"), tst_xgb)
    print(f"Saved both 100% leak-free distilled models! Total time: {time.time()-t_all:.1f}s", flush=True)

if __name__ == "__main__":
    main()
