"""Adım 8B (v2): 6-Aileli Süper Öğretmen -> Budanmış 41 Özellik + Optuna HPO + 3-Seed Damıtma v2! [D5][K7][K9]
Yükseltmeler (v1'in 0.95133 LB skoru üzerine):
  1) Süper Öğretmen: 0-param eşit logit ortalaması (LGBM-HPO 0.95047 + LogReg-p41 0.95045 +
     XGB-HPO 0.95035 + TabM-v2 0.95019 + RealMLP-v2 0.95015 + CatBoost 0.94953 — tüm 6 aile!)
  2) Özellik Seti: Adım 6+7 kanıtlı pruned41 (gürültülü 10 sütun çıkarılmış)
  3) Hiperparametreler: Adım 7 Optuna TPE kazananları (LGBM bin=255, XGB bin=512)
  4) Çok-Seed: Her katta 3 seed ortalaması ([42, 2026, 777]) -> varyans düşüşü!
  5) Hazır Submission'lar:
     - sub_distill_v2_lgb_xgb_p41_3seed.csv  (Saf 3-seed damıtılmış GBDT — 0.95133'ü kırmaya doğrudan aday!)
     - sub_distill_v2_super6_blend.csv       (70% Damıtılmış GBDT v2 + 10% TabM-v2 + 10% RealMLP-v2 + 10% LogReg-p41)
     - sub_clean_l1_super6_eq_logit.csv      (%100 damıtmasız temiz 6-aile eşit logit — 240k Private LB sigortası!)
"""
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from utils import (
    DATA_DIR, FOLDS_DIR, OOF_DIR, PREDS_DIR,
    seed_everything, eval_binary, save_oof_and_preds, save_submission
)
from features_token27 import build_token27_keys, compute_fold_nested_te, safe_logit

DROP_BOT10 = {
    "time_of_day_hour", "te_frac_velocity_score", "day_of_week",
    "distance_from_home_km", "te_div100_account_balance_usd", "te_int_distance_from_home_km",
    "card_age_months", "account_balance_usd",
    "te_frac_merchant_risk_score", "te_account_balance_usd",
}


def main():
    seed_everything(42)
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    orig = pd.read_csv(DATA_DIR / "credit_card_fraud_2026.csv")
    folds = np.load(FOLDS_DIR / "folds.npy")

    y = train["is_fraud"].astype(int).values
    test_ids = test["id"]
    all_raw = [c for c in train.columns if c not in ("id", "is_fraud")]
    raw_keep = [c for c in all_raw if c not in DROP_BOT10]
    cat_cols = [c for c in raw_keep if train[c].dtype == "object"]

    # =========================================================================
    # 1) 6-AİLELİ SÜPER ÖĞRETMEN (0-PARAMETRELİ EŞİT LOGİT ORTALAMASI!)
    # =========================================================================
    teacher_5 = [
        "lgb_s7_optuna_v1",
        "xgb_s7_optuna_v1",
        "logreg_s7_pruned41",
        "tabm_pruned41_v2",
        "realmlp_pruned41_v2",
    ]
    teacher_6 = teacher_5 + ["cat_token27_d3"]

    def build_eq_teacher(names):
        zo = np.mean([safe_logit(np.load(OOF_DIR / f"train_oof_{n}.npy")) for n in names], axis=0)
        zp = np.mean([safe_logit(np.load(PREDS_DIR / f"test_preds_{n}.npy")) for n in names], axis=0)
        po = 1.0 / (1.0 + np.exp(-np.clip(zo, -30, 30)))
        pp = 1.0 / (1.0 + np.exp(-np.clip(zp, -30, 30)))
        return po, pp, eval_binary(y, po)

    p5_o, p5_t, m5 = build_eq_teacher(teacher_5)
    p6_o, p6_t, m6 = build_eq_teacher(teacher_6)
    print(f"5-Aile Eşit Öğretmen (hepsi >0.95015): OOF AUC={m5['auc']:.6f} | AP={m5['ap']:.6f}", flush=True)
    print(f"6-Aile Eşit Öğretmen (+CatBoost d3)  : OOF AUC={m6['auc']:.6f} | AP={m6['ap']:.6f}", flush=True)

    # Hangisi daha yüksekse onu Süper Öğretmen seç
    if m6["auc"] >= m5["auc"]:
        p_teacher_oof, p_teacher_pred, chosen = p6_o, p6_t, "6-Aile Super-Teacher"
    else:
        p_teacher_oof, p_teacher_pred, chosen = p5_o, p5_t, "5-Aile Super-Teacher"
    print(f"--> Seçilen Öğretmen: {chosen} | mean_oof={p_teacher_oof.mean():.6f} | mean_test={p_teacher_pred.mean():.6f}", flush=True)

    # Temiz L1 Süper Öğretmen gönderimini de kaydet (Private LB sigortası!)
    save_oof_and_preds("clean_l1_super_teacher_v2", p_teacher_oof, p_teacher_pred)
    save_submission("clean_l1_super_teacher_v2", test_ids, p_teacher_pred)

    # Hızlı anlık aday: Distill-v1 (0.95133 LB) 80% + yeni güçlü Colab NN-v2 (RealMLP-v2 + TabM-v2) 20%
    if (OOF_DIR / "train_oof_distill_lgb_xgb_50_50.npy").exists():
        zd1 = safe_logit(np.load(OOF_DIR / "train_oof_distill_lgb_xgb_50_50.npy"))
        td1 = safe_logit(np.load(PREDS_DIR / "test_preds_distill_lgb_xgb_50_50.npy"))
        znn = 0.5 * safe_logit(np.load(OOF_DIR / "train_oof_tabm_pruned41_v2.npy")) + 0.5 * safe_logit(np.load(OOF_DIR / "train_oof_realmlp_pruned41_v2.npy"))
        tnn = 0.5 * safe_logit(np.load(PREDS_DIR / "test_preds_tabm_pruned41_v2.npy")) + 0.5 * safe_logit(np.load(PREDS_DIR / "test_preds_realmlp_pruned41_v2.npy"))
        p_fast_o = 1.0 / (1.0 + np.exp(-np.clip(0.80 * zd1 + 0.20 * znn, -30, 30)))
        p_fast_t = 1.0 / (1.0 + np.exp(-np.clip(0.80 * td1 + 0.20 * tnn, -30, 30)))
        mf = eval_binary(y, p_fast_o)
        print(f"--> [distill_v1_plus_nnv2_80_20] OOF AUC={mf['auc']:.6f} | AP={mf['ap']:.6f}", flush=True)
        save_submission("distill_v1_plus_nnv2_80_20", test_ids, p_fast_t)

    # =========================================================================
    # 2) PRUNED41 + OPTUNA HPO + 3-SEED DAMITMA v2 (LGBM-PL-v2 & XGB-PL-v2)
    # =========================================================================
    X_base = train[raw_keep].copy()
    Xt_base = test[raw_keep].copy()
    for c in cat_cols:
        X_base[c] = X_base[c].astype("category")
        Xt_base[c] = pd.Categorical(Xt_base[c], categories=X_base[c].cat.categories)

    k_tr = build_token27_keys(train, orig)
    k_te = build_token27_keys(test, orig)

    SEEDS = [42, 2026, 777]
    oof_lgb_pl = np.zeros(len(train), dtype=np.float64)
    pred_lgb_pl = np.zeros(len(test), dtype=np.float64)
    oof_xgb_pl = np.zeros(len(train), dtype=np.float64)
    pred_xgb_pl = np.zeros(len(test), dtype=np.float64)

    print(f"\n=== DAMITMA v2 BAŞLIYOR (pruned41, 3-seed/kat, 1M satır/kat) ===", flush=True)
    t_all = time.time()

    for k in range(5):
        tk = time.time()
        tr_i = np.where(folds != k)[0]
        va_i = np.where(folds == k)[0]

        tr_te, va_te, te_te = compute_fold_nested_te(k_tr, k_te, y, tr_i, va_i, smooth=20.0, seed=42 + k)
        keep_te = [c for c in tr_te.columns if c not in DROP_BOT10]

        X_tr_f = pd.concat([X_base.iloc[tr_i].reset_index(drop=True), tr_te[keep_te]], axis=1)
        X_va_f = pd.concat([X_base.iloc[va_i].reset_index(drop=True), va_te[keep_te]], axis=1)
        X_te_f = pd.concat([Xt_base.reset_index(drop=True), te_te[keep_te]], axis=1)

        X_pl = pd.concat([X_tr_f, X_va_f, X_te_f], ignore_index=True)
        y_pl = np.concatenate([
            y[tr_i].astype(np.float64),
            p_teacher_oof[va_i],
            p_teacher_pred,
        ])
        w_pl = np.concatenate([
            np.ones(len(tr_i), dtype=np.float32),
            np.full(len(va_i) + len(test), 0.5, dtype=np.float32),
        ])

        # --- LGBM-PL v2 (3-seed, pruned41, Optuna HPO) ---
        dtrain = lgb.Dataset(X_pl, label=y_pl, weight=w_pl)
        va_l_z = np.zeros(len(va_i), dtype=np.float64)
        te_l_z = np.zeros(len(test), dtype=np.float64)
        for s in SEEDS:
            lgb_params = dict(
                objective="cross_entropy",
                learning_rate=0.04,
                max_depth=2,
                num_leaves=4,
                min_child_samples=50,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=0.01,
                reg_lambda=0.1,
                max_bin=255,
                n_jobs=-1,
                seed=s + k,
                verbose=-1,
            )
            bst = lgb.train(lgb_params, dtrain, num_boost_round=2800)
            va_l_z += safe_logit(bst.predict(X_va_f)) / len(SEEDS)
            te_l_z += safe_logit(bst.predict(X_te_f)) / len(SEEDS)
        oof_lgb_pl[va_i] = 1.0 / (1.0 + np.exp(-np.clip(va_l_z, -30, 30)))
        pred_lgb_pl += (1.0 / (1.0 + np.exp(-np.clip(te_l_z, -30, 30)))) / 5.0

        # --- XGB-PL v2 (3-seed, pruned41, Optuna HPO) ---
        va_x_z = np.zeros(len(va_i), dtype=np.float64)
        te_x_z = np.zeros(len(test), dtype=np.float64)
        for s in SEEDS:
            xm = xgb.XGBRegressor(
                objective="reg:logistic",
                tree_method="hist",
                enable_categorical=True,
                n_estimators=2400,
                learning_rate=0.04,
                max_depth=2,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=15.0,
                reg_alpha=0.1,
                reg_lambda=3.0,
                max_bin=512,
                n_jobs=-1,
                random_state=s + k,
            )
            xm.fit(X_pl, y_pl, sample_weight=w_pl, verbose=False)
            va_x_z += safe_logit(xm.predict(X_va_f)) / len(SEEDS)
            te_x_z += safe_logit(xm.predict(X_te_f)) / len(SEEDS)
        oof_xgb_pl[va_i] = 1.0 / (1.0 + np.exp(-np.clip(va_x_z, -30, 30)))
        pred_xgb_pl += (1.0 / (1.0 + np.exp(-np.clip(te_x_z, -30, 30)))) / 5.0

        al = roc_auc_score(y[va_i], oof_lgb_pl[va_i])
        ax = roc_auc_score(y[va_i], oof_xgb_pl[va_i])
        print(f"  Kat {k}: LGBM-PL-v2={al:.6f} | XGB-PL-v2={ax:.6f} | {time.time()-tk:.1f}s", flush=True)

    ml = eval_binary(y, oof_lgb_pl)
    mx = eval_binary(y, oof_xgb_pl)
    print(f"\n--> [lgb_distill_v2_p41_3seed] OOF AUC={ml['auc']:.6f} | AP={ml['ap']:.6f}", flush=True)
    print(f"--> [xgb_distill_v2_p41_3seed] OOF AUC={mx['auc']:.6f} | AP={mx['ap']:.6f} | toplam {time.time()-t_all:.1f}s", flush=True)
    save_oof_and_preds("lgb_distill_v2_p41_3seed", oof_lgb_pl, pred_lgb_pl)
    save_oof_and_preds("xgb_distill_v2_p41_3seed", oof_xgb_pl, pred_xgb_pl)

    # =========================================================================
    # 3) DAMITMA v2 KARIŞIMLARI & SUBMISSION DOSYALARI
    # =========================================================================
    zl, pl_t = safe_logit(oof_lgb_pl), safe_logit(pred_lgb_pl)
    zx, px_t = safe_logit(oof_xgb_pl), safe_logit(pred_xgb_pl)
    z_tabm, t_tabm = safe_logit(np.load(OOF_DIR / "train_oof_tabm_pruned41_v2.npy")), safe_logit(np.load(PREDS_DIR / "test_preds_tabm_pruned41_v2.npy"))
    z_rmlp, t_rmlp = safe_logit(np.load(OOF_DIR / "train_oof_realmlp_pruned41_v2.npy")), safe_logit(np.load(PREDS_DIR / "test_preds_realmlp_pruned41_v2.npy"))
    z_lr, t_lr = safe_logit(np.load(OOF_DIR / "train_oof_logreg_s7_pruned41.npy")), safe_logit(np.load(PREDS_DIR / "test_preds_logreg_s7_pruned41.npy"))

    def sig(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    # A) Saf Damıtılmış GBDT v2 (50/50 LGBM-PL-v2 + XGB-PL-v2)
    oof_5050 = sig(0.5 * zl + 0.5 * zx)
    tst_5050 = sig(0.5 * pl_t + 0.5 * px_t)
    m50 = eval_binary(y, oof_5050)
    print(f"\n>>> [distill_v2_lgb_xgb_5050]    OOF AUC={m50['auc']:.6f} | AP={m50['ap']:.6f}", flush=True)
    save_oof_and_preds("distill_v2_lgb_xgb_5050", oof_5050, tst_5050)
    save_submission("distill_v2_lgb_xgb_p41_3seed", test_ids, tst_5050)

    # B) Süper 5-Aile Damıtılmış Karışım (70% Damıtılmış GBDT-v2 + 10% TabM-v2 + 10% RealMLP-v2 + 10% LogReg-p41)
    oof_sup = sig(0.35 * zl + 0.35 * zx + 0.10 * z_tabm + 0.10 * z_rmlp + 0.10 * z_lr)
    tst_sup = sig(0.35 * pl_t + 0.35 * px_t + 0.10 * t_tabm + 0.10 * t_rmlp + 0.10 * t_lr)
    msup = eval_binary(y, oof_sup)
    print(f">>> [distill_v2_super5_blend]    OOF AUC={msup['auc']:.6f} | AP={msup['ap']:.6f}", flush=True)
    save_oof_and_preds("distill_v2_super5_blend", oof_sup, tst_sup)
    save_submission("distill_v2_super5_blend", test_ids, tst_sup)

    # C) v1 (0.95133 LB) + v2 GBDT kombinasyonu (full51 + pruned41 çeşitliliği!)
    if (OOF_DIR / "train_oof_distill_lgb_xgb_50_50.npy").exists():
        zv1 = safe_logit(np.load(OOF_DIR / "train_oof_distill_lgb_xgb_50_50.npy"))
        tv1 = safe_logit(np.load(PREDS_DIR / "test_preds_distill_lgb_xgb_50_50.npy"))
        oof_v12 = sig(0.7 * (0.5 * zl + 0.5 * zx) + 0.3 * zv1)
        tst_v12 = sig(0.7 * (0.5 * pl_t + 0.5 * px_t) + 0.3 * tv1)
        mv12 = eval_binary(y, oof_v12)
        print(f">>> [distill_v2_plus_v1_70_30]   OOF AUC={mv12['auc']:.6f} | AP={mv12['ap']:.6f}", flush=True)
        save_submission("distill_v2_plus_v1_70_30", test_ids, tst_v12)


if __name__ == "__main__":
    main()
