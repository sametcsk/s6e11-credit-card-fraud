# NOTE (added after the competition): the teacher's TEST predictions in this script come from models fitted on ALL folds,
# so the distilled students (pseudo_distill_v1) carry a second-order, test-mediated leak. Do not reuse this recipe as-is.
# The v8 stack removes these members; see README 'Known issues' and src/43_clean_nested_distill.py for the in-fold version.
"""Adım 8B: Deotte [D5] Kat-İçi Yumuşak Pseudo-Label & Bilgi Damıtma (Sızıntısız!).
Her kat k için:
  - Öğretmen = YALNIZ folds != k ile eğitilmiş güçlü 4-aileli topluluk (X_val'in gerçek hedefi ASLA görülmez!).
  - Öğrenci (LGBM & XGBoost) = X_train (gerçek y) + X_val (öğretmen OOF yumuşak hedef) + X_test (öğretmen test yumuşak hedef)
    ile eğitilir (early stopping'te y[va_i] KULLANILMAZ -> sıfır sızıntı!).
  - Kazanç = Öğrencinin gerçek y[va_i] üzerindeki OOF AUC'u vs öğretmensiz baz OOF AUC!
"""
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from utils import (
    DATA_DIR, FOLDS_DIR, OOF_DIR, PREDS_DIR, seed_everything, eval_binary, save_oof_and_preds
)
from features_token27 import build_token27_keys, compute_fold_nested_te, safe_logit


def main():
    seed_everything(42)
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    orig = pd.read_csv(DATA_DIR / "credit_card_fraud_2026.csv")
    folds = np.load(FOLDS_DIR / "folds.npy")

    y = train["is_fraud"].astype(int).values
    features = [c for c in train.columns if c not in ("id", "is_fraud")]
    cat_cols = [c for c in features if train[c].dtype == "object"]

    # Öğretmen: %100 temiz, her katı yalnız o katın eğitimiyle üretilmiş 5-aileli eşit logit ortalaması
    # ÖNEMLİ SIZINTISIZLIK KURALI:
    # Burada meta-ağırlık öğrenmeden sabit eşit logit ortalaması kullanıyoruz; böylece
    # teacher_oof[va_i]'nin oluşumunda y[va_i] HİÇBİR aşamada kullanılmamış olur! [D5]
    teacher_models = [
        "lgb_r4_gpt2_token_parts_d2",
        "xgb_token27_d2",
        "cat_token27_d3",
        "cat_token27_d4",
        "logreg_spline_token_te_v1",
        "nn_resnet_token_te_v1",
    ]
    teacher_models = [n for n in teacher_models if (OOF_DIR / f"train_oof_{n}.npy").exists()]
    t_oofs = [safe_logit(np.load(OOF_DIR / f"train_oof_{n}.npy")) for n in teacher_models]
    t_preds = [safe_logit(np.load(PREDS_DIR / f"test_preds_{n}.npy")) for n in teacher_models]

    # Dengeli sabit ağırlık (LGBM/XGB/CatBoost + LogReg + NN) -> 0 sızıntı!
    z_teacher_oof = np.mean(t_oofs, axis=0)
    z_teacher_pred = np.mean(t_preds, axis=0)
    p_teacher_oof = 1.0 / (1.0 + np.exp(-np.clip(z_teacher_oof, -30, 30)))
    p_teacher_pred = 1.0 / (1.0 + np.exp(-np.clip(z_teacher_pred, -30, 30)))

    mt = eval_binary(y, p_teacher_oof)
    print(f"ÖĞRETMEN (Sabit Eşit Logit Ort., {len(teacher_models)} temiz model): OOF AUC = {mt['auc']:.6f} | AP = {mt['ap']:.6f}")

    X_base = train[features].copy()
    Xt_base = test[features].copy()
    for c in cat_cols:
        X_base[c] = X_base[c].astype("category")
        Xt_base[c] = pd.Categorical(Xt_base[c], categories=X_base[c].cat.categories)

    k_tr = build_token27_keys(train, orig)
    k_te = build_token27_keys(test, orig)

    # 1) Öğrenci A: LightGBM (xentropy yumuşak hedef, max_depth=2, sabit 2200 ağaç — y_val'a hiç bakmaz!)
    t0 = time.time()
    oof_lgb_pl = np.zeros(len(train), dtype=np.float64)
    pred_lgb_pl = np.zeros(len(test), dtype=np.float64)

    # 2) Öğrenci B: XGBoost (reg:logistic yumuşak hedef, max_depth=2, sabit 1800 ağaç!)
    oof_xgb_pl = np.zeros(len(train), dtype=np.float64)
    pred_xgb_pl = np.zeros(len(test), dtype=np.float64)

    for k in range(5):
        tk = time.time()
        tr_i = np.where(folds != k)[0]
        va_i = np.where(folds == k)[0]

        tr_te, va_te, te_te = compute_fold_nested_te(k_tr, k_te, y, tr_i, va_i, smooth=20.0, seed=42 + k)
        X_tr_f = pd.concat([X_base.iloc[tr_i].reset_index(drop=True), tr_te], axis=1)
        X_va_f = pd.concat([X_base.iloc[va_i].reset_index(drop=True), va_te], axis=1)
        X_te_f = pd.concat([Xt_base.reset_index(drop=True), te_te], axis=1)

        # Kat-içi yumuşak pseudo-label birleşimi: X_train (gerçek y) + X_val (öğretmen OOF) + X_test (öğretmen test) [D5]
        X_pl = pd.concat([X_tr_f, X_va_f, X_te_f], ignore_index=True)
        y_pl = np.concatenate([
            y[tr_i].astype(np.float64),
            p_teacher_oof[va_i],
            p_teacher_pred,
        ])
        # Gerçek etiketlere 1.0, pseudo etiketlere 0.5 ağırlık (aşırı yumuşak hedef baskısını önler)
        w_pl = np.concatenate([
            np.ones(len(tr_i), dtype=np.float32),
            np.full(len(va_i) + len(test), 0.5, dtype=np.float32),
        ])

        # LightGBM xentropy (yumuşak olasılık hedefi destekler!)
        dtrain = lgb.Dataset(X_pl, label=y_pl, weight=w_pl)
        lgb_params = dict(
            objective="cross_entropy",
            learning_rate=0.04,
            max_depth=2,
            num_leaves=4,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            n_jobs=-1,
            seed=42 + k,
            verbose=-1,
        )
        bst = lgb.train(lgb_params, dtrain, num_boost_round=2500)
        oof_lgb_pl[va_i] = bst.predict(X_va_f)
        pred_lgb_pl += bst.predict(X_te_f) / 5.0

        # XGBoost reg:logistic (yumuşak olasılık hedefi destekler! [D5 m2])
        x_m = xgb.XGBRegressor(
            objective="reg:logistic",
            tree_method="hist",
            enable_categorical=True,
            n_estimators=2200,
            learning_rate=0.04,
            max_depth=2,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=15,
            reg_lambda=3.0,
            max_bin=512,
            n_jobs=-1,
            random_state=42 + k,
        )
        x_m.fit(X_pl, y_pl, sample_weight=w_pl, verbose=False)
        oof_xgb_pl[va_i] = x_m.predict(X_va_f)
        pred_xgb_pl += x_m.predict(X_te_f) / 5.0

        a_l = eval_binary(y[va_i], oof_lgb_pl[va_i])["auc"]
        a_x = eval_binary(y[va_i], oof_xgb_pl[va_i])["auc"]
        print(f"  Kat {k}: LGBM-PL AUC={a_l:.6f} | XGB-PL AUC={a_x:.6f} | {time.time()-tk:.1f}s")

    ml = eval_binary(y, oof_lgb_pl)
    mx = eval_binary(y, oof_xgb_pl)
    print(f"\n--> [lgb_pseudo_distill_v1] OOF AUC = {ml['auc']:.6f} (baz LGBM 0.950360'dan {ml['auc']-0.950360:+.6f}!!) | AP = {ml['ap']:.6f}")
    print(f"--> [xgb_pseudo_distill_v1] OOF AUC = {mx['auc']:.6f} (baz XGB  0.950182'den {mx['auc']-0.950182:+.6f}!!) | AP = {mx['ap']:.6f}")
    save_oof_and_preds("lgb_pseudo_distill_v1", oof_lgb_pl, pred_lgb_pl)
    save_oof_and_preds("xgb_pseudo_distill_v1", oof_xgb_pl, pred_xgb_pl)


if __name__ == "__main__":
    main()
