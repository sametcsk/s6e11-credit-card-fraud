"""Adım 3: LightGBM Standart vs Sığ (max_depth=2) Baseline, Seed Gürültü Bandı ve İlk Submission [K7][D1][D3]."""
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import logit
from utils import (
    DATA_DIR, FOLDS_DIR, OOF_DIR, seed_everything, eval_binary,
    save_oof_and_preds, save_submission
)


def run_lgb_cv(X, y, X_test, folds, seed=42, params=None):
    oof = np.zeros(len(X), dtype=np.float64)
    preds = np.zeros(len(X_test), dtype=np.float64)
    fold_aucs = []
    best_iters = []
    importances = np.zeros(X.shape[1], dtype=np.float64)

    base_params = dict(
        objective="binary",
        metric="auc",
        n_estimators=4000,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=seed,
        verbose=-1,
    )
    if params:
        base_params.update(params)

    for k in range(5):
        tr_idx = folds != k
        va_idx = folds == k
        model = lgb.LGBMClassifier(**base_params)
        model.fit(
            X.iloc[tr_idx], y[tr_idx],
            eval_set=[(X.iloc[va_idx], y[va_idx])],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        oof[va_idx] = model.predict_proba(X.iloc[va_idx])[:, 1]
        preds += model.predict_proba(X_test)[:, 1] / 5.0
        m = eval_binary(y[va_idx], oof[va_idx])
        fold_aucs.append(m["auc"])
        best_iters.append(model.best_iteration_)
        importances += model.booster_.feature_importance(importance_type="gain") / 5.0

    overall = eval_binary(y, oof)
    return oof, preds, overall, fold_aucs, best_iters, importances


def main():
    seed_everything(42)
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    folds = np.load(FOLDS_DIR / "folds.npy")

    y = train["is_fraud"].astype(int).values
    features = [c for c in train.columns if c not in ("id", "is_fraud")]
    cat_cols = [c for c in features if train[c].dtype == "object"]

    X = train[features].copy()
    X_test = test[features].copy()
    for c in cat_cols:
        X[c] = X[c].astype("category")
        X_test[c] = pd.Categorical(X_test[c], categories=X[c].cat.categories)

    # 1) Standart varsayılan baseline (num_leaves=31)
    t0 = time.time()
    print("=" * 72)
    print("ADIM 3A: STANDART LIGHTGBM BASELINE (num_leaves=31, seed=42)")
    print("=" * 72)
    oof_def, pred_def, m_def, f_def, it_def, _ = run_lgb_cv(X, y, X_test, folds, seed=42)
    for k, (a, it) in enumerate(zip(f_def, it_def)):
        print(f"  Kat {k}: AUC = {a:.6f} | best_iter = {it}")
    print(f"--> Standart LGBM OOF AUC = {m_def['auc']:.6f} | OOF AP = {m_def['ap']:.6f} | std = {np.std(f_def):.6f} | {time.time()-t0:.1f} sn")
    save_oof_and_preds("lgb_default_v1", oof_def, pred_def)

    # 2) Keşfimize dayalı sığ LightGBM baseline (max_depth=2, num_leaves=4) + 5-seed bandı
    t1 = time.time()
    print("\n" + "=" * 72)
    print("ADIM 3B: SIĞ LIGHTGBM BASELINE (max_depth=2, num_leaves=4) + 5-SEED BANDI")
    print("=" * 72)
    shallow_params = dict(max_depth=2, num_leaves=4, n_estimators=5000, learning_rate=0.05)
    oof_s, pred_s, m_s, f_s, it_s, imp_s = run_lgb_cv(X, y, X_test, folds, seed=42, params=shallow_params)
    for k, (a, it) in enumerate(zip(f_s, it_s)):
        print(f"  Kat {k}: AUC = {a:.6f} | best_iter = {it}")
    print(f"--> Sığ LGBM (seed=42) OOF AUC = {m_s['auc']:.6f} (+{m_s['auc']-m_def['auc']:.6f} vs default) | OOF AP = {m_s['ap']:.6f} | std = {np.std(f_s):.6f} | {time.time()-t1:.1f} sn")
    save_oof_and_preds("lgb_shallow_v1", oof_s, pred_s)

    imp_ser = pd.Series(imp_s, index=features).sort_values(ascending=False)
    print("\nSığ LGBM en önemli 12 özellik (ortalama gain):")
    print(imp_ser.head(12).round(1).to_string())
    print("\nSığ LGBM en düşük 5 özellik (ortalama gain):")
    print(imp_ser.tail(5).round(1).to_string())

    # 5 farklı seed ile gürültü bandı [K7][D1]
    print("\nSeed-seed gürültü bandı ölçülüyor (4 ek seed)...")
    seed_aucs = [m_s["auc"]]
    oofs_multi = [oof_s]
    preds_multi = [pred_s]
    for s in (100, 2026, 777, 999):
        o_i, p_i, m_i, _, _, _ = run_lgb_cv(X, y, X_test, folds, seed=s, params=shallow_params)
        seed_aucs.append(m_i["auc"])
        oofs_multi.append(o_i)
        preds_multi.append(p_i)
        print(f"  seed={s:4d} -> OOF AUC = {m_i['auc']:.6f} | OOF AP = {m_i['ap']:.6f}")

    band = max(seed_aucs) - min(seed_aucs)
    print(f"\nSEED GÜRÜLTÜ BANDI (max - min): {band:.6f} | std: {np.std(seed_aucs):.6f}")
    oof_5s = np.mean(oofs_multi, axis=0)
    pred_5s = np.mean(preds_multi, axis=0)
    m_5s = eval_binary(y, oof_5s)
    print(f"5-Seed Ortalaması -> OOF AUC = {m_5s['auc']:.6f} (+{m_5s['auc']-m_s['auc']:.6f}) | OOF AP = {m_5s['ap']:.6f}")
    save_oof_and_preds("lgb_shallow_v1_5seed", oof_5s, pred_5s)
    save_submission("lgb_shallow_v1_5seed", test["id"], pred_5s)

    # 3) LogReg baseline ile korelasyon ve hızlı logit-blend kontrolü [D4]
    lr_path = OOF_DIR / "train_oof_logreg_base_v1.npy"
    if lr_path.exists():
        lr_oof = np.load(lr_path)
        corr = float(np.corrcoef(oof_5s, lr_oof)[0, 1])
        print(f"\nSığ LGBM (5-seed) vs LogReg OOF korelasyonu: {corr:.5f}")
        z_lgb = logit(np.clip(oof_5s, 1e-15, 1 - 1e-15))
        z_lr = logit(np.clip(lr_oof, 1e-15, 1 - 1e-15))
        for w in (0.05, 0.10, 0.15, 0.20):
            m_b = eval_binary(y, (1 - w) * z_lgb + w * z_lr)
            print(f"  Logit blend ({int((1-w)*100)}% LGBM + {int(w*100)}% LogReg) -> OOF AUC = {m_b['auc']:.6f}")


if __name__ == "__main__":
    main()
