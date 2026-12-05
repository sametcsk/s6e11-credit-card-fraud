"""Model Ailesi #4: XGBoost (Level-Wise Trees, tree_method='hist') + 27 GPT-2 Token TE [K9][D1][D3].
3 çeşitlilik modeli: depth=2, depth=3 ve Base Margin (Boosting over LogReg residuals) [D5].
"""
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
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

    X_base = train[features].copy()
    Xt_base = test[features].copy()
    for c in cat_cols:
        X_base[c] = X_base[c].astype("category")
        Xt_base[c] = pd.Categorical(Xt_base[c], categories=X_base[c].cat.categories)

    print("27 GPT-2 Token anahtarı hazırlanıyor...")
    k_tr = build_token27_keys(train, orig)
    k_te = build_token27_keys(test, orig)

    # 5 katın Nested TE'lerini bir kez hesaplayıp 3 XGBoost varyantında yeniden kullanalım (3x hız!)
    fold_te_cache = []
    for k in range(5):
        tr_i = np.where(folds != k)[0]
        va_i = np.where(folds == k)[0]
        tr_te, va_te, te_te = compute_fold_nested_te(k_tr, k_te, y, tr_i, va_i, smooth=20.0, seed=42 + k)
        fold_te_cache.append((tr_i, va_i, tr_te, va_te, te_te))
    print("5-Kat Nested TE önbelleği hazır!\n")

    lr_oof = safe_logit(np.load(OOF_DIR / "train_oof_logreg_spline_token_te_v1.npy"))
    lr_pred = safe_logit(np.load(PREDS_DIR / "test_preds_logreg_spline_token_te_v1.npy"))

    configs = [
        ("xgb_token27_d2", dict(
            max_depth=2, learning_rate=0.05, n_estimators=5000,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=10,
            reg_lambda=2.0, reg_alpha=0.5, max_bin=512
        ), False),
        ("xgb_token27_d3", dict(
            max_depth=3, learning_rate=0.04, n_estimators=5000,
            subsample=0.8, colsample_bytree=0.7, min_child_weight=20,
            reg_lambda=5.0, reg_alpha=1.0, max_bin=512
        ), False),
        ("xgb_token27_d2_mb255", dict(
            max_depth=2, learning_rate=0.03, n_estimators=7000,
            subsample=0.8, colsample_bytree=0.75, min_child_weight=15,
            reg_lambda=3.0, reg_alpha=0.5, max_bin=255
        ), False),
    ]

    lgb_oof = np.load(OOF_DIR / "train_oof_lgb_r4_gpt2_token_parts_d2.npy")

    for name, cfg, use_bm in configs:
        t0 = time.time()
        oof = np.zeros(len(train), dtype=np.float64)
        preds = np.zeros(len(test), dtype=np.float64)
        fold_aucs = []

        for k, (tr_i, va_i, tr_te, va_te, te_te) in enumerate(fold_te_cache):
            X_fit = pd.concat([X_base.iloc[tr_i].reset_index(drop=True), tr_te], axis=1)
            X_val = pd.concat([X_base.iloc[va_i].reset_index(drop=True), va_te], axis=1)
            X_tst = pd.concat([Xt_base.reset_index(drop=True), te_te], axis=1)

            model = xgb.XGBClassifier(
                objective="binary:logistic",
                eval_metric="auc",
                tree_method="hist",
                enable_categorical=True,
                early_stopping_rounds=100,
                n_jobs=-1,
                random_state=42 + k,
                **cfg
            )
            if use_bm:
                model.fit(
                    X_fit, y[tr_i],
                    base_margin=lr_oof[tr_i],
                    eval_set=[(X_val, y[va_i])],
                    base_margin_eval_set=[lr_oof[va_i]],
                    verbose=False,
                )
                oof[va_i] = model.predict_proba(X_val, base_margin=lr_oof[va_i])[:, 1]
                preds += model.predict_proba(X_tst, base_margin=lr_pred)[:, 1] / 5.0
            else:
                model.fit(
                    X_fit, y[tr_i],
                    eval_set=[(X_val, y[va_i])],
                    verbose=False,
                )
                oof[va_i] = model.predict_proba(X_val)[:, 1]
                preds += model.predict_proba(X_tst)[:, 1] / 5.0

            fold_aucs.append(eval_binary(y[va_i], oof[va_i])["auc"])

        m = eval_binary(y, oof)
        corr = float(np.corrcoef(oof, lgb_oof)[0, 1])
        print(f"[{name:28s}] OOF AUC = {m['auc']:.6f} | AP = {m['ap']:.6f} | vs LGBM r={corr:.5f} | {time.time()-t0:.1f}s")
        save_oof_and_preds(name, oof, preds)


if __name__ == "__main__":
    main()
