"""Model Ailesi #5: CatBoost (Symmetric/Oblivious Trees + Native Ordered Target Statistics) + 27 GPT-2 Token TE [K9][D3]."""
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from utils import (
    DATA_DIR, FOLDS_DIR, OOF_DIR, seed_everything, eval_binary, save_oof_and_preds
)
from features_token27 import build_token27_keys, compute_fold_nested_te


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

    X_base = train[features].copy()
    Xt_base = test[features].copy()
    for c in cat_cols:
        # Kural [FE Ek B.4]: CatBoost kategorikte NaN kabul etmez -> string
        X_base[c] = X_base[c].fillna("Missing").astype(str)
        Xt_base[c] = Xt_base[c].fillna("Missing").astype(str)
    for c in bool_cols:
        X_base[c] = X_base[c].astype(np.int8)
        Xt_base[c] = Xt_base[c].astype(np.int8)

    print("27 GPT-2 Token anahtarı hazırlanıyor...")
    k_tr = build_token27_keys(train, orig)
    k_te = build_token27_keys(test, orig)

    fold_te_cache = []
    for k in range(5):
        tr_i = np.where(folds != k)[0]
        va_i = np.where(folds == k)[0]
        tr_te, va_te, te_te = compute_fold_nested_te(k_tr, k_te, y, tr_i, va_i, smooth=20.0, seed=42 + k)
        fold_te_cache.append((tr_i, va_i, tr_te, va_te, te_te))
    print("5-Kat Nested TE önbelleği hazır!\n")

    lgb_oof = np.load(OOF_DIR / "train_oof_lgb_r4_gpt2_token_parts_d2.npy")

    configs = [
        ("cat_token27_d3", dict(
            iterations=5000, learning_rate=0.06, depth=3, l2_leaf_reg=5.0,
            random_strength=1.0, eval_metric="AUC", early_stopping_rounds=150,
            thread_count=-1, verbose=0
        )),
        ("cat_token27_d4", dict(
            iterations=5000, learning_rate=0.05, depth=4, l2_leaf_reg=10.0,
            random_strength=1.0, eval_metric="AUC", early_stopping_rounds=150,
            thread_count=-1, verbose=0
        )),
    ]

    for name, cfg in configs:
        t0 = time.time()
        oof = np.zeros(len(train), dtype=np.float64)
        preds = np.zeros(len(test), dtype=np.float64)

        for k, (tr_i, va_i, tr_te, va_te, te_te) in enumerate(fold_te_cache):
            X_fit = pd.concat([X_base.iloc[tr_i].reset_index(drop=True), tr_te], axis=1)
            X_val = pd.concat([X_base.iloc[va_i].reset_index(drop=True), va_te], axis=1)
            X_tst = pd.concat([Xt_base.reset_index(drop=True), te_te], axis=1)

            tr_pool = Pool(X_fit, y[tr_i], cat_features=cat_cols)
            va_pool = Pool(X_val, y[va_i], cat_features=cat_cols)
            te_pool = Pool(X_tst, cat_features=cat_cols)

            cb = CatBoostClassifier(random_seed=42 + k, **cfg)
            cb.fit(tr_pool, eval_set=va_pool, use_best_model=True)
            oof[va_i] = cb.predict_proba(va_pool)[:, 1]
            preds += cb.predict_proba(te_pool)[:, 1] / 5.0
            print(f"  {name} Kat {k}: AUC = {eval_binary(y[va_i], oof[va_i])['auc']:.6f} (best_iter={cb.get_best_iteration()})")

        m = eval_binary(y, oof)
        corr = float(np.corrcoef(oof, lgb_oof)[0, 1])
        print(f"[{name:24s}] OOF AUC = {m['auc']:.6f} | AP = {m['ap']:.6f} | vs LGBM r={corr:.5f} | {time.time()-t0:.1f}s\n")
        save_oof_and_preds(name, oof, preds)


if __name__ == "__main__":
    main()
