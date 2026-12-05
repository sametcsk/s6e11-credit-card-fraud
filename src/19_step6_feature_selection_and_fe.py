"""Adım 6 (Özellik Seçimi: Gain + OOF Permütasyon Budaması [FS]) +
Son Yüksek Kaldıraçlı FE Kontrolleri (Adım 5 [D3][D3.2]).
Her deney tek değişiklik kuralıyla ortak folds/folds.npy üzerinde ölçülür.
"""
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from utils import (
    DATA_DIR, FOLDS_DIR, seed_everything, eval_binary, save_oof_and_preds
)
from features_token27 import build_token27_keys, compute_fold_nested_te

LGB_BASE_PARAMS = dict(
    objective="binary",
    metric="auc",
    learning_rate=0.04,
    max_depth=2,
    num_leaves=4,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    n_jobs=-1,
    verbose=-1,
)


def run_cv_lgb(folds_data, y, drop_cols=None, name="exp", extra_folds_te=None, save=False):
    t0 = time.time()
    n_tr = len(y)
    n_te = len(folds_data[0]["X_te"])
    oof = np.zeros(n_tr, dtype=np.float64)
    preds = np.zeros(n_te, dtype=np.float64)
    iters = []
    drop_set = set(drop_cols or [])

    for k in range(5):
        fd = folds_data[k]
        X_tr = fd["X_tr"]
        X_va = fd["X_va"]
        X_te = fd["X_te"]
        if extra_folds_te is not None:
            e_tr, e_va, e_te = extra_folds_te[k]
            X_tr = pd.concat([X_tr, e_tr], axis=1)
            X_va = pd.concat([X_va, e_va], axis=1)
            X_te = pd.concat([X_te, e_te], axis=1)
        if drop_set:
            keep = [c for c in X_tr.columns if c not in drop_set]
            X_tr, X_va, X_te = X_tr[keep], X_va[keep], X_te[keep]

        tr_i, va_i = fd["tr_i"], fd["va_i"]
        dtr = lgb.Dataset(X_tr, label=y[tr_i])
        dva = lgb.Dataset(X_va, label=y[va_i], reference=dtr)
        params = dict(LGB_BASE_PARAMS, seed=42 + k)
        bst = lgb.train(
            params, dtr, num_boost_round=5000,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        oof[va_i] = bst.predict(X_va, num_iteration=bst.best_iteration)
        preds += bst.predict(X_te, num_iteration=bst.best_iteration) / 5.0
        iters.append(bst.best_iteration)

    m = eval_binary(y, oof)
    print(f"[{name:36s}] OOF AUC={m['auc']:.6f} | AP={m['ap']:.6f} | mean_iter={np.mean(iters):.0f} | {time.time()-t0:.1f}s")
    if save:
        save_oof_and_preds(name, oof, preds)
    return m, oof, preds


def main():
    seed_everything(42)
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    orig = pd.read_csv(DATA_DIR / "credit_card_fraud_2026.csv")
    folds = np.load(FOLDS_DIR / "folds.npy")

    # Fold parmak izi (Colab Pro notebook eşleştirme garantisi için)
    print(f"Folds fingerprint: len={len(folds)}, sum={int(folds.sum())}, first20={folds[:20].tolist()}")

    y = train["is_fraud"].astype(int).values
    features = [c for c in train.columns if c not in ("id", "is_fraud")]
    cat_cols = [c for c in features if train[c].dtype == "object"]

    X_base = train[features].copy()
    Xt_base = test[features].copy()
    for c in cat_cols:
        X_base[c] = X_base[c].astype("category")
        Xt_base[c] = pd.Categorical(Xt_base[c], categories=X_base[c].cat.categories)

    print("1) 27 Token TE kat verileri hazırlanıyor...")
    t0 = time.time()
    k_tr = build_token27_keys(train, orig)
    k_te = build_token27_keys(test, orig)

    folds_data = []
    for k in range(5):
        tr_i = np.where(folds != k)[0]
        va_i = np.where(folds == k)[0]
        tr_te, va_te, te_te = compute_fold_nested_te(k_tr, k_te, y, tr_i, va_i, smooth=20.0, seed=42 + k)
        folds_data.append({
            "tr_i": tr_i, "va_i": va_i,
            "X_tr": pd.concat([X_base.iloc[tr_i].reset_index(drop=True), tr_te], axis=1),
            "X_va": pd.concat([X_base.iloc[va_i].reset_index(drop=True), va_te], axis=1),
            "X_te": pd.concat([Xt_base.reset_index(drop=True), te_te], axis=1),
        })
    all_cols = list(folds_data[0]["X_tr"].columns)
    print(f"   Hazır: {len(all_cols)} özellik | {time.time()-t0:.1f}s")

    # =========================================================================
    # BÖLÜM A: 51 ÖZELLİKTE GAIN + OOF PERMÜTASYON ÖNEMİ DENETİMİ [FS]
    # =========================================================================
    print("\n=== BÖLÜM A: ADIM 6 — 51 ÖZELLİK GAIN & OOF PERMÜTASYON DENETİMİ ===")
    oof_base = np.zeros(len(y), dtype=np.float64)
    gain_imp = np.zeros(len(all_cols), dtype=np.float64)
    perm_drop = np.zeros(len(all_cols), dtype=np.float64)
    rng = np.random.default_rng(42)

    for k in range(5):
        fd = folds_data[k]
        tr_i, va_i = fd["tr_i"], fd["va_i"]
        dtr = lgb.Dataset(fd["X_tr"], label=y[tr_i])
        dva = lgb.Dataset(fd["X_va"], label=y[va_i], reference=dtr)
        bst = lgb.train(
            dict(LGB_BASE_PARAMS, seed=42 + k), dtr, num_boost_round=5000,
            valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        p_va = bst.predict(fd["X_va"], num_iteration=bst.best_iteration)
        oof_base[va_i] = p_va
        base_auc_k = roc_auc_score(y[va_i], p_va)
        gain_imp += bst.feature_importance(importance_type="gain") / 5.0

        # Hızlı OOF permütasyon önemi (her sütun için 2 permütasyon ortalaması)
        X_va_work = fd["X_va"].copy()
        for ci, col in enumerate(all_cols):
            orig_col = X_va_work[col].values.copy()
            drops = []
            for _ in range(2):
                idx_perm = rng.permutation(len(orig_col))
                if isinstance(X_va_work[col].dtype, pd.CategoricalDtype):
                    X_va_work[col] = pd.Categorical.from_codes(
                        X_va_work[col].cat.codes.values[idx_perm],
                        categories=X_va_work[col].cat.categories,
                    )
                else:
                    X_va_work[col] = orig_col[idx_perm]
                p_shuf = bst.predict(X_va_work, num_iteration=bst.best_iteration)
                drops.append(base_auc_k - roc_auc_score(y[va_i], p_shuf))
            # Geri koy
            if isinstance(fd["X_va"][col].dtype, pd.CategoricalDtype):
                X_va_work[col] = fd["X_va"][col]
            else:
                X_va_work[col] = orig_col
            perm_drop[ci] += np.mean(drops) / 5.0

    m_base = eval_binary(y, oof_base)
    print(f"Baz 51 özellik doğrulama: OOF AUC={m_base['auc']:.6f} | AP={m_base['ap']:.6f}")

    imp_df = pd.DataFrame({
        "feature": all_cols,
        "gain": gain_imp,
        "perm_auc_drop": perm_drop,
    }).sort_values("perm_auc_drop", ascending=False).reset_index(drop=True)

    print("\nEn Güçlü 15 Özellik (Permütasyon AUC Düşüşü):")
    print(imp_df.head(15).to_string(index=False))
    print("\nEn Zayıf 18 Özellik (Budama Adayları):")
    print(imp_df.tail(18).to_string(index=False))

    # =========================================================================
    # BÖLÜM B: BİLİMSEL BUDAMA TESTLERİ (CV İLE DOĞRULAMA)
    # =========================================================================
    print("\n=== BÖLÜM B: BUDAMA TESTLERİ ===")
    neg_cols = imp_df.loc[imp_df["perm_auc_drop"] <= 0.0, "feature"].tolist()
    bot5_cols = imp_df.tail(5)["feature"].tolist()
    bot10_cols = imp_df.tail(10)["feature"].tolist()
    bot15_cols = imp_df.tail(15)["feature"].tolist()
    print(f"perm <= 0 olanlar ({len(neg_cols)}): {neg_cols}")

    best_auc = m_base["auc"]
    if neg_cols:
        m, _, _ = run_cv_lgb(folds_data, y, drop_cols=neg_cols, name="lgb_s6_prune_perm_le0", save=True)
    run_cv_lgb(folds_data, y, drop_cols=bot5_cols, name="lgb_s6_prune_bot5", save=True)
    run_cv_lgb(folds_data, y, drop_cols=bot10_cols, name="lgb_s6_prune_bot10", save=False)
    run_cv_lgb(folds_data, y, drop_cols=bot15_cols, name="lgb_s6_prune_bot15", save=False)

    # =========================================================================
    # BÖLÜM C: SON YÜKSEK KALDIRAÇLI FE TESTLERİ [D3][D3.2]
    # =========================================================================
    print("\n=== BÖLÜM C: SON FE KONTROLLERİ (TEK DEĞİŞİKLİKLE) ===")

    # FE-6A: İnce kesir / yuvarlama / card_age token parçaları (round1 + frac_d1/d2 + card_age)
    def build_extra_tokens(df):
        out = pd.DataFrame(index=df.index)
        out["card_age_months"] = df["card_age_months"].astype(str)
        out["div10_customer_age"] = (df["customer_age"] // 10).astype(str)
        for c in ("merchant_risk_score", "velocity_score", "hours_since_last_txn", "distance_from_home_km", "amount_usd"):
            out[f"r1_{c}"] = np.round(df[c].values, 1).astype(str)
            frac = df[c].astype(str).str.split(".", n=1, expand=True)[1].fillna("0")
            out[f"fd1_{c}"] = frac.str[0]
            out[f"fd2_{c}"] = frac.str[1:2].replace("", "0")
        return out

    ek_tr = build_extra_tokens(train)
    ek_te = build_extra_tokens(test)
    extra_te_a = []
    for k in range(5):
        fd = folds_data[k]
        extra_te_a.append(compute_fold_nested_te(ek_tr, ek_te, y, fd["tr_i"], fd["va_i"], smooth=20.0, seed=142 + k))
    m_a, _, _ = run_cv_lgb(folds_data, y, extra_folds_te=extra_te_a, name="lgb_s6_fe_extra_token_parts", save=True)

    # FE-6B: Çok ölçekli kantil binning (qcut 30 & 150) -> Nested TE [playbook Adım 5]
    q_cols = ["merchant_risk_score", "velocity_score", "amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"]
    extra_te_b = []
    for k in range(5):
        fd = folds_data[k]
        tr_i, va_i = fd["tr_i"], fd["va_i"]
        qtr, qte = pd.DataFrame(index=train.index), pd.DataFrame(index=test.index)
        for c in q_cols:
            for nb in (30, 150):
                edges = np.unique(np.quantile(train[c].values[tr_i], np.linspace(0, 1, nb + 1)))
                qtr[f"q{nb}_{c}"] = np.digitize(train[c].values, edges[1:-1]).astype(str)
                qte[f"q{nb}_{c}"] = np.digitize(test[c].values, edges[1:-1]).astype(str)
        extra_te_b.append(compute_fold_nested_te(qtr, qte, y, tr_i, va_i, smooth=20.0, seed=242 + k))
    m_b, _, _ = run_cv_lgb(folds_data, y, extra_folds_te=extra_te_b, name="lgb_s6_fe_multiscale_qbins", save=True)

    # FE-6C: Cerrahi 6 yüksek-gain ikili etkileşim (smooth=30)
    def build_top_pairs(df):
        out = pd.DataFrame(index=df.index)
        imr = df["merchant_risk_score"].astype(str).str.split(".", n=1, expand=True)[0]
        ivel = df["velocity_score"].astype(str).str.split(".", n=1, expand=True)[0]
        age = df["customer_age"].astype(str)
        cvv = df["cvv_retry_count"].astype(str)
        auth = df["auth_method"].astype(str)
        mcat = df["merchant_category"].astype(str)
        out["p_imr_ivel"] = imr + "_" + ivel
        out["p_imr_auth"] = imr + "_" + auth
        out["p_imr_cvv"] = imr + "_" + cvv
        out["p_ivel_cvv"] = ivel + "_" + cvv
        out["p_age_mcat"] = age + "_" + mcat
        out["p_imr_mcat"] = imr + "_" + mcat
        return out

    pk_tr = build_top_pairs(train)
    pk_te = build_top_pairs(test)
    extra_te_c = []
    for k in range(5):
        fd = folds_data[k]
        extra_te_c.append(compute_fold_nested_te(pk_tr, pk_te, y, fd["tr_i"], fd["va_i"], smooth=30.0, seed=342 + k))
    m_c, _, _ = run_cv_lgb(folds_data, y, extra_folds_te=extra_te_c, name="lgb_s6_fe_top6_pairs", save=True)


if __name__ == "__main__":
    main()
