"""Yerel CPU Paralel Çalışma (Colab GPT-2 koşarken):
Aynı 10-Kat full51 bölmesi (StratifiedKFold(10, shuffle=True, random_state=42)) üzerinde:
  1) 10-Fold full51 Zengin Etkileşimli GLM (12-knot B-Spline + Logit(27 Token TE) + 2-Yönlü Risk/Kategori Etkileşimleri)
  2) 10-Fold full51 %100 Sızdırmasız 10x5 Nested Base Margin (Rich-GLM init_score -> Sığ LGBM depth=2)
  3) Mevcut 0.95166 lideriyle (10f_lgb_pl_v3 + 10f_xgb_pl_v3 + 10f_cat_pl_v3 + zones) anında 10-Fold füzyon testi!
"""
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import SplineTransformer, StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from utils import (
    DATA_DIR, FOLDS_DIR, OOF_DIR, PREDS_DIR,
    seed_everything, eval_binary, save_oof_and_preds, save_submission
)
from features_token27 import build_token27_keys, compute_fold_nested_te, safe_logit


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def build_rich_interactions(df: pd.DataFrame) -> np.ndarray:
    """Ekonometrik/GLM için yüksek sinyalli 2-yönlü etkileşimler (bool x bool, risk x velocity, risk_sum)."""
    flags = [
        "is_new_merchant", "is_foreign_transaction", "used_vpn",
        "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"
    ]
    F = df[flags].astype(np.float32).values
    feats = [F]
    # Risk bayrağı toplamı + karesi (monoton doğrusal-olmayan etki)
    rsum = F.sum(axis=1, keepdims=True)
    feats.append(rsum)
    feats.append(rsum ** 2)
    # Tüm 15 bool çifti çarpımı (6 choose 2 = 15)
    pairs = []
    for i in range(F.shape[1]):
        for j in range(i + 1, F.shape[1]):
            pairs.append((F[:, i] * F[:, j])[:, None])
    feats.extend(pairs)
    # Ana sürekli x ana sürekli/kesikli etkileşimler (ölçeklenmeden önce)
    mr = df["merchant_risk_score"].astype(np.float32).values[:, None]
    vel = df["velocity_score"].astype(np.float32).values[:, None]
    cvv = df["cvv_retry_count"].astype(np.float32).values[:, None]
    t24 = df["txn_count_last_24h"].astype(np.float32).values[:, None]
    age = df["customer_age"].astype(np.float32).values[:, None]
    no_auth = (df["auth_method"].values == "No Authentication").astype(np.float32)[:, None]
    bio_auth = (df["auth_method"].values == "Biometric").astype(np.float32)[:, None]

    feats.extend([
        mr * vel, mr * cvv, vel * cvv, mr * rsum, vel * rsum,
        cvv * rsum, mr * no_auth, mr * bio_auth, cvv * no_auth,
        mr * t24, vel * t24, mr * age,
    ])
    return np.hstack(feats).astype(np.float32)


def build_zero_zones(df: pd.DataFrame) -> np.ndarray:
    flags = [
        "is_new_merchant", "is_foreign_transaction", "used_vpn",
        "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"
    ]
    cl = df.cvv_retry_count.eq(0) & df.prior_disputes.eq(0) & ~df[flags].astype(bool).any(axis=1)
    r, v = df.merchant_risk_score, df.velocity_score
    return ((r < 13.1) | ((v <= 4.1) & (r <= 20)) | (cl & (((v <= 4.1) & (r <= 33.8)) | ((v <= 6) & (r <= 25))))).to_numpy()


def fit_predict_rich_glm(Xn_tr, Xi_tr, Xc_tr, te_tr, y_tr, Xn_ev, Xi_ev, Xc_ev, te_ev):
    sp = SplineTransformer(n_knots=10, degree=3, include_bias=False).fit(Xn_tr)
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(Xc_tr)
    M_tr = np.hstack([sp.transform(Xn_tr), safe_logit(te_tr), Xi_tr, ohe.transform(Xc_tr)])
    M_ev = np.hstack([sp.transform(Xn_ev), safe_logit(te_ev), Xi_ev, ohe.transform(Xc_ev)])
    sc = StandardScaler().fit(M_tr)
    clf = LogisticRegression(C=0.35, max_iter=500, solver="lbfgs").fit(sc.transform(M_tr), y_tr)
    return safe_logit(clf.predict_proba(sc.transform(M_ev))[:, 1]), (sp, ohe, sc, clf)


def main():
    seed_everything(42)
    t_start = time.time()
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    orig = pd.read_csv(DATA_DIR / "credit_card_fraud_2026.csv")
    y = train["is_fraud"].astype(int).values
    test_ids = test["id"]

    # Colab 3A/3B ile %100 birebir aynı 10-Kat bölme!
    N_FOLDS = 10
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    folds10 = np.zeros(len(train), dtype=np.int32)
    for k, (_, va_i) in enumerate(skf.split(train, y)):
        folds10[va_i] = k
    np.save(FOLDS_DIR / "folds_10.npy", folds10)

    features = [c for c in train.columns if c not in ("id", "is_fraud")]
    cat_cols = [c for c in features if train[c].dtype == "object"]
    bool_cols = [c for c in features if train[c].dtype == "bool"]
    num_cols = [c for c in features if c not in cat_cols and c not in bool_cols]

    X_gb = train[features].copy()
    Xt_gb = test[features].copy()
    for c in cat_cols:
        X_gb[c] = X_gb[c].astype("category")
        Xt_gb[c] = pd.Categorical(Xt_gb[c], categories=X_gb[c].cat.categories)

    skew_cols = ["amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km", "cvv_retry_count", "prior_disputes"]
    Xn_tr_df = train[num_cols].astype(np.float32).copy()
    Xn_te_df = test[num_cols].astype(np.float32).copy()
    for c in skew_cols:
        Xn_tr_df[c] = np.log1p(np.maximum(Xn_tr_df[c].values, 0.0))
        Xn_te_df[c] = np.log1p(np.maximum(Xn_te_df[c].values, 0.0))
    Xn_all = Xn_tr_df.values
    Xnt_all = Xn_te_df.values

    Xi_all = build_rich_interactions(train)
    Xit_all = build_rich_interactions(test)

    print("1) full51 27 Token anahtarları hazırlanıyor...", flush=True)
    k_tr = build_token27_keys(train, orig)
    k_te = build_token27_keys(test, orig)

    oof_glm = np.zeros(len(y), dtype=np.float64)
    pred_glm = np.zeros(len(test), dtype=np.float64)
    oof_nbm = np.zeros(len(y), dtype=np.float64)
    pred_nbm = np.zeros(len(test), dtype=np.float64)

    print("\n=== 10-FOLD full51 RICH-GLM + %100 SIZINTISIZ 10x5 NESTED BASE-MARGIN LGBM ===", flush=True)
    for k in range(N_FOLDS):
        tk = time.time()
        tr_i = np.where(folds10 != k)[0]
        va_i = np.where(folds10 == k)[0]

        tr_te, va_te, te_te = compute_fold_nested_te(k_tr, k_te, y, tr_i, va_i, smooth=20.0, seed=42 + k)
        tr_te_v, va_te_v, te_te_v = tr_te.values, va_te.values, te_te.values

        # 1) Dış kat Rich-GLM (tam tr_i ile fit -> va_i ve test)
        va_margin, (sp, ohe, sc, clf) = fit_predict_rich_glm(
            Xn_all[tr_i], Xi_all[tr_i], train[cat_cols].iloc[tr_i], tr_te_v, y[tr_i],
            Xn_all[va_i], Xi_all[va_i], train[cat_cols].iloc[va_i], va_te_v,
        )
        M_te = np.hstack([sp.transform(Xnt_all), safe_logit(te_te_v), Xit_all, ohe.transform(test[cat_cols])])
        te_margin = safe_logit(clf.predict_proba(sc.transform(M_te))[:, 1])

        oof_glm[va_i] = sig(va_margin)
        pred_glm += sig(te_margin) / N_FOLDS

        # 2) İç 5-kat Rich-GLM margin -> %100 sızıntısız Nested Base Margin LGBM!
        inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=242 + k)
        tr_margin = np.zeros(len(tr_i), dtype=np.float64)
        for itr, iva in inner_skf.split(tr_i, y[tr_i]):
            g_itr, g_iva = tr_i[itr], tr_i[iva]
            tr_margin[iva], _ = fit_predict_rich_glm(
                Xn_all[g_itr], Xi_all[g_itr], train[cat_cols].iloc[g_itr], tr_te_v[itr], y[g_itr],
                Xn_all[g_iva], Xi_all[g_iva], train[cat_cols].iloc[g_iva], tr_te_v[iva],
            )

        X_tr_f = pd.concat([X_gb.iloc[tr_i].reset_index(drop=True), tr_te], axis=1)
        X_va_f = pd.concat([X_gb.iloc[va_i].reset_index(drop=True), va_te], axis=1)
        X_te_f = pd.concat([Xt_gb.reset_index(drop=True), te_te], axis=1)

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
        oof_nbm[va_i] = sig(va_z)
        pred_nbm += sig(te_z) / N_FOLDS

        print(
            f"  Kat {k:02d}/10 | Rich-GLM={roc_auc_score(y[va_i], oof_glm[va_i]):.6f} | "
            f"Nested-BM={roc_auc_score(y[va_i], oof_nbm[va_i]):.6f} (iter={bst.best_iteration}) | {time.time()-tk:.1f}s",
            flush=True,
        )

    mg = eval_binary(y, oof_glm)
    mb = eval_binary(y, oof_nbm)
    print(f"\n--> [10f_rich_glm_full51]      OOF AUC={mg['auc']:.6f} | AP={mg['ap']:.6f}", flush=True)
    print(f"--> [10f_nested_bm_lgb_full51] OOF AUC={mb['auc']:.6f} | AP={mb['ap']:.6f} | toplam {(time.time()-t_start)/60:.1f} dk", flush=True)
    save_oof_and_preds("10f_rich_glm_full51", oof_glm, pred_glm)
    save_oof_and_preds("10f_nested_bm_lgb_full51", oof_nbm, pred_nbm)

    # Mevcut 0.95166 lideriyle (10-Fold full51 55/35/10 + zones) aynı 10-kat üzerinde füzyon kontrolü!
    zl, pl = safe_logit(np.load(OOF_DIR / "train_oof_10f_lgb_pl_v3.npy")), safe_logit(np.load(PREDS_DIR / "test_preds_10f_lgb_pl_v3.npy"))
    zx, px = safe_logit(np.load(OOF_DIR / "train_oof_10f_xgb_pl_v3.npy")), safe_logit(np.load(PREDS_DIR / "test_preds_10f_xgb_pl_v3.npy"))
    zc, pc = safe_logit(np.load(OOF_DIR / "train_oof_10f_cat_pl_v3.npy")), safe_logit(np.load(PREDS_DIR / "test_preds_10f_cat_pl_v3.npy"))
    z_base_o = 0.55 * zl + 0.35 * zx + 0.10 * zc
    z_base_t = 0.55 * pl + 0.35 * px + 0.10 * pc

    zg_o, zg_t = safe_logit(oof_glm), safe_logit(pred_glm)
    zb_o, zb_t = safe_logit(oof_nbm), safe_logit(pred_nbm)
    zt_tr, zt_te = build_zero_zones(train), build_zero_zones(test)

    print(f"\nKorelasyonlar -> vs 0.95166: Rich-GLM={np.corrcoef(z_base_o, zg_o)[0,1]:.5f} | Nested-BM={np.corrcoef(z_base_o, zb_o)[0,1]:.5f}", flush=True)
    for label, zo, zt in [
        ("Baz 0.95166 (+zones)", z_base_o, z_base_t),
        ("85% 0.95166 + 15% 10f-Nested-BM (+zones)", 0.85 * z_base_o + 0.15 * zb_o, 0.85 * z_base_t + 0.15 * zb_t),
        ("80% 0.95166 + 10% 10f-Nested-BM + 10% 10f-Rich-GLM (+zones)", 0.80 * z_base_o + 0.10 * zb_o + 0.10 * zg_o, 0.80 * z_base_t + 0.10 * zb_t + 0.10 * zg_t),
        ("90% 0.95166 + 10% 10f-Rich-GLM (+zones)", 0.90 * z_base_o + 0.10 * zg_o, 0.90 * z_base_t + 0.10 * zg_t),
    ]:
        zo_pp = zo.copy(); zo_pp[zt_tr] -= 50.0
        m = eval_binary(y, sig(zo_pp))
        print(f"  {label:60s} | AUC={m['auc']:.6f} | AP={m['ap']:.6f}", flush=True)

    # En güçlü yeni 10-Fold full51 füzyonu kaydet
    best_t = 0.80 * z_base_t + 0.10 * zb_t + 0.10 * zg_t
    best_t[zt_te] -= 50.0
    save_submission("10f_full51_distill3_plus_richglm_nestedbm_zones", test_ids, sig(best_t))


if __name__ == "__main__":
    main()
