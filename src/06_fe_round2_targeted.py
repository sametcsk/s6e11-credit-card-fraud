"""Adım 5 — FE Tur 2: Cerrahi, Tek Değişkenli Hipotez Testleri (baz: lgb_shallow_v1, CV=0.947768)."""
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from utils import (
    DATA_DIR, FOLDS_DIR, seed_everything, eval_binary, save_oof_and_preds
)

BASE_CV = 0.947768
BASE_AP = 0.516188


def eval_lgb(X: pd.DataFrame, y: np.ndarray, X_test: pd.DataFrame, folds: np.ndarray,
             cat_cols: list[str], extra_params: dict | None = None,
             orig_X: pd.DataFrame | None = None, orig_y: np.ndarray | None = None,
             orig_weight: float = 1.0, seed: int = 42):
    X_tr = X.copy()
    X_te = X_test.copy()
    X_or = orig_X.copy() if orig_X is not None else None
    for c in cat_cols:
        if c in X_tr.columns:
            X_tr[c] = X_tr[c].astype("category")
            X_te[c] = pd.Categorical(X_te[c], categories=X_tr[c].cat.categories)
            if X_or is not None and c in X_or.columns:
                X_or[c] = pd.Categorical(X_or[c], categories=X_tr[c].cat.categories)

    params = dict(
        objective="binary",
        metric="auc",
        n_estimators=5000,
        learning_rate=0.05,
        max_depth=2,
        num_leaves=4,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=seed,
        verbose=-1,
    )
    if extra_params:
        params.update(extra_params)

    oof = np.zeros(len(X_tr), dtype=np.float64)
    preds = np.zeros(len(X_te), dtype=np.float64)
    for k in range(5):
        tr_i = folds != k
        va_i = folds == k
        if X_or is not None:
            X_fit = pd.concat([X_tr.iloc[tr_i], X_or], ignore_index=True)
            y_fit = np.concatenate([y[tr_i], orig_y])
            sw = np.concatenate([np.ones(tr_i.sum(), dtype=np.float32),
                                 np.full(len(orig_y), orig_weight, dtype=np.float32)])
        else:
            X_fit = X_tr.iloc[tr_i]
            y_fit = y[tr_i]
            sw = None

        m = lgb.LGBMClassifier(**params)
        m.fit(
            X_fit, y_fit,
            sample_weight=sw,
            eval_set=[(X_tr.iloc[va_i], y[va_i])],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        oof[va_i] = m.predict_proba(X_tr.iloc[va_i])[:, 1]
        preds += m.predict_proba(X_te)[:, 1] / 5.0

    return oof, preds, eval_binary(y, oof)


def eval_lgb_with_nested_te(train: pd.DataFrame, y: np.ndarray, test: pd.DataFrame,
                            folds: np.ndarray, base_features: list[str], cat_cols: list[str],
                            te_cols_fn, smooth: float = 20.0, seed: int = 42):
    """Tamamen SIZINTISIZ Nested 5-Kat Target Encoding + Sığ LGBM [D3][FE Ek B.1].
    Her dış kat k için:
      - Dış eğitim seti (tr_i) içinde 5-kat inner CV ile TE hesaplanır.
      - Dış doğrulama (va_i) ve test seti yalnızca dış eğitim setinden (tr_i) map edilir.
    """
    tr_keys = te_cols_fn(train)
    te_keys = te_cols_fn(test)
    te_names = list(tr_keys.columns)

    X_base = train[base_features].copy()
    Xt_base = test[base_features].copy()
    for c in cat_cols:
        X_base[c] = X_base[c].astype("category")
        Xt_base[c] = pd.Categorical(Xt_base[c], categories=X_base[c].cat.categories)

    params = dict(
        objective="binary", metric="auc", n_estimators=5000, learning_rate=0.05,
        max_depth=2, num_leaves=4, min_child_samples=50,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        n_jobs=-1, random_state=seed, verbose=-1,
    )
    oof = np.zeros(len(train), dtype=np.float64)
    preds = np.zeros(len(test), dtype=np.float64)

    for k in range(5):
        tr_i = np.where(folds != k)[0]
        va_i = np.where(folds == k)[0]
        y_tr = y[tr_i]
        prior = float(y_tr.mean())

        tr_te_df = pd.DataFrame(index=tr_i, columns=te_names, dtype=np.float32)
        va_te_df = pd.DataFrame(index=va_i, columns=te_names, dtype=np.float32)
        test_te_df = pd.DataFrame(index=test.index, columns=te_names, dtype=np.float32)

        inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + k)
        inner_splits = list(inner_skf.split(tr_i, y_tr))

        for col in te_names:
            s_tr = tr_keys[col].iloc[tr_i].values
            s_va = tr_keys[col].iloc[va_i].values
            s_te = te_keys[col].values

            # İç katlar (tr_i kendi hedefini ASLA görmez!)
            oof_col = np.empty(len(tr_i), dtype=np.float32)
            for itr, iva in inner_splits:
                df_tmp = pd.DataFrame({"k": s_tr[itr], "y": y_tr[itr]})
                st = df_tmp.groupby("k")["y"].agg(["count", "mean"])
                mp = (st["count"] * st["mean"] + smooth * prior) / (st["count"] + smooth)
                oof_col[iva] = pd.Series(s_tr[iva]).map(mp).fillna(prior).values
            tr_te_df[col] = oof_col

            # Dış doğrulama ve test: tüm tr_i'den öğrenilen harita
            df_full = pd.DataFrame({"k": s_tr, "y": y_tr})
            st_full = df_full.groupby("k")["y"].agg(["count", "mean"])
            mp_full = (st_full["count"] * st_full["mean"] + smooth * prior) / (st_full["count"] + smooth)
            va_te_df[col] = pd.Series(s_va).map(mp_full).fillna(prior).values
            test_te_df[col] = pd.Series(s_te).map(mp_full).fillna(prior).values

        X_fit = pd.concat([X_base.iloc[tr_i].reset_index(drop=True), tr_te_df.reset_index(drop=True)], axis=1)
        X_val = pd.concat([X_base.iloc[va_i].reset_index(drop=True), va_te_df.reset_index(drop=True)], axis=1)
        X_tst = pd.concat([Xt_base.reset_index(drop=True), test_te_df.reset_index(drop=True)], axis=1)

        m = lgb.LGBMClassifier(**params)
        m.fit(
            X_fit, y_tr,
            eval_set=[(X_val, y[va_i])],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        oof[va_i] = m.predict_proba(X_val)[:, 1]
        preds += m.predict_proba(X_tst)[:, 1] / 5.0

    return oof, preds, eval_binary(y, oof)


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

    orig_X = orig[features].copy()
    for c in bool_cols:
        orig_X[c] = orig_X[c].astype(bool)
    orig_y = orig["is_fraud"].astype(int).values

    print(f"REFERANS BAZ (lgb_shallow_v1, seed=42): OOF AUC = {BASE_CV:.6f} | AP = {BASE_AP:.6f}\n")

    def report(name, oof, pred, m, dt):
        d = m["auc"] - BASE_CV
        da = m["ap"] - BASE_AP
        tag = "KAZANÇ!!" if d > 0.00010 else ("HAFİF +" if d > 0 else "DÜŞTÜ")
        print(f"[{name:28s}] AUC = {m['auc']:.6f} ({d:+.6f}) | AP = {m['ap']:.6f} ({da:+.6f}) | {dt:5.1f}s | {tag}")
        save_oof_and_preds(f"lgb_r2_{name}", oof, pred)

    # 2A: İnce bölme (max_bin=1023 ve max_bin=4095) [D3]
    for mb in (1023, 4095):
        t0 = time.time()
        o, p, m = eval_lgb(train[features], y, test[features], folds, cat_cols,
                           extra_params=dict(max_bin=mb))
        report(f"max_bin_{mb}", o, p, m, time.time() - t0)

    # 2B: Orijinal 20k satırı eğitim katlarına eklemek (ağırlık 1.0 ve 0.3) [D3]
    for w in (1.0, 0.3):
        t0 = time.time()
        o, p, m = eval_lgb(train[features], y, test[features], folds, cat_cols,
                           orig_X=orig_X, orig_y=orig_y, orig_weight=w)
        report(f"add_orig_w{str(w).replace('.','')}", o, p, m, time.time() - t0)

    # 2C: Zayıf 5 sütunu budama (device_type, channel, time_of_day_hour, card_type, day_of_week)
    weak5 = ["device_type", "channel", "time_of_day_hour", "card_type", "day_of_week"]
    keep_feats = [c for c in features if c not in weak5]
    keep_cats = [c for c in cat_cols if c not in weak5]
    t0 = time.time()
    o, p, m = eval_lgb(train[keep_feats], y, test[keep_feats], folds, keep_cats)
    report("drop_weak5", o, p, m, time.time() - t0)

    # 2D: Yalnızca risk_sum (tek sütun!)
    t0 = time.time()
    X_rs = train[features].copy(); Xt_rs = test[features].copy()
    X_rs["risk_sum"] = train[bool_cols].sum(axis=1).astype(np.int8)
    Xt_rs["risk_sum"] = test[bool_cols].sum(axis=1).astype(np.int8)
    o, p, m = eval_lgb(X_rs, y, Xt_rs, folds, cat_cols)
    report("only_risk_sum", o, p, m, time.time() - t0)

    # 2E: Nested 5-Kat TE — Exact Value TE (sayısal değerler string gibi) [D3]
    def exact_num_keys(df):
        cols = ["merchant_risk_score", "velocity_score", "customer_age",
                "amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"]
        return pd.DataFrame({f"te_exact_{c}": df[c].astype(str) for c in cols}, index=df.index)

    t0 = time.time()
    o, p, m = eval_lgb_with_nested_te(train, y, test, folds, features, cat_cols, exact_num_keys, smooth=20.0)
    report("nested_te_exact_nums", o, p, m, time.time() - t0)

    # 2F: Nested 5-Kat TE — En güçlü özelliklerin ikili kombinasyonları (bigrams) [D3]
    pairs = [
        ("cvv_retry_count", "auth_method"),
        ("cvv_retry_count", "merchant_category"),
        ("cvv_retry_count", "is_new_merchant"),
        ("cvv_retry_count", "ip_country_mismatch"),
        ("auth_method", "merchant_category"),
        ("auth_method", "is_new_merchant"),
        ("auth_method", "ip_country_mismatch"),
        ("auth_method", "used_vpn"),
        ("merchant_category", "is_new_merchant"),
        ("merchant_category", "is_foreign_transaction"),
        ("ip_country_mismatch", "is_foreign_transaction"),
        ("ip_country_mismatch", "used_vpn"),
        ("billing_shipping_mismatch", "is_foreign_transaction"),
        ("is_new_merchant", "used_vpn"),
        ("customer_age", "auth_method"),
        ("txn_count_last_24h", "cvv_retry_count"),
    ]
    def bigram_keys(df):
        return pd.DataFrame(
            {f"te_{a}_x_{b}": df[a].astype(str) + "_" + df[b].astype(str) for a, b in pairs},
            index=df.index
        )

    t0 = time.time()
    o, p, m = eval_lgb_with_nested_te(train, y, test, folds, features, cat_cols, bigram_keys, smooth=20.0)
    report("nested_te_bigrams", o, p, m, time.time() - t0)

    # 2G: Daha düşük learning_rate + güçlü düzenlileştirme + colsample_bytree=0.5 (sığ ağaçlarda altın ayar!)
    t0 = time.time()
    o, p, m = eval_lgb(
        train[features], y, test[features], folds, cat_cols,
        extra_params=dict(
            n_estimators=10000, learning_rate=0.02,
            max_depth=2, num_leaves=4,
            colsample_bytree=0.5, subsample=0.8,
            reg_alpha=1.0, reg_lambda=10.0, min_child_samples=100
        )
    )
    report("lgb_d2_reg_lr002", o, p, m, time.time() - t0)


if __name__ == "__main__":
    main()
