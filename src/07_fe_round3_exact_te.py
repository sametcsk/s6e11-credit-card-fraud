"""Adım 5 — FE Tur 3: Exact-Value Nested TE Altın Madenini Derinleştirme (Yeni Baz: CV=0.948856, LB=0.94955)."""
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

NEW_BASE_CV = 0.948856
NEW_BASE_AP = 0.521668

EXACT7 = [
    "merchant_risk_score", "velocity_score", "customer_age",
    "amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"
]


def snap_to_orig(vals: np.ndarray, orig_sorted: np.ndarray) -> np.ndarray:
    """Her değeri sıralı orijinal değer kümesindeki en yakın orijinal değere eşler [D3]."""
    idx = np.searchsorted(orig_sorted, vals)
    idx_r = np.clip(idx, 0, len(orig_sorted) - 1)
    idx_l = np.clip(idx - 1, 0, len(orig_sorted) - 1)
    choose_l = np.abs(vals - orig_sorted[idx_l]) <= np.abs(vals - orig_sorted[idx_r])
    return np.where(choose_l, orig_sorted[idx_l], orig_sorted[idx_r])


def run_cv_with_te(
    train: pd.DataFrame, y: np.ndarray, test: pd.DataFrame, folds: np.ndarray,
    base_features: list[str], cat_cols: list[str],
    te_keys_tr: pd.DataFrame, te_keys_te: pd.DataFrame,
    smooths: list[float],
    extra_tr: pd.DataFrame | None = None,
    extra_te: pd.DataFrame | None = None,
    orig_prior_maps: dict[str, pd.Series] | None = None,
    add_count: bool = False,
    lgb_overrides: dict | None = None,
    seed: int = 42,
    print_imp: bool = False,
):
    """Tamamen sızıntısız Nested 5-Kat TE + opsiyonel Bayesyen orijinal öncül + opsiyonel ek sütunlar."""
    X_base = train[base_features].copy()
    Xt_base = test[base_features].copy()
    for c in cat_cols:
        X_base[c] = X_base[c].astype("category")
        Xt_base[c] = pd.Categorical(Xt_base[c], categories=X_base[c].cat.categories)

    if extra_tr is not None:
        X_base = pd.concat([X_base, extra_tr], axis=1)
        Xt_base = pd.concat([Xt_base, extra_te], axis=1)

    params = dict(
        objective="binary", metric="auc", n_estimators=5000, learning_rate=0.05,
        max_depth=2, num_leaves=4, min_child_samples=50,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        n_jobs=-1, random_state=seed, verbose=-1,
    )
    if lgb_overrides:
        params.update(lgb_overrides)

    key_names = list(te_keys_tr.columns)
    oof = np.zeros(len(train), dtype=np.float64)
    preds = np.zeros(len(test), dtype=np.float64)
    imp_acc = None
    col_names_final = None

    for k in range(5):
        tr_i = np.where(folds != k)[0]
        va_i = np.where(folds == k)[0]
        y_tr = y[tr_i]
        global_prior = float(y_tr.mean())

        inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + k)
        inner_splits = list(inner_skf.split(tr_i, y_tr))

        tr_feats = {}
        va_feats = {}
        te_feats = {}

        for col in key_names:
            s_tr = te_keys_tr[col].iloc[tr_i].values
            s_va = te_keys_tr[col].iloc[va_i].values
            s_te = te_keys_te[col].values

            # Öncül (sabit global_prior veya orijinal veriden gelen yerel prior!)
            if orig_prior_maps is not None and col in orig_prior_maps:
                p_map = orig_prior_maps[col]
                pr_tr = pd.Series(s_tr).map(p_map).fillna(global_prior).values
                pr_va = pd.Series(s_va).map(p_map).fillna(global_prior).values
                pr_te = pd.Series(s_te).map(p_map).fillna(global_prior).values
            else:
                pr_tr = np.full(len(tr_i), global_prior, dtype=np.float64)
                pr_va = np.full(len(va_i), global_prior, dtype=np.float64)
                pr_te = np.full(len(test), global_prior, dtype=np.float64)

            # İç 5-kat sayım ve pozitif toplamı (bir kez hesapla, tüm smooth değerleri için kullan!)
            oof_cnt = np.zeros(len(tr_i), dtype=np.float64)
            oof_sum = np.zeros(len(tr_i), dtype=np.float64)
            for itr, iva in inner_splits:
                df_tmp = pd.DataFrame({"k": s_tr[itr], "y": y_tr[itr]})
                st = df_tmp.groupby("k")["y"].agg(["count", "sum"])
                oof_cnt[iva] = pd.Series(s_tr[iva]).map(st["count"]).fillna(0.0).values
                oof_sum[iva] = pd.Series(s_tr[iva]).map(st["sum"]).fillna(0.0).values

            # Dış doğrulama ve test için tüm tr_i istatistiği
            df_full = pd.DataFrame({"k": s_tr, "y": y_tr})
            st_full = df_full.groupby("k")["y"].agg(["count", "sum"])
            va_cnt = pd.Series(s_va).map(st_full["count"]).fillna(0.0).values
            va_sum = pd.Series(s_va).map(st_full["sum"]).fillna(0.0).values
            te_cnt = pd.Series(s_te).map(st_full["count"]).fillna(0.0).values
            te_sum = pd.Series(s_te).map(st_full["sum"]).fillna(0.0).values

            for sm in smooths:
                cname = f"te_{col}_m{int(sm)}"
                tr_feats[cname] = ((oof_sum + sm * pr_tr) / (oof_cnt + sm)).astype(np.float32)
                va_feats[cname] = ((va_sum + sm * pr_va) / (va_cnt + sm)).astype(np.float32)
                te_feats[cname] = ((te_sum + sm * pr_te) / (te_cnt + sm)).astype(np.float32)

            if add_count:
                tr_feats[f"cnt_{col}"] = np.log1p(oof_cnt).astype(np.float32)
                va_feats[f"cnt_{col}"] = np.log1p(va_cnt * 0.8).astype(np.float32)
                te_feats[f"cnt_{col}"] = np.log1p(te_cnt * 0.8).astype(np.float32)

        X_fit = pd.concat([X_base.iloc[tr_i].reset_index(drop=True), pd.DataFrame(tr_feats)], axis=1)
        X_val = pd.concat([X_base.iloc[va_i].reset_index(drop=True), pd.DataFrame(va_feats)], axis=1)
        X_tst = pd.concat([Xt_base.reset_index(drop=True), pd.DataFrame(te_feats)], axis=1)

        m = lgb.LGBMClassifier(**params)
        m.fit(
            X_fit, y_tr,
            eval_set=[(X_val, y[va_i])],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        oof[va_i] = m.predict_proba(X_val)[:, 1]
        preds += m.predict_proba(X_tst)[:, 1] / 5.0

        gain = m.booster_.feature_importance(importance_type="gain")
        if imp_acc is None:
            imp_acc = gain / 5.0
            col_names_final = list(X_fit.columns)
        else:
            imp_acc += gain / 5.0

    overall = eval_binary(y, oof)
    if print_imp:
        imp_s = pd.Series(imp_acc, index=col_names_final).sort_values(ascending=False)
        te_imp = imp_s[[c for c in imp_s.index if c.startswith("te_") or c.startswith("orig_") or c.startswith("cnt_")]]
        print("  -> En önemli yeni özellikler (gain):", te_imp.head(12).round(1).to_dict())
    return oof, preds, overall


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
    all_num_cols = [c for c in features if c not in cat_cols and c not in bool_cols]

    print(f"YENİ REFERANS BAZ (lgb_r2_nested_te_exact_nums): CV = {NEW_BASE_CV:.6f} | AP = {NEW_BASE_AP:.6f} | LB = 0.94955\n")

    def report(name, oof, pred, m, dt):
        d = m["auc"] - NEW_BASE_CV
        da = m["ap"] - NEW_BASE_AP
        tag = "YENI REKOR!!" if d > 0.00010 else ("HAFİF +" if d > 0 else "DÜŞTÜ")
        print(f"[{name:30s}] AUC = {m['auc']:.6f} ({d:+.6f}) | AP = {m['ap']:.6f} ({da:+.6f}) | {dt:5.1f}s | {tag}")
        save_oof_and_preds(f"lgb_r3_{name}", oof, pred)

    # Exact7 string anahtarları
    k7_tr = pd.DataFrame({c: train[c].astype(str) for c in EXACT7}, index=train.index)
    k7_te = pd.DataFrame({c: test[c].astype(str) for c in EXACT7}, index=test.index)

    # 3A: Exact7 TE + max_bin=4095 (iki kazananın birleşimi + hangi 7 TE sütunu taşıyor?)
    t0 = time.time()
    o, p, m = run_cv_with_te(train, y, test, folds, features, cat_cols, k7_tr, k7_te,
                             smooths=[20.0], lgb_overrides=dict(max_bin=4095), print_imp=True)
    report("exact7_mb4095", o, p, m, time.time() - t0)

    # 3B: Daha küçük smoothing (m=5) vs Çoklu smoothing (m=5, 20, 80)
    t0 = time.time()
    o, p, m = run_cv_with_te(train, y, test, folds, features, cat_cols, k7_tr, k7_te,
                             smooths=[5.0], lgb_overrides=dict(max_bin=4095))
    report("exact7_m5_mb4095", o, p, m, time.time() - t0)

    t0 = time.time()
    o, p, m = run_cv_with_te(train, y, test, folds, features, cat_cols, k7_tr, k7_te,
                             smooths=[3.0, 20.0, 100.0], lgb_overrides=dict(max_bin=4095))
    report("exact7_multi_m3_20_100", o, p, m, time.time() - t0)

    # 3C: Tüm 13 sayısalda Exact TE (kalan 6 sayısalda da sinyal var mı?)
    k13_tr = pd.DataFrame({c: train[c].astype(str) for c in all_num_cols}, index=train.index)
    k13_te = pd.DataFrame({c: test[c].astype(str) for c in all_num_cols}, index=test.index)
    t0 = time.time()
    o, p, m = run_cv_with_te(train, y, test, folds, features, cat_cols, k13_tr, k13_te,
                             smooths=[20.0], lgb_overrides=dict(max_bin=4095), print_imp=True)
    report("exact13_all_nums", o, p, m, time.time() - t0)

    # 3D: Cerrahi Orijinal Exact Öncüller (sadece EXACT7 için orig_te + orig_pos + orig_cnt) [D3]
    orig_prior = float(orig["is_fraud"].mean())
    orig_extra_tr = pd.DataFrame(index=train.index)
    orig_extra_te = pd.DataFrame(index=test.index)
    orig_prior_maps = {}
    for c in EXACT7:
        s_or = orig[c].astype(str)
        st = pd.DataFrame({"k": s_or, "y": orig["is_fraud"].astype(int)}).groupby("k")["y"].agg(["count", "sum"])
        # Orijinal öncül haritası (m=5 ile yumuşatılmış)
        te_or = (st["sum"] + 5.0 * orig_prior) / (st["count"] + 5.0)
        orig_prior_maps[c] = te_or
        orig_extra_tr[f"orig_te_{c}"] = k7_tr[c].map(te_or).fillna(orig_prior).astype(np.float32)
        orig_extra_te[f"orig_te_{c}"] = k7_te[c].map(te_or).fillna(orig_prior).astype(np.float32)
        orig_extra_tr[f"orig_pos_{c}"] = k7_tr[c].map(st["sum"]).fillna(0.0).astype(np.float32)
        orig_extra_te[f"orig_pos_{c}"] = k7_te[c].map(st["sum"]).fillna(0.0).astype(np.float32)

    t0 = time.time()
    o, p, m = run_cv_with_te(train, y, test, folds, features, cat_cols, k7_tr, k7_te,
                             smooths=[20.0], extra_tr=orig_extra_tr, extra_te=orig_extra_te,
                             lgb_overrides=dict(max_bin=4095), print_imp=True)
    report("exact7_plus_orig_exact", o, p, m, time.time() - t0)

    # 3E: Bayesyen Orijinal Öncüllü Nested TE (prior = orig_te(v)!) [D3][FE §9.2]
    t0 = time.time()
    o, p, m = run_cv_with_te(train, y, test, folds, features, cat_cols, k7_tr, k7_te,
                             smooths=[10.0], orig_prior_maps=orig_prior_maps,
                             lgb_overrides=dict(max_bin=4095), print_imp=True)
    report("exact7_bayesian_orig_prior", o, p, m, time.time() - t0)

    # 3F: Snap + Yuvarlama Exact TE (amount_usd & account_balance_usd yeni sentetik değerlerini orijinale yapıştır!) [D3]
    k_snap_tr = k7_tr.copy()
    k_snap_te = k7_te.copy()
    for c in ("amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km"):
        orig_vals = np.sort(orig[c].dropna().unique())
        k_snap_tr[f"snap_{c}"] = pd.Series(snap_to_orig(train[c].values, orig_vals), index=train.index).astype(str)
        k_snap_te[f"snap_{c}"] = pd.Series(snap_to_orig(test[c].values, orig_vals), index=test.index).astype(str)
        k_snap_tr[f"round0_{c}"] = np.round(train[c], 0).astype(int).astype(str)
        k_snap_te[f"round0_{c}"] = np.round(test[c], 0).astype(int).astype(str)

    t0 = time.time()
    o, p, m = run_cv_with_te(train, y, test, folds, features, cat_cols, k_snap_tr, k_snap_te,
                             smooths=[20.0], lgb_overrides=dict(max_bin=4095), print_imp=True)
    report("exact7_plus_snap_round0", o, p, m, time.time() - t0)


if __name__ == "__main__":
    main()
