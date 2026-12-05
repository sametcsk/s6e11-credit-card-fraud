"""Adım 5 — FE Tur 4: GPT-2 Sayı Token Parçaları (int/frac/prefix) + Çok Ölçekli Binning + Derinlik Kontrolü [D3.2]."""
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from utils import (
    DATA_DIR, FOLDS_DIR, seed_everything, eval_binary,
    save_oof_and_preds, save_submission
)

NEW_BASE_CV = 0.949014
EXACT7 = [
    "merchant_risk_score", "velocity_score", "customer_age",
    "amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"
]
FLOAT6 = [
    "merchant_risk_score", "velocity_score", "amount_usd",
    "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"
]


def snap_to_orig(vals: np.ndarray, orig_sorted: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(orig_sorted, vals)
    idx_r = np.clip(idx, 0, len(orig_sorted) - 1)
    idx_l = np.clip(idx - 1, 0, len(orig_sorted) - 1)
    choose_l = np.abs(vals - orig_sorted[idx_l]) <= np.abs(vals - orig_sorted[idx_r])
    return np.where(choose_l, orig_sorted[idx_l], orig_sorted[idx_r])


def run_nested_te_lgb(
    train: pd.DataFrame, y: np.ndarray, test: pd.DataFrame, folds: np.ndarray,
    base_features: list[str], cat_cols: list[str],
    te_keys_tr: pd.DataFrame, te_keys_te: pd.DataFrame,
    smooth: float = 20.0, n_inner: int = 5,
    lgb_overrides: dict | None = None, seed: int = 42, print_imp: bool = False
):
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
        prior = float(y_tr.mean())

        inner_skf = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed + k)
        inner_splits = list(inner_skf.split(tr_i, y_tr))

        tr_feats, va_feats, te_feats = {}, {}, {}
        for col in key_names:
            s_tr = te_keys_tr[col].iloc[tr_i].values
            s_va = te_keys_tr[col].iloc[va_i].values
            s_te = te_keys_te[col].values

            oof_cnt = np.zeros(len(tr_i), dtype=np.float64)
            oof_sum = np.zeros(len(tr_i), dtype=np.float64)
            for itr, iva in inner_splits:
                st = pd.DataFrame({"k": s_tr[itr], "y": y_tr[itr]}).groupby("k")["y"].agg(["count", "sum"])
                oof_cnt[iva] = pd.Series(s_tr[iva]).map(st["count"]).fillna(0.0).values
                oof_sum[iva] = pd.Series(s_tr[iva]).map(st["sum"]).fillna(0.0).values

            st_full = pd.DataFrame({"k": s_tr, "y": y_tr}).groupby("k")["y"].agg(["count", "sum"])
            va_cnt = pd.Series(s_va).map(st_full["count"]).fillna(0.0).values
            va_sum = pd.Series(s_va).map(st_full["sum"]).fillna(0.0).values
            te_cnt = pd.Series(s_te).map(st_full["count"]).fillna(0.0).values
            te_sum = pd.Series(s_te).map(st_full["sum"]).fillna(0.0).values

            tr_feats[f"te_{col}"] = ((oof_sum + smooth * prior) / (oof_cnt + smooth)).astype(np.float32)
            va_feats[f"te_{col}"] = ((va_sum + smooth * prior) / (va_cnt + smooth)).astype(np.float32)
            te_feats[f"te_{col}"] = ((te_sum + smooth * prior) / (te_cnt + smooth)).astype(np.float32)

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
        te_imp = imp_s[[c for c in imp_s.index if c.startswith("te_")]]
        print("  -> En önemli 12 TE özelliği (gain):", te_imp.head(12).round(1).to_dict())
    return oof, preds, overall


def build_token_keys(df: pd.DataFrame, orig: pd.DataFrame) -> pd.DataFrame:
    """GPT-2 / GReaT sayı yazım parçaları: exact + int_part (floor) + frac_part (kuruş/ondalık) + prefix + snap [D3.2]."""
    out = pd.DataFrame(index=df.index)
    for c in EXACT7:
        out[c] = df[c].astype(str)

    # 6 float sütunun tam kısım ve ondalık (token!) parçaları
    for c in FLOAT6:
        s = df[c].astype(str)
        parts = s.str.split(".", n=1, expand=True)
        out[f"int_{c}"] = parts[0]
        out[f"frac_{c}"] = parts[1].fillna("0")

    # 4 çok basamaklı sütun için snap + kaba basamak (10'luk / 100'lük)
    for c in ("amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km"):
        orig_vals = np.sort(orig[c].dropna().unique())
        out[f"snap_{c}"] = pd.Series(snap_to_orig(df[c].values, orig_vals), index=df.index).astype(str)
    for c in ("amount_usd", "account_balance_usd"):
        out[f"div10_{c}"] = (np.floor(df[c].values / 10.0)).astype(np.int64).astype(str)
        out[f"div100_{c}"] = (np.floor(df[c].values / 100.0)).astype(np.int64).astype(str)
    return out


def main():
    seed_everything(42)
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    orig = pd.read_csv(DATA_DIR / "credit_card_fraud_2026.csv")
    folds = np.load(FOLDS_DIR / "folds.npy")

    y = train["is_fraud"].astype(int).values
    features = [c for c in train.columns if c not in ("id", "is_fraud")]
    cat_cols = [c for c in features if train[c].dtype == "object"]

    print(f"REFERANS REKOR (lgb_r3_exact7_plus_snap_round0): CV = {NEW_BASE_CV:.6f}\n")

    best_cv = NEW_BASE_CV
    best_name, best_pred = None, None

    def report(name, oof, pred, m, dt):
        nonlocal best_cv, best_name, best_pred
        d = m["auc"] - NEW_BASE_CV
        tag = "YENI REKOR!!" if m["auc"] > best_cv else ("İYİ" if d > 0 else "DÜŞTÜ")
        print(f"[{name:30s}] AUC = {m['auc']:.6f} ({d:+.6f}) | AP = {m['ap']:.6f} | {dt:5.1f}s | {tag}")
        save_oof_and_preds(f"lgb_r4_{name}", oof, pred)
        if m["auc"] > best_cv:
            best_cv = m["auc"]
            best_name = f"lgb_r4_{name}"
            best_pred = pred

    # 4A: Tur 3 kazananı (exact7 + snap + round0) ama max_bin=255 (freni kaldır!)
    k_sr_tr = pd.DataFrame({c: train[c].astype(str) for c in EXACT7}, index=train.index)
    k_sr_te = pd.DataFrame({c: test[c].astype(str) for c in EXACT7}, index=test.index)
    for c in ("amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km"):
        orig_vals = np.sort(orig[c].dropna().unique())
        k_sr_tr[f"snap_{c}"] = pd.Series(snap_to_orig(train[c].values, orig_vals), index=train.index).astype(str)
        k_sr_te[f"snap_{c}"] = pd.Series(snap_to_orig(test[c].values, orig_vals), index=test.index).astype(str)
        k_sr_tr[f"round0_{c}"] = np.round(train[c], 0).astype(int).astype(str)
        k_sr_te[f"round0_{c}"] = np.round(test[c], 0).astype(int).astype(str)

    t0 = time.time()
    o, p, m = run_nested_te_lgb(train, y, test, folds, features, cat_cols, k_sr_tr, k_sr_te, smooth=20.0)
    report("exact7_snap_round0_mb255", o, p, m, time.time() - t0)

    # 4B: GPT-2 Sayı Token Parçaları (exact7 + int + frac + snap + div10/100) [D3.2]
    k_tok_tr = build_token_keys(train, orig)
    k_tok_te = build_token_keys(test, orig)
    print(f"\nToken parçaları TE sütun sayısı: {k_tok_tr.shape[1]}")
    t0 = time.time()
    o, p, m = run_nested_te_lgb(train, y, test, folds, features, cat_cols, k_tok_tr, k_tok_te,
                                smooth=20.0, print_imp=True)
    report("gpt2_token_parts_d2", o, p, m, time.time() - t0)

    # 4C: Token parçaları TE ama max_depth=3 (num_leaves=8) ve max_depth=1 (num_leaves=2) kontrolü!
    for depth, leaves in ((1, 2), (3, 8)):
        t0 = time.time()
        o, p, m = run_nested_te_lgb(
            train, y, test, folds, features, cat_cols, k_tok_tr, k_tok_te,
            smooth=20.0, lgb_overrides=dict(max_depth=depth, num_leaves=leaves)
        )
        report(f"gpt2_token_parts_d{depth}", o, p, m, time.time() - t0)

    # 4D: Token parçaları TE + 10-kat inner CV + smooth=30 (daha az gürültülü TE!)
    t0 = time.time()
    o, p, m = run_nested_te_lgb(
        train, y, test, folds, features, cat_cols, k_tok_tr, k_tok_te,
        smooth=30.0, n_inner=10
    )
    report("gpt2_token_parts_d2_in10_m30", o, p, m, time.time() - t0)

    if best_name is not None:
        print(f"\n==> TUR 4 ŞAMPİYONU: {best_name} (CV = {best_cv:.6f})")
        save_submission(best_name, test["id"], best_pred)


if __name__ == "__main__":
    main()
