"""Adım 5 — FE Tur 5: Smoothing (m=5,10), GPT-2 BPE String Önek/Sonek Token'ları,
Top-Token Anchor Bigramları ve Deotte Base Margin (Boosting Over Residuals) [D3.2][D5].
"""
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from utils import (
    DATA_DIR, FOLDS_DIR, OOF_DIR, PREDS_DIR, seed_everything, eval_binary,
    save_oof_and_preds
)

BASE_CV = 0.950360
BASE_AP = 0.528408
EXACT7 = [
    "merchant_risk_score", "velocity_score", "customer_age",
    "amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"
]
FLOAT6 = [
    "merchant_risk_score", "velocity_score", "amount_usd",
    "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"
]


def safe_logit(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_c / (1.0 - p_c))


def snap_to_orig(vals: np.ndarray, orig_sorted: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(orig_sorted, vals)
    idx_r = np.clip(idx, 0, len(orig_sorted) - 1)
    idx_l = np.clip(idx - 1, 0, len(orig_sorted) - 1)
    choose_l = np.abs(vals - orig_sorted[idx_l]) <= np.abs(vals - orig_sorted[idx_r])
    return np.where(choose_l, orig_sorted[idx_l], orig_sorted[idx_r])


def build_base_token_keys(df: pd.DataFrame, orig: pd.DataFrame) -> pd.DataFrame:
    """Tur 4 şampiyonunun 27 GPT-2 token parçası anahtarı."""
    out = pd.DataFrame(index=df.index)
    for c in EXACT7:
        out[c] = df[c].astype(str)
    for c in FLOAT6:
        parts = df[c].astype(str).str.split(".", n=1, expand=True)
        out[f"int_{c}"] = parts[0]
        out[f"frac_{c}"] = parts[1].fillna("0")
    for c in ("amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km"):
        orig_vals = np.sort(orig[c].dropna().unique())
        out[f"snap_{c}"] = pd.Series(snap_to_orig(df[c].values, orig_vals), index=df.index).astype(str)
    for c in ("amount_usd", "account_balance_usd"):
        out[f"div10_{c}"] = (np.floor(df[c].values / 10.0)).astype(np.int64).astype(str)
        out[f"div100_{c}"] = (np.floor(df[c].values / 100.0)).astype(np.int64).astype(str)
    return out


def build_bpe_extra_keys(df: pd.DataFrame) -> pd.DataFrame:
    """5B: Gerçek GPT-2 BPE string önek/sonek/basamak token parçaları (4-5 haneli sayılar için) [D3.2]."""
    out = pd.DataFrame(index=df.index)
    for c in ("amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km"):
        parts = df[c].astype(str).str.split(".", n=1, expand=True)
        ip = parts[0]
        fp = parts[1].fillna("0")
        out[f"pref2_{c}"] = ip.str[:2]
        out[f"pref3_{c}"] = ip.str[:3]
        out[f"suff2_{c}"] = ip.str[-2:]
        out[f"fd1_{c}"] = fp.str[0]
        out[f"fd2_{c}"] = fp.str[1:2].replace("", "x")
        out[f"lenstr_{c}"] = ip.str.len().astype(str) + "_" + fp.str.len().astype(str)
    return out


def build_anchor_bigram_keys(df: pd.DataFrame) -> pd.DataFrame:
    """5C: En güçlü tokenların (int_risk, int_vel, age) kritik özelliklerle ikili kombinasyonları [D3]."""
    out = pd.DataFrame(index=df.index)
    ir = np.floor(df["merchant_risk_score"].values).astype(np.int64).astype(str)
    iv = np.floor(df["velocity_score"].values).astype(np.int64).astype(str)
    ir5 = (np.floor(df["merchant_risk_score"].values) // 5).astype(np.int64).astype(str)
    iv5 = (np.floor(df["velocity_score"].values) // 5).astype(np.int64).astype(str)
    age = df["customer_age"].astype(str)

    s_ir = pd.Series(ir, index=df.index)
    s_iv = pd.Series(iv, index=df.index)
    s_ir5 = pd.Series(ir5, index=df.index)
    s_iv5 = pd.Series(iv5, index=df.index)

    out["ir_x_auth"] = s_ir + "_" + df["auth_method"].astype(str)
    out["ir_x_cvv"] = s_ir + "_" + df["cvv_retry_count"].astype(str)
    out["ir_x_new"] = s_ir + "_" + df["is_new_merchant"].astype(str)
    out["ir_x_mcat"] = s_ir + "_" + df["merchant_category"].astype(str)
    out["iv_x_auth"] = s_iv + "_" + df["auth_method"].astype(str)
    out["iv_x_cvv"] = s_iv + "_" + df["cvv_retry_count"].astype(str)
    out["iv_x_new"] = s_iv + "_" + df["is_new_merchant"].astype(str)
    out["age_x_auth"] = age + "_" + df["auth_method"].astype(str)
    out["age_x_cvv"] = age + "_" + df["cvv_retry_count"].astype(str)
    out["ir5_x_iv5"] = s_ir5 + "_" + s_iv5
    return out


def run_nested_te_lgb(
    train: pd.DataFrame, y: np.ndarray, test: pd.DataFrame, folds: np.ndarray,
    base_features: list[str], cat_cols: list[str],
    te_keys_tr: pd.DataFrame, te_keys_te: pd.DataFrame,
    smooth: float = 20.0, add_count: bool = False,
    init_oof: np.ndarray | None = None, init_pred: np.ndarray | None = None,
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

        inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + k)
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

            if add_count:
                tr_feats[f"cnt_{col}"] = np.log1p(oof_cnt).astype(np.float32)
                va_feats[f"cnt_{col}"] = np.log1p(va_cnt * 0.8).astype(np.float32)
                te_feats[f"cnt_{col}"] = np.log1p(te_cnt * 0.8).astype(np.float32)

        X_fit = pd.concat([X_base.iloc[tr_i].reset_index(drop=True), pd.DataFrame(tr_feats)], axis=1)
        X_val = pd.concat([X_base.iloc[va_i].reset_index(drop=True), pd.DataFrame(va_feats)], axis=1)
        X_tst = pd.concat([Xt_base.reset_index(drop=True), pd.DataFrame(te_feats)], axis=1)

        m = lgb.LGBMClassifier(**params)
        if init_oof is not None:
            # Deotte Base Margin / Boosting Over Residuals [D5]
            m.fit(
                X_fit, y_tr,
                init_score=init_oof[tr_i],
                eval_set=[(X_val, y[va_i])],
                eval_init_score=[init_oof[va_i]],
                callbacks=[lgb.early_stopping(100, verbose=False)],
            )
            # raw_score + init_score -> sigmoid
            raw_va = m.predict(X_val, raw_score=True) + init_oof[va_i]
            raw_te = m.predict(X_tst, raw_score=True) + init_pred
            oof[va_i] = 1.0 / (1.0 + np.exp(-np.clip(raw_va, -30, 30)))
            preds += (1.0 / (1.0 + np.exp(-np.clip(raw_te, -30, 30)))) / 5.0
        else:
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
        new_imp = imp_s[[c for c in imp_s.index if c.startswith("te_") or c.startswith("cnt_")]]
        print("  -> En önemli 12 yeni özellik (gain):", new_imp.head(12).round(1).to_dict())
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

    k_base_tr = build_base_token_keys(train, orig)
    k_base_te = build_base_token_keys(test, orig)

    print(f"REFERANS TEK-MODEL REKOR (lgb_r4_gpt2_token_parts_d2): CV = {BASE_CV:.6f} | AP = {BASE_AP:.6f} | LB = 0.95111\n")

    def report(name, oof, pred, m, dt):
        d = m["auc"] - BASE_CV
        da = m["ap"] - BASE_AP
        tag = "YENI REKOR!!" if d > 0.00005 else ("HAFİF +" if d > 0 else "DÜŞTÜ")
        print(f"[{name:30s}] AUC = {m['auc']:.6f} ({d:+.6f}) | AP = {m['ap']:.6f} ({da:+.6f}) | {dt:5.1f}s | {tag}")
        save_oof_and_preds(f"lgb_r5_{name}", oof, pred)

    # 5A: Smoothing taraması (m=10 ve m=5)
    best_m, best_m_auc = 20.0, BASE_CV
    for sm in (10.0, 5.0):
        t0 = time.time()
        o, p, m = run_nested_te_lgb(train, y, test, folds, features, cat_cols, k_base_tr, k_base_te, smooth=sm)
        report(f"token27_m{int(sm)}", o, p, m, time.time() - t0)
        if m["auc"] > best_m_auc:
            best_m_auc, best_m = m["auc"], sm
    print(f"  --> En iyi smoothing: m={int(best_m)} (CV={best_m_auc:.6f})\n")

    # 5B: + GPT-2 BPE String Önek/Sonek/Basamak Token'ları [D3.2]
    bpe_tr = build_bpe_extra_keys(train)
    bpe_te = build_bpe_extra_keys(test)
    t0 = time.time()
    o, p, m = run_nested_te_lgb(
        train, y, test, folds, features, cat_cols,
        pd.concat([k_base_tr, bpe_tr], axis=1),
        pd.concat([k_base_te, bpe_te], axis=1),
        smooth=best_m, print_imp=True
    )
    report("token27_plus_bpe_strings", o, p, m, time.time() - t0)

    # 5C: + Top-Token Anchor İkili Kombinasyonları [D3]
    anc_tr = build_anchor_bigram_keys(train)
    anc_te = build_anchor_bigram_keys(test)
    t0 = time.time()
    o, p, m = run_nested_te_lgb(
        train, y, test, folds, features, cat_cols,
        pd.concat([k_base_tr, anc_tr], axis=1),
        pd.concat([k_base_te, anc_te], axis=1),
        smooth=best_m, print_imp=True
    )
    report("token27_plus_anchor_bigrams", o, p, m, time.time() - t0)

    # 5D: + TE değer sayımı (log1p(count))
    t0 = time.time()
    o, p, m = run_nested_te_lgb(
        train, y, test, folds, features, cat_cols,
        k_base_tr, k_base_te, smooth=best_m, add_count=True
    )
    report("token27_plus_counts", o, p, m, time.time() - t0)

    # 5E: Deotte Base Margin / Boosting Over Residuals (init_score = logit(logreg_spline_token_te_v1)) [D5]
    lr_oof = np.load(OOF_DIR / "train_oof_logreg_spline_token_te_v1.npy")
    lr_pred = np.load(PREDS_DIR / "test_preds_logreg_spline_token_te_v1.npy")
    t0 = time.time()
    o, p, m = run_nested_te_lgb(
        train, y, test, folds, features, cat_cols,
        k_base_tr, k_base_te, smooth=best_m,
        init_oof=safe_logit(lr_oof), init_pred=safe_logit(lr_pred),
        lgb_overrides=dict(learning_rate=0.03, n_estimators=5000, reg_lambda=5.0)
    )
    report("base_margin_over_logreg", o, p, m, time.time() - t0)


if __name__ == "__main__":
    main()
