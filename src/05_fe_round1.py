"""Adım 5 — FE Tur 1: Her fikir grubunu TEK TEK izole test et (baz: lgb_shallow_v1, CV=0.947768)."""
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from utils import (
    DATA_DIR, FOLDS_DIR, seed_everything, eval_binary,
    save_oof_and_preds
)

BASE_CV = 0.947768
BASE_AP = 0.516188
NOISE_BAND = 0.000218


def eval_lgb_shallow(X: pd.DataFrame, y: np.ndarray, X_test: pd.DataFrame, folds: np.ndarray,
                     cat_cols: list[str], extra_params: dict | None = None, seed: int = 42):
    X_tr = X.copy()
    X_te = X_test.copy()
    for c in cat_cols:
        if c in X_tr.columns:
            X_tr[c] = X_tr[c].astype("category")
            X_te[c] = pd.Categorical(X_te[c], categories=X_tr[c].cat.categories)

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
    fold_aucs = []
    for k in range(5):
        tr_i = folds != k
        va_i = folds == k
        m = lgb.LGBMClassifier(**params)
        m.fit(
            X_tr.iloc[tr_i], y[tr_i],
            eval_set=[(X_tr.iloc[va_i], y[va_i])],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        oof[va_i] = m.predict_proba(X_tr.iloc[va_i])[:, 1]
        preds += m.predict_proba(X_te)[:, 1] / 5.0
        fold_aucs.append(eval_binary(y[va_i], oof[va_i])["auc"])
    overall = eval_binary(y, oof)
    return oof, preds, overall, fold_aucs


def build_fe1_domain(df: pd.DataFrame, bool_cols: list[str]) -> pd.DataFrame:
    """FE-1: Alan bilgisi oranları, farkları ve satır içi risk toplamları [FE §17][K8]."""
    out = pd.DataFrame(index=df.index)
    out["risk_sum"] = df[bool_cols].sum(axis=1).astype(np.int8)
    out["risk_plus_cvv"] = out["risk_sum"] + (df["cvv_retry_count"] > 0).astype(np.int8) + (df["auth_method"] == "No Authentication").astype(np.int8)
    out["amount_to_balance"] = df["amount_usd"] / (df["account_balance_usd"] + 1.0)
    out["balance_minus_amount"] = df["account_balance_usd"] - df["amount_usd"]
    out["travel_speed"] = df["distance_from_home_km"] / (df["hours_since_last_txn"] + 0.01)
    out["txn_rate_24h"] = df["txn_count_last_24h"] / (df["hours_since_last_txn"] + 0.1)
    out["card_to_age_ratio"] = df["card_age_months"] / (df["customer_age"] * 12.0)
    out["risk_x_velocity"] = df["merchant_risk_score"] * df["velocity_score"]
    out["risk_plus_velocity"] = df["merchant_risk_score"] + df["velocity_score"]
    out["risk_div_velocity"] = df["merchant_risk_score"] / (df["velocity_score"] + 1.0)
    out["cvv_x_risk"] = df["cvv_retry_count"] * df["merchant_risk_score"]
    out["cvv_x_velocity"] = df["cvv_retry_count"] * df["velocity_score"]
    out["age_x_risk"] = df["customer_age"] * df["merchant_risk_score"]
    out["amount_x_risk"] = df["amount_usd"] * df["merchant_risk_score"]
    return out


def build_fe2_freq(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """FE-2: Tüm özellikler için sentetik frekans encoding (train+test birleşik, etiketsiz) [FE §8][D3]."""
    all_df = pd.concat([train[features], test[features]], ignore_index=True)
    tr_out = pd.DataFrame(index=train.index)
    te_out = pd.DataFrame(index=test.index)
    for c in features:
        vc = all_df[c].value_counts(normalize=True)
        tr_out[f"freq_{c}"] = train[c].map(vc).astype(np.float32)
        te_out[f"freq_{c}"] = test[c].map(vc).astype(np.float32)
    return tr_out, te_out


def snap_distance(vals: np.ndarray, orig_sorted: np.ndarray) -> np.ndarray:
    """Her değerin sıralı orijinal değer kümesindeki en yakın değere uzaklığı [D3]."""
    idx = np.searchsorted(orig_sorted, vals)
    idx_r = np.clip(idx, 0, len(orig_sorted) - 1)
    idx_l = np.clip(idx - 1, 0, len(orig_sorted) - 1)
    d_r = np.abs(vals - orig_sorted[idx_r])
    d_l = np.abs(vals - orig_sorted[idx_l])
    return np.minimum(d_r, d_l).astype(np.float32)


def build_fe3_forensics(train: pd.DataFrame, test: pd.DataFrame, orig: pd.DataFrame,
                        features: list[str], cat_cols: list[str], bool_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """FE-3: Sentetik-Orijinal Adli Bilişim: is_in_orig, snap farkı, syn/orig frekans oranı,
    ondalık basamaklar, orijinal hedef öncülleri ve orijinalde eğitilmiş depth=1 model tahmini [D3]."""
    tr_out = pd.DataFrame(index=train.index)
    te_out = pd.DataFrame(index=test.index)

    # Tip uyumu
    orig_c = orig[features + ["is_fraud"]].copy()
    for c in bool_cols:
        orig_c[c] = orig_c[c].astype(bool)

    all_syn = pd.concat([train[features], test[features]], ignore_index=True)

    # 1) Snap uzaklığı + orijinalde var mı (çok basamaklı sayısallarda)
    snap_cols = ["amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km"]
    for c in snap_cols:
        orig_vals = np.sort(orig_c[c].dropna().unique())
        orig_set = set(orig_vals)
        tr_out[f"in_orig_{c}"] = train[c].isin(orig_set).astype(np.int8)
        te_out[f"in_orig_{c}"] = test[c].isin(orig_set).astype(np.int8)
        tr_out[f"snap_diff_{c}"] = snap_distance(train[c].values, orig_vals)
        te_out[f"snap_diff_{c}"] = snap_distance(test[c].values, orig_vals)

    # 2) Sentetik / Orijinal Frekans Oranı (üreticinin aşırı/az örnekleme parmak izi!) [D3]
    for c in features:
        f_syn = all_syn[c].value_counts(normalize=True)
        f_orig = orig_c[c].value_counts(normalize=True)
        ratio = (f_syn / (f_orig.reindex(f_syn.index).fillna(0.0) + 1e-6))
        log_ratio = np.log1p(ratio)
        tr_out[f"syn_orig_ratio_{c}"] = train[c].map(log_ratio).astype(np.float32)
        te_out[f"syn_orig_ratio_{c}"] = test[c].map(log_ratio).astype(np.float32)

    # 3) Ondalık basamak ve yuvarlaklık parmak izleri [D3]
    for c in ["amount_usd", "account_balance_usd", "merchant_risk_score", "velocity_score",
              "hours_since_last_txn", "distance_from_home_km"]:
        for df_src, df_dst in ((train, tr_out), (test, te_out)):
            x = df_src[c].values
            frac = x - np.floor(x)
            df_dst[f"{c}_d1"] = np.floor(frac * 10 + 1e-9).astype(np.int8)
            df_dst[f"{c}_d2"] = (np.floor(frac * 100 + 1e-9) % 10).astype(np.int8)
            df_dst[f"{c}_mod10"] = (np.floor(x).astype(np.int64) % 10).astype(np.int8)

    # 4) Orijinal veri hedef öncülleri (sızıntısız: tamamen dış orijinal 20k veriden!) [D3]
    prior = float(orig_c["is_fraud"].mean())
    m_smooth = 20.0
    for c in features:
        stats = orig_c.groupby(c)["is_fraud"].agg(["count", "mean"])
        te_map = (stats["count"] * stats["mean"] + m_smooth * prior) / (stats["count"] + m_smooth)
        tr_out[f"orig_te_{c}"] = train[c].map(te_map).fillna(prior).astype(np.float32)
        te_out[f"orig_te_{c}"] = test[c].map(te_map).fillna(prior).astype(np.float32)

    # 5) Orijinal veride eğitilmiş sığ model (depth=1 LGBM + LogReg) tahminleri -> sızıntısız özellik! [D3]
    Xo = orig_c[features].copy()
    yo = orig_c["is_fraud"].astype(int).values
    Xtr_tmp, Xte_tmp = train[features].copy(), test[features].copy()
    for c in cat_cols:
        Xo[c] = Xo[c].astype("category")
        Xtr_tmp[c] = pd.Categorical(Xtr_tmp[c], categories=Xo[c].cat.categories)
        Xte_tmp[c] = pd.Categorical(Xte_tmp[c], categories=Xo[c].cat.categories)

    m_orig_d1 = lgb.LGBMClassifier(
        n_estimators=1200, learning_rate=0.03, max_depth=1, num_leaves=2,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        n_jobs=-1, random_state=42, verbose=-1
    ).fit(Xo, yo)
    tr_out["orig_lgb_d1_pred"] = m_orig_d1.predict_proba(Xtr_tmp)[:, 1].astype(np.float32)
    te_out["orig_lgb_d1_pred"] = m_orig_d1.predict_proba(Xte_tmp)[:, 1].astype(np.float32)

    # Orijinal veride LogReg tahmini (doğrusal skor!)
    skew_cols = ["amount_usd", "account_balance_usd", "hours_since_last_txn",
                 "distance_from_home_km", "cvv_retry_count", "prior_disputes"]
    other_num = [c for c in features if c not in cat_cols and c not in bool_cols and c not in skew_cols]
    Xo_lr = orig_c[features].copy()
    Xtr_lr, Xte_lr = train[features].copy(), test[features].copy()
    for df_ in (Xo_lr, Xtr_lr, Xte_lr):
        for c in bool_cols:
            df_[c] = df_[c].astype(np.float32)
    pre = ColumnTransformer([
        ("skew", Pipeline([("log", FunctionTransformer(lambda a: np.log1p(np.maximum(a, 0)))), ("sc", StandardScaler())]), skew_cols),
        ("num", StandardScaler(), other_num),
        ("bool", "passthrough", bool_cols),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), cat_cols),
    ])
    pipe_lr = Pipeline([("pre", pre), ("clf", LogisticRegression(C=0.5, max_iter=500))]).fit(Xo_lr, yo)
    tr_out["orig_lr_pred"] = pipe_lr.predict_proba(Xtr_lr)[:, 1].astype(np.float32)
    te_out["orig_lr_pred"] = pipe_lr.predict_proba(Xte_lr)[:, 1].astype(np.float32)

    return tr_out, te_out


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

    print(f"REFERANS BAZ (lgb_shallow_v1, seed=42): OOF AUC = {BASE_CV:.6f} | OOF AP = {BASE_AP:.6f} | Gürültü bandı = {NOISE_BAND:.6f}\n")

    # Özellik gruplarını üret
    fe1_tr, fe1_te = build_fe1_domain(train, bool_cols), build_fe1_domain(test, bool_cols)
    fe2_tr, fe2_te = build_fe2_freq(train, test, features)
    fe3_tr, fe3_te = build_fe3_forensics(train, test, orig, features, cat_cols, bool_cols)

    experiments = [
        ("fe1_domain", fe1_tr, fe1_te),
        ("fe2_freq", fe2_tr, fe2_te),
        ("fe3_forensics", fe3_tr, fe3_te),
    ]

    winners = []
    for name, f_tr, f_te in experiments:
        t0 = time.time()
        X_tr = pd.concat([train[features], f_tr], axis=1)
        X_te = pd.concat([test[features], f_te], axis=1)
        oof, pred, m, f_aucs = eval_lgb_shallow(X_tr, y, X_te, folds, cat_cols)
        diff = m["auc"] - BASE_CV
        ap_diff = m["ap"] - BASE_AP
        status = "TUT!" if diff > 0.00010 else ("SINIRDA" if diff > 0 else "DÜŞTÜ")
        print(f"[{name:16s}] (+{f_tr.shape[1]:2d} sütun) -> OOF AUC = {m['auc']:.6f} ({diff:+.6f}) | AP = {m['ap']:.6f} ({ap_diff:+.6f}) | {time.time()-t0:.1f} sn | {status}")
        save_oof_and_preds(f"lgb_shallow_{name}", oof, pred)
        if diff > 0:
            winners.append((name, f_tr, f_te))

    # Kazananların birleşimi + ayrıca max_depth=3 kontrolü
    if len(winners) >= 2:
        t0 = time.time()
        X_tr_all = pd.concat([train[features]] + [w[1] for w in winners], axis=1)
        X_te_all = pd.concat([test[features]] + [w[2] for w in winners], axis=1)
        oof_c, pred_c, m_c, _ = eval_lgb_shallow(X_tr_all, y, X_te_all, folds, cat_cols)
        print(f"\n[BİRLEŞİM depth=2] ({X_tr_all.shape[1]} sütun: {[w[0] for w in winners]}) -> OOF AUC = {m_c['auc']:.6f} ({m_c['auc']-BASE_CV:+.6f}) | AP = {m_c['ap']:.6f} ({m_c['ap']-BASE_AP:+.6f}) | {time.time()-t0:.1f} sn")
        save_oof_and_preds("lgb_shallow_fe_r1_combo", oof_c, pred_c)

        # Bir de max_depth=3 (num_leaves=8) yeni özelliklerle nasıl çalışıyor?
        t0 = time.time()
        oof_d3, pred_d3, m_d3, _ = eval_lgb_shallow(
            X_tr_all, y, X_te_all, folds, cat_cols,
            extra_params=dict(max_depth=3, num_leaves=8)
        )
        print(f"[BİRLEŞİM depth=3] ({X_tr_all.shape[1]} sütun) -> OOF AUC = {m_d3['auc']:.6f} ({m_d3['auc']-BASE_CV:+.6f}) | AP = {m_d3['ap']:.6f} ({m_d3['ap']-BASE_AP:+.6f}) | {time.time()-t0:.1f} sn")
        save_oof_and_preds("lgb_d3_fe_r1_combo", oof_d3, pred_d3)


if __name__ == "__main__":
    main()
