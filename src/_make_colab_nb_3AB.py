"""Colab Pro GPU 10-Fold full51 Defter 3A (6-Aile L1 Süper Öğretmen) ve
Defter 3B (3-Aile Damıtma v3: LGBM-PL + XGB-PL + CatBoost-PL) üreticisi!
"""
import json
from pathlib import Path

OUT_DIR = Path(r"<LOCAL_PATH>")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def md(text: str):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def code(text: str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def write_nb(path: Path, cells: list):
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "A100"},
        },
        "cells": cells,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=2)
    print(f"Oluşturuldu: {path.name} ({path.stat().st_size} byte)")


# =============================================================================
# DEFTER 3A: 10-FOLD full51 — 6-AİLE L1 MODELLERİ & SÜPER ÖĞRETMEN
# =============================================================================
SHARED_SETUP = """
import os, gc, time, zipfile, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from scipy.optimize import brentq
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score

print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

from google.colab import drive
drive.mount("/content/drive")

DATA_DIR = Path("/content/drive/MyDrive/s6e11_data")
OUT_DIR = Path("/content/drive/MyDrive/s6e11_10fold_full51")
OUT_DIR.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
orig = pd.read_csv(DATA_DIR / "credit_card_fraud_2026.csv")
y = train["is_fraud"].astype(int).values
test_ids = test["id"].values

# 10-Kat Ortak Bölme (%90 veriyle Token TE -> +%12.5 daha zengin token sinyali!)
N_FOLDS = 10
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
folds = np.zeros(len(train), dtype=np.int32)
for k, (_, va_i) in enumerate(skf.split(train, y)):
    folds[va_i] = k
np.save(OUT_DIR / "folds_10.npy", folds)
print(f"10-Kat hazır! Train={train.shape}, Test={test.shape}, Folds sum={int(folds.sum())}")
"""

SHARED_TOKEN27 = """
# %100 full51 — 24 ham + 27 GPT-2 Sayı Token Parçası Nested 5-Kat TE (HİÇBİR SÜTUN ATILMAZ!)
EXACT7 = [
    "merchant_risk_score", "velocity_score", "customer_age",
    "amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"
]
FLOAT6 = [
    "merchant_risk_score", "velocity_score", "amount_usd",
    "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"
]

def safe_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))

def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

def calibrate_bias_on_train(tr_logits: np.ndarray, target_mean: float) -> float:
    def f(b):
        return float(np.mean(sigmoid(tr_logits + b))) - target_mean
    try:
        return float(brentq(f, -5.0, 5.0))
    except Exception:
        return 0.0

def snap_to_orig(vals: np.ndarray, orig_sorted: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(orig_sorted, vals)
    idx_r = np.clip(idx, 0, len(orig_sorted) - 1)
    idx_l = np.clip(idx - 1, 0, len(orig_sorted) - 1)
    choose_l = np.abs(vals - orig_sorted[idx_l]) <= np.abs(vals - orig_sorted[idx_r])
    return np.where(choose_l, orig_sorted[idx_l], orig_sorted[idx_r])

def build_token27_keys(df: pd.DataFrame, orig_df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in EXACT7:
        out[c] = df[c].astype(str)
    for c in FLOAT6:
        parts = df[c].astype(str).str.split(".", n=1, expand=True)
        out[f"int_{c}"] = parts[0]
        out[f"frac_{c}"] = parts[1].fillna("0")
    for c in ("amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km"):
        orig_vals = np.sort(orig_df[c].dropna().unique())
        out[f"snap_{c}"] = pd.Series(snap_to_orig(df[c].values, orig_vals), index=df.index).astype(str)
    for c in ("amount_usd", "account_balance_usd"):
        out[f"div10_{c}"] = (np.floor(df[c].values / 10.0)).astype(np.int64).astype(str)
        out[f"div100_{c}"] = (np.floor(df[c].values / 100.0)).astype(np.int64).astype(str)
    return out

def compute_fold_nested_te(k_tr, k_te, y, tr_i, va_i, smooth=20.0, seed=42):
    y_tr = y[tr_i]
    prior = float(y_tr.mean())
    inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    inner_splits = list(inner_skf.split(tr_i, y_tr))
    tr_d, va_d, te_d = {}, {}, {}
    for col in k_tr.columns:
        s_tr = k_tr[col].iloc[tr_i].values
        s_va = k_tr[col].iloc[va_i].values
        s_te = k_te[col].values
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
        tr_d[f"te_{col}"] = ((oof_sum + smooth * prior) / (oof_cnt + smooth)).astype(np.float32)
        va_d[f"te_{col}"] = ((va_sum + smooth * prior) / (va_cnt + smooth)).astype(np.float32)
        te_d[f"te_{col}"] = ((te_sum + smooth * prior) / (te_cnt + smooth)).astype(np.float32)
    return pd.DataFrame(tr_d), pd.DataFrame(va_d), pd.DataFrame(te_d)

t0 = time.time()
features = [c for c in train.columns if c not in ("id", "is_fraud")]
cat_cols = [c for c in features if train[c].dtype == "object"]
bool_cols = [c for c in features if train[c].dtype == "bool"]
num_cols = [c for c in features if c not in cat_cols and c not in bool_cols]

k_tr = build_token27_keys(train, orig)
k_te = build_token27_keys(test, orig)

# 10 katın full51 Token27 matrislerini 1 kez hesaplayıp RAM'de tut (tüm 6 aile ortak kullanacak!)
fold_te_cache = []
for k in range(N_FOLDS):
    tr_i = np.where(folds != k)[0]
    va_i = np.where(folds == k)[0]
    tr_te, va_te, te_te = compute_fold_nested_te(k_tr, k_te, y, tr_i, va_i, smooth=20.0, seed=42 + k)
    fold_te_cache.append((tr_i, va_i, tr_te, va_te, te_te))
    print(f"  Kat {k:02d}/10 full51 Token27 hazır ({time.time()-t0:.1f}s)")
"""

cells_3a = [
    md("""
# Kaggle S6E11 — Colab Pro GPU Defter 3A: **10-Fold `%100 full51` 6-Aile Süper Öğretmen**

Bu defter dünkü kritik dersimizi uygular:
- **`%100 full51`** (24 ham + 27 GPT-2 Token TE — **sıfır sütun atımı!**)
- **10-Fold CV (`%90` veriyle Token TE!)** — 5-Fold'a göre +%12.5 daha zengin token sinyali + yarıya inen varyans (`[K7]`).
- **6 Farklı Model Ailesi** aynı 10 kat üzerinde eğitilir ve her model için hem `oof` hem **kat-bazlı `test_folds (10, 299984)`** Drive'a (`s6e11_10fold_full51/`) kaydedilir (böylece Defter 3B'deki Damıtma v3 %100 sıfır-sızıntılı olacak!).

**Runtime:** `A100` (veya `L4`) GPU + **Yüksek RAM**. Her model bittiğinde Drive'a kaydeder; bağlantı koparsa tekrar çalıştırmak biten modelleri otomatik atlar!
"""),

    code("!pip install -q lightgbm xgboost catboost pytabkit tabm rtdl_num_embeddings"),
    code(SHARED_SETUP),
    code(SHARED_TOKEN27),

    md("## 1) Model Ailesi #1 — `10-Fold Spline + Logit-TE LogReg (full51)`"),
    code("""
from sklearn.preprocessing import SplineTransformer, StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

if (OUT_DIR / "oof_10f_logreg.npy").exists():
    oof_lr = np.load(OUT_DIR / "oof_10f_logreg.npy")
    tf_lr = np.load(OUT_DIR / "tf_10f_logreg.npy")
    print(f"[LogReg] Önbellekten yüklendi: AUC={roc_auc_score(y, oof_lr):.6f}")
else:
    t0 = time.time()
    skew_cols = ["amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km", "cvv_retry_count", "prior_disputes"]
    Xn_tr = train[num_cols].astype(np.float32).copy()
    Xn_te = test[num_cols].astype(np.float32).copy()
    for c in skew_cols:
        Xn_tr[c] = np.log1p(np.maximum(Xn_tr[c].values, 0.0))
        Xn_te[c] = np.log1p(np.maximum(Xn_te[c].values, 0.0))
    Xb_tr = train[bool_cols].astype(np.float32).values
    Xb_te = test[bool_cols].astype(np.float32).values

    oof_lr = np.zeros(len(y), dtype=np.float64)
    tf_lr = np.zeros((N_FOLDS, len(test)), dtype=np.float64)
    for k in range(N_FOLDS):
        tr_i, va_i, tr_te, va_te, te_te = fold_te_cache[k]
        sp = SplineTransformer(n_knots=8, degree=3, include_bias=False).fit(Xn_tr.iloc[tr_i].values)
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(train[cat_cols].iloc[tr_i])
        M_tr = np.hstack([sp.transform(Xn_tr.iloc[tr_i].values), safe_logit(tr_te.values), Xb_tr[tr_i], ohe.transform(train[cat_cols].iloc[tr_i])])
        M_va = np.hstack([sp.transform(Xn_tr.iloc[va_i].values), safe_logit(va_te.values), Xb_tr[va_i], ohe.transform(train[cat_cols].iloc[va_i])])
        M_te = np.hstack([sp.transform(Xn_te.values), safe_logit(te_te.values), Xb_te, ohe.transform(test[cat_cols])])
        sc = StandardScaler().fit(M_tr)
        clf = LogisticRegression(C=0.5, max_iter=500, solver="lbfgs").fit(sc.transform(M_tr), y[tr_i])
        oof_lr[va_i] = clf.predict_proba(sc.transform(M_va))[:, 1]
        tf_lr[k] = clf.predict_proba(sc.transform(M_te))[:, 1]
    print(f">>> [10f_logreg_full51] OOF AUC={roc_auc_score(y, oof_lr):.6f} | AP={average_precision_score(y, oof_lr):.6f} | {time.time()-t0:.1f}s")
    np.save(OUT_DIR / "oof_10f_logreg.npy", oof_lr)
    np.save(OUT_DIR / "tf_10f_logreg.npy", tf_lr)
"""),

    md("## 2) Model Ailesi #2 — `10-Fold LightGBM (full51, d=2, 2-seed)`"),
    code("""
import lightgbm as lgb

X_gb_base = train[features].copy()
Xt_gb_base = test[features].copy()
for c in cat_cols:
    X_gb_base[c] = X_gb_base[c].astype("category")
    Xt_gb_base[c] = pd.Categorical(Xt_gb_base[c], categories=X_gb_base[c].cat.categories)

if (OUT_DIR / "oof_10f_lgb.npy").exists():
    oof_lgb = np.load(OUT_DIR / "oof_10f_lgb.npy")
    tf_lgb = np.load(OUT_DIR / "tf_10f_lgb.npy")
    print(f"[LGBM] Önbellekten yüklendi: AUC={roc_auc_score(y, oof_lgb):.6f}")
else:
    t0 = time.time()
    oof_lgb = np.zeros(len(y), dtype=np.float64)
    tf_lgb = np.zeros((N_FOLDS, len(test)), dtype=np.float64)
    SEEDS = [42, 2026]
    for k in range(N_FOLDS):
        tr_i, va_i, tr_te, va_te, te_te = fold_te_cache[k]
        X_tr = pd.concat([X_gb_base.iloc[tr_i].reset_index(drop=True), tr_te], axis=1)
        X_va = pd.concat([X_gb_base.iloc[va_i].reset_index(drop=True), va_te], axis=1)
        X_te = pd.concat([Xt_gb_base.reset_index(drop=True), te_te], axis=1)
        dtr = lgb.Dataset(X_tr, label=y[tr_i])
        dva = lgb.Dataset(X_va, label=y[va_i], reference=dtr)
        va_z, te_z = np.zeros(len(va_i)), np.zeros(len(test))
        for s in SEEDS:
            bst = lgb.train(
                dict(objective="binary", metric="auc", learning_rate=0.05, max_depth=2, num_leaves=4,
                     min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                     reg_alpha=0.01, reg_lambda=0.1, max_bin=255, n_jobs=-1, seed=s + k, verbose=-1),
                dtr, num_boost_round=6000, valid_sets=[dva],
                callbacks=[lgb.early_stopping(200, verbose=False)],
            )
            va_z += safe_logit(bst.predict(X_va, num_iteration=bst.best_iteration)) / len(SEEDS)
            te_z += safe_logit(bst.predict(X_te, num_iteration=bst.best_iteration)) / len(SEEDS)
        oof_lgb[va_i] = sigmoid(va_z)
        tf_lgb[k] = sigmoid(te_z)
        print(f"  [LGBM] Kat {k:02d}: AUC={roc_auc_score(y[va_i], oof_lgb[va_i]):.6f}")
    print(f">>> [10f_lgb_full51] OOF AUC={roc_auc_score(y, oof_lgb):.6f} | AP={average_precision_score(y, oof_lgb):.6f} | {time.time()-t0:.1f}s")
    np.save(OUT_DIR / "oof_10f_lgb.npy", oof_lgb)
    np.save(OUT_DIR / "tf_10f_lgb.npy", tf_lgb)
"""),

    md("## 3) Model Ailesi #3 — `10-Fold XGBoost GPU hist (full51, d=2, bin=512, 2-seed)`"),
    code("""
import xgboost as xgb

if (OUT_DIR / "oof_10f_xgb.npy").exists():
    oof_xgb = np.load(OUT_DIR / "oof_10f_xgb.npy")
    tf_xgb = np.load(OUT_DIR / "tf_10f_xgb.npy")
    print(f"[XGB] Önbellekten yüklendi: AUC={roc_auc_score(y, oof_xgb):.6f}")
else:
    t0 = time.time()
    oof_xgb = np.zeros(len(y), dtype=np.float64)
    tf_xgb = np.zeros((N_FOLDS, len(test)), dtype=np.float64)
    SEEDS = [42, 2026]
    for k in range(N_FOLDS):
        tr_i, va_i, tr_te, va_te, te_te = fold_te_cache[k]
        X_tr = pd.concat([X_gb_base.iloc[tr_i].reset_index(drop=True), tr_te], axis=1)
        X_va = pd.concat([X_gb_base.iloc[va_i].reset_index(drop=True), va_te], axis=1)
        X_te = pd.concat([Xt_gb_base.reset_index(drop=True), te_te], axis=1)
        va_z, te_z = np.zeros(len(va_i)), np.zeros(len(test))
        for s in SEEDS:
            xm = xgb.XGBClassifier(
                objective="binary:logistic", eval_metric="auc",
                tree_method="hist", device="cuda", enable_categorical=True,
                n_estimators=6000, early_stopping_rounds=200,
                learning_rate=0.04, max_depth=2, min_child_weight=15.0,
                subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=3.0,
                max_bin=512, random_state=s + k,
            )
            xm.fit(X_tr, y[tr_i], eval_set=[(X_va, y[va_i])], verbose=False)
            va_z += safe_logit(xm.predict_proba(X_va)[:, 1]) / len(SEEDS)
            te_z += safe_logit(xm.predict_proba(X_te)[:, 1]) / len(SEEDS)
        oof_xgb[va_i] = sigmoid(va_z)
        tf_xgb[k] = sigmoid(te_z)
        print(f"  [XGB-GPU] Kat {k:02d}: AUC={roc_auc_score(y[va_i], oof_xgb[va_i]):.6f}")
    print(f">>> [10f_xgb_full51] OOF AUC={roc_auc_score(y, oof_xgb):.6f} | AP={average_precision_score(y, oof_xgb):.6f} | {time.time()-t0:.1f}s")
    np.save(OUT_DIR / "oof_10f_xgb.npy", oof_xgb)
    np.save(OUT_DIR / "tf_10f_xgb.npy", tf_xgb)
"""),

    md("## 4) Model Ailesi #4 — `10-Fold CatBoost GPU (full51, depth=3 + depth=4, Symmetric Trees)`"),
    code("""
from catboost import CatBoostClassifier, Pool

X_cb_base = train[features].copy()
Xt_cb_base = test[features].copy()
for c in cat_cols:
    X_cb_base[c] = X_cb_base[c].astype(str)
    Xt_cb_base[c] = Xt_cb_base[c].astype(str)
for c in bool_cols:
    X_cb_base[c] = X_cb_base[c].astype(np.int8)
    Xt_cb_base[c] = Xt_cb_base[c].astype(np.int8)

if (OUT_DIR / "oof_10f_cat.npy").exists():
    oof_cat = np.load(OUT_DIR / "oof_10f_cat.npy")
    tf_cat = np.load(OUT_DIR / "tf_10f_cat.npy")
    print(f"[CatBoost] Önbellekten yüklendi: AUC={roc_auc_score(y, oof_cat):.6f}")
else:
    t0 = time.time()
    oof_cat = np.zeros(len(y), dtype=np.float64)
    tf_cat = np.zeros((N_FOLDS, len(test)), dtype=np.float64)
    for k in range(N_FOLDS):
        tr_i, va_i, tr_te, va_te, te_te = fold_te_cache[k]
        X_tr = pd.concat([X_cb_base.iloc[tr_i].reset_index(drop=True), tr_te], axis=1)
        X_va = pd.concat([X_cb_base.iloc[va_i].reset_index(drop=True), va_te], axis=1)
        X_te = pd.concat([Xt_cb_base.reset_index(drop=True), te_te], axis=1)
        tr_p = Pool(X_tr, y[tr_i], cat_features=cat_cols)
        va_p = Pool(X_va, y[va_i], cat_features=cat_cols)
        te_p = Pool(X_te, cat_features=cat_cols)
        va_z, te_z = np.zeros(len(va_i)), np.zeros(len(test))
        for depth in (3, 4):
            cb = CatBoostClassifier(
                loss_function="Logloss", eval_metric="AUC", task_type="GPU",
                iterations=6000, learning_rate=0.04, depth=depth, l2_leaf_reg=5.0,
                random_seed=42 + k + depth * 100, verbose=False,
            )
            cb.fit(tr_p, eval_set=va_p, early_stopping_rounds=250, verbose=False)
            va_z += safe_logit(cb.predict_proba(va_p)[:, 1]) / 2.0
            te_z += safe_logit(cb.predict_proba(te_p)[:, 1]) / 2.0
        oof_cat[va_i] = sigmoid(va_z)
        tf_cat[k] = sigmoid(te_z)
        print(f"  [Cat-GPU] Kat {k:02d}: AUC={roc_auc_score(y[va_i], oof_cat[va_i]):.6f}")
    print(f">>> [10f_cat_full51] OOF AUC={roc_auc_score(y, oof_cat):.6f} | AP={average_precision_score(y, oof_cat):.6f} | {time.time()-t0:.1f}s")
    np.save(OUT_DIR / "oof_10f_cat.npy", oof_cat)
    np.save(OUT_DIR / "tf_10f_cat.npy", tf_cat)
"""),

    md("## 5) Model Ailesi #5 — `10-Fold RealMLP GPU (full51, use_ls=False, kalibreli)`"),
    code("""
from pytabkit import RealMLP_TD_Classifier

if (OUT_DIR / "oof_10f_realmlp.npy").exists():
    oof_rm = np.load(OUT_DIR / "oof_10f_realmlp.npy")
    tf_rm = np.load(OUT_DIR / "tf_10f_realmlp.npy")
    print(f"[RealMLP] Önbellekten yüklendi: AUC={roc_auc_score(y, oof_rm):.6f}")
else:
    t0 = time.time()
    X_rm_base = train[features].copy()
    Xt_rm_base = test[features].copy()
    for c in cat_cols:
        X_rm_base[c] = X_rm_base[c].astype("category")
        Xt_rm_base[c] = pd.Categorical(Xt_rm_base[c], categories=X_rm_base[c].cat.categories)
    for c in bool_cols + num_cols:
        X_rm_base[c] = X_rm_base[c].astype(np.float32)
        Xt_rm_base[c] = Xt_rm_base[c].astype(np.float32)

    oof_rm = np.zeros(len(y), dtype=np.float64)
    tf_rm = np.zeros((N_FOLDS, len(test)), dtype=np.float64)
    for k in range(N_FOLDS):
        tk = time.time()
        tr_i, va_i, tr_te, va_te, te_te = fold_te_cache[k]
        tr_lte = pd.DataFrame(safe_logit(tr_te.values).astype(np.float32), columns=[f"l{c}" for c in tr_te.columns])
        va_lte = pd.DataFrame(safe_logit(va_te.values).astype(np.float32), columns=[f"l{c}" for c in va_te.columns])
        te_lte = pd.DataFrame(safe_logit(te_te.values).astype(np.float32), columns=[f"l{c}" for c in te_te.columns])
        X_tr = pd.concat([X_rm_base.iloc[tr_i].reset_index(drop=True), tr_lte], axis=1)
        X_va = pd.concat([X_rm_base.iloc[va_i].reset_index(drop=True), va_lte], axis=1)
        X_te = pd.concat([Xt_rm_base.reset_index(drop=True), te_lte], axis=1)

        clf = RealMLP_TD_Classifier(
            device="cuda", random_state=42 + k, n_cv=1, n_refit=0,
            n_epochs=80, batch_size=2048, lr=0.04,
            use_ls=False, ls_eps=0.0, val_metric_name="cross_entropy", verbosity=0,
        )
        clf.fit(X_tr, y[tr_i], X_val=X_va, y_val=y[va_i], cat_col_names=cat_cols)
        b_shift = calibrate_bias_on_train(safe_logit(clf.predict_proba(X_tr)[:, 1]), float(y[tr_i].mean()))
        oof_rm[va_i] = sigmoid(safe_logit(clf.predict_proba(X_va)[:, 1]) + b_shift)
        tf_rm[k] = sigmoid(safe_logit(clf.predict_proba(X_te)[:, 1]) + b_shift)
        del clf
        torch.cuda.empty_cache()
        print(f"  [RealMLP] Kat {k:02d}: AUC={roc_auc_score(y[va_i], oof_rm[va_i]):.6f} | mean={oof_rm[va_i].mean():.5f} | {time.time()-tk:.1f}s")
    print(f">>> [10f_realmlp_full51] OOF AUC={roc_auc_score(y, oof_rm):.6f} | AP={average_precision_score(y, oof_rm):.6f} | {time.time()-t0:.1f}s")
    np.save(OUT_DIR / "oof_10f_realmlp.npy", oof_rm)
    np.save(OUT_DIR / "tf_10f_realmlp.npy", tf_rm)
"""),

    md("## 6) Model Ailesi #6 — `10-Fold TabM-PLE GPU (full51, k=32, kalibreli)`"),
    code("""
import tabm
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import QuantileTransformer
from rtdl_num_embeddings import PiecewiseLinearEmbeddings, compute_bins

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if (OUT_DIR / "oof_10f_tabm.npy").exists():
    oof_tm = np.load(OUT_DIR / "oof_10f_tabm.npy")
    tf_tm = np.load(OUT_DIR / "tf_10f_tabm.npy")
    print(f"[TabM] Önbellekten yüklendi: AUC={roc_auc_score(y, oof_tm):.6f}")
else:
    t0 = time.time()
    skew_cols = ["amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km", "cvv_retry_count", "prior_disputes"]
    cat_plus_bool = cat_cols + bool_cols
    cat_tr_arr = np.zeros((len(train), len(cat_plus_bool)), dtype=np.int64)
    cat_te_arr = np.zeros((len(test), len(cat_plus_bool)), dtype=np.int64)
    cat_cards = []
    for ci, c in enumerate(cat_plus_bool):
        if c in bool_cols:
            cat_tr_arr[:, ci] = train[c].astype(np.int64).values
            cat_te_arr[:, ci] = test[c].astype(np.int64).values
            cat_cards.append(2)
        else:
            cats = sorted(train[c].unique().tolist())
            cmap = {v: i for i, v in enumerate(cats)}
            cat_tr_arr[:, ci] = train[c].map(cmap).values
            cat_te_arr[:, ci] = test[c].map(cmap).values
            cat_cards.append(len(cats))

    raw_num_tr = train[num_cols].astype(np.float32).copy()
    raw_num_te = test[num_cols].astype(np.float32).copy()
    for c in skew_cols:
        raw_num_tr[f"log_{c}"] = np.log1p(np.maximum(raw_num_tr[c].values, 0.0))
        raw_num_te[f"log_{c}"] = np.log1p(np.maximum(raw_num_te[c].values, 0.0))

    @torch.no_grad()
    def pred_logits(model, loader):
        model.eval()
        outs = []
        for batch in loader:
            xn, xc = batch[0].to(DEVICE, non_blocking=True), batch[1].to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                outs.append(model(xn, xc).squeeze(-1).mean(dim=1).float().cpu().numpy())
        return np.concatenate(outs)

    oof_tm = np.zeros(len(y), dtype=np.float64)
    tf_tm = np.zeros((N_FOLDS, len(test)), dtype=np.float64)

    for k in range(N_FOLDS):
        tk = time.time()
        torch.manual_seed(42 + k); np.random.seed(42 + k)
        tr_i, va_i, tr_te, va_te, te_te = fold_te_cache[k]
        Xn_tr = np.hstack([raw_num_tr.iloc[tr_i].values, safe_logit(tr_te.values)]).astype(np.float32)
        Xn_va = np.hstack([raw_num_tr.iloc[va_i].values, safe_logit(va_te.values)]).astype(np.float32)
        Xn_te = np.hstack([raw_num_te.values, safe_logit(te_te.values)]).astype(np.float32)

        qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=42 + k)
        Xn_tr = np.clip(qt.fit_transform(Xn_tr), -5.0, 5.0).astype(np.float32)
        Xn_va = np.clip(qt.transform(Xn_va), -5.0, 5.0).astype(np.float32)
        Xn_te = np.clip(qt.transform(Xn_te), -5.0, 5.0).astype(np.float32)

        bins = compute_bins(torch.from_numpy(Xn_tr), n_bins=32)
        num_emb = PiecewiseLinearEmbeddings(bins, d_embedding=16, activation=False, version="B")
        model = tabm.TabM.make(
            n_num_features=Xn_tr.shape[1], cat_cardinalities=cat_cards, d_out=1,
            num_embeddings=num_emb, k=32, n_blocks=3, d_block=384, dropout=0.15,
        ).to(DEVICE)

        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=5e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=26, eta_min=1e-5)
        loss_fn = nn.BCEWithLogitsLoss()
        scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

        tr_loader = DataLoader(TensorDataset(torch.from_numpy(Xn_tr), torch.from_numpy(cat_tr_arr[tr_i]), torch.from_numpy(y[tr_i].astype(np.float32))), batch_size=2048, shuffle=True, num_workers=2, pin_memory=True)
        tr_ev_loader = DataLoader(TensorDataset(torch.from_numpy(Xn_tr), torch.from_numpy(cat_tr_arr[tr_i])), batch_size=4096, shuffle=False, num_workers=2, pin_memory=True)
        va_loader = DataLoader(TensorDataset(torch.from_numpy(Xn_va), torch.from_numpy(cat_tr_arr[va_i])), batch_size=4096, shuffle=False, num_workers=2, pin_memory=True)
        te_loader = DataLoader(TensorDataset(torch.from_numpy(Xn_te), torch.from_numpy(cat_te_arr)), batch_size=4096, shuffle=False, num_workers=2, pin_memory=True)

        best_bce, best_state, wait = 1e9, None, 0
        y_va_f = y[va_i].astype(np.float64)
        for ep in range(26):
            model.train()
            for xn, xc, yb in tr_loader:
                xn, xc, yb = xn.to(DEVICE, non_blocking=True), xc.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                    z = model(xn, xc).squeeze(-1)
                    loss = loss_fn(z, yb.unsqueeze(1).expand_as(z))
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            sched.step()
            vz = pred_logits(model, va_loader)
            vp = np.clip(sigmoid(vz), 1e-7, 1 - 1e-7)
            bce = float(-np.mean(y_va_f * np.log(vp) + (1.0 - y_va_f) * np.log(1.0 - vp)))
            if bce < best_bce:
                best_bce = bce
                best_state = {kk: vv.cpu().clone() for kk, vv in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= 6:
                    break

        model.load_state_dict(best_state)
        b_shift = calibrate_bias_on_train(pred_logits(model, tr_ev_loader), float(y[tr_i].mean()))
        oof_tm[va_i] = sigmoid(pred_logits(model, va_loader) + b_shift)
        tf_tm[k] = sigmoid(pred_logits(model, te_loader) + b_shift)
        del model, best_state; torch.cuda.empty_cache(); gc.collect()
        print(f"  [TabM] Kat {k:02d}: AUC={roc_auc_score(y[va_i], oof_tm[va_i]):.6f} | mean={oof_tm[va_i].mean():.5f} | {time.time()-tk:.1f}s")

    print(f">>> [10f_tabm_full51] OOF AUC={roc_auc_score(y, oof_tm):.6f} | AP={average_precision_score(y, oof_tm):.6f} | {time.time()-t0:.1f}s")
    np.save(OUT_DIR / "oof_10f_tabm.npy", oof_tm)
    np.save(OUT_DIR / "tf_10f_tabm.npy", tf_tm)
"""),

    md("## 7) 10-Fold `full51` 6-Aile Süper Öğretmen Özeti + Temiz L1 Submission"),
    code("""
names = ["lgb", "xgb", "cat", "logreg", "realmlp", "tabm"]
oofs = {n: np.load(OUT_DIR / f"oof_10f_{n}.npy") for n in names}
tfs = {n: np.load(OUT_DIR / f"tf_10f_{n}.npy") for n in names}

print("=== 10-FOLD full51 6-AİLE L1 LİDERLİK TABLOSU ===")
for n in names:
    print(f"  10f_{n:8s} | OOF AUC={roc_auc_score(y, oofs[n]):.6f} | AP={average_precision_score(y, oofs[n]):.6f} | mean={oofs[n].mean():.5f}")

# 0-parametreli 6-aile eşit logit Süper Öğretmen (hem OOF hem kat-bazlı test!)
z_teacher_oof = np.mean([safe_logit(oofs[n]) for n in names], axis=0)
z_teacher_tf = np.mean([safe_logit(tfs[n]) for n in names], axis=0)  # (10, 299984) -> kat-bazlı sıfır sızıntı!
p_teacher_oof = sigmoid(z_teacher_oof)
p_teacher_tf = sigmoid(z_teacher_tf)
p_teacher_test_mean = sigmoid(z_teacher_tf.mean(axis=0))

print(f"\\n>>> [10-FOLD full51 6-AİLE SÜPER ÖĞRETMEN] OOF AUC={roc_auc_score(y, p_teacher_oof):.6f} | AP={average_precision_score(y, p_teacher_oof):.6f}")
np.save(OUT_DIR / "teacher_10f_oof.npy", p_teacher_oof)
np.save(OUT_DIR / "teacher_10f_test_folds.npy", p_teacher_tf)
np.save(OUT_DIR / "teacher_10f_test_mean.npy", p_teacher_test_mean)

sub_l1 = pd.DataFrame({"id": test_ids, "is_fraud": p_teacher_test_mean})
sub_l1_path = OUT_DIR / "sub_10fold_full51_clean_l1_super6.csv"
sub_l1.to_csv(sub_l1_path, index=False)
print("Temiz L1 submission kaydedildi:", sub_l1_path, "| mean:", p_teacher_test_mean.mean())
print("\\nDEFTER 3A TAMAMLANDI! Şimdi Defter 3B'yi (10-Fold 3-Aile Damıtma v3) çalıştırabilirsin!")
"""),
]

# =============================================================================
# DEFTER 3B: 10-FOLD full51 — 3-AİLE DAMITMA v3 (LGBM-PL + XGB-PL + CATBOOST-PL)
# =============================================================================
cells_3b = [
    md("""
# Kaggle S6E11 — Colab Pro GPU Defter 3B: **10-Fold `%100 full51` 3-Aile Damıtma v3 (`LGBM-PL` + `XGB-PL` + `CatBoost-PL`)**

Bu defter Defter 3A'nın Google Drive'a (`s6e11_10fold_full51/`) kaydettiği **10-Fold `full51` 6-Aile Süper Öğretmeni** okur ve 3 farklı saf GBDT geometrisine damıtır (`[D5][K7]`):
1. **`10-Fold LGBM-PL v3`** (`cross_entropy`, `max_depth=2`, 2-seed/kat = 20 model)
2. **`10-Fold XGB-PL v3`** (`reg:logistic`, `max_depth=2`, `max_bin=512`, GPU `hist`, 2-seed/kat = 20 model)
3. **`10-Fold CatBoost-PL v3`** (`CrossEntropy`, `depth=3`, simetrik ağaçlar, GPU, 2-seed/kat = 20 model) ← **YENİ 3. SAF ÖĞRENCİ!**

**Altın Sızıntısızlık Yükseltmesi:** Her `k` katında test pseudo-etiketleri için yalnız `folds != k` ile eğitilmiş **`teacher_10f_test_folds[k]`** kullanılır → yerel CV'de dahi **%100.00 sıfır sızıntı!**
"""),

    code("!pip install -q lightgbm xgboost catboost"),
    code(SHARED_SETUP),
    code(SHARED_TOKEN27),

    code("""
# Defter 3A'nın ürettiği 10-Fold full51 Süper Öğretmeni yükle!
p_teacher_oof = np.load(OUT_DIR / "teacher_10f_oof.npy")
p_teacher_tf = np.load(OUT_DIR / "teacher_10f_test_folds.npy")  # (10, 299984)
p_teacher_test_mean = np.load(OUT_DIR / "teacher_10f_test_mean.npy")

print(f"Yüklenen 10-Fold Süper Öğretmen: OOF AUC={roc_auc_score(y, p_teacher_oof):.6f} | AP={average_precision_score(y, p_teacher_oof):.6f}")

# Pseudo-label ağırlığı: Yerel full51 taramamızda w=0.85, w=0.50'yi +0.00029 AUC geçti!
W_PSEUDO = 0.85
SEEDS = [42, 2026]
"""),

    md("## 1) 10-Fold `full51` 3-Aile Damıtma Döngüsü (`LGBM-PL` + `XGB-PL` + `CatBoost-PL`)"),
    code("""
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoost, Pool

X_gb_base = train[features].copy()
Xt_gb_base = test[features].copy()
for c in cat_cols:
    X_gb_base[c] = X_gb_base[c].astype("category")
    Xt_gb_base[c] = pd.Categorical(Xt_gb_base[c], categories=X_gb_base[c].cat.categories)

X_cb_base = train[features].copy()
Xt_cb_base = test[features].copy()
for c in cat_cols:
    X_cb_base[c] = X_cb_base[c].astype(str)
    Xt_cb_base[c] = Xt_cb_base[c].astype(str)
for c in bool_cols:
    X_cb_base[c] = X_cb_base[c].astype(np.int8)
    Xt_cb_base[c] = Xt_cb_base[c].astype(np.int8)

oof_lgb_pl = np.zeros(len(y), dtype=np.float64)
pred_lgb_pl = np.zeros(len(test), dtype=np.float64)
oof_xgb_pl = np.zeros(len(y), dtype=np.float64)
pred_xgb_pl = np.zeros(len(test), dtype=np.float64)
oof_cat_pl = np.zeros(len(y), dtype=np.float64)
pred_cat_pl = np.zeros(len(test), dtype=np.float64)

t_all = time.time()
for k in range(N_FOLDS):
    tk = time.time()
    tr_i, va_i, tr_te, va_te, te_te = fold_te_cache[k]

    # Kat-bazlı %100 sıfır-sızıntı yumuşak hedefler:
    # X_train (gerçek y, w=1.0) + X_val (teacher_oof[va_i], w=W_PSEUDO) + X_test (teacher_tf[k], w=W_PSEUDO)
    y_pl = np.concatenate([
        y[tr_i].astype(np.float64),
        p_teacher_oof[va_i],
        p_teacher_tf[k],
    ])
    w_pl = np.concatenate([
        np.ones(len(tr_i), dtype=np.float32),
        np.full(len(va_i) + len(test), W_PSEUDO, dtype=np.float32),
    ])

    # --- LGBM & XGB matrisleri ---
    X_tr_g = pd.concat([X_gb_base.iloc[tr_i].reset_index(drop=True), tr_te], axis=1)
    X_va_g = pd.concat([X_gb_base.iloc[va_i].reset_index(drop=True), va_te], axis=1)
    X_te_g = pd.concat([Xt_gb_base.reset_index(drop=True), te_te], axis=1)
    X_pl_g = pd.concat([X_tr_g, X_va_g, X_te_g], ignore_index=True)

    # 1) LGBM-PL (2-seed)
    dtrain = lgb.Dataset(X_pl_g, label=y_pl, weight=w_pl)
    va_lz, te_lz = np.zeros(len(va_i)), np.zeros(len(test))
    for s in SEEDS:
        bst = lgb.train(
            dict(objective="cross_entropy", learning_rate=0.04, max_depth=2, num_leaves=4,
                 min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                 reg_alpha=0.01, reg_lambda=0.1, max_bin=255, n_jobs=-1, seed=s + k, verbose=-1),
            dtrain, num_boost_round=2600,
        )
        va_lz += safe_logit(bst.predict(X_va_g)) / len(SEEDS)
        te_lz += safe_logit(bst.predict(X_te_g)) / len(SEEDS)
    oof_lgb_pl[va_i] = sigmoid(va_lz)
    pred_lgb_pl += sigmoid(te_lz) / N_FOLDS

    # 2) XGB-PL GPU hist (2-seed)
    va_xz, te_xz = np.zeros(len(va_i)), np.zeros(len(test))
    for s in SEEDS:
        xm = xgb.XGBRegressor(
            objective="reg:logistic", tree_method="hist", device="cuda", enable_categorical=True,
            n_estimators=2300, learning_rate=0.04, max_depth=2,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=15.0,
            reg_alpha=0.1, reg_lambda=3.0, max_bin=512, random_state=s + k,
        )
        xm.fit(X_pl_g, y_pl, sample_weight=w_pl, verbose=False)
        va_xz += safe_logit(xm.predict(X_va_g)) / len(SEEDS)
        te_xz += safe_logit(xm.predict(X_te_g)) / len(SEEDS)
    oof_xgb_pl[va_i] = sigmoid(va_xz)
    pred_xgb_pl += sigmoid(te_xz) / N_FOLDS
    del X_pl_g, X_tr_g, X_va_g, X_te_g, dtrain
    gc.collect()

    # 3) CatBoost-PL GPU CrossEntropy (2-seed, simetrik ağaç!)
    X_tr_c = pd.concat([X_cb_base.iloc[tr_i].reset_index(drop=True), tr_te], axis=1)
    X_va_c = pd.concat([X_cb_base.iloc[va_i].reset_index(drop=True), va_te], axis=1)
    X_te_c = pd.concat([Xt_cb_base.reset_index(drop=True), te_te], axis=1)
    X_pl_c = pd.concat([X_tr_c, X_va_c, X_te_c], ignore_index=True)

    pl_pool = Pool(X_pl_c, label=y_pl, weight=w_pl, cat_features=cat_cols)
    va_pool = Pool(X_va_c, cat_features=cat_cols)
    te_pool = Pool(X_te_c, cat_features=cat_cols)
    va_cz, te_cz = np.zeros(len(va_i)), np.zeros(len(test))
    for s in SEEDS:
        cb = CatBoost(dict(
            loss_function="CrossEntropy", task_type="GPU",
            iterations=3500, learning_rate=0.04, depth=3, l2_leaf_reg=5.0,
            random_seed=s + k, verbose=False,
        ))
        cb.fit(pl_pool, verbose=False)
        va_cz += safe_logit(cb.predict(va_pool, prediction_type="Probability")[:, 1]) / len(SEEDS)
        te_cz += safe_logit(cb.predict(te_pool, prediction_type="Probability")[:, 1]) / len(SEEDS)
    oof_cat_pl[va_i] = sigmoid(va_cz)
    pred_cat_pl += sigmoid(te_cz) / N_FOLDS
    del X_pl_c, X_tr_c, X_va_c, X_te_c, pl_pool
    torch.cuda.empty_cache(); gc.collect()

    print(
        f"  Kat {k:02d}/10: LGBM-PL={roc_auc_score(y[va_i], oof_lgb_pl[va_i]):.6f} | "
        f"XGB-PL={roc_auc_score(y[va_i], oof_xgb_pl[va_i]):.6f} | "
        f"Cat-PL={roc_auc_score(y[va_i], oof_cat_pl[va_i]):.6f} | {time.time()-tk:.1f}s"
    )

print(f"\\n>>> [10f_lgb_pl_v3] OOF AUC={roc_auc_score(y, oof_lgb_pl):.6f} | AP={average_precision_score(y, oof_lgb_pl):.6f}")
print(f">>> [10f_xgb_pl_v3] OOF AUC={roc_auc_score(y, oof_xgb_pl):.6f} | AP={average_precision_score(y, oof_xgb_pl):.6f}")
print(f">>> [10f_cat_pl_v3] OOF AUC={roc_auc_score(y, oof_cat_pl):.6f} | AP={average_precision_score(y, oof_cat_pl):.6f}")
print(f"Toplam süre: {(time.time()-t_all)/60:.1f} dk")

np.save(OUT_DIR / "oof_10f_lgb_pl_v3.npy", oof_lgb_pl)
np.save(OUT_DIR / "pred_10f_lgb_pl_v3.npy", pred_lgb_pl)
np.save(OUT_DIR / "oof_10f_xgb_pl_v3.npy", oof_xgb_pl)
np.save(OUT_DIR / "pred_10f_xgb_pl_v3.npy", pred_xgb_pl)
np.save(OUT_DIR / "oof_10f_cat_pl_v3.npy", oof_cat_pl)
np.save(OUT_DIR / "pred_10f_cat_pl_v3.npy", pred_cat_pl)
"""),

    md("## 2) Final 10-Fold `full51` Damıtma v3 Karışımları & 1-Tıkla `.zip` İndirme"),
    code("""
zl, pl = safe_logit(oof_lgb_pl), safe_logit(pred_lgb_pl)
zx, px = safe_logit(oof_xgb_pl), safe_logit(pred_xgb_pl)
zc, pc = safe_logit(oof_cat_pl), safe_logit(pred_cat_pl)

z_tm = safe_logit(np.load(OUT_DIR / "oof_10f_tabm.npy"))
t_tm = safe_logit(np.load(OUT_DIR / "tf_10f_tabm.npy")).mean(axis=0)
z_rm = safe_logit(np.load(OUT_DIR / "oof_10f_realmlp.npy"))
t_rm = safe_logit(np.load(OUT_DIR / "tf_10f_realmlp.npy")).mean(axis=0)
z_lr = safe_logit(np.load(OUT_DIR / "oof_10f_logreg.npy"))
t_lr = safe_logit(np.load(OUT_DIR / "tf_10f_logreg.npy")).mean(axis=0)

combos = {
    "sub_10fold_full51_distill3_lgb_xgb_5050.csv": (
        sigmoid(0.50 * zl + 0.50 * zx),
        sigmoid(0.50 * pl + 0.50 * px),
    ),
    "sub_10fold_full51_distill3_lgb_xgb_cat.csv": (
        sigmoid(0.40 * zl + 0.40 * zx + 0.20 * zc),
        sigmoid(0.40 * pl + 0.40 * px + 0.20 * pc),
    ),
    "sub_10fold_full51_distill3_super6_blend.csv": (
        sigmoid(0.30 * zl + 0.30 * zx + 0.15 * zc + 0.10 * z_tm + 0.08 * z_rm + 0.07 * z_lr),
        sigmoid(0.30 * pl + 0.30 * px + 0.15 * pc + 0.10 * t_tm + 0.08 * t_rm + 0.07 * t_lr),
    ),
}

print("=== FINAL 10-FOLD full51 DAMITMA v3 TABLOSU (SIFIR SIZINTI CV!) ===")
saved_csvs = []
for fname, (po, pt) in combos.items():
    print(f"  {fname:46s} | AUC={roc_auc_score(y, po):.6f} | AP={average_precision_score(y, po):.6f} | mean={pt.mean():.5f}")
    out_csv = OUT_DIR / fname
    pd.DataFrame({"id": test_ids, "is_fraud": pt}).to_csv(out_csv, index=False)
    saved_csvs.append(out_csv)

# Tüm CSV ve ana OOF/pred dosyalarını tek .zip'te indir
zip_path = Path("/content/s6e11_10fold_full51_v3_submissions.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for fp in saved_csvs + [OUT_DIR / "sub_10fold_full51_clean_l1_super6.csv"]:
        if fp.exists():
            zf.write(fp, arcname=fp.name)
    for npy in ["oof_10f_lgb_pl_v3.npy", "pred_10f_lgb_pl_v3.npy", "oof_10f_xgb_pl_v3.npy", "pred_10f_xgb_pl_v3.npy", "oof_10f_cat_pl_v3.npy", "pred_10f_cat_pl_v3.npy"]:
        p = OUT_DIR / npy
        if p.exists():
            zf.write(p, arcname=p.name)

print("Zip hazır:", zip_path)
from google.colab import files
files.download(str(zip_path))
"""),
]

write_nb(OUT_DIR / "s6e11_colab_3A_10fold_full51_l1_models.ipynb", cells_3a)
write_nb(OUT_DIR / "s6e11_colab_3B_10fold_full51_distill_v3.ipynb", cells_3b)
