"""Colab Pro GPU v2 (RealMLP use_ls=False + TabM-PLE Kalibreli 2-Seed + Adım 6 Budanmış 41 Özellik)."""
import json
from pathlib import Path

OUT_PATH = Path(r"<LOCAL_PATH>")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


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


cells = [
    md("""
# Kaggle Playground S6E11 — Colab Pro GPU v2: Düzeltilmiş `RealMLP` (`use_ls=False`) + Kalibreli `TabM`

### v1 Teşhisinden Öğrenilen 2 Büyük Düzeltme:
1. **`RealMLP` v1 (`0.9315`) → v2 (`use_ls=False`!):** `RealMLP_TD_Classifier` varsayılan olarak **Label Smoothing (`ls_eps=0.1`)** açtığı için `y=0` hedefini `0.05`'e çekti (%1.67 fraud verisinde 3 kat gürültü tabanı oluşturdu!). **`use_ls=False`** ile taban çökmesi kalkıyor ve RealMLP gerçek gücüne çıkıyor!
2. **`TabM` v1 (`Kat ort. 0.95014` ama birleşik `0.94766`!):** TabM zaten kat içinde **0.95014** vurdu (Kat 2: **0.95524 / AP 0.54585!**) ama AUC'a göre erken durdurmada kat ortalamaları kaydı (`0.0112` vs `0.0202`). v2'de **sıfır sızıntılı `X_train` bias hizalaması (`mean = 0.0167`) + 2-seed/kat + Adım 6 budanmış 41 temiz özellik** ile doğrudan **0.9505+** hedefliyoruz!

Drive'daki `s6e11_data` klasörün zaten hazır olduğu için doğrudan **A100/L4 GPU + Yüksek RAM** ile `Ctrl+F9` yapabilirsin!
"""),

    code("""
!pip install -q pytabkit tabm rtdl_num_embeddings

import os, gc, time, zipfile, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from scipy.optimize import brentq
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer, RobustScaler, StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
"""),

    code("""
from google.colab import drive
drive.mount("/content/drive")

DATA_DIR = Path("/content/drive/MyDrive/s6e11_data")
OUT_DIR = Path("/content/drive/MyDrive/s6e11_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
orig = pd.read_csv(DATA_DIR / "credit_card_fraud_2026.csv")
y = train["is_fraud"].astype(int).values

EXPECTED_FIRST20 = [0, 3, 3, 3, 4, 2, 3, 0, 3, 4, 4, 4, 3, 3, 0, 4, 2, 2, 0, 3]
if (DATA_DIR / "folds.npy").exists():
    folds = np.load(DATA_DIR / "folds.npy")
else:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = np.zeros(len(train), dtype=np.int32)
    for k, (_, va_i) in enumerate(skf.split(train, y)):
        folds[va_i] = k

assert len(folds) == 699960 and folds[:20].tolist() == EXPECTED_FIRST20, "Fold parmak izi uyuşmadı!"
print("FOLD PARMAK İZİ %100 DOĞRULANDI! Train:", train.shape, "| Test:", test.shape)
"""),

    code("""
# 3) 27 GPT-2 Token Parçası Nested 5-Kat Logit-TE + Adım 6 Budama Listesi [FS]
EXACT7 = [
    "merchant_risk_score", "velocity_score", "customer_age",
    "amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"
]
FLOAT6 = [
    "merchant_risk_score", "velocity_score", "amount_usd",
    "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"
]

# Adım 6 OOF Permütasyon Denetiminde gürültü olduğu kanıtlanan 10 sütun
DROP_BOT10_RAW = {"time_of_day_hour", "day_of_week", "distance_from_home_km", "card_age_months", "account_balance_usd"}
DROP_BOT10_TE = {
    "lte_int_distance_from_home_km", "lte_div100_account_balance_usd",
    "lte_frac_velocity_score", "lte_frac_merchant_risk_score", "lte_account_balance_usd",
}

def safe_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))

def calibrate_bias_on_train(tr_logits: np.ndarray, target_mean: float) -> float:
    \"\"\"Sıfır sızıntı: Yalnız eğitim katı logitlerinin ortalama olasılığını y_tr.mean() değerine hizalar.\"\"\"
    def f(b):
        return float(np.mean(1.0 / (1.0 + np.exp(-np.clip(tr_logits + b, -30, 30))))) - target_mean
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
        cname = f"lte_{col}"
        if cname in DROP_BOT10_TE:
            continue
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
        tr_d[cname] = safe_logit((oof_sum + smooth * prior) / (oof_cnt + smooth)).astype(np.float32)
        va_d[cname] = safe_logit((va_sum + smooth * prior) / (va_cnt + smooth)).astype(np.float32)
        te_d[cname] = safe_logit((te_sum + smooth * prior) / (te_cnt + smooth)).astype(np.float32)
    return pd.DataFrame(tr_d), pd.DataFrame(va_d), pd.DataFrame(te_d)

t0 = time.time()
all_raw = [c for c in train.columns if c not in ("id", "is_fraud")]
features = [c for c in all_raw if c not in DROP_BOT10_RAW]
cat_cols = [c for c in features if train[c].dtype == "object"]
bool_cols = [c for c in features if train[c].dtype == "bool"]
num_cols = [c for c in features if c not in cat_cols and c not in bool_cols]

k_tr = build_token27_keys(train, orig)
k_te = build_token27_keys(test, orig)

fold_te_cache = []
for k in range(5):
    tr_i = np.where(folds != k)[0]
    va_i = np.where(folds == k)[0]
    tr_te, va_te, te_te = compute_fold_nested_te(k_tr, k_te, y, tr_i, va_i, smooth=20.0, seed=42 + k)
    fold_te_cache.append((tr_i, va_i, tr_te, va_te, te_te))
    print(f"  Kat {k} Budanmış 41-Özellik Logit-TE hazır ({len(features)}+{tr_te.shape[1]}={len(features)+tr_te.shape[1]}) | {time.time()-t0:.1f}s")
"""),

    md("""
## 4) Model Ailesi #6A (v2) — `RealMLP_TD_Classifier` (`use_ls=False` + `ls_eps=0.0`!)
Label smoothing tamamen kapatıldı (`use_ls=False, ls_eps=0.0`), böylece `%1.67`'lik dengesiz fraud kuyruğunda olasılıklar `0.00001`–`0.999` aralığında tertemiz sıralanacak!
"""),

    code("""
from pytabkit import RealMLP_TD_Classifier

X_rm_base = train[features].copy()
Xt_rm_base = test[features].copy()
for c in cat_cols:
    X_rm_base[c] = X_rm_base[c].astype("category")
    Xt_rm_base[c] = pd.Categorical(Xt_rm_base[c], categories=X_rm_base[c].cat.categories)
for c in bool_cols + num_cols:
    X_rm_base[c] = X_rm_base[c].astype(np.float32)
    Xt_rm_base[c] = Xt_rm_base[c].astype(np.float32)

oof_realmlp = np.zeros(len(train), dtype=np.float64)
pred_realmlp = np.zeros(len(test), dtype=np.float64)
SEEDS_REALMLP = [42, 2026]

for k in range(5):
    tk = time.time()
    tr_i, va_i, tr_te, va_te, te_te = fold_te_cache[k]
    X_tr = pd.concat([X_rm_base.iloc[tr_i].reset_index(drop=True), tr_te], axis=1)
    X_va = pd.concat([X_rm_base.iloc[va_i].reset_index(drop=True), va_te], axis=1)
    X_te = pd.concat([Xt_rm_base.reset_index(drop=True), te_te], axis=1)

    va_logits_acc = np.zeros(len(va_i), dtype=np.float64)
    te_logits_acc = np.zeros(len(test), dtype=np.float64)

    for s in SEEDS_REALMLP:
        clf = RealMLP_TD_Classifier(
            device="cuda",
            random_state=s + k,
            n_cv=1,
            n_refit=0,
            n_epochs=80,
            batch_size=2048,
            lr=0.04,
            use_ls=False,
            ls_eps=0.0,
            val_metric_name="cross_entropy",
            verbosity=0,
        )
        clf.fit(X_tr, y[tr_i], X_val=X_va, y_val=y[va_i], cat_col_names=cat_cols)
        # Logit uzayında ortala + X_train üzerinde sıfır-sızıntılı bias hizalama
        p_tr_s = clf.predict_proba(X_tr)[:, 1]
        p_va_s = clf.predict_proba(X_va)[:, 1]
        p_te_s = clf.predict_proba(X_te)[:, 1]
        b_shift = calibrate_bias_on_train(safe_logit(p_tr_s), float(y[tr_i].mean()))
        va_logits_acc += (safe_logit(p_va_s) + b_shift) / len(SEEDS_REALMLP)
        te_logits_acc += (safe_logit(p_te_s) + b_shift) / len(SEEDS_REALMLP)
        del clf
        torch.cuda.empty_cache()

    va_fold_p = 1.0 / (1.0 + np.exp(-np.clip(va_logits_acc, -30, 30)))
    te_fold_p = 1.0 / (1.0 + np.exp(-np.clip(te_logits_acc, -30, 30)))
    oof_realmlp[va_i] = va_fold_p
    pred_realmlp += te_fold_p / 5.0
    print(f"[RealMLP-v2] Kat {k}: AUC={roc_auc_score(y[va_i], va_fold_p):.6f} | AP={average_precision_score(y[va_i], va_fold_p):.6f} | mean={va_fold_p.mean():.5f} | {time.time()-tk:.1f}s")

print(f"\\n>>> [realmlp_pruned41_v2] 5-Fold OOF AUC = {roc_auc_score(y, oof_realmlp):.6f} | AP = {average_precision_score(y, oof_realmlp):.6f}")
np.save(OUT_DIR / "train_oof_realmlp_pruned41_v2.npy", oof_realmlp)
np.save(OUT_DIR / "test_preds_realmlp_pruned41_v2.npy", pred_realmlp)
"""),

    md("""
## 5) Model Ailesi #6B (v2) — `TabM` + `PLE` (Kalibreli + 2-Seed/Kat + Logit Ortalama + Budanmış 41 Özellik)
v1'de kat içi **0.95014** vuran `TabM`'i şu 4 iyileştirmeyle yükseltiyoruz:
1. Budanmış 41 temiz özellik (gürültüsüz PLE binleri),
2. `k=32` başlıkta **logit ortalaması** + erken durdurma (`val_bce` ile kalibreli seçim) + **`X_train` bias hizalaması** (kat kayması sıfır!),
3. **2-seed/kat** ortalama ile varyans düşüşü!
"""),

    code("""
import tabm
from rtdl_num_embeddings import PiecewiseLinearEmbeddings, compute_bins

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SKEW_COLS = [c for c in ["amount_usd", "cvv_retry_count", "prior_disputes", "hours_since_last_txn"] if c in num_cols]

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
for c in SKEW_COLS:
    raw_num_tr[f"log_{c}"] = np.log1p(np.maximum(raw_num_tr[c].values, 0.0))
    raw_num_te[f"log_{c}"] = np.log1p(np.maximum(raw_num_te[c].values, 0.0))

oof_tabm = np.zeros(len(train), dtype=np.float64)
pred_tabm = np.zeros(len(test), dtype=np.float64)

K_HEADS = 32
EPOCHS_TABM = 28
BATCH_SIZE = 2048
SEEDS_TABM = [42, 2026]

@torch.no_grad()
def predict_logits(model, loader):
    model.eval()
    outs = []
    for batch in loader:
        xb_num = batch[0].to(DEVICE, non_blocking=True)
        xb_cat = batch[1].to(DEVICE, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            logits = model(xb_num, xb_cat).squeeze(-1).mean(dim=1)  # k=32 başlık logit ortalaması
        outs.append(logits.float().cpu().numpy())
    return np.concatenate(outs)

for k in range(5):
    tk = time.time()
    tr_i, va_i, tr_te, va_te, te_te = fold_te_cache[k]

    X_num_tr = np.hstack([raw_num_tr.iloc[tr_i].values, tr_te.values]).astype(np.float32)
    X_num_va = np.hstack([raw_num_tr.iloc[va_i].values, va_te.values]).astype(np.float32)
    X_num_te = np.hstack([raw_num_te.values, te_te.values]).astype(np.float32)

    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=42 + k)
    X_num_tr = np.clip(qt.fit_transform(X_num_tr), -5.0, 5.0).astype(np.float32)
    X_num_va = np.clip(qt.transform(X_num_va), -5.0, 5.0).astype(np.float32)
    X_num_te = np.clip(qt.transform(X_num_te), -5.0, 5.0).astype(np.float32)

    X_cat_tr, X_cat_va, X_cat_te = cat_tr_arr[tr_i], cat_tr_arr[va_i], cat_te_arr
    bins = compute_bins(torch.from_numpy(X_num_tr), n_bins=32)

    tr_ds = TensorDataset(torch.from_numpy(X_num_tr), torch.from_numpy(X_cat_tr), torch.from_numpy(y[tr_i].astype(np.float32)))
    tr_eval_ds = TensorDataset(torch.from_numpy(X_num_tr), torch.from_numpy(X_cat_tr))
    va_ds = TensorDataset(torch.from_numpy(X_num_va), torch.from_numpy(X_cat_va))
    te_ds = TensorDataset(torch.from_numpy(X_num_te), torch.from_numpy(X_cat_te))

    tr_eval_loader = DataLoader(tr_eval_ds, batch_size=4096, shuffle=False, num_workers=2, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=4096, shuffle=False, num_workers=2, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=4096, shuffle=False, num_workers=2, pin_memory=True)

    va_logits_acc = np.zeros(len(va_i), dtype=np.float64)
    te_logits_acc = np.zeros(len(test), dtype=np.float64)

    for s in SEEDS_TABM:
        torch.manual_seed(s + k)
        np.random.seed(s + k)
        tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False, num_workers=2, pin_memory=True)

        num_emb = PiecewiseLinearEmbeddings(bins, d_embedding=16, activation=False, version="B")
        model = tabm.TabM.make(
            n_num_features=X_num_tr.shape[1],
            cat_cardinalities=cat_cards,
            d_out=1,
            num_embeddings=num_emb,
            k=K_HEADS,
            n_blocks=3,
            d_block=384,
            dropout=0.15,
        ).to(DEVICE)

        optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_TABM, eta_min=1e-5)
        loss_fn = nn.BCEWithLogitsLoss()
        scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

        best_val_bce = 1e9
        best_state = None
        patience, wait = 6, 0
        y_va_f = y[va_i].astype(np.float64)

        for ep in range(EPOCHS_TABM):
            model.train()
            for xb_num, xb_cat, yb in tr_loader:
                xb_num = xb_num.to(DEVICE, non_blocking=True)
                xb_cat = xb_cat.to(DEVICE, non_blocking=True)
                yb = yb.to(DEVICE, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                    logits = model(xb_num, xb_cat).squeeze(-1)
                    y_rep = yb.unsqueeze(1).expand_as(logits)
                    loss = loss_fn(logits, y_rep)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            scheduler.step()

            va_z = predict_logits(model, va_loader)
            va_p_ep = np.clip(1.0 / (1.0 + np.exp(-np.clip(va_z, -30, 30))), 1e-7, 1 - 1e-7)
            val_bce = float(-np.mean(y_va_f * np.log(va_p_ep) + (1.0 - y_va_f) * np.log(1.0 - va_p_ep)))
            if val_bce < best_val_bce:
                best_val_bce = val_bce
                best_state = {kk: vv.cpu().clone() for kk, vv in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

        model.load_state_dict(best_state)
        # Sıfır sızıntılı X_train bias kalibrasyonu -> katlar arası kayma SIFIR!
        tr_z = predict_logits(model, tr_eval_loader)
        b_shift = calibrate_bias_on_train(tr_z, float(y[tr_i].mean()))
        va_z = predict_logits(model, va_loader) + b_shift
        te_z = predict_logits(model, te_loader) + b_shift
        va_logits_acc += va_z / len(SEEDS_TABM)
        te_logits_acc += te_z / len(SEEDS_TABM)

        del model, best_state
        torch.cuda.empty_cache()

    va_fold_p = 1.0 / (1.0 + np.exp(-np.clip(va_logits_acc, -30, 30)))
    te_fold_p = 1.0 / (1.0 + np.exp(-np.clip(te_logits_acc, -30, 30)))
    oof_tabm[va_i] = va_fold_p
    pred_tabm += te_fold_p / 5.0
    print(f"[TabM-v2] Kat {k}: AUC={roc_auc_score(y[va_i], va_fold_p):.6f} | AP={average_precision_score(y[va_i], va_fold_p):.6f} | mean={va_fold_p.mean():.5f} | {time.time()-tk:.1f}s")
    gc.collect()

print(f"\\n>>> [tabm_pruned41_v2] 5-Fold OOF AUC = {roc_auc_score(y, oof_tabm):.6f} | AP = {average_precision_score(y, oof_tabm):.6f}")
np.save(OUT_DIR / "train_oof_tabm_pruned41_v2.npy", oof_tabm)
np.save(OUT_DIR / "test_preds_tabm_pruned41_v2.npy", pred_tabm)
"""),

    code("""
# 6) v2 Özet ve .zip İndirme
corr = np.corrcoef(safe_logit(oof_realmlp), safe_logit(oof_tabm))[0, 1]
blend_p = 1.0 / (1.0 + np.exp(-(0.5 * safe_logit(oof_realmlp) + 0.5 * safe_logit(oof_tabm))))
print(f"RealMLP-v2 OOF AUC = {roc_auc_score(y, oof_realmlp):.6f} | AP = {average_precision_score(y, oof_realmlp):.6f}")
print(f"TabM-v2    OOF AUC = {roc_auc_score(y, oof_tabm):.6f} | AP = {average_precision_score(y, oof_tabm):.6f}")
print(f"Korelasyon (RealMLP-v2 vs TabM-v2 logit) = {corr:.5f}")
print(f"50/50 NN-v2 Blend OOF AUC = {roc_auc_score(y, blend_p):.6f} | AP = {average_precision_score(y, blend_p):.6f}")

zip_path = Path("/content/s6e11_colab_nn_v2_outputs.zip")
files_to_zip = [
    OUT_DIR / "train_oof_realmlp_pruned41_v2.npy",
    OUT_DIR / "test_preds_realmlp_pruned41_v2.npy",
    OUT_DIR / "train_oof_tabm_pruned41_v2.npy",
    OUT_DIR / "test_preds_tabm_pruned41_v2.npy",
]
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for fp in files_to_zip:
        if fp.exists():
            zf.write(fp, arcname=fp.name)
print("Zip hazır:", zip_path)

from google.colab import files
files.download(str(zip_path))
"""),
]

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

with open(OUT_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=2)

print(f"v2 Notebook başarıyla oluşturuldu: {OUT_PATH} ({OUT_PATH.stat().st_size} byte)")
