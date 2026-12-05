"""Colab Pro GPU (RealMLP + TabM) için %100 geçerli .ipynb defteri üreticisi."""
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
# Kaggle Playground S6E11 — Colab Pro GPU: Büyük 6 Sinir Ağları (`RealMLP` + `TabM`)

Bu defter, yerel projemizdeki **birebir aynı 5-katlı CV bölmesi (`StratifiedKFold(5, shuffle=True, random_state=42)`)** ve **birebir aynı 27 GPT-2 Token Parçası Nested 5-Kat TE** üzerinde iki modern tablo sinir ağı ailesini eğitir (`[D2]`):
1. **Model Ailesi #6A — `RealMLP`** (`pytabkit` — RobustScale + SmoothClip + Numerical Embeddings + ScalingLayer + SWA)
2. **Model Ailesi #6B — `TabM`** (`tabm` + `PiecewiseLinearEmbeddings` — `k=32` BatchEnsemble başlığıyla tek geçişte 32-model sinir ağı topluluğu)

### Çalıştırmadan Önce (2 Dakikalık Hazırlık)
1. **Colab Runtime:** `Çalışma Zamanı → Çalışma zamanı türünü değiştir → GPU (A100 veya L4) + Yüksek RAM`.
2. **Google Drive Klasörü:** Google Drive'ında `s6e11_data` adında bir klasör aç ve içine şu 3 dosyayı (ve istersen yereldeki `folds/folds.npy` dosyasını) yükle:
   - `train.csv`
   - `test.csv`
   - `credit_card_fraud_2026.csv`
   - *(opsiyonel ama garanti)* `folds.npy`
3. Tüm hücreleri sırayla çalıştır (`Ctrl+F9`). Bittiğinde hem Drive'daki `s6e11_outputs/` klasörüne kaydedilir hem de `s6e11_colab_nn_outputs.zip` otomatik indirilir.
4. İndirdiğin `.npy` dosyalarını yereldeki `oof/` ve `preds/` klasörlerine kopyala — yerel stacker & damıtma (v2) otomatik görecektir!
"""),

    code("""
# 1) Gerekli kütüphaneler ve GPU kontrolü
!pip install -q pytabkit tabm rtdl_num_embeddings

import os, gc, time, zipfile, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.metrics import roc_auc_score, average_precision_score

print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
"""),

    code("""
# 2) Google Drive bağla, veriyi yükle ve yerel folds.npy ile %100 birebir eşleşmeyi doğrula!
from google.colab import drive
drive.mount("/content/drive")

DATA_DIR = Path("/content/drive/MyDrive/s6e11_data")
OUT_DIR = Path("/content/drive/MyDrive/s6e11_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

assert (DATA_DIR / "train.csv").exists(), f"train.csv bulunamadı: {DATA_DIR}"
assert (DATA_DIR / "test.csv").exists(), f"test.csv bulunamadı: {DATA_DIR}"
assert (DATA_DIR / "credit_card_fraud_2026.csv").exists(), f"credit_card_fraud_2026.csv bulunamadı: {DATA_DIR}"

train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
orig = pd.read_csv(DATA_DIR / "credit_card_fraud_2026.csv")
y = train["is_fraud"].astype(int).values

# Yerel folds.npy yüklendiyse onu kullan, yoksa birebir aynı StratifiedKFold'u üret ve parmak izini doğrula!
EXPECTED_FIRST20 = [0, 3, 3, 3, 4, 2, 3, 0, 3, 4, 4, 4, 3, 3, 0, 4, 2, 2, 0, 3]
if (DATA_DIR / "folds.npy").exists():
    folds = np.load(DATA_DIR / "folds.npy")
    print("Yerel folds.npy doğrudan yüklendi.")
else:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = np.zeros(len(train), dtype=np.int32)
    for k, (_, va_i) in enumerate(skf.split(train, y)):
        folds[va_i] = k
    print("StratifiedKFold(5, shuffle=True, random_state=42) üretildi.")

assert len(folds) == 699960, f"Satır sayısı uyuşmuyor: {len(folds)}"
assert folds[:20].tolist() == EXPECTED_FIRST20, (
    "DİKKAT: Fold parmak izi yerel folds.npy ile uyuşmadı! "
    "Lütfen yereldeki folds/folds.npy dosyasını Drive'daki s6e11_data/ klasörüne yükle."
)
print("FOLD PARMAK İZİ %100 DOĞRULANDI! Train:", train.shape, "| Test:", test.shape)
"""),

    code("""
# 3) Birebir aynı 27 GPT-2 Sayı Token Parçası Nested 5-Kat TE (features_token27.py ile özdeş)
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

def compute_fold_nested_te(k_tr, k_te, y, tr_i, va_i, smooth=20.0, seed=42, as_logit=True):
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
        v_tr = (oof_sum + smooth * prior) / (oof_cnt + smooth)
        v_va = (va_sum + smooth * prior) / (va_cnt + smooth)
        v_te = (te_sum + smooth * prior) / (te_cnt + smooth)
        if as_logit:
            v_tr, v_va, v_te = safe_logit(v_tr), safe_logit(v_va), safe_logit(v_te)
        prefix = "lte_" if as_logit else "te_"
        tr_d[f"{prefix}{col}"] = v_tr.astype(np.float32)
        va_d[f"{prefix}{col}"] = v_va.astype(np.float32)
        te_d[f"{prefix}{col}"] = v_te.astype(np.float32)
    return pd.DataFrame(tr_d), pd.DataFrame(va_d), pd.DataFrame(te_d)

t0 = time.time()
features = [c for c in train.columns if c not in ("id", "is_fraud")]
cat_cols = [c for c in features if train[c].dtype == "object"]
bool_cols = [c for c in features if train[c].dtype == "bool"]
num_cols = [c for c in features if c not in cat_cols and c not in bool_cols]

k_tr = build_token27_keys(train, orig)
k_te = build_token27_keys(test, orig)

# 5 katın logit(Token27-TE) matrislerini 1 kez hesaplayıp RAM'de tut (RealMLP ve TabM ortak kullanacak)
fold_te_cache = []
for k in range(5):
    tr_i = np.where(folds != k)[0]
    va_i = np.where(folds == k)[0]
    tr_te, va_te, te_te = compute_fold_nested_te(k_tr, k_te, y, tr_i, va_i, smooth=20.0, seed=42 + k, as_logit=True)
    fold_te_cache.append((tr_i, va_i, tr_te, va_te, te_te))
    print(f"  Kat {k} Token27 Logit-TE hazır ({time.time()-t0:.1f}s)")
"""),

    md("""
## 4) Model Ailesi #6A — `RealMLP` (`pytabkit` GPU)
RealMLP (`RealMLP_TD_Classifier`), tablo verileri için özel tasarlanmış **RobustScale + SmoothClip + Numerical Embeddings + ScalingLayer + CosineAnnealing + SWA** mimarisini kullanır (`[D2]`). Her katta 2 farklı seed ortalamasıyla düşük varyanslı ve çok güçlü OOF üretiyoruz.
"""),

    code("""
from pytabkit import RealMLP_TD_Classifier

X_rm_base = train[features].copy()
Xt_rm_base = test[features].copy()
for c in cat_cols:
    X_rm_base[c] = X_rm_base[c].astype("category")
    Xt_rm_base[c] = pd.Categorical(Xt_rm_base[c], categories=X_rm_base[c].cat.categories)
for c in bool_cols:
    X_rm_base[c] = X_rm_base[c].astype(np.float32)
    Xt_rm_base[c] = Xt_rm_base[c].astype(np.float32)
for c in num_cols:
    X_rm_base[c] = X_rm_base[c].astype(np.float32)
    Xt_rm_base[c] = Xt_rm_base[c].astype(np.float32)

oof_realmlp = np.zeros(len(train), dtype=np.float64)
pred_realmlp = np.zeros(len(test), dtype=np.float64)

SEEDS_REALMLP = [42, 2026]  # A100'de hızlıca 2-seed/kat; T4'te yavaşsa [42] yapabilirsin

for k in range(5):
    tk = time.time()
    tr_i, va_i, tr_te, va_te, te_te = fold_te_cache[k]
    X_tr = pd.concat([X_rm_base.iloc[tr_i].reset_index(drop=True), tr_te], axis=1)
    X_va = pd.concat([X_rm_base.iloc[va_i].reset_index(drop=True), va_te], axis=1)
    X_te = pd.concat([Xt_rm_base.reset_index(drop=True), te_te], axis=1)

    va_fold_p = np.zeros(len(va_i), dtype=np.float64)
    te_fold_p = np.zeros(len(test), dtype=np.float64)

    for s in SEEDS_REALMLP:
        clf = RealMLP_TD_Classifier(
            device="cuda",
            random_state=s + k,
            n_cv=1,
            n_refit=0,
            n_epochs=64,
            batch_size=2048,
            lr=0.04,
            val_metric_name="cross_entropy",
            verbosity=0,
        )
        clf.fit(X_tr, y[tr_i], X_val=X_va, y_val=y[va_i], cat_col_names=cat_cols)
        va_fold_p += clf.predict_proba(X_va)[:, 1] / len(SEEDS_REALMLP)
        te_fold_p += clf.predict_proba(X_te)[:, 1] / len(SEEDS_REALMLP)
        del clf
        torch.cuda.empty_cache()

    oof_realmlp[va_i] = va_fold_p
    pred_realmlp += te_fold_p / 5.0
    print(f"[RealMLP] Kat {k}: AUC={roc_auc_score(y[va_i], va_fold_p):.6f} | AP={average_precision_score(y[va_i], va_fold_p):.6f} | {time.time()-tk:.1f}s")

rm_auc = roc_auc_score(y, oof_realmlp)
rm_ap = average_precision_score(y, oof_realmlp)
print(f"\\n>>> [realmlp_token27_v1] 5-Fold OOF AUC = {rm_auc:.6f} | AP = {rm_ap:.6f}")

np.save(OUT_DIR / "train_oof_realmlp_token27_v1.npy", oof_realmlp)
np.save(OUT_DIR / "test_preds_realmlp_token27_v1.npy", pred_realmlp)
print("RealMLP OOF ve test tahminleri Drive'a kaydedildi!")
"""),

    md("""
## 5) Model Ailesi #6B — `TabM` + `PiecewiseLinearEmbeddings` (PyTorch GPU)
**TabM** (ICLR 2025, Yandex Research `[D2]`): Tek bir sinir ağı içinde `k=32` adet BatchEnsemble alt-ağı paralel eğitir + **Piecewise Linear Embeddings (PLE)** ile sürekli sayısal özelliklerde ağaç benzeri keskin eşikler öğrenir!
"""),

    code("""
import tabm
from rtdl_num_embeddings import PiecewiseLinearEmbeddings, compute_bins

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SKEW_COLS = ["account_balance_usd", "amount_usd", "cvv_retry_count", "prior_disputes", "hours_since_last_txn", "distance_from_home_km"]

# Kategorik + Bool kodlama (train+test sabit sözlük — bool'lar cardinality=2 kategorik olarak verilir!)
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

# Sayısal temel matris (çarpıklara log1p — yalnız çok-değerli sayısallar PLE'ye girer)
raw_num_tr = train[num_cols].astype(np.float32).copy()
raw_num_te = test[num_cols].astype(np.float32).copy()
for c in SKEW_COLS:
    raw_num_tr[f"log_{c}"] = np.log1p(np.maximum(raw_num_tr[c].values, 0.0))
    raw_num_te[f"log_{c}"] = np.log1p(np.maximum(raw_num_te[c].values, 0.0))

oof_tabm = np.zeros(len(train), dtype=np.float64)
pred_tabm = np.zeros(len(test), dtype=np.float64)

K_HEADS = 32
EPOCHS_TABM = 24
BATCH_SIZE = 2048

for k in range(5):
    tk = time.time()
    torch.manual_seed(42 + k)
    np.random.seed(42 + k)

    tr_i, va_i, tr_te, va_te, te_te = fold_te_cache[k]

    # Sızıntısız kat-içi sayısal ölçekleme (QuantileTransformer-Normal + StandardScaler)
    X_num_tr = np.hstack([raw_num_tr.iloc[tr_i].values, tr_te.values]).astype(np.float32)
    X_num_va = np.hstack([raw_num_tr.iloc[va_i].values, va_te.values]).astype(np.float32)
    X_num_te = np.hstack([raw_num_te.values, te_te.values]).astype(np.float32)

    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=42 + k)
    X_num_tr = np.clip(qt.fit_transform(X_num_tr), -5.0, 5.0).astype(np.float32)
    X_num_va = np.clip(qt.transform(X_num_va), -5.0, 5.0).astype(np.float32)
    X_num_te = np.clip(qt.transform(X_num_te), -5.0, 5.0).astype(np.float32)

    X_cat_tr, X_cat_va, X_cat_te = cat_tr_arr[tr_i], cat_tr_arr[va_i], cat_te_arr

    # PLE bin sınırları YALNIZ eğitim katından hesaplanır (sıfır sızıntı!)
    bins = compute_bins(torch.from_numpy(X_num_tr), n_bins=32)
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

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_TABM, eta_min=1e-5)
    loss_fn = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    tr_ds = TensorDataset(torch.from_numpy(X_num_tr), torch.from_numpy(X_cat_tr), torch.from_numpy(y[tr_i].astype(np.float32)))
    va_ds = TensorDataset(torch.from_numpy(X_num_va), torch.from_numpy(X_cat_va))
    te_ds = TensorDataset(torch.from_numpy(X_num_te), torch.from_numpy(X_cat_te))

    tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False, num_workers=2, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=4096, shuffle=False, num_workers=2, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=4096, shuffle=False, num_workers=2, pin_memory=True)

    best_auc_k = 0.0
    best_va_p = None
    best_state = None
    patience, wait = 5, 0

    for ep in range(EPOCHS_TABM):
        model.train()
        for xb_num, xb_cat, yb in tr_loader:
            xb_num = xb_num.to(DEVICE, non_blocking=True)
            xb_cat = xb_cat.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                logits = model(xb_num, xb_cat).squeeze(-1)  # (B, K)
                y_rep = yb.unsqueeze(1).expand_as(logits)
                loss = loss_fn(logits, y_rep)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        model.eval()
        va_preds_list = []
        with torch.no_grad():
            for xb_num, xb_cat in va_loader:
                xb_num = xb_num.to(DEVICE, non_blocking=True)
                xb_cat = xb_cat.to(DEVICE, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                    logits = model(xb_num, xb_cat).squeeze(-1)  # (B, K)
                    probs = torch.sigmoid(logits).mean(dim=1)
                va_preds_list.append(probs.float().cpu().numpy())
        va_p = np.concatenate(va_preds_list)
        auc_ep = roc_auc_score(y[va_i], va_p)
        if auc_ep > best_auc_k:
            best_auc_k = auc_ep
            best_va_p = va_p
            best_state = {kk: vv.cpu().clone() for kk, vv in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    te_preds_list = []
    with torch.no_grad():
        for xb_num, xb_cat in te_loader:
            xb_num = xb_num.to(DEVICE, non_blocking=True)
            xb_cat = xb_cat.to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                logits = model(xb_num, xb_cat).squeeze(-1)
                probs = torch.sigmoid(logits).mean(dim=1)
            te_preds_list.append(probs.float().cpu().numpy())
    te_p = np.concatenate(te_preds_list)

    oof_tabm[va_i] = best_va_p
    pred_tabm += te_p / 5.0
    print(f"[TabM-PLE] Kat {k}: AUC={best_auc_k:.6f} | AP={average_precision_score(y[va_i], best_va_p):.6f} | ep={ep+1} | {time.time()-tk:.1f}s")

    del model, best_state
    torch.cuda.empty_cache()
    gc.collect()

tm_auc = roc_auc_score(y, oof_tabm)
tm_ap = average_precision_score(y, oof_tabm)
print(f"\\n>>> [tabm_token27_v1] 5-Fold OOF AUC = {tm_auc:.6f} | AP = {tm_ap:.6f}")

np.save(OUT_DIR / "train_oof_tabm_token27_v1.npy", oof_tabm)
np.save(OUT_DIR / "test_preds_tabm_token27_v1.npy", pred_tabm)
print("TabM OOF ve test tahminleri Drive'a kaydedildi!")
"""),

    code("""
# 6) Özet, korelasyon ve tek tıkla .zip indirme
corr = np.corrcoef(safe_logit(oof_realmlp), safe_logit(oof_tabm))[0, 1]
blend_p = 1.0 / (1.0 + np.exp(-(0.5 * safe_logit(oof_realmlp) + 0.5 * safe_logit(oof_tabm))))
print(f"RealMLP OOF AUC = {roc_auc_score(y, oof_realmlp):.6f} | AP = {average_precision_score(y, oof_realmlp):.6f}")
print(f"TabM    OOF AUC = {roc_auc_score(y, oof_tabm):.6f} | AP = {average_precision_score(y, oof_tabm):.6f}")
print(f"Korelasyon (RealMLP vs TabM logit) = {corr:.5f}")
print(f"50/50 NN Blend OOF AUC = {roc_auc_score(y, blend_p):.6f} | AP = {average_precision_score(y, blend_p):.6f}")

zip_path = Path("/content/s6e11_colab_nn_outputs.zip")
files_to_zip = [
    OUT_DIR / "train_oof_realmlp_token27_v1.npy",
    OUT_DIR / "test_preds_realmlp_token27_v1.npy",
    OUT_DIR / "train_oof_tabm_token27_v1.npy",
    OUT_DIR / "test_preds_tabm_token27_v1.npy",
]
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for fp in files_to_zip:
        if fp.exists():
            zf.write(fp, arcname=fp.name)
print("Zip hazır:", zip_path, "| Drive klasörü:", OUT_DIR)

from google.colab import files
files.download(str(zip_path))
"""),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.11.0",
        },
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "A100"},
    },
    "cells": cells,
}

with open(OUT_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=2)

print(f"Notebook başarıyla oluşturuldu: {OUT_PATH} ({OUT_PATH.stat().st_size} byte)")
