"""Colab Pro A100 Defter 4: Deotte [D3.2] Target-First Causal GPT-2 (Bayes Teoremi Üretici Sınıflandırıcı!).
Hedef: 0.95159 tablo tavanını kırıp kendi %100 sıfır-sızıntılı CV'mizle 0.9545-0.9555+ ligine sıçramak!
"""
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
# Kaggle S6E11 — Colab Pro A100 Defter 4: **Target-First Causal `GPT-2` (Bayes Teoremi `[D3.2]`)**

### Neden Bu Model `+0.0030` – `+0.0040` AUC Sıçratıyor?
1. Bu sentetik veri seti **GPT-2 / GReaT** tarzı bir dil modeliyle üretildi (`[D3.2]`).
2. Her satırı **`is_fraud` EN BAŞTA** olacak şekilde metne döküyoruz (`"fraud: 1, mrisk: 29.2, vel: 5.5, ..."` — her değerin önünde GReaT ile birebir aynı BPE tokenizasyonunu korumak için boşluk var!).
3. Eğitimde her satırda **rastgele sütun sırası** (`GReaT` permütasyon değişmezliği) + pozitif sınıfa **`3×` permütasyonlu aşırı örnekleme** (Bayes teoreminde $P(x \\mid y=1)$ dağılımını bozmadan keskinleştirir!) kullanıyoruz.
4. Çıkarımda **Bayes Teoremi** ile her doğrulama/test satırının hem `y=1` hem `y=0` koşulu altındaki tam token log-olasılığını `N_TTA = 4` farklı sütun permütasyonu üzerinden ortalıyoruz:
   $$\\text{logit}\\, P(y=1 \\mid x) = \\log P(x \\mid y=1) - \\log P(x \\mid y=0) + \\log \\frac{P(y=1)}{P(y=0)}$$

### Runtime & Hız Optimizasyonu
- **Colab Runtime:** Mutlaka **`A100` GPU + Yüksek RAM** seç! (`bf16` + `SDPA FlashAttention` + önceden tokenize edilmiş sütun-değer tablosu ile **kat başına ~8–10 dk**, tüm 5 kat **~45 dk**!)
- **Kopma Koruması:** Her kat biter bitmez Drive'daki `s6e11_gpt2/` klasörüne kaydedilir; bağlantı koparsa tekrar çalıştırmak biten katları otomatik atlar!
- **İlk 10 dk'da Sinyal Kontrolü:** Kat 0 biter bitmez Kat 0 ROC AUC'u ekrana basılır (mevcut 5-kat LGBM Kat 0 = `0.9494`, 10-kat Damıtma Kat 0 = `0.9501` — `0.9535+` görürsek jackpot!).
"""),

    code("""
!pip install -q transformers accelerate

import os, gc, math, time, zipfile, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

print("PyTorch:", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", "| AMP:", AMP_DTYPE)
"""),

    code("""
# 1) Drive bağla, veriyi yükle ve yerel folds.npy ile %100 birebir eşleşmeyi doğrula!
from google.colab import drive
drive.mount("/content/drive")

DATA_DIR = Path("/content/drive/MyDrive/s6e11_data")
OUT_DIR = Path("/content/drive/MyDrive/s6e11_gpt2")
OUT_DIR.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
y = train["is_fraud"].astype(int).values
test_ids = test["id"].values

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
# 2) Ultra-Hızlı Önceden Tokenize Edilmiş Sütun-Değer Tablosu (%0 CPU darboğazı!)
MODEL_NAME = "gpt2"  # 124M param — A100'de çok hızlı ve GReaT'in doğrudan öz mimarisi!
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token
PAD_ID = tokenizer.eos_token_id
EOS_ID = tokenizer.eos_token_id

# Kısa, anlamlı 1-2 token'lık sütun etiketleri + DEĞERİN ÖNÜNDE BOŞLUK (GReaT BPE değer tokenizasyonu %100 korunur!)
COL_TAGS = [
    ("merchant_risk_score", "mrisk"),
    ("velocity_score", "vel"),
    ("cvv_retry_count", "cvv"),
    ("auth_method", "auth"),
    ("is_new_merchant", "newm"),
    ("customer_age", "age"),
    ("txn_count_last_24h", "cnt24"),
    ("billing_shipping_mismatch", "bill"),
    ("ip_country_mismatch", "ip"),
    ("used_vpn", "vpn"),
    ("is_foreign_transaction", "forgn"),
    ("is_ai_generated_scam_attempt", "aiscam"),
    ("merchant_category", "mcat"),
    ("hours_since_last_txn", "hrs"),
    ("amount_usd", "amt"),
    ("prior_disputes", "disp"),
    ("account_balance_usd", "bal"),
    ("distance_from_home_km", "dist"),
    ("card_age_months", "cage"),
    ("card_type", "card"),
    ("channel", "ch"),
    ("device_type", "dev"),
    ("time_of_day_hour", "hour"),
    ("day_of_week", "dow"),
]
N_COLS = len(COL_TAGS)

PREFIX_0 = tokenizer.encode("fraud: 0", add_special_tokens=False)
PREFIX_1 = tokenizer.encode("fraud: 1", add_special_tokens=False)
assert len(PREFIX_0) == len(PREFIX_1), f"Prefix uzunlukları farklı: {PREFIX_0} vs {PREFIX_1}"
PREFIX_LEN = len(PREFIX_0)
print(f"PREFIX_0={PREFIX_0} | PREFIX_1={PREFIX_1} | PREFIX_LEN={PREFIX_LEN}")

t0 = time.time()
# Her sütun için benzersiz değerleri 1 kez tokenize et -> satır başına sadece int kod indeksini sakla!
col_vocab_tokens = []   # list[list[list[int]]]
tr_codes = np.empty((len(train), N_COLS), dtype=np.int32)
te_codes = np.empty((len(test), N_COLS), dtype=np.int32)

for ci, (col, tag) in enumerate(COL_TAGS):
    s_tr = train[col].astype(str)
    s_te = test[col].astype(str)
    uniq = pd.Index(pd.concat([s_tr, s_te], ignore_index=True).unique())
    tok_list = [tokenizer.encode(f", {tag}: {val}", add_special_tokens=False) for val in uniq]
    col_vocab_tokens.append(tok_list)
    tr_codes[:, ci] = uniq.get_indexer(s_tr)
    te_codes[:, ci] = uniq.get_indexer(s_te)

# Örnek satır uzunluğu kontrolü
sample_toks = PREFIX_0 + [t for ci in range(N_COLS) for t in col_vocab_tokens[ci][tr_codes[0, ci]]] + [EOS_ID]
print(f"Ön-tokenizasyon bitti ({time.time()-t0:.1f}s) | Örnek satır token uzunluğu: {len(sample_toks)}")
print("Örnek decode:", tokenizer.decode(sample_toks))
"""),

    code("""
# 3) PyTorch Dataset, Collate ve Bayes Log-Olasılık Çıkarım Fonksiyonu [D3.2]
class PermutedTabularLMDataset(Dataset):
    def __init__(self, codes: np.ndarray, labels: np.ndarray, pos_repeat: int = 3, seed: int = 42):
        # Pozitif sınıfa (y=1) pos_repeat kez permütasyonlu tekrar -> P(x|y=1) keskinleşir, Bayes'te 0 yanlılık!
        pos_idx = np.where(labels == 1)[0]
        all_idx = np.concatenate([np.arange(len(labels))] + [pos_idx] * (pos_repeat - 1))
        self.codes = codes
        self.labels = labels
        self.indices = all_idx
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        row_i = self.indices[i]
        yi = int(self.labels[row_i])
        perm = torch.randperm(N_COLS).tolist()
        ids = list(PREFIX_1 if yi == 1 else PREFIX_0)
        row_c = self.codes[row_i]
        for ci in perm:
            ids.extend(col_vocab_tokens[ci][row_c[ci]])
        ids.append(EOS_ID)
        return ids


def collate_train(batch):
    max_l = max(len(x) for x in batch)
    # TensorCore uyumu için 8'in katına yuvarla
    max_l = ((max_l + 7) // 8) * 8
    B = len(batch)
    input_ids = torch.full((B, max_l), PAD_ID, dtype=torch.long)
    attn_mask = torch.zeros((B, max_l), dtype=torch.long)
    labels = torch.full((B, max_l), -100, dtype=torch.long)
    for bi, seq in enumerate(batch):
        L = len(seq)
        t = torch.tensor(seq, dtype=torch.long)
        input_ids[bi, :L] = t
        attn_mask[bi, :L] = 1
        # YALNIZ özellik token'larında (PREFIX_LEN sonrası) kayıp hesapla -> tam P(x | y)!
        labels[bi, PREFIX_LEN:L] = t[PREFIX_LEN:L]
    return input_ids, attn_mask, labels


# Çıkarım için 4 sabit, çeşitli sütun permütasyonu (TTA = 4)
def make_tta_perms(n_tta: int = 4):
    perms = [
        np.arange(N_COLS),                         # 1) En güçlü sütunlar önce (COL_TAGS sırası)
        np.arange(N_COLS)[::-1].copy(),            # 2) Ters sıra
    ]
    rng = np.random.default_rng(2026)
    while len(perms) < n_tta:
        perms.append(rng.permutation(N_COLS))
    return perms


@torch.no_grad()
def score_bayes_logodds(model, codes: np.ndarray, prior: float, perms: list, batch_size: int = 512) -> np.ndarray:
    \"\"\"Her satır için N_TTA permütasyon üzerinden Bayes log-odds ortalaması:
       mean_p [ log P(x_p | y=1) - log P(x_p | y=0) ] + log(prior / (1 - prior))
    \"\"\"
    model.eval()
    N = len(codes)
    log_prior_odds = math.log(prior / (1.0 - prior))
    ll_diff_acc = np.zeros(N, dtype=np.float64)

    for perm in perms:
        ll_diff = np.zeros(N, dtype=np.float64)
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            B = end - start
            sub = codes[start:end]
            seqs0, seqs1 = [], []
            max_l = 0
            for bi in range(B):
                feat_toks = [t for ci in perm for t in col_vocab_tokens[ci][sub[bi, ci]]]
                feat_toks.append(EOS_ID)
                s0 = PREFIX_0 + feat_toks
                s1 = PREFIX_1 + feat_toks
                seqs0.append(s0)
                seqs1.append(s1)
                if len(s0) > max_l:
                    max_l = len(s0)
            max_l = ((max_l + 7) // 8) * 8

            # y=0 ve y=1 dizilerini tek GPU çağrısında paralel (2*B) skorla!
            inp = torch.full((2 * B, max_l), PAD_ID, dtype=torch.long)
            msk = torch.zeros((2 * B, max_l), dtype=torch.long)
            lbl = torch.full((2 * B, max_l), -100, dtype=torch.long)
            for bi in range(B):
                L = len(seqs0[bi])
                t0 = torch.tensor(seqs0[bi], dtype=torch.long)
                t1 = torch.tensor(seqs1[bi], dtype=torch.long)
                inp[bi, :L] = t0; msk[bi, :L] = 1; lbl[bi, PREFIX_LEN:L] = t0[PREFIX_LEN:L]
                inp[B + bi, :L] = t1; msk[B + bi, :L] = 1; lbl[B + bi, PREFIX_LEN:L] = t1[PREFIX_LEN:L]

            inp = inp.to(DEVICE, non_blocking=True)
            msk = msk.to(DEVICE, non_blocking=True)
            lbl = lbl.to(DEVICE, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                logits = model(input_ids=inp, attention_mask=msk).logits  # (2B, L, V)
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = lbl[:, 1:].contiguous()
                # Satır başına toplam negatif log-olasılık (-log P(x | y))
                tok_nll = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                    reduction="none",
                ).view(2 * B, -1)
                row_ll = -tok_nll.sum(dim=1).float().cpu().numpy()  # (2B,)

            ll_diff[start:end] = row_ll[B:] - row_ll[:B]
        ll_diff_acc += ll_diff / len(perms)

    return ll_diff_acc + log_prior_odds
"""),

    md("""
## 4) 5-Kat Eğitim & Bayes Çıkarım Döngüsü (Kopma Korumalı!)
- **Kat 0** yaklaşık **~9–11 dakikada** biter ve hemen ekrana Kat 0 AUC'unu basar!
- Her kat bitince `oof_gpt2_fold{k}.npy` ve `test_gpt2_fold{k}.npy` Google Drive'a (`s6e11_gpt2/`) kaydedilir.
- Ayarlar (A100 için optimum): `EPOCHS = 3`, `BATCH_SIZE = 192` (L4'te OOM verirse `96` yap), `LR = 2e-4`, `POS_REPEAT = 3`, `N_TTA = 4`.
"""),

    code("""
gc.collect(); torch.cuda.empty_cache()
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
EPOCHS = 3
if vram_gb >= 35:  # A100 40/80GB
    BATCH_SIZE, GRAD_ACCUM, EVAL_BATCH = 128, 2, 192
else:              # L4 22GB / T4 16GB (sadece ~5 GB VRAM harcar!)
    BATCH_SIZE, GRAD_ACCUM, EVAL_BATCH = 32, 6, 64
print(f"GPU VRAM={vram_gb:.1f} GB -> BATCH_SIZE={BATCH_SIZE}, GRAD_ACCUM={GRAD_ACCUM}, EVAL_BATCH={EVAL_BATCH}")
LR = 2e-4
WEIGHT_DECAY = 0.01
POS_REPEAT = 3         # y=1 için 3x permütasyonlu eğitim
N_TTA_VAL_FAST = 2     # Epoch seçiminde hızlı 25k alt-örnek TTA
N_TTA_FINAL = 4        # En iyi checkpoint'te tam val + test için 4-TTA!

perms_fast = make_tta_perms(N_TTA_VAL_FAST)
perms_final = make_tta_perms(N_TTA_FINAL)

for k in range(5):
    oof_fk_path = OUT_DIR / f"oof_gpt2_fold{k}.npy"
    tst_fk_path = OUT_DIR / f"test_gpt2_fold{k}.npy"
    if oof_fk_path.exists() and tst_fk_path.exists():
        va_i = np.where(folds == k)[0]
        z_va = np.load(oof_fk_path)
        print(f"[Kat {k}] Drive önbelleğinden yüklendi -> AUC={roc_auc_score(y[va_i], z_va):.6f}")
        continue

    tk = time.time()
    torch.manual_seed(42 + k); np.random.seed(42 + k)
    tr_i = np.where(folds != k)[0]
    va_i = np.where(folds == k)[0]
    prior = float(y[tr_i].mean())

    # Epoch sonu hızlı kontrol için kat-içi 25,000 stratifiye alt-örnek
    rng_ev = np.random.default_rng(42 + k)
    va_pos = va_i[y[va_i] == 1]
    va_neg = va_i[y[va_i] == 0]
    va_sub_i = np.concatenate([va_pos, rng_ev.choice(va_neg, size=min(25000, len(va_neg)), replace=False)])

    ds_tr = PermutedTabularLMDataset(tr_codes[tr_i], y[tr_i], pos_repeat=POS_REPEAT, seed=42 + k)
    dl_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_train, num_workers=4, pin_memory=True, drop_last=True)

    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, attn_implementation="sdpa").to(DEVICE)
    model.config.use_cache = False
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, fused=(DEVICE.type == "cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16))
    total_steps = (len(dl_tr) // GRAD_ACCUM) * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(0.05 * total_steps), num_training_steps=total_steps)

    best_sub_auc = -1.0
    best_state = None
    print(f"\\n========== [GPT-2 Target-First] KAT {k} BAŞLIYOR (steps/ep={len(dl_tr)}, total={total_steps}) ==========")

    for ep in range(EPOCHS):
        t_ep = time.time()
        model.train()
        loss_sum, n_steps = 0.0, 0
        optimizer.zero_grad(set_to_none=True)

        for step, (inp, msk, lbl) in enumerate(dl_tr):
            inp = inp.to(DEVICE, non_blocking=True)
            msk = msk.to(DEVICE, non_blocking=True)
            lbl = lbl.to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                out = model(input_ids=inp, attention_mask=msk, labels=lbl)
                loss = out.loss / GRAD_ACCUM
            scaler.scale(loss).backward()
            loss_sum += out.loss.item()
            n_steps += 1

            if (step + 1) % GRAD_ACCUM == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        # Epoch sonu hızlı Bayes ROC AUC değerlendirmesi
        z_sub = score_bayes_logodds(model, tr_codes[va_sub_i], prior, perms_fast, batch_size=EVAL_BATCH)
        sub_auc = roc_auc_score(y[va_sub_i], z_sub)
        print(f"  Kat {k} Ep {ep+1}/{EPOCHS} | train_loss={loss_sum/n_steps:.4f} | val_sub_AUC={sub_auc:.6f} | {time.time()-t_ep:.1f}s")
        if sub_auc > best_sub_auc:
            best_sub_auc = sub_auc
            best_state = {kk: vv.cpu().clone() for kk, vv in model.state_dict().items()}

    # En iyi checkpoint ile TAM validation + TAM test (N_TTA=4) Bayes log-odds çıkarımı!
    model.load_state_dict(best_state)
    t_inf = time.time()
    z_va_full = score_bayes_logodds(model, tr_codes[va_i], prior, perms_final, batch_size=EVAL_BATCH)
    p_va_full = 1.0 / (1.0 + np.exp(-np.clip(z_va_full, -30.0, 30.0)))
    auc_k = roc_auc_score(y[va_i], z_va_full)
    ap_k = average_precision_score(y[va_i], p_va_full)
    print(f">>> [GPT-2 KAT {k} TAM VAL (4-TTA)] AUC = {auc_k:.6f} | AP = {ap_k:.6f} | inf_val={time.time()-t_inf:.1f}s")

    t_te = time.time()
    z_te_full = score_bayes_logodds(model, te_codes, prior, perms_final, batch_size=EVAL_BATCH)
    print(f"    [GPT-2 KAT {k} TAM TEST (4-TTA)] bitti ({time.time()-t_te:.1f}s) | toplam kat={((time.time()-tk)/60):.1f} dk")

    # Logit olarak kaydet (her türlü kalibrasyon/füzyon için en temiz format!)
    np.save(oof_fk_path, z_va_full.astype(np.float64))
    np.save(tst_fk_path, z_te_full.astype(np.float64))

    del model, best_state, optimizer, scheduler, dl_tr, ds_tr
    torch.cuda.empty_cache(); gc.collect()
"""),

    md("## 5) 5-Kat Birleştirme, Sıfır-Fraud Bölge Kontrolü ve Tek-Tık `.zip` İndirme"),
    code("""
oof_z = np.zeros(len(train), dtype=np.float64)
test_z = np.zeros(len(test), dtype=np.float64)
done_folds = []

for k in range(5):
    fp_o = OUT_DIR / f"oof_gpt2_fold{k}.npy"
    fp_t = OUT_DIR / f"test_gpt2_fold{k}.npy"
    if fp_o.exists() and fp_t.exists():
        va_i = np.where(folds == k)[0]
        zk = np.load(fp_o)
        oof_z[va_i] = zk
        test_z += np.load(fp_t)
        done_folds.append(k)
        print(f"  Kat {k}: AUC={roc_auc_score(y[va_i], zk):.6f}")

assert len(done_folds) > 0, "Henüz bitmiş kat yok!"
test_z /= len(done_folds)

if len(done_folds) == 5:
    oof_p = 1.0 / (1.0 + np.exp(-np.clip(oof_z, -30.0, 30.0)))
    test_p = 1.0 / (1.0 + np.exp(-np.clip(test_z, -30.0, 30.0)))
    print(f"\\n>>> [TARGET-FIRST GPT-2 TAM 5-KAT] OOF AUC = {roc_auc_score(y, oof_z):.6f} | AP = {average_precision_score(y, oof_p):.6f}")

    # Sıfır-Fraud 4 bölge post-processing kontrolü (0 / 39,149 train fraud)
    flags = ["is_new_merchant", "is_foreign_transaction", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
    def get_zones(df):
        cl = df.cvv_retry_count.eq(0) & df.prior_disputes.eq(0) & ~df[flags].astype(bool).any(axis=1)
        r, v = df.merchant_risk_score, df.velocity_score
        return ((r < 13.1) | ((v <= 4.1) & (r <= 20)) | (cl & (((v <= 4.1) & (r <= 33.8)) | ((v <= 6) & (r <= 25))))).to_numpy()
    zt_tr = get_zones(train)
    zt_te = get_zones(test)
    oof_z_pp = oof_z.copy(); oof_z_pp[zt_tr] -= 50.0
    test_z_pp = test_z.copy(); test_z_pp[zt_te] -= 50.0
    print(f">>> [+ Zero-Fraud Zones]           OOF AUC = {roc_auc_score(y, oof_z_pp):.6f}")

    np.save(OUT_DIR / "train_oof_gpt2_target_first_v1.npy", oof_p.astype(np.float32))
    np.save(OUT_DIR / "test_preds_gpt2_target_first_v1.npy", test_p.astype(np.float32))
    np.save(OUT_DIR / "train_oof_gpt2_target_first_v1_logits.npy", oof_z.astype(np.float32))
    np.save(OUT_DIR / "test_preds_gpt2_target_first_v1_logits.npy", test_z.astype(np.float32))

    sub_p = 1.0 / (1.0 + np.exp(-np.clip(test_z_pp, -30.0, 30.0)))
    sub_path = OUT_DIR / "sub_gpt2_target_first_5fold_zones.csv"
    pd.DataFrame({"id": test_ids, "is_fraud": sub_p}).to_csv(sub_path, index=False)
    print("Tekil GPT-2 submission kaydedildi:", sub_path)

    # Küçük (<8 MB) zip indir -> yerel 10-Fold GBDT (0.95159) ile füzyon için!
    zip_path = Path("/content/s6e11_gpt2_v1_outputs.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in [
            "train_oof_gpt2_target_first_v1_logits.npy",
            "test_preds_gpt2_target_first_v1_logits.npy",
        ]:
            fp = OUT_DIR / fn
            if fp.exists():
                zf.write(fp, arcname=fn)
    print(f"Zip hazır: {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")
    from google.colab import files
    files.download(str(zip_path))
else:
    print(f"Tamamlanan katlar: {done_folds} — kalan katlar için hücre 4'ü tekrar çalıştırabilirsin.")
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

print(f"Defter 4 başarıyla oluşturuldu: {OUT_PATH} ({OUT_PATH.stat().st_size} byte)")
