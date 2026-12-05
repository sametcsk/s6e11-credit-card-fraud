# %% [markdown]
# # S6E11 — Colab Defter 5: GPT-2 **Target-Anywhere** LM (Deotte S6E10 tarifi, 2. LM ailesi)
#
# **Amaç:** Havuzdaki tek LM'den (Masaya, target-first, OOF 0.9500) *farklı hata yapan* ikinci bir LM üyesi.
#
# **Tarif (S6E10 1. lik yazısı):**
# 1. **Replica:** GPT-2'yi orijinal 20k satırda (`credit_card_fraud_2026.csv`) GReaT tarzı eğit: `"kolon is değer"`, her satırda rastgele kolon sırası, hedef de rastgele bir konumda.
# 2. **Kat eğitimi:** Replica'dan devam ederek kat-train satırlarında aynı formatta eğit (hedef rastgele konumda = *target anywhere*), loss tüm token'larda.
# 3. **Skor:** Her satır için `K` rastgele (kolon sırası, hedef konumu) çifti; her biri için `log P(seq | y=1) − log P(seq | y=0)` (hedeften önceki token'lar iki dizide aynı → sadeleşir). `K` sıra üzerinden ortalama = log-odds.
#
# **Kopma koruması:** Replica, her katın modeli ve her katın OOF/test log-odds'u Drive'a yazılır; tekrar çalıştırınca bitenler atlanır.
# **Paralel çalışma:** İki ayrı Colab oturumu açabiliyorsan `FOLDS_TO_RUN`'ı bölüştür (ör. `[0,1,2]` ve `[3,4]`). Replica'yı önce tek oturumda bitir.
#
# **Runtime:** A100 (önerilen). L4'te çalışır ama ~2–3 kat yavaştır.

# %%
import os, sys, time, math, json, gc
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    os.system("pip -q install transformers==4.46.3 accelerate")

import numpy as np, pandas as pd, torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, get_linear_schedule_with_warmup
from sklearn.metrics import roc_auc_score

SMOKE = os.environ.get("S6E11_SMOKE") == "1"   # yerel CPU duman testi
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CC = torch.cuda.get_device_capability(0)[0] if DEV.type == "cuda" else 0
# T4/V100 (cc<8) bf16'yı yalnızca emüle eder ve çok yavaştır -> fp16 + GradScaler
AMP = torch.bfloat16 if CC >= 8 else (torch.float16 if DEV.type == "cuda" else torch.float32)
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
print("GPU:", torch.cuda.get_device_name(0) if DEV.type == "cuda" else "CPU", "| AMP:", AMP, "| SMOKE:", SMOKE)

# %% [markdown]
# ## 1) Ayarlar ve veri
# Drive'da `MyDrive/s6e11_data/` içinde **train.csv, test.csv, credit_card_fraud_2026.csv** olmalı (önceki defterlerin klasörü). Orijinal CSV yoksa oraya yükle.

# %%
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    DATA = "/content/drive/MyDrive/s6e11_data"
    OUT = "/content/drive/MyDrive/s6e11_gpt2_anywhere"
else:
    DATA = os.environ.get("S6E11_DATA", "data")
    OUT = os.environ.get("S6E11_OUT", "data/gpt2_anywhere_smoke")
os.makedirs(OUT, exist_ok=True)

FOLDS_TO_RUN = [0, 1, 2, 3, 4]     # iki oturumda bölüştürülebilir
MODEL_NAME = "gpt2"
REPLICA_EPOCHS = 40                # orijinal 20k satır üzerinde
FOLD_EPOCHS = 1                    # replica genel dağılımı zaten öğrendi; kat ince ayarı 1 epoch
FOLD_NEG = 150_000                 # kat eğitiminde rastgele negatif sayısı (tüm fraud'lar alınır; AUC'yi etkilemez)
POS_REPEAT = 3                     # fraud satırları epoch başına 3 kez (farklı sıralarla)
LR_REPLICA, LR_FOLD = 1e-4, 5e-5
K_ORDERS = 4                       # OOF skoru için rastgele (sıra, hedef konumu) sayısı
K_TEST = 2                         # test: kat başına 2 sıra (5 kat ortalaması = 10 sıra)
BATCH = (128 if CC >= 8 else 64) if DEV.type == "cuda" else 8
EVAL_BATCH = (512 if CC >= 8 else 256) if DEV.type == "cuda" else 16
if SMOKE:
    REPLICA_EPOCHS, FOLD_EPOCHS, K_ORDERS, K_TEST, FOLDS_TO_RUN, FOLD_NEG = 1, 1, 2, 2, [0], 200

for f in ["train.csv", "test.csv", "credit_card_fraud_2026.csv"]:
    assert os.path.exists(os.path.join(DATA, f)), f"Eksik: {DATA}/{f}"
# Değerleri CSV'de YAZILDIĞI GİBİ kullan (dtype=str): GPT-2 aynı metni görmeli.
tr = pd.read_csv(os.path.join(DATA, "train.csv"), dtype=str, keep_default_na=False)
te = pd.read_csv(os.path.join(DATA, "test.csv"), dtype=str, keep_default_na=False)
og = pd.read_csv(os.path.join(DATA, "credit_card_fraud_2026.csv"), dtype=str, keep_default_na=False)
FEATS = [c for c in te.columns if c != "id"]
assert set(FEATS) <= set(og.columns), "Orijinal veride eksik kolon"
y = tr["is_fraud"].astype(float).astype(int).values
y_og = og["is_fraud"].astype(float).astype(int).values

from sklearn.model_selection import StratifiedKFold
folds = np.zeros(len(tr), dtype=np.int8)
for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
    folds[va] = k
assert folds[:20].tolist() == [0, 3, 3, 3, 4, 2, 3, 0, 3, 4, 4, 4, 3, 3, 0, 4, 2, 2, 0, 3], "Kat parmak izi uyuşmadı"
if SMOKE:
    keep = np.concatenate([np.where(y == 1)[0][:40], np.where(y == 0)[0][:260]])
    tr, y, folds = tr.iloc[keep].reset_index(drop=True), y[keep], folds[keep]
    te, og, y_og = te.iloc[:40].reset_index(drop=True), og.iloc[:120].reset_index(drop=True), y_og[:120]
print("train", tr.shape, "test", te.shape, "orig", og.shape, "| fraud oranı", y.mean().round(5))

# %% [markdown]
# ## 2) Ön-tokenizasyon: her (kolon, değer) parçası bir kez tokenize edilir
# Parça metni `", kolon is değer"`. GPT-2 ön-tokenizer'ı virgül ve boşlukta böldüğü için parçaların token'larını uç uca eklemek, tüm satırı tek seferde tokenize etmekle aynıdır (aşağıda doğrulanıyor).

# %%
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
EOS = tok.eos_token_id
NF = len(FEATS)
vocab = []                         # vocab[c] = list of token lists per unique value
codes_tr = np.empty((len(tr), NF), np.int32); codes_te = np.empty((len(te), NF), np.int32); codes_og = np.empty((len(og), NF), np.int32)
for c, col in enumerate(FEATS):
    u = pd.Index(pd.concat([tr[col], te[col], og[col]]).unique())
    vocab.append([tok.encode(f", {col} is {v}", add_special_tokens=False) for v in u])
    codes_tr[:, c] = u.get_indexer(tr[col]); codes_te[:, c] = u.get_indexer(te[col]); codes_og[:, c] = u.get_indexer(og[col])
TGT = [tok.encode(", is_fraud is 0", add_special_tokens=False), tok.encode(", is_fraud is 1", add_special_tokens=False)]
assert len(TGT[0]) == len(TGT[1]), TGT

# doğrulama: parça birleştirme == bütün metin tokenizasyonu
_txt = "".join(f", {col} is {tr[col].iloc[0]}" for col in FEATS) + ", is_fraud is 1"
_cat = [t for c in range(NF) for t in vocab[c][codes_tr[0, c]]] + TGT[1]
assert tok.encode(_txt, add_special_tokens=False) == _cat, "Parça tokenizasyonu uyuşmadı"
print("Örnek satır token sayısı:", len(_cat) + 2)


def build(code_row, label, order, tpos):
    """[EOS] + parçalar (order sırasıyla), hedef parçası tpos konumuna eklenir + [EOS]."""
    ids = [EOS]
    for i, c in enumerate(order):
        if i == tpos:
            ids += TGT[label]
        ids += vocab[c][code_row[c]]
    if tpos >= len(order):
        ids += TGT[label]
    ids.append(EOS)
    return ids


class RowDS(torch.utils.data.Dataset):
    def __init__(self, codes, labels, pos_repeat=1, seed=0):
        idx = np.arange(len(labels))
        self.idx = np.concatenate([idx] + [idx[labels == 1]] * (pos_repeat - 1))
        self.codes, self.labels, self.rng = codes, labels, np.random.default_rng(seed)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        r = self.idx[i]
        order = self.rng.permutation(NF)
        return build(self.codes[r], int(self.labels[r]), order, int(self.rng.integers(0, NF + 1)))


def collate(batch):
    L = max(map(len, batch)); L = (L + 7) // 8 * 8
    x = torch.full((len(batch), L), EOS, dtype=torch.long); m = torch.zeros_like(x); lab = torch.full_like(x, -100)
    for i, s in enumerate(batch):
        t = torch.tensor(s); x[i, :len(s)] = t; m[i, :len(s)] = 1; lab[i, 1:len(s)] = t[1:]
    return x, m, lab

# %% [markdown]
# ## 3) Eğitim ve skor fonksiyonları

# %%
def train_lm(model, codes, labels, epochs, lr, pos_repeat, seed, tag, max_steps=0):
    ds = RowDS(codes, labels, pos_repeat, seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=True, collate_fn=collate, num_workers=2 if IN_COLAB else 0, drop_last=True,
                                     worker_init_fn=lambda w: setattr(ds, "rng", np.random.default_rng(seed * 100 + w + int(time.time()))))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=DEV.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=AMP == torch.float16)
    steps = len(dl) * epochs
    sch = get_linear_schedule_with_warmup(opt, int(0.03 * steps), steps)
    model.train(); t0 = time.time(); n = 0
    for ep in range(epochs):
        ls = 0.0
        for i, (x, m, lab) in enumerate(dl):
            x, m, lab = x.to(DEV), m.to(DEV), lab.to(DEV)
            with torch.autocast(DEV.type, dtype=AMP, enabled=AMP != torch.float32):
                loss = model(input_ids=x, attention_mask=m, labels=lab).loss
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step(); opt.zero_grad(set_to_none=True)
            if max_steps and i + 1 >= max_steps:
                break
            ls += loss.item(); n += len(x)
            if i % 2000 == 0 and i:
                print(f"  [{tag}] ep{ep+1} step {i}/{len(dl)} loss={ls/(i+1):.4f} | {n/(time.time()-t0):.0f} satır/s", flush=True)
        print(f"  [{tag}] ep{ep+1}/{epochs} loss={ls/(i+1):.4f} | {(time.time()-t0)/60:.1f} dk | {n/(time.time()-t0):.0f} satır/s", flush=True)
    model.eval()
    return model


@torch.no_grad()
def score(model, codes, k_orders, seed):
    """Her satır için k_orders adet (sıra, hedef konumu) üzerinden ortalama log-odds."""
    rng = np.random.default_rng(seed)
    out = np.zeros(len(codes))
    for o in range(k_orders):
        order = rng.permutation(NF); tpos = int(rng.integers(0, NF + 1))
        for s in range(0, len(codes), EVAL_BATCH):
            sub = codes[s:s + EVAL_BATCH]; B = len(sub)
            seqs = [build(r, 0, order, tpos) for r in sub] + [build(r, 1, order, tpos) for r in sub]
            x, m, lab = collate(seqs)
            x, m, lab = x.to(DEV), m.to(DEV), lab.to(DEV)
            # Tüm dizinin log P'si. Hedeften önceki token'lar iki dizide aynı olduğundan farkta sadeleşir.
            with torch.autocast(DEV.type, dtype=AMP, enabled=AMP != torch.float32):
                h = model.transformer(input_ids=x, attention_mask=m).last_hidden_state
            lp = torch.empty(2 * B, device=DEV)
            for c0 in range(0, 2 * B, 32):   # logitleri 32 satırlık parçalarla float32'de hesapla (bellek)
                lg = model.lm_head(h[c0:c0 + 32, :-1].float()).log_softmax(-1)
                tgt = lab[c0:c0 + 32, 1:]
                g = lg.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
                lp[c0:c0 + 32] = (g * (tgt != -100)).sum(1)
            lp = lp.cpu().numpy()
            out[s:s + B] += (lp[B:] - lp[:B]) / k_orders
        print(f"    skor sırası {o+1}/{k_orders} tamam", flush=True)
    return out

# %% [markdown]
# ## 4) Replica: orijinal 20k satırda GReaT tarzı ön-eğitim (bir kez; Drive'a kaydedilir)

# %%
REP_DIR = os.path.join(OUT, "replica")
if os.path.exists(os.path.join(REP_DIR, "config.json")):
    print("Replica Drive'dan bulundu, atlanıyor.")
else:
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(DEV)
    train_lm(model, codes_og, y_og, REPLICA_EPOCHS, LR_REPLICA, 1, 7, "replica")
    model.save_pretrained(REP_DIR)
    print(f"Replica bitti: {(time.time()-t0)/60:.1f} dk")
    del model; gc.collect(); torch.cuda.empty_cache() if DEV.type == "cuda" else None

# %% [markdown]
# ## 4b) Hız testi ve süre tahmini (~2 dk)
# Kat döngüsünden önce eğitim ve skor hızını ölçer, toplam süreyi tahmin eder. Tahmin uzun gelirse `FOLD_NEG`, `K_ORDERS`, `K_TEST` küçült veya `FOLDS_TO_RUN`'ı iki oturuma böl.

# %%
_m = AutoModelForCausalLM.from_pretrained(REP_DIR).to(DEV)
_ix = np.random.default_rng(0).choice(len(tr), BATCH * 30 + BATCH, replace=False)
_t = time.time(); train_lm(_m, codes_tr[_ix], y[_ix], 1, 1e-6, 1, 0, "hız", max_steps=30); tr_rps = BATCH * 30 / (time.time() - _t)
_n = min(len(te), EVAL_BATCH * 4); _t = time.time(); score(_m, codes_te[:_n], 1, 0); sc_rps = _n / (time.time() - _t)
del _m; gc.collect(); torch.cuda.empty_cache() if DEV.type == "cuda" else None
n_fold_tr = (int((y == 1).sum() * 0.8) * POS_REPEAT + FOLD_NEG) * FOLD_EPOCHS
per_fold = n_fold_tr / tr_rps + (len(tr) / 5 * K_ORDERS + len(te) * K_TEST) / sc_rps
print(f"GPU={torch.cuda.get_device_name(0) if DEV.type == 'cuda' else 'CPU'} AMP={AMP}")
print(f"eğitim {tr_rps:.0f} satır/s | skor {sc_rps:.0f} satır·sıra/s")
print(f"TAHMİN: kat başına {per_fold/3600:.2f} saat -> {len(FOLDS_TO_RUN)} kat {len(FOLDS_TO_RUN)*per_fold/3600:.1f} saat")

# %% [markdown]
# ## 5) Kat döngüsü: replica'dan devam → kat-train eğitimi → OOF + test skoru
# Her kat bitince `oof_fold{k}.npy`, `test_fold{k}.npy` Drive'a yazılır. Kat 0 sonunda AUC basılır (Masaya LM kat 0: 0.9489).

# %%
for k in FOLDS_TO_RUN:
    fo, ft = os.path.join(OUT, f"oof_fold{k}.npy"), os.path.join(OUT, f"test_fold{k}.npy")
    va = np.where(folds == k)[0]; trn = np.where(folds != k)[0]
    if os.path.exists(fo) and os.path.exists(ft):
        print(f"[Kat {k}] Drive'da var → AUC={roc_auc_score(y[va], np.load(fo)):.6f}"); continue
    t0 = time.time()
    mdir = os.path.join(OUT, f"model_fold{k}")
    if os.path.exists(os.path.join(mdir, "config.json")):
        model = AutoModelForCausalLM.from_pretrained(mdir).to(DEV).eval(); print(f"[Kat {k}] eğitilmiş model Drive'dan yüklendi")
    else:
        model = AutoModelForCausalLM.from_pretrained(REP_DIR).to(DEV)
        rs = np.random.default_rng(100 + k); neg = trn[y[trn] == 0]
        trn = np.concatenate([trn[y[trn] == 1], rs.choice(neg, min(FOLD_NEG, len(neg)), replace=False)])
        train_lm(model, codes_tr[trn], y[trn], FOLD_EPOCHS, LR_FOLD, POS_REPEAT, 100 + k, f"kat{k}")
        model.save_pretrained(mdir)
    z_va = score(model, codes_tr[va], K_ORDERS, 1000 + k)
    print(f">>> [Kat {k}] OOF AUC = {roc_auc_score(y[va], z_va):.6f} | {(time.time()-t0)/60:.1f} dk", flush=True)
    np.save(fo, z_va)
    z_te = score(model, codes_te, K_TEST, 2000 + k)
    np.save(ft, z_te)
    print(f"[Kat {k}] test skoru bitti | toplam {(time.time()-t0)/60:.1f} dk", flush=True)
    del model; gc.collect(); torch.cuda.empty_cache() if DEV.type == "cuda" else None

# %% [markdown]
# ## 6) Birleştir ve indir
# Tüm katlar bitince `gpt2_anywhere_oof.npy` (train sırasında) ve `gpt2_anywhere_test.npy` (5 kat ortalaması) Drive'a yazılır. Bu iki dosyayı indirip proje klasöründe `data/external/own_gpt2_anywhere/` içine koy.

# %%
done = [k for k in range(5) if os.path.exists(os.path.join(OUT, f"oof_fold{k}.npy")) and os.path.exists(os.path.join(OUT, f"test_fold{k}.npy"))]
print("Biten katlar:", done)
if len(done) == 5:
    oof = np.zeros(len(tr)); tst = np.zeros(len(te))
    for k in range(5):
        oof[folds == k] = np.load(os.path.join(OUT, f"oof_fold{k}.npy")); tst += np.load(os.path.join(OUT, f"test_fold{k}.npy")) / 5
    print(f"GPT-2 target-anywhere OOF AUC = {roc_auc_score(y, oof):.6f}")
    np.save(os.path.join(OUT, "gpt2_anywhere_oof.npy"), oof); np.save(os.path.join(OUT, "gpt2_anywhere_test.npy"), tst)
    if IN_COLAB:
        from google.colab import files
        files.download(os.path.join(OUT, "gpt2_anywhere_oof.npy")); files.download(os.path.join(OUT, "gpt2_anywhere_test.npy"))
