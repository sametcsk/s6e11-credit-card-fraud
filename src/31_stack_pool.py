"""Adım 8b: Havuz üzerinde dürüst stacking.

- Girdi: data/pool/{oof_rank,test_rank}.npy (rank [0,1]) -> probit uzayı.
- Stacker CV: StratifiedKFold(5, seed=7)  (üyelerin seed=42 katlarından FARKLI).
- Yöntemler: (a) L2 LogReg, C taraması; (b) Caruana hill-climbing (replacement, logit ortalaması).
- Sıfır-fraud bölgeleri son adımda uygulanır ve ayrıca raporlanır.
"""
import os, sys, time
import numpy as np
import pandas as pd
from scipy.special import ndtri
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "data", "pool")
y = pd.read_csv(os.path.join(ROOT, "data", "train.csv"), usecols=["is_fraud"]).is_fraud.values
mem = pd.read_csv(os.path.join(P, "members.csv"))
Xo = ndtri(np.load(os.path.join(P, "oof_rank.npy")).astype(np.float64)).astype(np.float32)
Xt = ndtri(np.load(os.path.join(P, "test_rank.npy")).astype(np.float64)).astype(np.float32)

# --- 1) Zayıf ve kopya üyeleri ele
keep = np.where(mem.oof_auc.values >= 0.945)[0]
order = keep[np.argsort(-mem.oof_auc.values[keep])]
rng = np.random.default_rng(0)
samp = rng.choice(len(y), 120_000, replace=False)
S = Xo[samp][:, order]
S = (S - S.mean(0)) / S.std(0)
C = (S.T @ S) / len(samp)
sel = []
for i in range(len(order)):
    if all(C[i, j] < 0.9995 for j in sel):
        sel.append(i)
cols = order[sel]
print(f"Üye: {len(mem)} -> AUC>=0.945: {len(keep)} -> kopyasız: {len(cols)}")
Xo, Xt = Xo[:, cols], Xt[:, cols]
names = mem.name.values[cols]

skf = StratifiedKFold(5, shuffle=True, random_state=7)
splits = list(skf.split(np.zeros(len(y)), y))


def rep(tag, z):
    print(f"{tag:<42} AUC={roc_auc_score(y, z):.6f}  AP={average_precision_score(y, z):.6f}", flush=True)


rep("ref: best single (" + names[0] + ")", Xo[:, 0])

# --- 2) L2 LogReg stacker
mu, sd = Xo.mean(0), Xo.std(0)
Zo, Zt = (Xo - mu) / sd, (Xt - mu) / sd
best = None
for Cc in [0.0003, 0.001, 0.003, 0.01]:
    t = time.time()
    oof = np.zeros(len(y))
    for tr, va in splits:
        m = LogisticRegression(C=Cc, max_iter=300, tol=1e-5)
        m.fit(Zo[tr], y[tr])
        oof[va] = Zo[va] @ m.coef_.ravel()
    auc = roc_auc_score(y, oof)
    rep(f"LR C={Cc} ({time.time()-t:.0f}s)", oof)
    if best is None or auc > best[0]:
        best = (auc, Cc, oof)
lr_auc, lr_C, lr_oof = best
m = LogisticRegression(C=lr_C, max_iter=500, tol=1e-6).fit(Zo, y)
lr_test = Zt @ m.coef_.ravel()
w = pd.Series(m.coef_.ravel(), index=names).sort_values(key=np.abs, ascending=False)
print("LR en büyük 15 ağırlık:\n", w.head(15).round(3).to_string())


# --- 3) Caruana hill-climbing (kat-içi seçilir, dış katta ölçülür)
def hill(X, yy, iters=60):
    cnt = np.zeros(X.shape[1])
    cur = np.zeros(X.shape[0]); k = 0
    for _ in range(iters):
        best_j, best_a = -1, -1
        for j in range(X.shape[1]):
            a = roc_auc_score(yy, (cur * k + X[:, j]) / (k + 1))
            if a > best_a:
                best_a, best_j = a, j
        cur = (cur * k + X[:, best_j]) / (k + 1); k += 1
        cnt[best_j] += 1
    return cnt / cnt.sum()


TOPK = 60  # hill-climb aday sayısı (AUC sırasına göre ilk 60 kopyasız üye)
hc_oof = np.zeros(len(y))
t = time.time()
for tr, va in splits:
    sub = tr[rng.choice(len(tr), 250_000, replace=False)]
    wts = hill(Xo[sub][:, :TOPK], y[sub], iters=40)
    hc_oof[va] = Xo[va][:, :TOPK] @ wts
rep(f"Hill-climb top{TOPK} ({time.time()-t:.0f}s)", hc_oof)

# --- 4) Sıfır-fraud bölgeleri (src/28 ile aynı tanım)
tr_df = pd.read_csv(os.path.join(ROOT, "data", "train.csv"))
te_df = pd.read_csv(os.path.join(ROOT, "data", "test.csv"))
FLAGS = ["ip_country_mismatch", "is_ai_generated_scam_attempt", "billing_shipping_mismatch",
         "is_foreign_transaction", "used_vpn", "is_new_merchant"]


def zones(df):
    r, v = df.merchant_risk_score.values, df.velocity_score.values
    clean = (df.cvv_retry_count.values == 0) & (df.prior_disputes.values == 0) & ~df[FLAGS].any(axis=1).values
    return (r < 13.1) | ((v <= 4.1) & (r <= 20)) | (clean & (((v <= 4.1) & (r <= 33.8)) | ((v <= 6) & (r <= 25))))


zo, zt = zones(tr_df), zones(te_df)
print(f"Zones: train {zo.sum()} satır, fraud={y[zo].sum()} | test {zt.sum()} satır")
rep("LR + zones", np.where(zo, lr_oof - 50, lr_oof))
rep("HC + zones", np.where(zo, hc_oof - 50, hc_oof))

np.save(os.path.join(P, "stack_lr_oof.npy"), lr_oof)
np.save(os.path.join(P, "stack_lr_test.npy"), lr_test)
np.save(os.path.join(P, "zones_test.npy"), zt)
pd.Series(names).to_csv(os.path.join(P, "stack_cols.csv"), index=False)
