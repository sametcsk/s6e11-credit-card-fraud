"""Adım 11c: v8 ablasyonu — 2 damıtılmış üye (v7_clean_distill lgb/xgb) olmadan stack CV ne olur?

Damıtmada kat-k öğretmeninin test hedefleri, kat-k satırlarını görmüş temel modellerin test tahminlerinden
geliyor (ikinci dereceden, test üzerinden sızıntı ihtimali). Bu ablasyon o iki üyenin CV katkısını ölçer:
katkı çok küçükse sızıntı riski de pratikte önemsizdir.
Aynı prosedür (l6 uzayı: logit(rank), pos_weight=6, C=0.025, SKF(5,42), soğuk başlangıç) iki kez çalışır.
"""
import os, gc, time
import numpy as np
import pandas as pd
from scipy.special import ndtri, logit, expit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P7 = os.path.join(ROOT, "data", "pool_v7")
train = pd.read_csv(os.path.join(ROOT, "data", "train.csv"))
y_i = train.is_fraud.values.astype(int); y_f = y_i.astype(float); N = len(y_i)
FOLDS = np.load(os.path.join(ROOT, "folds", "folds.npy"))
splits42 = [(np.where(FOLDS != k)[0], np.where(FOLDS == k)[0]) for k in range(5)]
FLAGS = ["ip_country_mismatch", "is_ai_generated_scam_attempt", "billing_shipping_mismatch",
         "is_foreign_transaction", "used_vpn", "is_new_merchant"]
r, v = train.merchant_risk_score.values, train.velocity_score.values
clean = (train.cvv_retry_count.values == 0) & (train.prior_disputes.values == 0) & ~train[FLAGS].any(axis=1).values
zo = (r < 13.1) | ((v <= 4.1) & (r <= 20)) | (clean & (((v <= 4.1) & (r <= 33.8)) | ((v <= 6) & (r <= 25))))

def r01(x): return (rankdata(x) - 0.5) / len(x)
def fold_rank(o):
    out = np.empty(N, dtype=np.float32)
    for _, va in splits42: out[va] = r01(o[va])
    return out

mem7 = pd.read_csv(os.path.join(P7, "members_v7.csv"))
Rf7 = np.load(os.path.join(P7, "oof_rank_fold.npy"))
ok_core = (np.arange(len(mem7)) < 461) & mem7.ok42.values & ~mem7.is_nested_meta.values & ~mem7.name.str.contains("pseudo_distill", case=False).values
ok_new = (np.arange(len(mem7)) >= 461) & mem7.ok42.values & (mem7.mean_fold_auc.values >= 0.9488)
cand = np.where(ok_core | ok_new)[0]
order = cand[np.argsort(-mem7.mean_fold_auc.values[cand])]
samp = np.sort(np.random.default_rng(0).choice(N, 120_000, replace=False))
S = ndtri(np.clip(Rf7[samp][:, order].astype(np.float64), 1e-6, 1 - 1e-6)); S = (S - S.mean(0)) / (S.std(0) + 1e-12)
Cm = (S.T @ S) / len(samp); sel = []
for i in range(len(order)):
    if all(Cm[i, j] < 0.9998 for j in sel): sel.append(i)
cols = order[sel]
dl = np.load(os.path.join(ROOT, "oof", "train_oof_v7_clean_distill_lgb_d3.npy"))
dx = np.load(os.path.join(ROOT, "oof", "train_oof_v7_clean_distill_xgb_d3.npy"))
U = np.hstack([Rf7[:, cols], fold_rank(dl)[:, None], fold_rank(dx)[:, None]])
del Rf7, S; gc.collect()
X = logit(np.clip(U, np.float32(1e-6), np.float32(1 - 1e-6))).astype(np.float32); del U
print(f"members: {len(cols)} + 2 distill", flush=True)

def newton(X32, yb, C, pw, iters=12):
    n, d = X32.shape
    sw = np.where(yb > 0.5, pw, 1.0); sw /= sw.mean(); sw32 = sw.astype(np.float32)
    p0, pb = yb.mean(), np.sum(sw * yb) / np.sum(sw); hs = pb * (1 - pb) / (p0 * (1 - p0))
    Xb = np.empty((n, d + 1), np.float32); Xb[:, :d] = X32; Xb[:, d] = 1
    th = np.zeros(d + 1); th[d] = np.log(pb / (1 - pb)); reg = np.zeros(d + 1); reg[:d] = hs / C
    for _ in range(iters):
        p = expit((Xb @ th.astype(np.float32)).astype(float)); w = sw * np.maximum(p * (1 - p), 1e-12)
        g = (Xb.T @ (sw32 * (p.astype(np.float32) - yb.astype(np.float32)))).astype(float) + reg * th
        H = np.zeros((d + 1, d + 1)); sr = np.sqrt(w).astype(np.float32)
        for s in range(0, n, 100_000):
            ch = Xb[s:s + 100_000] * sr[s:s + 100_000, None]; H += (ch.T @ ch).astype(float)
        H[np.diag_indices(d + 1)] += reg; st = np.linalg.solve(H, g); th -= st
        if np.abs(st).max() < 1e-5: break
    return th[:d], th[d]

def cv(Xc, tag):
    t = time.time(); oof = np.zeros(N)
    for tr, va in splits42:
        mu, sd = Xc[tr].mean(0), Xc[tr].std(0) + 1e-12
        w, b = newton((Xc[tr] - mu) / sd, y_f[tr], 0.025, 6.0)
        oof[va] = ((Xc[va] - mu) / sd) @ w + b
    oz = np.where(zo, oof - 50, oof)
    fa = [roc_auc_score(y_i[va], oz[va]) for _, va in splits42]
    print(f"{tag:28s} AUC={roc_auc_score(y_i, oz):.6f} meanFold={np.mean(fa):.6f} f={[round(x,5) for x in fa]} ({time.time()-t:.0f}s)", flush=True)
    return oz

saved = np.load(os.path.join(P7, "meta_v7e_l6_oof.npy"))
print(f"saved l6 (warm-start CV) AUC={roc_auc_score(y_i, np.where(zo, saved - 50, saved)):.6f}", flush=True)
a = cv(X, "l6 with distill (cold)")
names = list(mem7.name.values[cols]) + ["v7_dl", "v7_dx"]
pl10 = [i for i, n in enumerate(names) if "_pl_v3" in n]
print("10f PL members:", [names[i] for i in pl10], flush=True)
keep = [i for i in range(X.shape[1]) if i not in pl10 and i < X.shape[1] - 2]
b = cv(X[:, keep], "l6 without any distilled")
print(f"all distilled members contribution: {roc_auc_score(y_i, a) - roc_auc_score(y_i, b):+.6f}")
