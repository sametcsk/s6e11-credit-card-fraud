"""Adım 11: Son gün yeni public üyeleri v8a'nın üstüne ekleme testi (seviye-2, dürüst CV).

- Aday: kiza123123 exp05/06a/07/09 ve sylvie23 v15 OOF/test çıktıları (havuzda yok).
- Kat kontrolü: SKF(5,42) parmak izi (pool_v7 ile aynı kural: kat 2 en iyi, kat 4 en kötü, fark > 0.004)
  + v8a OOF ile kat-başına AUC tutarlılığı.
- Test: LR( probit-rank v8a , probit-rank yeni üyeler ), CV = SKF(5, seed=7), sonra zones.
  Karşılaştırma: aynı CV'de yalnız v8a. Kazanç < ~0.00005 ise gönderme.
"""
import os, glob, sys
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KO = os.path.join(ROOT, "data", "kernel_out")
tr = pd.read_csv(os.path.join(ROOT, "data", "train.csv"))
te = pd.read_csv(os.path.join(ROOT, "data", "test.csv"), usecols=["id"])
y = tr.is_fraud.values.astype(int); N, NT = len(y), len(te)
FOLDS = np.load(os.path.join(ROOT, "folds", "folds.npy"))
fidx = [np.where(FOLDS == k)[0] for k in range(5)]

FLAGS = ["ip_country_mismatch", "is_ai_generated_scam_attempt", "billing_shipping_mismatch",
         "is_foreign_transaction", "used_vpn", "is_new_merchant"]
def zones(df):
    r, v = df.merchant_risk_score.values, df.velocity_score.values
    clean = (df.cvv_retry_count.values == 0) & (df.prior_disputes.values == 0) & ~df[FLAGS].any(axis=1).values
    return (r < 13.1) | ((v <= 4.1) & (r <= 20)) | (clean & (((v <= 4.1) & (r <= 33.8)) | ((v <= 6) & (r <= 25))))
zo = zones(tr); zt = zones(pd.read_csv(os.path.join(ROOT, "data", "test.csv")))

def r01(x): return (rankdata(x) - 0.5) / len(x)
def fold_rank(o):
    out = np.empty(N)
    for ix in fidx: out[ix] = r01(o[ix])
    return out

BASE = sys.argv[1] if len(sys.argv) > 1 else "v8a_fullrefit_70v8_30gpalm_zones"
bo = np.load(os.path.join(ROOT, "oof", f"train_oof_{BASE}.npy"))
bt = np.load(os.path.join(ROOT, "preds", f"test_preds_{BASE}.npy"))
print(f"base {BASE}: AUC={roc_auc_score(y, bo):.6f}  folds={[round(roc_auc_score(y[i], bo[i]),5) for i in fidx]}")

# --- candidates ---
cands = {}
for slug in ["kiza123123_s6e11-exp09-2way-logreg-fm-dcnv2-gpu", "kiza123123_s6e11-exp07-expanded-pvte-lgbm-cb-xgb",
             "kiza123123_s6e11-exp06a-pervalue-te-shallow-xgb", "kiza123123_s6e11-exp05-stump-bin4096-plr-mlp"]:
    d = os.path.join(KO, slug)
    for p in sorted(glob.glob(os.path.join(d, "oof_*.npy"))):
        k = os.path.basename(p)[4:-4]
        pt = os.path.join(d, f"test_{k}.npy")
        if not os.path.exists(pt) or k.endswith(("meta", "ens", "final")):
            continue  # meta/ens = stack çıktıları, nested belgesi yok -> dışarıda
        o, t = np.load(p).astype(np.float64).ravel(), np.load(pt).astype(np.float64).ravel()
        if len(o) == N and len(t) == NT and np.isfinite(o).all() and np.isfinite(t).all():
            cands[f"kiz_{k}"] = (o, t)
d = os.path.join(KO, "sylvie23_s6e11-v15-own-shallowtree-xgb-rankblend-ablation")
for p in sorted(glob.glob(os.path.join(d, "oof_V15_*.csv"))):
    k = os.path.basename(p)[4:-4]
    pt = os.path.join(d, f"test_{k}.csv")
    if os.path.exists(pt):
        o = pd.read_csv(p); t = pd.read_csv(pt)
        oc = [c for c in o.columns if c != "id"][-1]; tc = [c for c in t.columns if c != "id"][-1]
        if "id" in o.columns: o = o.set_index("id").loc[tr.id.values]
        if "id" in t.columns: t = t.set_index("id").loc[te.id.values]
        cands[f"syl_{k}"] = (o[oc].values.astype(float), t[tc].values.astype(float))

keep = {}
for k, (o, t) in cands.items():
    fa = [roc_auc_score(y[i], o[i]) for i in fidx]
    ok42 = (fa[2] == max(fa)) and (fa[4] == min(fa)) and (fa[2] - fa[4] > 0.004)
    c = np.corrcoef(ndtri(np.clip(fold_rank(o), 1e-6, 1 - 1e-6)), ndtri(np.clip(fold_rank(bo), 1e-6, 1 - 1e-6)))[0, 1]
    print(f"  {k:32s} AUC={roc_auc_score(y, o):.6f} mf={np.mean(fa):.6f} ok42={ok42} corr(v8a)={c:.4f}")
    if ok42 and np.mean(fa) >= 0.945:
        keep[k] = (o, t)
print(f"kept {len(keep)}: {list(keep)}")

def P(x): return ndtri(np.clip(x, 1e-6, 1 - 1e-6))
Xo = [P(fold_rank(bo))] + [P(fold_rank(o)) for o, _ in keep.values()]
Xt = [P(r01(bt))] + [P(r01(t)) for _, t in keep.values()]
Xo, Xt = np.column_stack(Xo), np.column_stack(Xt)
mu, sd = Xo.mean(0), Xo.std(0); Xo, Xt = (Xo - mu) / sd, (Xt - mu) / sd

spl = list(StratifiedKFold(5, shuffle=True, random_state=7).split(Xo, y))
def cv(cols, C=0.03):
    o = np.zeros(N)
    for a, b in spl:
        m = LogisticRegression(C=C, max_iter=500, tol=1e-6).fit(Xo[a][:, cols], y[a]); o[b] = Xo[b][:, cols] @ m.coef_.ravel()
    oz = np.where(zo, o - 50, o)
    return roc_auc_score(y, oz), [roc_auc_score(y[b], oz[b]) for _, b in spl]

a0, f0 = cv([0])
print(f"\nL2 CV(seed7) base only     : {a0:.6f}")
allc = list(range(Xo.shape[1]))
a1, f1 = cv(allc)
print(f"L2 CV(seed7) base + {len(keep)} new  : {a1:.6f}  delta={a1-a0:+.6f}  fold deltas={[round(x-y_,6) for x,y_ in zip(f1,f0)]}")
for j, k in enumerate(keep, 1):
    aj, _ = cv([0, j]); print(f"   base + {k:30s}: {aj-a0:+.6f}")
m = LogisticRegression(C=0.03, max_iter=500, tol=1e-6).fit(Xo, y)
print("coef:", dict(zip(["base"] + list(keep), np.round(m.coef_.ravel(), 3))))
if len(sys.argv) > 2 and sys.argv[2] == "save":
    t = Xt @ m.coef_.ravel(); t = np.where(zt, t - 50, t); s = r01(t)
    assert s[zt].max() < s[~zt].min()
    out = os.path.join(ROOT, "submissions", f"sub_v9_{BASE[:3]}_plus_new_l2_zones.csv")
    pd.DataFrame({"id": te.id.values, "is_fraud": s}).to_csv(out, index=False); print("Yazıldı:", out)
