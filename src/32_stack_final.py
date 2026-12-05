"""Adım 8c: Final LR stack — pruned41 (seçim yanlılıklı) üyeler hariç, C taraması devamı, zones, submission."""
import os, time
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
import sys
TAG = sys.argv[1] if len(sys.argv) > 1 else "v2"
# seçim yanlılığı / sızıntılı stack / kendi stack çıktılarımız (s8_)
BAD = ("p41", "pruned41", "super5", "stack3fam", "foldnorm", "v2_plus_v1", "distill_v2", "super_teacher_v2", "s8_")
ok = (mem.oof_auc.values >= 0.945) & ~np.array([n.startswith("own_") and any(b in n for b in BAD) for n in mem.name])
order = np.where(ok)[0][np.argsort(-mem.oof_auc.values[ok])]
R = np.load(os.path.join(P, "oof_rank.npy"), mmap_mode="r")
samp = np.sort(np.random.default_rng(0).choice(len(y), 120_000, replace=False))
S = ndtri(np.asarray(R[samp][:, order], dtype=np.float64)); S = (S - S.mean(0)) / S.std(0)
Cm = (S.T @ S) / len(samp); sel = []
for i in range(len(order)):
    if all(Cm[i, j] < 0.9995 for j in sel):
        sel.append(i)
cols = order[sel]; names = mem.name.values[cols]
print(f"Üye: {len(mem)} -> filtre: {ok.sum()} -> kopyasız: {len(cols)}", flush=True)
Xo = ndtri(np.asarray(R[:, cols], dtype=np.float64))
Xt = ndtri(np.load(os.path.join(P, "test_rank.npy"))[:, cols].astype(np.float64))
mu, sd = Xo.mean(0), Xo.std(0)
Zo, Zt = ((Xo - mu) / sd).astype(np.float32), ((Xt - mu) / sd).astype(np.float32)
del Xo, Xt
zo_tr = None

splits = list(StratifiedKFold(5, shuffle=True, random_state=7).split(np.zeros(len(y)), y))
res = {}
for Cc in [0.03]:
    t = time.time(); oof = np.zeros(len(y))
    for tr, va in splits:
        m = LogisticRegression(C=Cc, max_iter=400, tol=1e-5).fit(Zo[tr], y[tr])
        oof[va] = Zo[va] @ m.coef_.ravel()
    res[Cc] = oof
    print(f"LR C={Cc}: AUC={roc_auc_score(y, oof):.6f} AP={average_precision_score(y, oof):.6f} ({time.time()-t:.0f}s)", flush=True)

Cb = max(res, key=lambda c: roc_auc_score(y, res[c]))
m = LogisticRegression(C=Cb, max_iter=600, tol=1e-6).fit(Zo, y)
test_z = Zt @ m.coef_.ravel()
oof = res[Cb]

# zones
import importlib.util
FLAGS = ["ip_country_mismatch", "is_ai_generated_scam_attempt", "billing_shipping_mismatch",
         "is_foreign_transaction", "used_vpn", "is_new_merchant"]
def zones(df):
    r, v = df.merchant_risk_score.values, df.velocity_score.values
    clean = (df.cvv_retry_count.values == 0) & (df.prior_disputes.values == 0) & ~df[FLAGS].any(axis=1).values
    return (r < 13.1) | ((v <= 4.1) & (r <= 20)) | (clean & (((v <= 4.1) & (r <= 33.8)) | ((v <= 6) & (r <= 25))))
tr_df = pd.read_csv(os.path.join(ROOT, "data", "train.csv")); te_df = pd.read_csv(os.path.join(ROOT, "data", "test.csv"))
zo, zt = zones(tr_df), zones(te_df)
oof_z = np.where(zo, oof - 50, oof); test_zz = np.where(zt, test_z - 50, test_z)
print(f"FINAL C={Cb} + zones: AUC={roc_auc_score(y, oof_z):.6f} AP={average_precision_score(y, oof_z):.6f}", flush=True)

# korelasyon kontrolü: eski şampiyonla test rank korelasyonu
old = pd.read_csv(os.path.join(ROOT, "submissions", "sub_10f_full51_distill3_plus_richglm_nestedbm_zones.csv"))
from scipy.stats import spearmanr
print("Test spearman vs eski şampiyon:", round(spearmanr(old.is_fraud.values, test_zz).statistic, 5))

p = 1 / (1 + np.exp(-np.clip(test_zz, -40, 40)))
p = np.clip(p, 1e-9, 1 - 1e-9)
sub = pd.DataFrame({"id": te_df.id.values, "is_fraud": p})
out = os.path.join(ROOT, "submissions", f"sub_s8_pool_lr_c{Cb}_zones_{TAG}.csv")
assert len(sub) == 299984 and np.isfinite(sub.is_fraud).all()
sub.to_csv(out, index=False)
np.save(os.path.join(ROOT, "oof", f"train_oof_s8_pool_lr_zones_{TAG}.npy"), oof_z)
np.save(os.path.join(ROOT, "preds", f"test_preds_s8_pool_lr_zones_{TAG}.npy"), test_zz)
print("Yazıldı:", out)
print(pd.Series(m.coef_.ravel(), index=names).sort_values(key=np.abs, ascending=False).head(12).round(3).to_string())
