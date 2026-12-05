"""Adım 8-v5 Final Montaj & Doğrulama:
Tüm ALL-396 ultra-temiz (0 sızıntı, 0 dış meta-stack, 0 sızıntılı pseudo-distill)
bileşenlerini diskten yükler, kuramsal olarak temiz çoklu-link + çoklu-pos_weight
birleştirmelerini exact SKF(5, seed=42) üzerinde kıyaslar, final ağırlıkları denetler
ve iki final submission dosyasını tam bütünlük testleriyle üretir:
  - Slot 1: submissions/sub_v5_championship_roc_auc_all396_zones.csv
  - Slot 2: submissions/sub_v5_lowvar_c012_clusterbal_all396_zones.csv
"""
import os
import numpy as np
import pandas as pd
from scipy.special import ndtri, logit, expit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "data", "pool_v4")

train = pd.read_csv(os.path.join(ROOT, "data", "train.csv"))
test = pd.read_csv(os.path.join(ROOT, "data", "test.csv"))
y_i = train["is_fraud"].values.astype(int)
y_f = y_i.astype(np.float64)
N, NT = len(y_i), len(test)
FOLDS = np.load(os.path.join(ROOT, "folds", "folds.npy"))
splits42 = [(np.where(FOLDS != k)[0], np.where(FOLDS == k)[0]) for k in range(5)]

FLAGS = ["ip_country_mismatch", "is_ai_generated_scam_attempt", "billing_shipping_mismatch",
         "is_foreign_transaction", "used_vpn", "is_new_merchant"]
def get_zones(df):
    r, v = df.merchant_risk_score.values, df.velocity_score.values
    clean = (df.cvv_retry_count.values == 0) & (df.prior_disputes.values == 0) & ~df[FLAGS].any(axis=1).values
    return (r < 13.1) | ((v <= 4.1) & (r <= 20)) | (clean & (((v <= 4.1) & (r <= 33.8)) | ((v <= 6) & (r <= 25))))
zo, zt = get_zones(train), get_zones(test)
assert y_i[zo].sum() == 0

def load_z(key):
    o = np.load(os.path.join(P, f"meta_{key}_oof.npy"))
    t = np.load(os.path.join(P, f"meta_{key}_tst.npy"))
    mu, sd = o.mean(), o.std() + 1e-12
    return (o - mu) / sd, (t - mu) / sd

def eval_oof(name, oof):
    oz = np.where(zo, oof - 50.0, oof)
    fa = [roc_auc_score(y_i[va], oz[va]) for _, va in splits42]
    pa, mfa, ap = roc_auc_score(y_i, oz), float(np.mean(fa)), average_precision_score(y_i, oz)
    print(f"  {name:62s} | poolAUC={pa:.6f} | meanFold={mfa:.6f} | AP={ap:.6f} | f={[round(x,5) for x in fa]}")
    return pa, mfa, ap, fa

def save_final_sub(tag, oof_raw, test_raw):
    oof_z = np.where(zo, oof_raw - 50.0, oof_raw)
    test_z = np.where(zt, test_raw - 50.0, test_raw)
    sub_rank = (rankdata(test_z) - 0.5) / NT
    sub_path = os.path.join(ROOT, "submissions", f"sub_{tag}.csv")
    df_sub = pd.DataFrame({"id": test.id.values, "is_fraud": sub_rank})
    df_sub.to_csv(sub_path, index=False)
    np.save(os.path.join(ROOT, "oof", f"train_oof_{tag}.npy"), oof_z)
    np.save(os.path.join(ROOT, "preds", f"test_preds_{tag}.npy"), test_z)

    # Strict integrity assertions
    assert len(df_sub) == NT == 299_984
    assert list(df_sub.columns) == ["id", "is_fraud"]
    assert np.array_equal(df_sub["id"].values, test["id"].values)
    assert np.isfinite(sub_rank).all()
    assert (sub_rank == sub_rank.min()).sum() == 1
    assert sub_rank[zt].max() < sub_rank[~zt].min()
    assert sub_rank.min() > 0.0 and sub_rank.max() < 1.0

    fa = [roc_auc_score(y_i[va], oof_z[va]) for _, va in splits42]
    pa, mfa, ap = roc_auc_score(y_i, oof_z), float(np.mean(fa)), average_precision_score(y_i, oof_z)
    print(f"\n  >>> SAVED & VERIFIED: {sub_path}")
    print(f"      SKF(5,42) poolAUC={pa:.6f} | meanFold={mfa:.6f} | AP={ap:.6f} | f={[round(x,5) for x in fa]}")
    print(f"      rows={len(df_sub):,} | NaNs=0 | min_ties=1 | zone_max={sub_rank[zt].max():.6f} < nonzone_min={sub_rank[~zt].min():.6f}")
    return oof_z, test_z, sub_rank, fa, pa, mfa, ap

# Load all saved ALL-396 components
l1_o, l1_t     = load_z("ucall_logit_pw1")
l3_o, l3_t     = load_z("ucall_logit_hpw3")
l6_o, l6_t     = load_z("ucall_logit_hpw6")
l10_o, l10_t   = load_z("ucall_logit_hpw10")
l15_o, l15_t   = load_z("ucall_logit_hpw15")
ul6_o, ul6_t   = load_z("ucall_ulogit_hpw6")
hy6_o, hy6_t   = load_z("ucall_hybrid_hpw6")
pr6_o, pr6_t   = load_z("ucall_probit_hpw6")
pr3_o, pr3_t   = load_z("ucall_probit_hpw3")
c12_o, c12_t   = load_z("ucall_logit_hpw6_c012")
cb6_o, cb6_t   = load_z("ucall_cbal_logit_hpw6")
cb1_o, cb1_t   = load_z("ucall_cbal_logit_pw1")
cbp_o, cbp_t   = load_z("ucall_cbal_probit_hpw6")

print("=== 1. PRINCIPLED MULTI-LINK + MULTI-POS-WEIGHT CANDIDATES (SKF 5, seed=42) ===")
cands = [
    ("Only Logit pw=6 (C=0.025)", l6_o, l6_t),
    ("Only Upper-Logit pw=6 (C=0.025)", ul6_o, ul6_t),
    ("Only Logit pw=10 (C=0.025)", l10_o, l10_t),
    ("A) 40% L6 + 40% UL6 + 20% Hyb6",
     0.40*l6_o + 0.40*ul6_o + 0.20*hy6_o,
     0.40*l6_t + 0.40*ul6_t + 0.20*hy6_t),
    ("B) 35% L6 + 35% UL6 + 20% L10 + 10% Hyb6",
     0.35*l6_o + 0.35*ul6_o + 0.20*l10_o + 0.10*hy6_o,
     0.35*l6_t + 0.35*ul6_t + 0.20*l10_t + 0.10*hy6_t),
    ("C) 30% L6 + 30% UL6 + 20% L10 + 10% Hyb6 + 10% L3",
     0.30*l6_o + 0.30*ul6_o + 0.20*l10_o + 0.10*hy6_o + 0.10*l3_o,
     0.30*l6_t + 0.30*ul6_t + 0.20*l10_t + 0.10*hy6_t + 0.10*l3_t),
    ("D) 30% L6 + 30% UL6 + 15% L10 + 15% Hyb6 + 5% L3 + 5% C12",
     0.30*l6_o + 0.30*ul6_o + 0.15*l10_o + 0.15*hy6_o + 0.05*l3_o + 0.05*c12_o,
     0.30*l6_t + 0.30*ul6_t + 0.15*l10_t + 0.15*hy6_t + 0.05*l3_t + 0.05*c12_t),
    ("E) AP-Anchored: 25%L6 + 25%UL6 + 15%L10 + 15%Hyb6 + 10%L3 + 10%L1",
     0.25*l6_o + 0.25*ul6_o + 0.15*l10_o + 0.15*hy6_o + 0.10*l3_o + 0.10*l1_o,
     0.25*l6_t + 0.25*ul6_t + 0.15*l10_t + 0.15*hy6_t + 0.10*l3_t + 0.10*l1_t),
    ("F) Broad Multi-pw+Link: 25%L6+25%UL6+15%L10+10%L15+10%Hyb6+10%L3+5%Pr6",
     0.25*l6_o + 0.25*ul6_o + 0.15*l10_o + 0.10*l15_o + 0.10*hy6_o + 0.10*l3_o + 0.05*pr6_o,
     0.25*l6_t + 0.25*ul6_t + 0.15*l10_t + 0.10*l15_t + 0.10*hy6_t + 0.10*l3_t + 0.05*pr6_t),
]
best = None
for nm, bo, bt in cands:
    pa, mfa, ap, fa = eval_oof(nm, bo)
    if best is None or mfa > best[3]:
        best = (nm, bo, bt, mfa, pa, ap, fa)

# Slot 2: Ultra-Low-Variance Private LB Insurance (C=0.012 + Cluster-Balanced + AP/AUC Balanced)
lowvar_o = 0.40*c12_o + 0.25*cb6_o + 0.15*cbp_o + 0.10*cb1_o + 0.10*l1_o
lowvar_t = 0.40*c12_t + 0.25*cb6_t + 0.15*cbp_t + 0.10*cb1_t + 0.10*l1_t
eval_oof("SLOT-2 Low-Var ClusterBal (C=0.012 + AP-Balanced)", lowvar_o)

print("\n=== 2. SAVING & VERIFYING FINAL v5 SUBMISSIONS ===")
print(f"Slot 1 Championship Winner: {best[0]}")
_, _, sub1, fa1, pa1, mfa1, ap1 = save_final_sub("v5_championship_roc_auc_all396_zones", best[1], best[2])
_, _, sub2, fa2, pa2, mfa2, ap2 = save_final_sub("v5_lowvar_c012_clusterbal_all396_zones", lowvar_o, lowvar_t)

# Check exact Top 20 weights of ALL396 Logit pw=6 C=0.025 (1 quick full fit ~8s)
mem = pd.read_csv(os.path.join(P, "members_v4.csv"))
Rf = np.load(os.path.join(P, "oof_rank_fold.npy"), mmap_mode="r")
ok = mem.ok42.values & ~mem.is_nested_meta.values & ~mem.name.str.contains("pseudo_distill", case=False).values
cand = np.where(ok)[0]
order = cand[np.argsort(-mem.mean_fold_auc.values[cand])]
samp = np.sort(np.random.default_rng(0).choice(N, 120_000, replace=False))
S = ndtri(np.clip(np.asarray(Rf[samp][:, order], dtype=np.float64), 1e-6, 1 - 1e-6))
S = (S - S.mean(0)) / (S.std(0) + 1e-12)
Cm = (S.T @ S) / len(samp)
sel = []
for i in range(len(order)):
    if all(Cm[i, j] < 0.9998 for j in sel):
        sel.append(i)
cols = order[sel]
Xo_l = logit(np.clip(np.asarray(Rf[:, cols], dtype=np.float64), 1e-6, 1 - 1e-6))
mu, sd = Xo_l.mean(0), Xo_l.std(0) + 1e-12
X = (Xo_l - mu) / sd
d = len(cols)
sw = np.where(y_f > 0.5, 6.0, 1.0); sw /= sw.mean()
p0, pbar = float(y_f.mean()), float(np.sum(sw * y_f) / np.sum(sw))
h_scale = (pbar * (1 - pbar)) / (p0 * (1 - p0))
Xb32 = np.empty((N, d + 1), dtype=np.float32); Xb32[:, :d] = X.astype(np.float32); Xb32[:, d] = 1.0
sw32 = sw.astype(np.float32); yb32 = y_f.astype(np.float32)
th = np.zeros(d + 1); th[d] = np.log(pbar / (1 - pbar))
reg = np.zeros(d + 1); reg[:d] = (1.0 / 0.025) * h_scale
for _ in range(9):
    z = (Xb32 @ th.astype(np.float32)).astype(np.float64)
    p = expit(z)
    w = sw * np.maximum(p * (1 - p), 1e-12)
    g = (Xb32.T @ (sw32 * (p.astype(np.float32) - yb32))).astype(np.float64) + reg * th
    Xw = Xb32 * np.sqrt(w).astype(np.float32)[:, None]
    H = (Xw.T @ Xw).astype(np.float64); H[np.diag_indices(d + 1)] += reg
    step = np.linalg.solve(H, g); th -= step
    if np.max(np.abs(step)) < 1e-5:
        break
ws = pd.Series(th[:d], index=mem.name.values[cols])
print("\n=== 3. TOP 20 |WEIGHTS| OF ALL-396 LOGIT pw=6.0 C_eff=0.025 (ZERO LEAKAGE!) ===")
print(ws.reindex(ws.abs().sort_values(ascending=False).index[:20]).round(4).to_string())

# 5-fold head-to-head vs the earlier v3 (0.95311 LB)
v3_oof = np.load(os.path.join(ROOT, "oof", "train_oof_s8_pool_lr_c0.03_zones_v3.npy"))
v3_fa = [roc_auc_score(y_i[va], v3_oof[va]) for _, va in splits42]
v3_pa, v3_mfa, v3_ap = roc_auc_score(y_i, v3_oof), float(np.mean(v3_fa)), average_precision_score(y_i, v3_oof)
print("\n=== 4. 5-FOLD HEAD-TO-HEAD vs earlier v3 (0.95311 LB) ON EXACT SKF(5, seed=42) ===")
for k in range(5):
    print(f"  Fold {k}: v3={v3_fa[k]:.6f} | v5_champ={fa1[k]:.6f} ({fa1[k]-v3_fa[k]:+.6f}) | v5_lowvar={fa2[k]:.6f} ({fa2[k]-v3_fa[k]:+.6f})")
print(f"  MEAN : v3={v3_mfa:.6f} | v5_champ={mfa1:.6f} ({mfa1-v3_mfa:+.6f}) | v5_lowvar={mfa2:.6f} ({mfa2-v3_mfa:+.6f})")
print(f"  POOL : v3={v3_pa:.6f} | v5_champ={pa1:.6f} ({pa1-v3_pa:+.6f}) | v5_lowvar={pa2:.6f} ({pa2-v3_pa:+.6f})")
print(f"  AP   : v3={v3_ap:.6f} | v5_champ={ap1:.6f} ({ap1-v3_ap:+.6f}) | v5_lowvar={ap2:.6f} ({ap2-v3_ap:+.6f})")

v3_sub = pd.read_csv(os.path.join(ROOT, "submissions", "sub_s8_pool_lr_c0.03_zones_v3.csv")).is_fraud.values
s18_sub = pd.read_csv(os.path.join(ROOT, "submissions", "sub_s8_simple18_lr_zones.csv")).is_fraud.values
print("\n=== 5. TEST SPEARMAN CORRELATIONS ===")
print(f"  v5_champ  vs v3       : {spearmanr(sub1, v3_sub).statistic:.6f}")
print(f"  v5_champ  vs simple18 : {spearmanr(sub1, s18_sub).statistic:.6f}")
print(f"  v5_champ  vs v5_lowvar: {spearmanr(sub1, sub2).statistic:.6f}")
print(f"  v5_lowvar vs v3       : {spearmanr(sub2, v3_sub).statistic:.6f}")
print(f"  v5_lowvar vs simple18 : {spearmanr(sub2, s18_sub).statistic:.6f}")
