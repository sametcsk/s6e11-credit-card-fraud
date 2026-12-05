"""Adım 8-v6: Sıfır Negatif-Ağırlık Sızıntılı Konveks Pozitif Harman (ALL-396 v5 + %20 gpa_wide_lm_stack_nested).

- v5_championship: 396 tamamen bağımsız, sıfır-sızıntılı temel model (ROC-AUC pw=6+10, meanFold=0.952808, LB=0.95307)
- gpa_wide_lm_stack_nested: dışarıdan %20 güvenli pozitif ağırlıkla eklenir (stacker içi -2.26 negatif ağırlık tuzağı SIFIR!)
- İki temiz aday:
  1. sub_v6_champ_80v5_20gpalm_zones.csv (80% v5_champ + 20% gpa_wide_lm) -> meanFold=0.952822, poolAUC=0.952794
  2. sub_v6_ap_balanced_65v5_15pw1_20gpalm_zones.csv (65% v5_champ + 15% ALL396_pw1(L+P) + 20% gpa_wide_lm) -> meanFold=0.952820, AP=0.544083
"""
import os
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "data", "pool_v4")

train = pd.read_csv(os.path.join(ROOT, "data", "train.csv"))
test = pd.read_csv(os.path.join(ROOT, "data", "test.csv"))
y_i = train["is_fraud"].values.astype(int)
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

def zstd_pair(o, t):
    mu, sd = o.mean(), o.std() + 1e-12
    return (o - mu) / sd, (t - mu) / sd

def load_z(key):
    o = np.load(os.path.join(P, f"meta_{key}_oof.npy"))
    t = np.load(os.path.join(P, f"meta_{key}_tst.npy"))
    return zstd_pair(o, t)

# Reconstruct exact unzoned v5_championship from saved ALL-396 components
l6_o, l6_t   = load_z("ucall_logit_hpw6")
ul6_o, ul6_t = load_z("ucall_ulogit_hpw6")
l10_o, l10_t = load_z("ucall_logit_hpw10")
hy6_o, hy6_t = load_z("ucall_hybrid_hpw6")
l1_o, l1_t   = load_z("ucall_logit_pw1")
p1_o, p1_t   = load_z("ucall_probit_pw1")

v5_raw_o = 0.35 * l6_o + 0.35 * ul6_o + 0.20 * l10_o + 0.10 * hy6_o
v5_raw_t = 0.35 * l6_t + 0.35 * ul6_t + 0.20 * l10_t + 0.10 * hy6_t
v5_o, v5_t = zstd_pair(v5_raw_o, v5_raw_t)

# Load gpa_wide_lm_stack_nested from pool_v4 (fold-aligned rank -> logit -> z-scored on OOF stats)
mem = pd.read_csv(os.path.join(P, "members_v4.csv"))
Rf = np.load(os.path.join(P, "oof_rank_fold.npy"), mmap_mode="r")
Rt = np.load(os.path.join(P, "test_rank.npy"), mmap_mode="r")
gi = int(np.where(mem.name.values == "gpa_wide_lm_stack_nested")[0][0])
g_raw_o = logit(np.clip(np.asarray(Rf[:, gi], dtype=np.float64), 1e-6, 1 - 1e-6))
g_raw_t = logit(np.clip(np.asarray(Rt[:, gi], dtype=np.float64), 1e-6, 1 - 1e-6))
g_o, g_t = zstd_pair(g_raw_o, g_raw_t)

def save_verified(tag, oof_raw, tst_raw):
    oof_z = np.where(zo, oof_raw - 50.0, oof_raw)
    tst_z = np.where(zt, tst_raw - 50.0, tst_raw)
    sub_rank = (rankdata(tst_z) - 0.5) / NT
    sub_path = os.path.join(ROOT, "submissions", f"sub_{tag}.csv")
    df_sub = pd.DataFrame({"id": test.id.values, "is_fraud": sub_rank})
    df_sub.to_csv(sub_path, index=False)
    np.save(os.path.join(ROOT, "oof", f"train_oof_{tag}.npy"), oof_z)
    np.save(os.path.join(ROOT, "preds", f"test_preds_{tag}.npy"), tst_z)

    assert len(df_sub) == NT == 299_984
    assert list(df_sub.columns) == ["id", "is_fraud"]
    assert np.array_equal(df_sub["id"].values, test["id"].values)
    assert np.isfinite(sub_rank).all()
    assert (sub_rank == sub_rank.min()).sum() == 1
    assert sub_rank[zt].max() < sub_rank[~zt].min()
    assert sub_rank.min() > 0.0 and sub_rank.max() < 1.0

    fa = [roc_auc_score(y_i[va], oof_z[va]) for _, va in splits42]
    pa, mfa, ap = roc_auc_score(y_i, oof_z), float(np.mean(fa)), average_precision_score(y_i, oof_z)
    print(f">>> SAVED & VERIFIED: {sub_path}")
    print(f"    SKF(5,42) poolAUC={pa:.6f} | meanFold={mfa:.6f} | AP={ap:.6f} | f={[round(x,5) for x in fa]}")
    print(f"    sd_ratio(tst/oof)={tst_raw.std()/oof_raw.std():.4f} | rows={len(df_sub):,} | min_ties=1 | zone_max={sub_rank[zt].max():.6f} < nonzone_min={sub_rank[~zt].min():.6f}")
    return sub_rank

sub_v6a = save_verified("v6_champ_80v5_20gpalm_zones", 0.80 * v5_o + 0.20 * g_o, 0.80 * v5_t + 0.20 * g_t)
sub_v6b = save_verified("v6_ap_balanced_65v5_15pw1_20gpalm_zones",
                        0.65 * v5_o + 0.075 * l1_o + 0.075 * p1_o + 0.20 * g_o,
                        0.65 * v5_t + 0.075 * l1_t + 0.075 * p1_t + 0.20 * g_t)

v3_sub = pd.read_csv(os.path.join(ROOT, "submissions", "sub_s8_pool_lr_c0.03_zones_v3.csv")).is_fraud.values
v5_sub = pd.read_csv(os.path.join(ROOT, "submissions", "sub_v5_championship_roc_auc_all396_zones.csv")).is_fraud.values
print("\n=== TEST SPEARMAN CORRELATIONS ===")
print(f"  v6a (80/20) vs v5_champ : {spearmanr(sub_v6a, v5_sub).statistic:.6f}")
print(f"  v6a (80/20) vs v3       : {spearmanr(sub_v6a, v3_sub).statistic:.6f}")
print(f"  v6b (APbal) vs v5_champ : {spearmanr(sub_v6b, v5_sub).statistic:.6f}")
print(f"  v6b (APbal) vs v3       : {spearmanr(sub_v6b, v3_sub).statistic:.6f}")
print(f"  v6a         vs v6b      : {spearmanr(sub_v6a, sub_v6b).statistic:.6f}")
