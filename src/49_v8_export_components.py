"""Adım 10-v8: %100 FULL-REFIT Test Matrisi + 1M Satır Distilasyon Full-Refit + Saf Rank v8 Stacker.

Neden v6 (0.95327 LB) > v7_grand (0.95321 LB) oldu ve bunu nasıl aşarız?
  1. v7'de %10 RawLogOdds (0.952688 zayıf bileşen) ve testte 50% fold_avg seyreltmesi vardı;
     v6'da ise %0 RawLogOdds ve %100 full-refit vardı!
  2. Ayrıca pool_v4/v7'de goodpjw2008, megayak, sameershaikh27, next2060, kiza123123, nirmalpatel02
     modellerinin *_full / refit_* test dosyalarını 50/50 fold_avg ile seyreltmiştik; oysa
     goodpjw2008 wide_lm_stack_test.npy'de %100 FULL-REFIT kullandı (+25% daha fazla nadir digit-key verisi!).
  3. Bu betik:
     a) Tüm 412 seçkin model için %100 FULL-REFIT test rank matrisini oluşturur (full/refit olan her modelde %100 refit!).
     b) Kendi 2 sızıntısız distilasyon modelimizi (LGB d3 + XGB d3) TÜM 700k train (gerçek y) + 300k test
        (v7_grand süper öğretmen yumuşak hedefleri) = 1.000.000 satır üzerinde %100 FULL-REFIT ile testte yeniden eğitir!
     c) Saf Rank-Space (0% RawLogOdds) v8_elite Newton-Cholesky stacker'ını %100 full-refit test tahminiyle çalıştırır.
     d) İki ultra-temiz v8 adayı üretip doğrular:
        - sub_v8a_fullrefit_70v8_30gpalm_zones.csv (70% v8_fullrefit + 30% gpa_wide_lm)
        - sub_v8b_fullrefit_65v8_28gpalm_7monya_zones.csv (65% v8_fullrefit + 28% gpa_wide_lm + 7% monya1)
        - sub_v8c_fullrefit_pure_0ext_zones.csv (%0 dış stack, saf 412 model full-refit)
"""
import os, sys, gc, glob, time, warnings
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from scipy.special import ndtri, logit, expit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
from features_token27 import build_token27_keys, compute_fold_nested_te

P7 = os.path.join(ROOT, "data", "pool_v7")
E  = os.path.join(ROOT, "data", "external")
KO = os.path.join(ROOT, "data", "kernel_out")

train = pd.read_csv(os.path.join(ROOT, "data", "train.csv"))
test  = pd.read_csv(os.path.join(ROOT, "data", "test.csv"))
y_i = train["is_fraud"].values.astype(int)
y_f = y_i.astype(np.float64)
tr_ids, te_ids = train["id"].values, test["id"].values
N, NT = len(y_i), len(test)
FOLDS = np.load(os.path.join(ROOT, "folds", "folds.npy"))
splits42 = [(np.where(FOLDS != k)[0], np.where(FOLDS == k)[0]) for k in range(5)]
fold_idxs = [np.where(FOLDS == k)[0] for k in range(5)]

FLAGS = ["ip_country_mismatch", "is_ai_generated_scam_attempt", "billing_shipping_mismatch",
         "is_foreign_transaction", "used_vpn", "is_new_merchant"]
def get_zones(df):
    r, v = df.merchant_risk_score.values, df.velocity_score.values
    clean = (df.cvv_retry_count.values == 0) & (df.prior_disputes.values == 0) & ~df[FLAGS].any(axis=1).values
    return (r < 13.1) | ((v <= 4.1) & (r <= 20)) | (clean & (((v <= 4.1) & (r <= 33.8)) | ((v <= 6) & (r <= 25))))
zo, zt = get_zones(train), get_zones(test)
assert y_i[zo].sum() == 0

def rank01(x):
    return (rankdata(x) - 0.5) / len(x)

def to_fold_rank(oof):
    rf = np.empty(N, dtype=np.float32)
    for idx in fold_idxs:
        rf[idx] = rank01(oof[idx]).astype(np.float32)
    return rf

# ==============================================================================
# 1. BUILD 100% FULL-REFIT OVERRIDES FOR ALL MODELS THAT PUBLISHED FULL/REFIT TEST
# ==============================================================================
print("=== 1. BUILDING 100% FULL-REFIT TEST OVERRIDES ===", flush=True)
full_overrides = {}

def reg_full(name, arr):
    arr = np.asarray(arr, dtype=np.float64).ravel()
    if len(arr) == NT and np.isfinite(arr).all() and np.std(arr) > 1e-12:
        full_overrides[name] = rank01(arr).astype(np.float32)

# goodpjw2008 artifacts (*_full.npy)
d = os.path.join(E, "goodpjw2008_s6e11-fraud-series-artifacts")
for p in sorted(glob.glob(os.path.join(d, "*_full.npy"))):
    k = os.path.basename(p)[:-9]
    reg_full(f"gpa_{k}", np.load(p))

# megayak tabular (refit_*.npy)
d = os.path.join(KO, "megayak_s6e11-per-value-digit-te-shallow-tree-stack")
for p in sorted(glob.glob(os.path.join(d, "refit_*.npy"))):
    k = os.path.basename(p)[6:-4]
    reg_full(f"mgy_k_{k}", np.load(p))

# sameershaikh27 (*_full.npy)
for slug, pre in [("sameershaikh27_s6e11-fraud-glm-boost-on-ten-folds", "smr10_"),
                  ("sameershaikh27_s6e11-fraud-glm-boost-seed-bag-and-full-refit", "smr5_"),
                  ("sameershaikh27_s6e11-fraud-digit-sequence-cnn-member", "smr_cnn_")]:
    d = os.path.join(KO, slug)
    for p in sorted(glob.glob(os.path.join(d, "*_full.npy"))):
        k = os.path.basename(p)[:-9]
        reg_full(f"{pre}{k}", np.load(p))

# next2060 (*_refit3)
d = os.path.join(E, "next2060_s6e11-next2060-oof")
t_nxt = pd.read_csv(os.path.join(d, "test.csv")).set_index("id").loc[te_ids]
for c in t_nxt.columns:
    if c.endswith("_refit3"):
        reg_full(f"nxt_{c[:-7]}", t_nxt[c].values)

# nirmalpatel02 (submission_glm_boost_refit.csv)
p = os.path.join(KO, "nirmalpatel02_glm-boost-digit-level-risk-residual-learning", "s6e11_beyond_baseline", "submission_glm_boost_refit.csv")
if os.path.exists(p):
    reg_full("nrm_glm_boost", pd.read_csv(p).set_index("id").loc[te_ids, "is_fraud"].values)

# kiza123123 Exp10 & Exp11 (*_refit.npy)
d = os.path.join(KO, "kiza123123_s6e11-exp10-exact-digit-te-glm-boost")
for k in ["glm_joint", "lgbm_glm_boost", "lgbm_p3_l4", "xgb_glm_boost", "xgb_p3_d2"]:
    p = os.path.join(d, f"test_exp10_{k}_refit.npy")
    if os.path.exists(p):
        reg_full(f"kiz10_{k}", np.load(p))

d = os.path.join(KO, "kiza123123_s6e11-exp11-pbld-realmlp-cb-exp10matrix")
for k in ["cb_d3_p3", "pbld_realmlp", "xgb_10f_2s"]:
    p = os.path.join(d, f"test_exp11_{k}_refit.npy")
    if os.path.exists(p):
        reg_full(f"kiz11_{k}", np.load(p))

print(f"  Registered {len(full_overrides)} 100% FULL-REFIT test prediction upgrades!", flush=True)

# 2. (49) Full-refit damıtma tahminleri 45'te kaydedildi -> yeniden eğitme yok, yükle.
dl_t_full = np.load(os.path.join(ROOT, "preds", "test_preds_v7_clean_distill_lgb_d3_fullrefit.npy"))
dx_t_full = np.load(os.path.join(ROOT, "preds", "test_preds_v7_clean_distill_xgb_d3_fullrefit.npy"))

# ==============================================================================
# 3. FIT v8 ELITE PURE RANK-ONLY STACKER WITH 100% FULL-REFIT TEST MATRIX!
# ==============================================================================
print("\n=== 3. FITTING v8 ELITE PURE RANK-ONLY STACKER (0% RawLogOdds, 100% FULL-REFIT TEST!) ===", flush=True)
mem7 = pd.read_csv(os.path.join(P7, "members_v7.csv"))
Rf7 = np.load(os.path.join(P7, "oof_rank_fold.npy"))
Rt7 = np.load(os.path.join(P7, "test_rank.npy"))

# Apply 100% FULL-REFIT overrides to Rt7 copy!
Rt7_full = Rt7.copy()
n_up = 0
for j, nm in enumerate(mem7.name.values):
    if nm in full_overrides:
        Rt7_full[:, j] = full_overrides[nm]
        n_up += 1
print(f"  Applied {n_up} 100% full-refit test columns into Rt7_full!", flush=True)

ok_core = (np.arange(len(mem7)) < 461) & mem7.ok42.values & ~mem7.is_nested_meta.values & ~mem7.name.str.contains("pseudo_distill", case=False).values
ok_new_elite = (np.arange(len(mem7)) >= 461) & mem7.ok42.values & (mem7.mean_fold_auc.values >= 0.9488)
cand = np.where(ok_core | ok_new_elite)[0]

order = cand[np.argsort(-mem7.mean_fold_auc.values[cand])]
samp = np.sort(np.random.default_rng(0).choice(N, 120_000, replace=False))
S = ndtri(np.clip(Rf7[samp][:, order].astype(np.float64), 1e-6, 1 - 1e-6))
S = (S - S.mean(0)) / (S.std(0) + 1e-12)
Cm = (S.T @ S) / len(samp)
sel = []
for i in range(len(order)):
    if all(Cm[i, j] < 0.9998 for j in sel):
        sel.append(i)
cols = order[sel]

dl_o = np.load(os.path.join(ROOT, "oof", "train_oof_v7_clean_distill_lgb_d3.npy"))
dx_o = np.load(os.path.join(ROOT, "oof", "train_oof_v7_clean_distill_xgb_d3.npy"))

Uo = np.hstack([Rf7[:, cols], to_fold_rank(dl_o)[:, None], to_fold_rank(dx_o)[:, None]])
Ut_full = np.hstack([Rt7_full[:, cols], rank01(dl_t_full).astype(np.float32)[:, None], rank01(dx_t_full).astype(np.float32)[:, None]])
del Rf7, Rt7, Rt7_full; gc.collect()

Uo = np.clip(Uo, np.float32(1e-6), np.float32(1.0 - 1e-6))
Ut_full = np.clip(Ut_full, np.float32(1e-6), np.float32(1.0 - 1e-6))

def fit_lr_damped_newton(X32, yb, C_eff, pos_weight=1.0, max_iter=10):
    n, d = X32.shape
    sw = np.where(yb > 0.5, pos_weight, 1.0); sw /= sw.mean()
    sw32 = sw.astype(np.float32)
    p0, pbar = float(yb.mean()), float(np.sum(sw * yb) / np.sum(sw))
    h_scale = (pbar * (1.0 - pbar)) / (p0 * (1.0 - p0))
    Xb32 = np.empty((n, d + 1), dtype=np.float32)
    Xb32[:, :d] = X32; Xb32[:, d] = 1.0
    yb32 = yb.astype(np.float32, copy=False)
    theta = np.zeros(d + 1, dtype=np.float64); theta[d] = np.log(pbar / (1.0 - pbar))
    reg = np.zeros(d + 1, dtype=np.float64); reg[:d] = (1.0 / C_eff) * h_scale
    for _ in range(max_iter):
        z = (Xb32 @ theta.astype(np.float32)).astype(np.float64)
        p = expit(z)
        w = sw * np.maximum(p * (1.0 - p), 1e-12)
        grad = (Xb32.T @ (sw32 * (p.astype(np.float32) - yb32))).astype(np.float64) + reg * theta
        H = np.zeros((d + 1, d + 1), dtype=np.float64)
        sw_root = np.sqrt(w).astype(np.float32)
        for s in range(0, n, 100_000):
            e = min(n, s + 100_000)
            chunk = Xb32[s:e] * sw_root[s:e, None]
            H += (chunk.T @ chunk).astype(np.float64)
        H[np.diag_indices(d + 1)] += reg
        step = np.linalg.solve(H, grad)
        theta -= step
        if np.max(np.abs(step)) < 1e-5:
            break
    del Xb32
    return theta[:d], float(theta[d])

def full_refit_test(Xo32, Xt32, C_eff, pos_weight):
    mu = Xo32.mean(0, dtype=np.float64).astype(np.float32)
    sd = (Xo32.std(0, dtype=np.float64) + 1e-12).astype(np.float32)
    Z = (Xo32 - mu) / sd
    wf, bf = fit_lr_damped_newton(Z, y_f, C_eff, pos_weight)
    del Z; gc.collect()
    return (((Xt32 - mu) / sd) @ wf.astype(np.float32)).astype(np.float64) + bf

# OOFs are IDENTICAL to step 44 (already saved in data/pool_v7/meta_v7e_*_oof.npy!) -> only fit 1 full-refit per component (10s each!)
def zstd_pair(o, t):
    mu, sd = o.mean(), o.std() + 1e-12
    return (o - mu) / sd, (t - mu) / sd

Xo_l, Xt_l = logit(Uo).astype(np.float32), logit(Ut_full).astype(np.float32)
o_l6  = np.load(os.path.join(P7, "meta_v7e_l6_oof.npy"))
t_l6  = full_refit_test(Xo_l, Xt_l, 0.025, 6.0)
o_l10 = np.load(os.path.join(P7, "meta_v7e_l10_oof.npy"))
t_l10 = full_refit_test(Xo_l, Xt_l, 0.025, 10.0)
o_l3  = np.load(os.path.join(P7, "meta_v7e_l3_oof.npy"))
t_l3  = full_refit_test(Xo_l, Xt_l, 0.025, 3.0)
del Xo_l, Xt_l; gc.collect()

Xo_u = np.log((Uo + np.float32(0.03)) / (np.float32(1.0) - Uo)).astype(np.float32)
Xt_u = np.log((Ut_full + np.float32(0.03)) / (np.float32(1.0) - Ut_full)).astype(np.float32)
o_u6 = np.load(os.path.join(P7, "meta_v7e_u6_oof.npy"))
t_u6 = full_refit_test(Xo_u, Xt_u, 0.025, 6.0)
del Xo_u, Xt_u; gc.collect()

Po, Pt = ndtri(Uo).astype(np.float32), ndtri(Ut_full).astype(np.float32)
Lo, Lt = logit(Uo).astype(np.float32), logit(Ut_full).astype(np.float32)
sp = Po.std(0, dtype=np.float64).astype(np.float32) + np.float32(1e-12)
sl = Lo.std(0, dtype=np.float64).astype(np.float32) + np.float32(1e-12)
Xo_h = (0.5 * (Po / sp) + 0.5 * (Lo / sl)).astype(np.float32)
Xt_h = (0.5 * (Pt / sp) + 0.5 * (Lt / sl)).astype(np.float32)
del Po, Pt, Lo, Lt, Uo, Ut_full; gc.collect()
o_h6 = np.load(os.path.join(P7, "meta_v7e_h6_oof.npy"))
t_h6 = full_refit_test(Xo_h, Xt_h, 0.025, 6.0)
del Xo_h, Xt_h; gc.collect()

zl6, zl6t   = zstd_pair(o_l6, t_l6)
zu6, zu6t   = zstd_pair(o_u6, t_u6)
zl10, zl10t = zstd_pair(o_l10, t_l10)
zl3, zl3t   = zstd_pair(o_l3, t_l3)
zh6, zh6t   = zstd_pair(o_h6, t_h6)

v8p_o, v8p_t = zstd_pair(0.30*zl6 + 0.30*zu6 + 0.15*zl10 + 0.15*zh6 + 0.10*zl3,
                         0.30*zl6t + 0.30*zu6t + 0.15*zl10t + 0.15*zh6t + 0.10*zl3t)

# Load gpa_wide_lm_stack_nested & monya1
Rf7_m = np.load(os.path.join(P7, "oof_rank_fold.npy"), mmap_mode="r")
Rt7_m = np.load(os.path.join(P7, "test_rank.npy"), mmap_mode="r")
gi = int(np.where(mem7.name.values == "gpa_wide_lm_stack_nested")[0][0])
go, gt = zstd_pair(logit(np.clip(np.asarray(Rf7_m[:, gi], dtype=np.float64), 1e-6, 1 - 1e-6)),
                   logit(np.clip(np.asarray(Rt7_m[:, gi], dtype=np.float64), 1e-6, 1 - 1e-6)))

zp_m = np.load(os.path.join(E, "monya1_s6e11-34m-lm-oof-pack", "monya1_34m_lm_stack.npz"))
mo_r = logit(np.clip(to_fold_rank(zp_m["oof_logit"].astype(np.float64)).astype(np.float64), 1e-6, 1 - 1e-6))
mt_r = logit(np.clip(rank01(zp_m["test_logit"].astype(np.float64)).astype(np.float64), 1e-6, 1 - 1e-6))
mo, mt = zstd_pair(mo_r, mt_r)


# ==============================================================================
# 4. (49) BİLEŞENLERİ KAYDET + v8a'yı birebir yeniden üret + ablasyon
# ==============================================================================
OUTD = os.path.join(ROOT, "kaggle_upload", "s6e11-v8-stack-components"); os.makedirs(OUTD, exist_ok=True)
np.savez_compressed(os.path.join(OUTD, "v8_components.npz"),
    train_id=tr_ids, test_id=te_ids,
    oof_l6=o_l6, oof_u6=o_u6, oof_l10=o_l10, oof_h6=o_h6, oof_l3=o_l3,
    test_l6=t_l6, test_u6=t_u6, test_l10=t_l10, test_h6=t_h6, test_l3=t_l3,
    oof_gpa_lm=go, test_gpa_lm=gt)
o8 = 0.70*v8p_o + 0.30*go; t8 = 0.70*v8p_t + 0.30*gt
oz8 = np.where(zo, o8 - 50, o8); tz8 = np.where(zt, t8 - 50, t8)
ref_o = np.load(os.path.join(ROOT, "oof", "train_oof_v8a_fullrefit_70v8_30gpalm_zones.npy"))
ref_t = np.load(os.path.join(ROOT, "preds", "test_preds_v8a_fullrefit_70v8_30gpalm_zones.npy"))
print("max|oof - v8a| =", np.abs(oz8 - ref_o).max(), " max|test - v8a| =", np.abs(tz8 - ref_t).max())
sub = pd.read_csv(os.path.join(ROOT, "submissions", "sub_v8a_fullrefit_70v8_30gpalm_zones.csv")).is_fraud.values
print("spearman(test, sub_v8a) =", spearmanr(tz8, sub).statistic, "| AUC v8a =", roc_auc_score(y_i, oz8))
pd.DataFrame({"name": list(mem7.name.values[cols]) + ["own_v7_clean_distill_lgb_d3", "own_v7_clean_distill_xgb_d3"],
              "source": list(mem7.source.values[cols]) + ["own", "own"],
              "mean_fold_auc": list(mem7.mean_fold_auc.values[cols]) + [roc_auc_score(y_i, dl_o), roc_auc_score(y_i, dx_o)]}
            ).to_csv(os.path.join(OUTD, "v8_members.csv"), index=False)
print("members:", len(cols) + 2)
