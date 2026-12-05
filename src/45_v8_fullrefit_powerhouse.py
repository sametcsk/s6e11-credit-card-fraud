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

# ==============================================================================
# 2. 100% FULL-REFIT (1,000,000 ROWS!) FOR OUR 2 LEAK-FREE DISTILLED MODELS
#    (Uses 700k true train + 300k v7_rank_l1 full-refit calibrated teacher probs!)
#    Note: OOF stays 100% untouched (strictly leak-free 5-fold CV from step 43!).
# ==============================================================================
print("\n=== 2. 100% FULL-REFIT (700k TRAIN + 300k TEST = 1M ROWS) FOR CLEAN DISTILLED LGB & XGB ===", flush=True)
t_ref = time.time()
orig = pd.read_csv(os.path.join(ROOT, "data", "credit_card_fraud_2026.csv"))
features = [c for c in train.columns if c not in ("id", "is_fraud")]
cat_cols = [c for c in features if train[c].dtype == "object"]
X_base = train[features].copy()
Xt_base = test[features].copy()
for c in cat_cols:
    X_base[c] = X_base[c].astype("category")
    Xt_base[c] = pd.Categorical(Xt_base[c], categories=X_base[c].cat.categories)

k_tr = build_token27_keys(train, orig)
k_te = build_token27_keys(test, orig)
# Build full-data nested TE for train (5-fold OOF TE on train, full-700k TE on test!)
tr_te_full = pd.DataFrame(index=np.arange(N))
te_te_accum = None
# Use exact compute_fold_nested_te with all 700k as tr_i for test, and inner OOF TE for train!
dummy_va = np.array([0])
tr_te_all, _, te_te_all = compute_fold_nested_te(k_tr, k_te, y_i, np.arange(N), dummy_va, smooth=20.0, seed=42)

# Calibrated full-data teacher probs on test (from v7_rank_l1 full-refit log-odds!)
p_te_full = expit(np.load(os.path.join(P7, "meta_v7_rank_l1_tst_full.npy")))
print(f"  Full-refit calibrated teacher prob on test: mean={p_te_full.mean():.5f} p99={np.quantile(p_te_full,0.99):.4f}", flush=True)

X_tr_all = pd.concat([X_base.reset_index(drop=True), tr_te_all], axis=1)
X_te_all = pd.concat([Xt_base.reset_index(drop=True), te_te_all], axis=1)
X_1m = pd.concat([X_tr_all, X_te_all], ignore_index=True)
y_1m = np.concatenate([y_i.astype(np.float64), p_te_full])
w_1m = np.concatenate([np.ones(N, dtype=np.float32), np.full(NT, 0.65, dtype=np.float32)])

# 2a) Full-refit LightGBM (2500 trees -> 1.15x more trees for 1.25x more rows)
dtr = lgb.Dataset(X_1m, label=y_1m, weight=w_1m)
bst_full = lgb.train(
    dict(objective="cross_entropy", learning_rate=0.04, max_depth=3, num_leaves=6,
         min_child_samples=75, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
         reg_alpha=1.0, reg_lambda=5.0, n_jobs=-1, seed=999, verbose=-1),
    dtr, num_boost_round=2500
)
dl_t_full = bst_full.predict(X_te_all)

# 2b) Full-refit XGBoost (2000 trees)
xm_full = xgb.XGBRegressor(
    objective="reg:logistic", tree_method="hist", enable_categorical=True,
    n_estimators=2000, learning_rate=0.04, max_depth=3,
    subsample=0.8, colsample_bytree=0.75, min_child_weight=25,
    reg_alpha=1.0, reg_lambda=5.0, max_bin=512, n_jobs=-1, random_state=999
)
xm_full.fit(X_1m, y_1m, sample_weight=w_1m, verbose=False)
dx_t_full = xm_full.predict(X_te_all)

np.save(os.path.join(ROOT, "preds", "test_preds_v7_clean_distill_lgb_d3_fullrefit.npy"), dl_t_full)
np.save(os.path.join(ROOT, "preds", "test_preds_v7_clean_distill_xgb_d3_fullrefit.npy"), dx_t_full)
dl_t_5f = np.load(os.path.join(ROOT, "preds", "test_preds_v7_clean_distill_lgb_d3.npy"))
dx_t_5f = np.load(os.path.join(ROOT, "preds", "test_preds_v7_clean_distill_xgb_d3.npy"))
print(f"  1M-row Full-Refit done in {time.time()-t_ref:.1f}s | rho(LGB full vs 5f)={spearmanr(dl_t_full, dl_t_5f).statistic:.5f} | rho(XGB full vs 5f)={spearmanr(dx_t_full, dx_t_5f).statistic:.5f}", flush=True)
del X_1m, X_tr_all, X_te_all, X_base, Xt_base, tr_te_all, te_te_all, k_tr, k_te, orig; gc.collect()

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

def eval_and_save(tag, o, t):
    oz = np.where(zo, o - 50.0, o)
    tz = np.where(zt, t - 50.0, t)
    sub = (rankdata(tz) - 0.5) / NT
    sub_path = os.path.join(ROOT, "submissions", f"sub_{tag}.csv")
    pd.DataFrame({"id": test.id.values, "is_fraud": sub}).to_csv(sub_path, index=False)
    np.save(os.path.join(ROOT, "oof", f"train_oof_{tag}.npy"), oz)
    np.save(os.path.join(ROOT, "preds", f"test_preds_{tag}.npy"), tz)
    assert len(sub) == NT == 299_984 and np.isfinite(sub).all() and (sub == sub.min()).sum() == 1
    assert sub[zt].max() < sub[~zt].min()
    fa = [roc_auc_score(y_i[va], oz[va]) for _, va in splits42]
    print(f"  >>> {tag:44s} | pool={roc_auc_score(y_i,oz):.6f} | mf={np.mean(fa):.6f} | AP={average_precision_score(y_i,oz):.6f} | sd_r={t.std()/o.std():.4f} | f={[round(x,5) for x in fa]}", flush=True)
    return sub

print("\n=== 4. SWEEPING & SAVING v8 FULL-REFIT CANDIDATES ===", flush=True)
s_v8c = eval_and_save("v8c_fullrefit_pure_0ext_zones", v8p_o, v8p_t)
s_v8d = eval_and_save("v8d_fullrefit_80v8_20gpalm_zones", 0.80*v8p_o + 0.20*go, 0.80*v8p_t + 0.20*gt)
s_v8a = eval_and_save("v8a_fullrefit_70v8_30gpalm_zones", 0.70*v8p_o + 0.30*go, 0.70*v8p_t + 0.30*gt)
s_v8b = eval_and_save("v8b_fullrefit_65v8_28gpalm_7monya_zones", 0.65*v8p_o + 0.28*go + 0.07*mo, 0.65*v8p_t + 0.28*gt + 0.07*mt)

v6_sub = pd.read_csv(os.path.join(ROOT, "submissions", "sub_v6_champ_80v5_20gpalm_zones.csv")).is_fraud.values
v5_sub = pd.read_csv(os.path.join(ROOT, "submissions", "sub_v5_championship_roc_auc_all396_zones.csv")).is_fraud.values
print("\n=== TEST SPEARMAN CORRELATIONS ===")
print(f"  v8c (pure fullrefit) vs v5 (0.95307): {spearmanr(s_v8c, v5_sub).statistic:.6f}")
print(f"  v8d (80/20 fullref)  vs v6 (0.95327): {spearmanr(s_v8d, v6_sub).statistic:.6f}")
print(f"  v8a (70/30 fullref)  vs v6 (0.95327): {spearmanr(s_v8a, v6_sub).statistic:.6f}")
print(f"  v8b (65/28/7 fullref)vs v6 (0.95327): {spearmanr(s_v8b, v6_sub).statistic:.6f}")
