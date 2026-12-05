"""Adım 9-v7a: Hızlı Genişletilmiş v7 Havuzu (461 mevcut + ~22 yeni dürüst model + Ham Log-Odds matrisi).

- Mevcut data/pool_v4/ (461 doğrulanmış SKF(5,42) üye) anında yüklenir; yek_realmlp_pytabkit
  bugünkü 2026-11-29 14:27 sürümüyle güncellenir.
- Yeni indirilen 10 dürüst kaynaktan ~22 yeni temel model (denpugovkin, nirmalpatel02, zhenruiweng,
  sylvie23, kiza123123 exp10/06b/11, kanuriviveknag JAX NN, rishabhbhartiya) eklenir;
  hepsi sıkı SKF(5, seed=42) kat parmak izinden geçirilir.
- Ayrıca en güçlü & ortogonal ~55 modelin HAM KALİBRELİ LOG-ODDS (rank'a ezilmemiş!)
  kat-standartlaştırılmış matrisi (oof_rawlogit.npy, test_rawlogit.npy) üretilir ki
  aşırı yüksek güven kuyruğundaki (p=0.995 vs p=0.80) bilgi kaybı giderilsin!
"""
import os, time
import numpy as np
import pandas as pd
from scipy.special import logit, ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

t0 = time.time()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P4 = os.path.join(ROOT, "data", "pool_v4")
P7 = os.path.join(ROOT, "data", "pool_v7")
KO = os.path.join(ROOT, "data", "kernel_out")
E  = os.path.join(ROOT, "data", "external")
os.makedirs(P7, exist_ok=True)

train = pd.read_csv(os.path.join(ROOT, "data", "train.csv"), usecols=["id", "is_fraud"])
test  = pd.read_csv(os.path.join(ROOT, "data", "test.csv"), usecols=["id"])
tr_ids = train.id.values
te_ids = test.id.values
y = train.is_fraud.values.astype(int)
N, NT = len(y), len(te_ids)
FOLDS = np.load(os.path.join(ROOT, "folds", "folds.npy"))
fold_idxs = [np.where(FOLDS == k)[0] for k in range(5)]

def rank01(x):
    return (rankdata(x) - 0.5) / len(x)

def to_fold_rank(oof):
    rf = np.empty(N, dtype=np.float32)
    for idx in fold_idxs:
        rf[idx] = rank01(oof[idx]).astype(np.float32)
    return rf

def to_clean_raw_logit(oof, tst):
    """Convert raw prob or margin to per-fold standardized, Winsorized log-odds without label leakage."""
    o = np.asarray(oof, dtype=np.float64).ravel()
    t = np.asarray(tst, dtype=np.float64).ravel()
    if o.min() >= 0.0 and o.max() <= 1.0 and t.min() >= 0.0 and t.max() <= 1.0:
        # Probability space -> logit
        o = logit(np.clip(o, 1e-6, 1.0 - 1e-6))
        t = logit(np.clip(t, 1e-6, 1.0 - 1e-6))
    # Per-fold z-score on OOF (label-free, removes fold shift while preserving tail confidence ratios!)
    oz = np.empty(N, dtype=np.float64)
    for idx in fold_idxs:
        m, s = o[idx].mean(), o[idx].std() + 1e-12
        oz[idx] = np.clip((o[idx] - m) / s, -8.0, 8.0)
    # Test z-score on test's own mean/std (label-free, aligns scale to OOF!)
    tz = np.clip((t - t.mean()) / (t.std() + 1e-12), -8.0, 8.0)
    return oz.astype(np.float32), tz.astype(np.float32)

# 1. Load existing 461 members from pool_v4
mem4 = pd.read_csv(os.path.join(P4, "members_v4.csv"))
Rf4  = np.load(os.path.join(P4, "oof_rank_fold.npy"))
Rt4  = np.load(os.path.join(P4, "test_rank.npy"))
print(f"Loaded pool_v4: {len(mem4)} members in {time.time()-t0:.1f}s", flush=True)

# Refresh yek_realmlp_pytabkit with Nov 29 14:27 update
p_yek = os.path.join(KO, "yekenot_ps-s6-e11-realmlp-pytabkit")
if os.path.exists(os.path.join(p_yek, "oof_preds.csv")):
    o_y = pd.read_csv(os.path.join(p_yek, "oof_preds.csv")).set_index("id").loc[tr_ids, "is_fraud"].values
    t_y = pd.read_csv(os.path.join(p_yek, "submission.csv")).set_index("id").loc[te_ids, "is_fraud"].values
    ji = int(np.where(mem4.name.values == "yek_realmlp_pytabkit")[0][0])
    f_aucs = [roc_auc_score(y[idx], o_y[idx]) for idx in fold_idxs]
    ok42 = (f_aucs[2] == max(f_aucs)) and (f_aucs[4] == min(f_aucs)) and ((f_aucs[2] - f_aucs[4]) > 0.004)
    if ok42:
        old_auc = mem4.loc[ji, "mean_fold_auc"]
        Rf4[:, ji] = to_fold_rank(o_y)
        Rt4[:, ji] = rank01(t_y).astype(np.float32)
        mem4.loc[ji, "mean_fold_auc"] = float(np.mean(f_aucs))
        mem4.loc[ji, "global_auc"] = float(roc_auc_score(y, o_y))
        print(f"  Refreshed yek_realmlp_pytabkit: {old_auc:.6f} -> {np.mean(f_aucs):.6f} (ok42={ok42})", flush=True)

# 2. Collect ALL new honest base models
new_rows = []
new_rf = []
new_rt = []
new_raw_o = []
new_raw_t = []
new_raw_names = []

def add_new(name, oof, tst, src):
    oof = np.asarray(oof, dtype=np.float64).ravel()
    tst = np.asarray(tst, dtype=np.float64).ravel()
    if len(oof) != N or len(tst) != NT or not np.isfinite(oof).all() or not np.isfinite(tst).all():
        print(f"  [SKIP BAD] {name} len=({len(oof)},{len(tst)})")
        return
    if np.std(oof) < 1e-12 or np.std(tst) < 1e-12:
        return
    g_auc = float(roc_auc_score(y, oof))
    if g_auc < 0.90:
        print(f"  [SKIP LOW] {name} auc={g_auc:.6f}")
        return
    f_aucs = [float(roc_auc_score(y[idx], oof[idx])) for idx in fold_idxs]
    mf_auc = float(np.mean(f_aucs))
    ok42 = (f_aucs[2] == max(f_aucs)) and (f_aucs[4] == min(f_aucs)) and ((f_aucs[2] - f_aucs[4]) > 0.004)
    rg = rank01(oof)
    fspread = max(rg[idx].mean() for idx in fold_idxs) - min(rg[idx].mean() for idx in fold_idxs)
    status = "OK42" if ok42 else "FAIL42"
    print(f"  [{status}] {name:34s} | src={src:16s} | meanFold={mf_auc:.6f} | f={[round(x,5) for x in f_aucs]}", flush=True)
    if not ok42:
        return
    new_rf.append(to_fold_rank(oof))
    new_rt.append(rank01(tst).astype(np.float32))
    oz, tz = to_clean_raw_logit(oof, tst)
    new_raw_o.append(oz)
    new_raw_t.append(tz)
    new_raw_names.append(name)
    new_rows.append(dict(
        name=name, source=src, is_nested_meta=False,
        global_auc=g_auc, mean_fold_auc=mf_auc,
        fold_spread=float(fspread), ok42=True,
        f0=f_aucs[0], f1=f_aucs[1], f2=f_aucs[2], f3=f_aucs[3], f4=f_aucs[4],
    ))

print("\n=== SCANNING NEWLY DOWNLOADED HONEST SOURCES ===", flush=True)
# A) denpugovkin Scale-Aware Digit GLM
d = os.path.join(KO, "denpugovkin_s6e11-scale-aware-digit-glm", "scale-aware-glm-v22")
if os.path.exists(os.path.join(d, "oof.parquet")):
    odf = pd.read_parquet(os.path.join(d, "oof.parquet")).set_index("id").loc[tr_ids]
    tdf = pd.read_parquet(os.path.join(d, "test_preds.parquet")).set_index("id").loc[te_ids]
    for c in ["prediction_parent", "prediction_scale_glm"]:
        add_new(f"den_{c.replace('prediction_','')}", odf[c].values, tdf[c].values, "denpugovkin")

# B) nirmalpatel02 GLM-Boost Digit-Level Risk Residual (rank-mean of foldavg + refit)
d = os.path.join(KO, "nirmalpatel02_glm-boost-digit-level-risk-residual-learning", "s6e11_beyond_baseline")
if os.path.exists(os.path.join(d, "oof_glm_boost.npy")):
    o = np.load(os.path.join(d, "oof_glm_boost.npy"))
    tf = pd.read_csv(os.path.join(d, "submission_glm_boost_foldavg.csv")).set_index("id").loc[te_ids, "is_fraud"].values
    trf = pd.read_csv(os.path.join(d, "submission_glm_boost_refit.csv")).set_index("id").loc[te_ids, "is_fraud"].values
    add_new("nrm_glm_boost", o, 0.5 * tf + 0.5 * trf, "nirmalpatel02")

# C) zhenruiweng 85-features RealMLP
d = os.path.join(KO, "zhenruiweng_s6e11-85-features-realmlp-for-fraud-prediction")
if os.path.exists(os.path.join(d, "oof_predictions.csv")):
    o = pd.read_csv(os.path.join(d, "oof_predictions.csv")).set_index("id").loc[tr_ids, "is_fraud"].values
    t = pd.read_csv(os.path.join(d, "submission_realmlp_oof0.94883.csv")).set_index("id").loc[te_ids, "is_fraud"].values
    add_new("zhn_realmlp_85f", o, t, "zhenruiweng")

# D) sylvie23 V18 GLM-as-Feature ShallowTree Full-Refit
d = os.path.join(KO, "sylvie23_s6e11-v18-glm-feature-shallowtree-own-triple-blend")
if os.path.exists(os.path.join(d, "oof_V18_GLM_AS_FEATURE.csv")):
    o = pd.read_csv(os.path.join(d, "oof_V18_GLM_AS_FEATURE.csv")).set_index("id").loc[tr_ids, "prediction"].values
    t = pd.read_csv(os.path.join(d, "submission_V18_GLM_AS_FEATURE_FULL_REFIT.csv")).set_index("id").loc[te_ids, "is_fraud"].values
    add_new("syl_v18_glm_feat_tree", o, t, "sylvie23")

# E) kiza123123 Exp10 (5 base models with cv + refit!)
d = os.path.join(KO, "kiza123123_s6e11-exp10-exact-digit-te-glm-boost")
for k in ["glm_joint", "lgbm_glm_boost", "lgbm_p3_l4", "xgb_glm_boost", "xgb_p3_d2"]:
    po = os.path.join(d, f"oof_exp10_{k}.npy")
    pc = os.path.join(d, f"test_exp10_{k}_cv.npy")
    pr = os.path.join(d, f"test_exp10_{k}_refit.npy")
    if os.path.exists(po) and os.path.exists(pc) and os.path.exists(pr):
        add_new(f"kiz10_{k}", np.load(po), 0.5 * np.load(pc) + 0.5 * np.load(pr), "kiza123123")

# F) kiza123123 Exp06b (RealMLP + TabM GPU!)
d = os.path.join(KO, "kiza123123_s6e11-exp06b-realmlp-tabm-gpu")
for k in ["realmlp", "tabm"]:
    po, pt = os.path.join(d, f"oof_exp06b_{k}.npy"), os.path.join(d, f"test_exp06b_{k}.npy")
    if os.path.exists(po) and os.path.exists(pt):
        add_new(f"kiz06b_{k}", np.load(po), np.load(pt), "kiza123123")

# G) kiza123123 Exp11 (CatBoost d3 + PBLD RealMLP + 10-Fold 2-Seed XGB, all cv + refit!)
d = os.path.join(KO, "kiza123123_s6e11-exp11-pbld-realmlp-cb-exp10matrix")
for k in ["cb_d3_p3", "pbld_realmlp", "xgb_10f_2s"]:
    po = os.path.join(d, f"oof_exp11_{k}.npy")
    pc = os.path.join(d, f"test_exp11_{k}_cv.npy")
    pr = os.path.join(d, f"test_exp11_{k}_refit.npy")
    if os.path.exists(po) and os.path.exists(pc) and os.path.exists(pr):
        add_new(f"kiz11_{k}", np.load(po), 0.5 * np.load(pc) + 0.5 * np.load(pr), "kiza123123")

# H) kanuriviveknag JAX Neural Net
d = os.path.join(KO, "kanuriviveknag_credit-card-fraud-jax-neural-net-gbdt-ensemble")
if os.path.exists(os.path.join(d, "oof_jax.csv")):
    o = pd.read_csv(os.path.join(d, "oof_jax.csv"))["oof"].values
    t = pd.read_csv(os.path.join(d, "test_jax.csv"))["test"].values
    add_new("knv_jax_nn", o, t, "kanuriviveknag")

# I) rishabhbhartiya (glm, glm_boost, lgb3)
d = os.path.join(KO, "rishabhbhartiya_s6e11-credit-card-fraud-target-encoding-glm-b")
if os.path.exists(os.path.join(d, "oof_own.csv")):
    odf = pd.read_csv(os.path.join(d, "oof_own.csv")).set_index("id").loc[tr_ids]
    tdf = pd.read_csv(os.path.join(d, "test_own.csv")).set_index("id").loc[te_ids]
    for c in ["glm", "glm_boost", "lgb3"]:
        add_new(f"rsh_{c}", odf[c].values, tdf[c].values, "rishabhbhartiya")

# Combine pool_v4 + new OK42 members into pool_v7
if new_rows:
    Rf7 = np.hstack([Rf4, np.column_stack(new_rf)])
    Rt7 = np.hstack([Rt4, np.column_stack(new_rt)])
    mem7 = pd.concat([mem4, pd.DataFrame(new_rows)], ignore_index=True)
else:
    Rf7, Rt7, mem7 = Rf4, Rt4, mem4

np.save(os.path.join(P7, "oof_rank_fold.npy"), Rf7)
np.save(os.path.join(P7, "test_rank.npy"), Rt7)
mem7.to_csv(os.path.join(P7, "members_v7.csv"), index=False)
print(f"\n>>> SAVED pool_v7 RANK MATRIX: {len(mem7)} verified SKF(5,42) members (+{len(new_rows)} new!) ({time.time()-t0:.1f}s)", flush=True)

# 3. ALSO BUILD RAW CALIBRATED LOG-ODDS MATRIX FOR HIGH-SIGNAL ORTHOGONAL MODELS (preserves extreme tail confidence!)
print("\n=== EXTRACTING RAW CALIBRATED LOG-ODDS MATRIX (TOP DIVERSE FAMILIES) ===", flush=True)
raw_o_list = list(new_raw_o)
raw_t_list = list(new_raw_t)
raw_names  = list(new_raw_names)

def add_raw(nm, o, t):
    if nm in raw_names:
        return
    o = np.asarray(o, dtype=np.float64).ravel()
    t = np.asarray(t, dtype=np.float64).ravel()
    if len(o) != N or len(t) != NT or not np.isfinite(o).all() or not np.isfinite(t).all():
        return
    oz, tz = to_clean_raw_logit(o, t)
    raw_o_list.append(oz)
    raw_t_list.append(tz)
    raw_names.append(nm)

# Add raw log-odds of ALL top orthogonal families:
# 1) All 4 GPT-2 / Language Models!
p = os.path.join(E, "masayakawamata_s6e11-gpt2-target-first-oof")
add_raw("msk_gpt2_tf", np.load(os.path.join(p, "oof_gpt2_target_first.npy")), np.load(os.path.join(p, "test_gpt2_target_first.npy")))
p = os.path.join(E, "megayak_s6e11-target-first-lm")
add_raw("mgy_lm_tf", np.load(os.path.join(p, "lm_oof.npy")), np.load(os.path.join(p, "lm_test.npy")))
p = os.path.join(E, "goodpjw2008_s6e11-target-first-gpt2-seed-2026")
add_raw("gpl_gpt2_s2026", np.load(os.path.join(p, "oof.npy")), np.load(os.path.join(p, "test.npy")))
p = os.path.join(E, "goodpjw2008_s6e11-compact-lm-seed7")
for k, ofn, tfn in [("gpl_lm7", "oof_lm7.npy", "test_lm7.npy"), ("gpl_megalm", "oof_megayak.npy", "test_megayak.npy")]:
    if os.path.exists(os.path.join(p, ofn)):
        add_raw(k, np.load(os.path.join(p, ofn)), np.load(os.path.join(p, tfn)))

# 2) sameershaikh27 10f, 5f, dcnn
for slug, pre in [("sameershaikh27_s6e11-fraud-glm-boost-on-ten-folds", "smr10_"),
                  ("sameershaikh27_s6e11-fraud-glm-boost-seed-bag-and-full-refit", "smr5_"),
                  ("sameershaikh27_s6e11-fraud-digit-sequence-cnn-member", "smr_cnn_")]:
    d = os.path.join(KO, slug)
    for fn in sorted(os.listdir(d)):
        if fn.endswith("_oof.npy"):
            k = fn[:-8]
            pf, pt = os.path.join(d, f"{k}_full.npy"), os.path.join(d, f"{k}_test.npy")
            if os.path.exists(pf) and os.path.exists(pt):
                add_raw(f"{pre}{k}", np.load(os.path.join(d, fn)), 0.5*np.load(pf) + 0.5*np.load(pt))

# 3) sadamtorres (TabPFN 50k/100k + v6 GLM-Boost + v4 Cat/LGB/XGB!)
d = os.path.join(E, "sadamtorres_ps-s6e11-tabpfn-gbdt-oof-test-pairs")
for fn in sorted(os.listdir(d)):
    if fn.startswith("pair_oof_") and fn.endswith(".csv"):
        k = fn[9:-4]
        o = pd.read_csv(os.path.join(d, fn)).set_index("id").loc[tr_ids, "is_fraud"].values
        t = pd.read_csv(os.path.join(d, f"pair_test_{k}.csv")).set_index("id").loc[te_ids, "is_fraud"].values
        add_raw(f"sdm_{k}", o, t)

# 4) megayak tabular + RealMLP
d = os.path.join(KO, "megayak_s6e11-per-value-digit-te-shallow-tree-stack")
for fn in sorted(os.listdir(d)):
    if fn.startswith("oof_") and fn.endswith(".npy"):
        k = fn[4:-4]
        pf, pa = os.path.join(d, f"refit_{k}.npy"), os.path.join(d, f"foldavg_{k}.npy")
        if os.path.exists(pf) and os.path.exists(pa):
            add_raw(f"mgy_k_{k}", np.load(os.path.join(d, fn)), 0.5*np.load(pf) + 0.5*np.load(pa))
d = os.path.join(E, "megayak_s6e11-realmlp-member")
for k in ("mlp", "mlp4"):
    add_raw(f"mgy_rmlp_{k}", np.load(os.path.join(d, f"{k}_oof.npy")), np.load(os.path.join(d, f"{k}_test.npy")))

# 5) next2060 v3 (GLM-boost + RealMLP)
d = os.path.join(E, "next2060_s6e11-next2060-oof")
o_df = pd.read_csv(os.path.join(d, "oof.csv")).set_index("id").loc[tr_ids]
t_df = pd.read_csv(os.path.join(d, "test.csv")).set_index("id").loc[te_ids]
for c in o_df.columns:
    if c in ("fold", "is_fraud"): continue
    if (c + "_refit3") in t_df.columns and c in t_df.columns:
        add_raw(f"nxt_{c}", o_df[c].values, 0.5*t_df[c].values + 0.5*t_df[c+"_refit3"].values)
    elif c in t_df.columns:
        add_raw(f"nxt_{c}", o_df[c].values, t_df[c].values)

# 6) wenimohamed (BPE + RealMLP + TabM) & xiffly (11 models including posterior_bpe)
d = os.path.join(E, "wenimohamed_s6e11-diverse-bpe-realmlp-tabm-oof-pack")
for fn in sorted(os.listdir(d)):
    if fn.endswith("_oof.npy"):
        k = fn[:-8]
        tp = os.path.join(d, f"{k}_test.npy")
        if os.path.exists(tp):
            add_raw(f"wen_{k}", np.load(os.path.join(d, fn)), np.load(tp))

d = os.path.join(E, "xiffly_s6e11-eleven-models-oof-0-951227", "models")
for sub in sorted(os.listdir(d)):
    zp = os.path.join(d, sub, "predictions.npz")
    if os.path.exists(zp):
        z = np.load(zp, allow_pickle=False)
        add_raw(f"xif_{sub}", z["oof_margin"], z["test_margin"])

# 7) goodpjw2008 oof-bank (70 clean models — raw log-odds/probs!)
d = os.path.join(E, "goodpjw2008_s6e11-oof-bank")
if os.path.exists(os.path.join(d, "oof_matrix.npy")):
    import json
    man = json.load(open(os.path.join(d, "manifest.json")))
    Om = np.load(os.path.join(d, "oof_matrix.npy"), mmap_mode="r")
    Tm = np.load(os.path.join(d, "test_matrix.npy"), mmap_mode="r")
    for j, m in enumerate(man["models"]):
        nm = m["name"] if isinstance(m, dict) else str(m)
        if "wide" not in nm.lower() and "stack" not in nm.lower():
            add_raw(f"gpw_{nm}", Om[:, j], Tm[:, j])

# 8) malyshevdanil pooled-stack-v9 (32 models)
d = os.path.join(E, "malyshevdanil_s6e11-pooled-stack-v9")
if os.path.exists(os.path.join(d, "pool_bank.npz")):
    import json
    z = np.load(os.path.join(d, "pool_bank.npz"), allow_pickle=False)
    man = json.load(open(os.path.join(d, "pool_manifest.json")))
    for j, nm in enumerate(man["names"]):
        add_raw(f"mly_{nm}", z["oof"][:, j], z["test"][:, j])

# 9) yekenot RealMLP / TabM & busyaprime top models
for slug, nm in [("yekenot_ps-s6-e11-realmlp-pytorch", "yek_realmlp_pytorch"),
                 ("yekenot_ps-s6-e11-realmlp-pytabkit", "yek_realmlp_pytabkit"),
                 ("yekenot_ps-s6-e11-tabm-pytabkit", "yek_tabm_pytabkit")]:
    d = os.path.join(KO, slug)
    if os.path.exists(os.path.join(d, "oof_preds.csv")):
        o = pd.read_csv(os.path.join(d, "oof_preds.csv")).set_index("id").loc[tr_ids, "is_fraud"].values
        t = pd.read_csv(os.path.join(d, "submission.csv")).set_index("id").loc[te_ids, "is_fraud"].values
        add_raw(nm, o, t)

Ro_raw = np.column_stack(raw_o_list)
Rt_raw = np.column_stack(raw_t_list)
np.save(os.path.join(P7, "oof_rawlogit.npy"), Ro_raw)
np.save(os.path.join(P7, "test_rawlogit.npy"), Rt_raw)
pd.Series(raw_names, name="name").to_csv(os.path.join(P7, "rawlogit_names.csv"), index=False)
print(f">>> SAVED pool_v7 RAW LOG-ODDS MATRIX: {len(raw_names)} models | shape={Ro_raw.shape} ({time.time()-t0:.1f}s)", flush=True)
