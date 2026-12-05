"""Adım 8-v4a: Temiz, genişletilmiş ve SKF(5,42) parmak izi doğrulanmış üye havuzu.

Önceki 30_build_member_pool.py'deki eksikler giderildi:
  1. Kendi sızıntılı/OOF-budanmış/bileşik dosyalarımız kesin olarak dışlanır
     (base_margin_over_logreg, s7_optuna/pruned41, s6_prune, distill_v1 bileşik kopyaları),
     temiz logreg_spline_token_te_v1 ve kat-hizalı tabm_token27_v1 korunur.
  2. Yeni indirilen doğrulanmış SKF(5,42) bankaları doğrudan eklenir:
     megayak GLM-boost + RealMLP, sameershaikh27 (10f GLM-boost, 5f GLM-boost, Digit-CNN,
     RealMLP/GLM), malyshevdanil pool_bank (lazyyeou + ebm_private_int5 + joint_token),
     güncel next2060 v3 (glmboost_cnt, glmboost_pair_cnt), yekenot (RealMLP/TabM),
     sanikamal, mayankraaz, masayakawamata tabpack, muhakabartay/arizalfirdaus123/aikoog.
  3. Her üye için SKF(5,42) kat parmak izi (Kat 2 en yüksek, Kat 4 en düşük) kontrol edilir.
  4. Etiketsiz kat-içi rank hizalama (oof_rank_fold.npy) + global rank birlikte üretilir.
  5. Çıktı data/pool_v4/ altına yazılır (mevcut data/pool/ dosyalarına dokunulmaz).
"""
import os, glob, re, json, time
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E = os.path.join(ROOT, "data", "external")
KO = os.path.join(ROOT, "data", "kernel_out")
OUT = os.path.join(ROOT, "data", "pool_v4")
os.makedirs(OUT, exist_ok=True)

t0 = time.time()
train = pd.read_csv(os.path.join(ROOT, "data", "train.csv"), usecols=["id", "is_fraud"])
test_ids = pd.read_csv(os.path.join(ROOT, "data", "test.csv"), usecols=["id"])["id"].values
y = train["is_fraud"].values.astype(int)
tr_ids = train["id"].values
N, NT = len(y), len(test_ids)
FOLDS = np.load(os.path.join(ROOT, "folds", "folds.npy"))

# Sızıntılı, OOF-budanmış (pruned41) veya kendi bileşik kopyalarımız
STRICT_OWN_BAD = (
    "p41", "pruned41", "super5", "stack3fam", "foldnorm", "v2_plus_v1",
    "distill_v2", "super_teacher_v2", "s8_",
    "base_margin_over_logreg", "s7_optuna", "s6_prune",
    "stack_clean_core5", "distill_lgb_xgb_50_50", "distill_all_families_v1",
    "realmlp_token27_v1",
)

members = {}  # name -> (oof, tst, src, is_nested_meta)


def rank01(v):
    return (rankdata(v) - 0.5) / len(v)


def add(name, oof, tst, src, is_nested_meta=False):
    oof = np.asarray(oof, dtype=np.float64).ravel()
    tst = np.asarray(tst, dtype=np.float64).ravel()
    if oof.shape[0] != N or tst.shape[0] != NT:
        return
    if not (np.isfinite(oof).all() and np.isfinite(tst).all()):
        return
    if np.std(oof) < 1e-12 or np.std(tst) < 1e-12:
        return
    members[name] = (oof, tst, src, bool(is_nested_meta))


def pairs(d, oof_pat, test_fmt, prefix, src, skip_substrings=()):
    if not os.path.isdir(d):
        return
    for p in sorted(glob.glob(os.path.join(d, oof_pat))):
        key = re.match(oof_pat.replace("*", "(.*)"), os.path.basename(p)).group(1)
        if any(s in key.lower() for s in skip_substrings):
            continue
        tp = os.path.join(d, test_fmt.format(key))
        if os.path.exists(tp):
            add(f"{prefix}{key}", np.load(p, allow_pickle=False), np.load(tp, allow_pickle=False), src)


# 1) Kendi temiz modellerimiz (STRICT_OWN_BAD hariç)
for p in sorted(glob.glob(os.path.join(ROOT, "oof", "train_oof_*.npy"))):
    key = os.path.basename(p)[10:-4]
    if any(b in key for b in STRICT_OWN_BAD):
        continue
    tp = os.path.join(ROOT, "preds", f"test_preds_{key}.npy")
    if os.path.exists(tp):
        add(f"own_{key}", np.load(p, allow_pickle=False), np.load(tp, allow_pickle=False), "own")

# 2) Standart oof_X / test_X bankaları (eski + yeni)
for ds, pre, skips in [
    ("goodpjw2008_s6e11-oof-bank", "gpw_", ()),
    ("alexchilton_s6e11-oof-predictions", "alx_", ()),
    ("dariushafshar_s6e11-golem-oof-library", "dgo_", ()),
    ("dariushafshar_s6e11-gpu-oof-members", "dgp_", ()),
    ("mathsonchain_s6e11-fraud-oof-test-17-single-models", "moc_", ()),
    ("wenimohamed_s6e11-diverse-bpe-realmlp-tabm-oof-pack", "wen_", ()),
    ("dimitriostsiakoulias_s6e11-fraud-stack-oof-test-predictions", "dim_", ()),
    ("sanikamal_s6e11-fraud-gbdt-oof-and-test-predictions", "snk_", ()),
]:
    pairs(os.path.join(E, ds), "oof_*.npy", "test_{}.npy", pre, ds, skips)

pairs(os.path.join(E, "sk20220623_s6e11-oof-predictions"), "oof_*.npy", "pred_{}.npy", "skx_", "sk20220623", ("stack", "blend"))
pairs(os.path.join(E, "sometimessubodh_ps6e11-dataset"), "*_oof.npy", "{}_preds.npy", "sub_", "subodh", ("stack", "blend"))

# 3) goodpjw2008 artifacts + nested wide stacks (flag: is_nested_meta=True)
d = os.path.join(E, "goodpjw2008_s6e11-fraud-series-artifacts")
for p in sorted(glob.glob(os.path.join(d, "*_oof.npy"))):
    key = os.path.basename(p)[:-8]
    p_full = os.path.join(d, key + "_full.npy")
    p_test = os.path.join(d, key + "_test.npy")
    if os.path.exists(p_full) and os.path.exists(p_test):
        tst = 0.5 * rank01(np.load(p_full)) + 0.5 * rank01(np.load(p_test))
        add(f"gpa_{key}", np.load(p), tst, "gpw_artifacts")
    elif os.path.exists(p_test):
        add(f"gpa_{key}", np.load(p), np.load(p_test), "gpw_artifacts")
    elif os.path.exists(p_full):
        add(f"gpa_{key}", np.load(p), np.load(p_full), "gpw_artifacts")
for key in ("wide_stack", "wide_lm_stack"):
    add(f"gpa_{key}_nested", np.load(os.path.join(d, f"{key}_nested.npy")),
        np.load(os.path.join(d, f"{key}_test.npy")), "gpw_artifacts", is_nested_meta=True)

# 4) Dil Modelleri (LMs)
d = os.path.join(E, "masayakawamata_s6e11-gpt2-target-first-oof")
add("msk_gpt2_tf", np.load(os.path.join(d, "oof.npy")), np.load(os.path.join(d, "test.npy")), "masaya")
d = os.path.join(E, "megayak_s6e11-target-first-lm")
add("mgy_lm_tf", np.load(os.path.join(d, "lm_oof.npy")), np.load(os.path.join(d, "lm_test.npy")), "megayak_lm")
d = os.path.join(E, "goodpjw2008_s6e11-target-first-gpt2-seed-2026")
add("gpl_gpt2_s2026", np.load(os.path.join(d, "gpt2_s2026_oof_5fold.npy")), np.load(os.path.join(d, "gpt2_s2026_test_5fold.npy")), "gpw_lm")
d = os.path.join(E, "goodpjw2008_s6e11-compact-lm-seed7")
add("gpl_lm7", np.load(os.path.join(d, "lm7_oof_5fold.npy")), np.load(os.path.join(d, "lm7_test_5fold.npy")), "gpw_lm")
add("gpl_megalm", np.load(os.path.join(d, "megalm_oof_sha181c.npy")), np.load(os.path.join(d, "megalm_test_sha3168.npy")), "gpw_lm")

# 5) busyaprime
d = os.path.join(E, "busyaprime_s6e11-33-own-members")
man = pd.read_csv(os.path.join(d, "manifest.csv"))
O, T = np.load(os.path.join(d, "oof.npy")), np.load(os.path.join(d, "test.npy"))
for j, nm in enumerate(man["name"].values):
    add(f"bsy_{nm}", O[:, j], T[:, j], "busyaprime")
add("bsy_tabm", np.load(os.path.join(d, "tabm_oof.npy")), np.load(os.path.join(d, "tabm_test.npy")), "busyaprime")

# 6) CSV bankaları (bizziberri + güncel next2060 v3!)
for ds, pre in [("bizziberri_s6e11-digit-te-shallow-trees-oof", "biz_"),
                ("next2060_s6e11-next2060-oof", "nxt_")]:
    o = pd.read_csv(os.path.join(E, ds, "oof.csv")).set_index("id").loc[tr_ids]
    t = pd.read_csv(os.path.join(E, ds, "test.csv")).set_index("id").loc[test_ids]
    for c in o.columns:
        if c in ("fold", "is_fraud"):
            continue
        if (c + "_refit3") in t.columns and c in t.columns:
            # Rank mean of full-refit and fold-average reduces test variance
            tst = 0.5 * rank01(t[c + "_refit3"].values) + 0.5 * rank01(t[c].values)
            add(f"{pre}{c}", o[c].values, tst, ds)
        elif (c + "_refit3") in t.columns:
            add(f"{pre}{c}", o[c].values, t[c + "_refit3"].values, ds)
        elif c in t.columns:
            add(f"{pre}{c}", o[c].values, t[c].values, ds)

# 7) xiffly, sadamtorres, wguesdon, nilanjan
for p in sorted(glob.glob(os.path.join(E, "xiffly_s6e11-eleven-models-oof-0-951227", "models", "*", "predictions.npz"))):
    z = np.load(p, allow_pickle=False)
    add("xif_" + os.path.basename(os.path.dirname(p)), z["oof_margin"], z["test_margin"], "xiffly")

d = os.path.join(E, "sadamtorres_ps-s6e11-tabpfn-gbdt-oof-test-pairs")
for p in sorted(glob.glob(os.path.join(d, "pair_oof_*.csv"))):
    key = os.path.basename(p)[9:-4]
    o = pd.read_csv(p).set_index("id").loc[tr_ids, "is_fraud"].values
    t = pd.read_csv(os.path.join(d, f"pair_test_{key}.csv")).set_index("id").loc[test_ids, "is_fraud"].values
    add(f"sdm_{key}", o, t, "sadamtorres")

for p in sorted(glob.glob(os.path.join(E, "wguesdon_s6e11-tree-ensemble-predictions", "*.npz"))):
    nm = os.path.basename(p)[:-4]
    if nm == "oof_stack_reference":
        continue
    z = np.load(p, allow_pickle=False)
    o = z["seed_oof"].mean(1) if "seed_oof" in z.files else z["oof"]
    add(f"wgd_{nm}", o, z["fold_test"].mean(0), "wguesdon")

d = os.path.join(KO, "96-key-digit-trie-gpt-2-full-refit-hybrid", "preds")
for p in sorted(glob.glob(os.path.join(d, "*_oof.npy"))):
    key = os.path.basename(p)[:-8]
    add(f"nil_{key}", np.load(p), np.load(os.path.join(d, key + "_full.npy")), "nilanjan")

# ==============================================================================
# 8) YENİ EKLENEN DOĞRULANMIŞ PUBLIC BANKALAR (2026-11-29!)
# ==============================================================================

# 8a) megayak RealMLP (8-seed + 4-epoch diversity)
d = os.path.join(E, "megayak_s6e11-realmlp-member")
if os.path.isdir(d):
    for k in ("mlp", "mlp4"):
        add(f"mgy_rmlp_{k}", np.load(os.path.join(d, f"{k}_oof.npy")), np.load(os.path.join(d, f"{k}_test.npy")), "megayak_mlp")

# 8b) megayak tabular GLM-boost kernel (0.95138!)
d = os.path.join(KO, "megayak_s6e11-per-value-digit-te-shallow-tree-stack")
if os.path.isdir(d):
    for p in sorted(glob.glob(os.path.join(d, "oof_*.npy"))):
        key = os.path.basename(p)[4:-4]
        pf = os.path.join(d, f"refit_{key}.npy")
        pa = os.path.join(d, f"foldavg_{key}.npy")
        if os.path.exists(pf) and os.path.exists(pa):
            tst = 0.5 * rank01(np.load(pf)) + 0.5 * rank01(np.load(pa))
            add(f"mgy_k_{key}", np.load(p), tst, "megayak_tab")
        elif os.path.exists(pf):
            add(f"mgy_k_{key}", np.load(p), np.load(pf), "megayak_tab")
        elif os.path.exists(pa):
            add(f"mgy_k_{key}", np.load(p), np.load(pa), "megayak_tab")

# 8c) malyshevdanil pooled-stack-v9 (32 verified SKF(5,42) base members: lazyyeou + ebm_private_int5 + joint_token!)
d = os.path.join(E, "malyshevdanil_s6e11-pooled-stack-v9")
if os.path.exists(os.path.join(d, "pool_bank.npz")):
    z = np.load(os.path.join(d, "pool_bank.npz"), allow_pickle=False)
    man_m = json.load(open(os.path.join(d, "pool_manifest.json")))
    O_m, T_m = z["oof"], z["test"]
    for j, nm in enumerate(man_m["names"]):
        add(f"mly_{nm}", O_m[:, j], T_m[:, j], "malyshevdanil")

# 8d) sameershaikh27: 10-fold GLM-boost (sameer_glm10f!), 5-fold GLM-boost, Digit-Sequence CNN, RealMLP+GLM
for slug, pre, src in [
    ("sameershaikh27_s6e11-fraud-glm-boost-on-ten-folds", "smr10_", "sameer_10f"),
    ("sameershaikh27_s6e11-fraud-glm-boost-seed-bag-and-full-refit", "smr5_", "sameer_5f"),
    ("sameershaikh27_s6e11-fraud-digit-sequence-cnn-member", "smr_cnn_", "sameer_dcnn"),
]:
    d = os.path.join(KO, slug)
    if os.path.isdir(d):
        for p in sorted(glob.glob(os.path.join(d, "*_oof.npy"))):
            if os.path.exists(p + ".kaggle-partial"):
                continue
            key = os.path.basename(p)[:-8]
            pf = os.path.join(d, f"{key}_full.npy")
            pt = os.path.join(d, f"{key}_test.npy")
            if os.path.exists(pf) and os.path.exists(pt):
                tst = 0.5 * rank01(np.load(pf)) + 0.5 * rank01(np.load(pt))
                add(f"{pre}{key}", np.load(p), tst, src)
            elif os.path.exists(pf):
                add(f"{pre}{key}", np.load(p), np.load(pf), src)
            elif os.path.exists(pt):
                add(f"{pre}{key}", np.load(p), np.load(pt), src)

d = os.path.join(KO, "sameershaikh27_s6e11-fraud-realmlp-glm-stack-on-digit-te")
if os.path.exists(os.path.join(d, "oof.csv")) and os.path.exists(os.path.join(d, "test_preds.csv")):
    o = pd.read_csv(os.path.join(d, "oof.csv")).set_index("id").loc[tr_ids]
    t = pd.read_csv(os.path.join(d, "test_preds.csv")).set_index("id").loc[test_ids]
    for c in o.columns:
        if c in ("id", "is_fraud", "fold", "blend", "stack") or c not in t.columns:
            continue
        add(f"smr_rm_{c}", o[c].values, t[c].values, "sameer_rm")

# 8e) lazyyeou individual seeds if downloaded
d = os.path.join(KO, "lazyyeou_s6e11-digit-trie-te-joint-glm-nested-stack", "preds")
if os.path.isdir(d):
    for p in sorted(glob.glob(os.path.join(d, "*_oof.npy"))):
        if os.path.exists(p + ".kaggle-partial"):
            continue
        key = os.path.basename(p)[:-8]
        pf = os.path.join(d, f"{key}_full.npy")
        if os.path.exists(pf) and not os.path.exists(pf + ".kaggle-partial"):
            add(f"lzy_{key}", np.load(p), np.load(pf), "lazyyeou")

# 8f) yekenot RealMLP / TabM
for slug, nm in [
    ("yekenot_ps-s6-e11-realmlp-pytorch", "yek_realmlp_pytorch"),
    ("yekenot_ps-s6-e11-realmlp-pytabkit", "yek_realmlp_pytabkit"),
    ("yekenot_ps-s6-e11-tabm-pytabkit", "yek_tabm_pytabkit"),
]:
    d = os.path.join(KO, slug)
    po, pt = os.path.join(d, "oof_preds.csv"), os.path.join(d, "submission.csv")
    if os.path.exists(po) and os.path.exists(pt) and not os.path.exists(po + ".kaggle-partial") and not os.path.exists(pt + ".kaggle-partial"):
        o = pd.read_csv(po).set_index("id").loc[tr_ids, "is_fraud"].values
        t = pd.read_csv(pt).set_index("id").loc[test_ids, "is_fraud"].values
        add(nm, o, t, "yekenot")

# 8g) mayankraaz & masayakawamata tabpack
d = os.path.join(E, "mayankraaz_s6e11-fraud-lab-reproducible-predictions")
if os.path.exists(os.path.join(d, "independent_train_predictions.csv")):
    o = pd.read_csv(os.path.join(d, "independent_train_predictions.csv")).set_index("id").loc[tr_ids, "prediction"].values
    t = pd.read_csv(os.path.join(d, "independent_test_predictions.csv")).set_index("id").loc[test_ids, "prediction"].values
    add("myn_indep_pred", o, t, "mayankraaz")

d = os.path.join(E, "masayakawamata_s6e11-tabpack-cpu-starter-predictions")
if os.path.exists(os.path.join(d, "oof_tabpack.csv")):
    o = pd.read_csv(os.path.join(d, "oof_tabpack.csv")).set_index("id").loc[tr_ids, "is_fraud"].values
    t = pd.read_csv(os.path.join(d, "test_tabpack.csv")).set_index("id").loc[test_ids, "is_fraud"].values
    add("msk_tabpack", o, t, "masaya_tabpack")

# 8h) Extra kernels if finished (muhakabartay, arizalfirdaus123, aikoog)
for slug, pre, src in [
    ("muhakabartay_s6e11-own-models-only-honest-5-fold-cv", "muh_", "muhakabartay"),
    ("arizalfirdaus123_s6e11-digit-keys-target-encoding-open-oof", "arz_", "arizalfirdaus"),
    ("aikoog_fraudlab-reproducible-neural-fraud-detection", "aik_", "aikoog"),
]:
    d = os.path.join(KO, slug)
    if not os.path.isdir(d):
        continue
    for p in sorted(glob.glob(os.path.join(d, "**", "*oof*.npy"), recursive=True)):
        if os.path.exists(p + ".kaggle-partial"):
            continue
        base = os.path.basename(p)
        cand_t = [p.replace("oof", rep) for rep in ("test", "full", "pred")]
        for tp in cand_t:
            if tp != p and os.path.exists(tp) and not os.path.exists(tp + ".kaggle-partial"):
                key = re.sub(r"^(train_)?oof_?|(_oof)?\.npy$", "", base)
                if "stack" not in key.lower() and "blend" not in key.lower():
                    add(f"{pre}{key}", np.load(p), np.load(tp), src)
                break

# ==============================================================================
# 9) FOLD-FINGERPRINT AUDIT + GLOBAL & PER-FOLD RANK ALIGNMENT
# ==============================================================================
names = list(members)
rows = []
oof_rank_g = np.empty((N, len(names)), dtype=np.float32)
oof_rank_f = np.empty((N, len(names)), dtype=np.float32)
test_rank = np.empty((NT, len(names)), dtype=np.float32)

fold_idxs = [np.where(FOLDS == k)[0] for k in range(5)]

for j, nm in enumerate(names):
    oof, tst, src, is_meta = members[nm]
    g_auc = roc_auc_score(y, oof)
    f_aucs = [roc_auc_score(y[idx], oof[idx]) for idx in fold_idxs]
    mf_auc = float(np.mean(f_aucs))
    rg = rank01(oof)
    oof_rank_g[:, j] = rg.astype(np.float32)
    fmeans = [float(rg[idx].mean()) for idx in fold_idxs]
    fspread = max(fmeans) - min(fmeans)
    # Label-free per-fold rank alignment on SKF(5,42)
    rf = np.empty(N, dtype=np.float32)
    for idx in fold_idxs:
        rf[idx] = rank01(oof[idx]).astype(np.float32)
    oof_rank_f[:, j] = rf
    test_rank[:, j] = rank01(tst).astype(np.float32)
    # SKF(5,42) fingerprint: Fold 2 is highest and Fold 4 is lowest (gap > 0.004)
    ok42 = (f_aucs[2] == max(f_aucs)) and (f_aucs[4] == min(f_aucs)) and ((f_aucs[2] - f_aucs[4]) > 0.004)
    rows.append(dict(
        name=nm, source=src, is_nested_meta=is_meta, ok42=ok42,
        global_auc=g_auc, mean_fold_auc=mf_auc, fold_std=float(np.std(f_aucs)),
        fold_rank_spread=fspread, f0=f_aucs[0], f1=f_aucs[1], f2=f_aucs[2], f3=f_aucs[3], f4=f_aucs[4],
    ))

df = pd.DataFrame(rows)
bad42 = df[~df.ok42]
if len(bad42):
    print(f"\nUYARI: SKF(5,42) parmak izi uyuşmayan {len(bad42)} üye (otomatik dışlanacak):")
    print(bad42[["name", "source", "global_auc", "f2", "f4"]].to_string(index=False))

np.save(os.path.join(OUT, "oof_rank_global.npy"), oof_rank_g)
np.save(os.path.join(OUT, "oof_rank_fold.npy"), oof_rank_f)
np.save(os.path.join(OUT, "test_rank.npy"), test_rank)
df.to_csv(os.path.join(OUT, "members_v4.csv"), index=False)

print(f"\n=== POOL v4 HAZIR ({time.time()-t0:.1f}s) | Toplam: {len(df)} | OK42: {df.ok42.sum()} ===")
print(df[df.ok42].groupby("source").mean_fold_auc.agg(["count", "max"]).sort_values("max", ascending=False).to_string())
print("\nEn iyi 25 üye (mean_fold_auc):")
print(df[df.ok42].sort_values("mean_fold_auc", ascending=False).head(25)[["name", "source", "mean_fold_auc", "global_auc", "fold_rank_spread"]].to_string(index=False))
