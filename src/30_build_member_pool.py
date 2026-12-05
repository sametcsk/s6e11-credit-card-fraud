"""Adım 8a: Tüm OOF/test üyelerini (bizim + 12 public banka) tek havuzda topla.

Her üye için: şekil/NaN kontrolü, train/test satır hizası, OOF AUC.
Çıktı: data/pool/oof_rank.npy (N_train x M, float32, kat-bağımsız rank [0,1]),
       data/pool/test_rank.npy (N_test x M), data/pool/members.csv (ad, kaynak, auc).
Rank normalizasyonu: refit vs kat-ortalaması test ölçek farklarını nötrler
(adversarial AUC 0.499 → train/test dağılımı aynı, rank eşlemesi geçerli).
"""
import os, glob, re
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E = os.path.join(ROOT, "data", "external")
OUT = os.path.join(ROOT, "data", "pool")
os.makedirs(OUT, exist_ok=True)

train = pd.read_csv(os.path.join(ROOT, "data", "train.csv"), usecols=["id", "is_fraud"])
test_ids = pd.read_csv(os.path.join(ROOT, "data", "test.csv"), usecols=["id"])["id"].values
y = train["is_fraud"].values
N, NT = len(y), len(test_ids)
FOLDS = np.load(os.path.join(ROOT, "folds", "folds.npy"))

members = {}  # name -> (oof, test, source)


def add(name, oof, tst, src):
    oof = np.asarray(oof, dtype=np.float64).ravel()
    tst = np.asarray(tst, dtype=np.float64).ravel()
    if oof.shape[0] != N or tst.shape[0] != NT:
        print(f"  SKIP {name}: shape {oof.shape} {tst.shape}")
        return
    if not (np.isfinite(oof).all() and np.isfinite(tst).all()):
        print(f"  SKIP {name}: NaN/Inf")
        return
    members[name] = (oof, tst, src)


def pairs(d, oof_pat, test_fmt, prefix, src):
    for p in sorted(glob.glob(os.path.join(d, oof_pat))):
        key = re.match(oof_pat.replace("*", "(.*)"), os.path.basename(p)).group(1)
        tp = os.path.join(d, test_fmt.format(key))
        if os.path.exists(tp):
            add(f"{prefix}{key}", np.load(p, allow_pickle=False), np.load(tp, allow_pickle=False), src)
        else:
            print(f"  no test for {prefix}{key}")


# --- Bizim modellerimiz (oof/, preds/)
pairs(os.path.join(ROOT, "oof"), "train_oof_*.npy", "../preds/test_preds_{}.npy", "own_", "own")

# --- Standart oof_X / test_X bankaları
for ds, pre in [("goodpjw2008_s6e11-oof-bank", "gpw_"),
                ("alexchilton_s6e11-oof-predictions", "alx_"),
                ("dariushafshar_s6e11-golem-oof-library", "dgo_"),
                ("dariushafshar_s6e11-gpu-oof-members", "dgp_"),
                ("mathsonchain_s6e11-fraud-oof-test-17-single-models", "moc_"),
                ("wenimohamed_s6e11-diverse-bpe-realmlp-tabm-oof-pack", "wen_")]:
    pairs(os.path.join(E, ds), "oof_*.npy", "test_{}.npy", pre, ds)

# --- goodpjw2008 artifacts: *_oof ile *_full veya *_test; nested stack'ler
d = os.path.join(E, "goodpjw2008_s6e11-fraud-series-artifacts")
for p in sorted(glob.glob(os.path.join(d, "*_oof.npy"))):
    key = os.path.basename(p)[:-8]
    for suf in ("_test.npy", "_full.npy"):
        if os.path.exists(os.path.join(d, key + suf)):
            add(f"gpa_{key}", np.load(p), np.load(os.path.join(d, key + suf)), "gpw_artifacts")
            break
for key in ("wide_stack", "wide_lm_stack"):
    add(f"gpa_{key}_nested", np.load(os.path.join(d, f"{key}_nested.npy")),
        np.load(os.path.join(d, f"{key}_test.npy")), "gpw_artifacts")

# --- GPT-2 target-first (Masaya)
d = os.path.join(E, "masayakawamata_s6e11-gpt2-target-first-oof")
add("msk_gpt2_tf", np.load(os.path.join(d, "oof.npy")), np.load(os.path.join(d, "test.npy")), "masaya")

# --- busyaprime: 52 sütunlu matris + tabm
d = os.path.join(E, "busyaprime_s6e11-33-own-members")
man = pd.read_csv(os.path.join(d, "manifest.csv"))
O, T = np.load(os.path.join(d, "oof.npy")), np.load(os.path.join(d, "test.npy"))
for j, nm in enumerate(man["name"].values):
    add(f"bsy_{nm}", O[:, j], T[:, j], "busyaprime")
add("bsy_tabm", np.load(os.path.join(d, "tabm_oof.npy")), np.load(os.path.join(d, "tabm_test.npy")), "busyaprime")

# --- CSV bankaları (id ile hizala)
for ds, pre in [("bizziberri_s6e11-digit-te-shallow-trees-oof", "biz_"),
                ("next2060_s6e11-next2060-oof", "nxt_")]:
    o = pd.read_csv(os.path.join(E, ds, "oof.csv")).set_index("id").loc[train["id"].values]
    t = pd.read_csv(os.path.join(E, ds, "test.csv")).set_index("id").loc[test_ids]
    for c in o.columns:
        if c in ("fold", "is_fraud"):
            continue
        tc = c + "_refit3" if (c + "_refit3") in t.columns else c
        if tc in t.columns:
            add(f"{pre}{c}", o[c].values, t[tc].values, ds)

# --- xiffly npz
for p in sorted(glob.glob(os.path.join(E, "xiffly_s6e11-eleven-models-oof-0-951227", "models", "*", "predictions.npz"))):
    z = np.load(p, allow_pickle=False)
    add("xif_" + os.path.basename(os.path.dirname(p)), z["oof_margin"], z["test_margin"], "xiffly")

# --- Tur 2 bankaları (2026-11-27). Stack/blend dosyaları (nested olduğu belgelenmemiş) ALINMAZ:
#     sk 'stacking', subodh 'stack', wguesdon 'oof_stack_reference', amanatar kasaları (hepsi blend).
pairs(os.path.join(E, "sk20220623_s6e11-oof-predictions"), "oof_*.npy", "pred_{}.npy", "skx_", "sk20220623")
members.pop("skx_stacking_exp008", None)
pairs(os.path.join(E, "dimitriostsiakoulias_s6e11-fraud-stack-oof-test-predictions"), "oof_*.npy", "test_{}.npy", "dim_", "dimitrios")
pairs(os.path.join(E, "sometimessubodh_ps6e11-dataset"), "*_oof.npy", "{}_preds.npy", "sub_", "subodh")
members.pop("sub_stack", None)
d = os.path.join(E, "sadamtorres_ps-s6e11-tabpfn-gbdt-oof-test-pairs")
for p in sorted(glob.glob(os.path.join(d, "pair_oof_*.csv"))):
    key = os.path.basename(p)[9:-4]
    o = pd.read_csv(p).set_index("id").loc[train["id"].values, "is_fraud"].values
    t = pd.read_csv(os.path.join(d, f"pair_test_{key}.csv")).set_index("id").loc[test_ids, "is_fraud"].values
    add(f"sdm_{key}", o, t, "sadamtorres")
for p in sorted(glob.glob(os.path.join(E, "wguesdon_s6e11-tree-ensemble-predictions", "*.npz"))):
    nm = os.path.basename(p)[:-4]
    if nm == "oof_stack_reference":
        continue
    z = np.load(p, allow_pickle=False)
    assert (z["train_id"] == train["id"].values).all() and (z["test_id"] == test_ids).all()
    o = z["seed_oof"].mean(1) if "seed_oof" in z.files else z["oof"]
    add(f"wgd_{nm}", o, z["fold_test"].mean(0), "wguesdon")

# --- Tur 3 (2026-11-28): ek LM üyeleri + 96-key hybrid
d = os.path.join(E, "megayak_s6e11-target-first-lm")
add("mgy_lm_tf", np.load(os.path.join(d, "lm_oof.npy")), np.load(os.path.join(d, "lm_test.npy")), "megayak")
d = os.path.join(E, "goodpjw2008_s6e11-target-first-gpt2-seed-2026")
add("gpl_gpt2_s2026", np.load(os.path.join(d, "gpt2_s2026_oof_5fold.npy")), np.load(os.path.join(d, "gpt2_s2026_test_5fold.npy")), "gpw_lm")
d = os.path.join(E, "goodpjw2008_s6e11-compact-lm-seed7")
add("gpl_lm7", np.load(os.path.join(d, "lm7_oof_5fold.npy")), np.load(os.path.join(d, "lm7_test_5fold.npy")), "gpw_lm")
add("gpl_megalm", np.load(os.path.join(d, "megalm_oof_sha181c.npy")), np.load(os.path.join(d, "megalm_test_sha3168.npy")), "gpw_lm")
d = os.path.join(ROOT, "data", "kernel_out", "96-key-digit-trie-gpt-2-full-refit-hybrid", "preds")
for p in sorted(glob.glob(os.path.join(d, "*_oof.npy"))):
    key = os.path.basename(p)[:-8]
    add(f"nil_{key}", np.load(p), np.load(os.path.join(d, key + "_full.npy")), "nilanjan")
# kendi Colab LM'imiz (Defter 5) gelince
d = os.path.join(E, "own_gpt2_anywhere")
if os.path.exists(os.path.join(d, "gpt2_anywhere_oof.npy")):
    add("own_gpt2_anywhere", np.load(os.path.join(d, "gpt2_anywhere_oof.npy")), np.load(os.path.join(d, "gpt2_anywhere_test.npy")), "own_colab5")

# --- Değerlendirme + rank matrisi
names = list(members)
rows = []
oof_rank = np.empty((N, len(names)), dtype=np.float32)
test_rank = np.empty((NT, len(names)), dtype=np.float32)
for j, nm in enumerate(names):
    oof, tst, src = members[nm]
    auc = roc_auc_score(y, oof)
    fold_aucs = [roc_auc_score(y[FOLDS == k], oof[FOLDS == k]) for k in range(5)]
    oof_rank[:, j] = (rankdata(oof) - 0.5) / N
    test_rank[:, j] = (rankdata(tst) - 0.5) / NT
    rows.append(dict(name=nm, source=src, oof_auc=auc, fold_std=np.std(fold_aucs),
                     test_mean=float(tst.mean()), oof_mean=float(oof.mean())))
df = pd.DataFrame(rows)
# AUC < 0.5 → ters işaretli olabilir; < 0.9 → hizalama şüphesi
bad = df[df.oof_auc < 0.9]
if len(bad):
    print("UYARI: düşük AUC (hizalama/işaret şüphesi):\n", bad.to_string())
np.save(os.path.join(OUT, "oof_rank.npy"), oof_rank)
np.save(os.path.join(OUT, "test_rank.npy"), test_rank)
df.to_csv(os.path.join(OUT, "members.csv"), index=False)
print(f"\nToplam üye: {len(df)}")
print(df.groupby("source").oof_auc.agg(["count", "max"]).sort_values("max", ascending=False).to_string())
print("\nEn iyi 25 üye:")
print(df.sort_values("oof_auc", ascending=False).head(25)[["name", "oof_auc", "fold_std"]].to_string(index=False))
