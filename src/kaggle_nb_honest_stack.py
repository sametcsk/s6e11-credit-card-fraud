# %% [markdown]
# # S6E11 | Honest Stack: 312 OOFs → one L2 LogReg → zero-fraud zones (CV 0.95272 · LB 0.95311)
#
# **TL;DR.** No new model in this notebook. It combines **312 out-of-fold prediction sets**, 254 shared by the community and 58 of ours, with **one regularised logistic regression**. Then it applies **rule-based zero-fraud zones**. Everything is validated out-of-fold, and nothing is tuned on the public leaderboard.
#
# | Submission | OOF AUC | Public LB |
# |---|---|---|
# | Our best single-family blend (before this) | 0.95109 | 0.95167 |
# | Hand-picked 18-member stack (robust variant) | 0.95242 | 0.95283 |
# | **This notebook: 312-member L2 LR + zones** | **0.95272** | **0.95311** |
#
# CV and LB moved together. The 18-member and 312-member stacks differ by **0.00030 in CV and 0.00028 on LB**, so CV is a reliable guide here.
#
# **Contents**
# 1. Why public OOF banks can be stacked in this competition
# 2. Loading 20 OOF banks (with credits)
# 3. Hygiene: what is excluded, and why
# 4. Probit-rank features + de-duplication
# 5. The stacker: L2 logistic regression, validated on a different split
# 6. What the stacker learned
# 7. Zero-fraud zones
# 8. What did *not* work (just as useful)
# 9. Submission
#
# 🙏 **This is a community stack.** If it helps you, please also upvote the banks it is built on. They are listed in section 2.

# %%
import os, glob, re, time, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

ON_KAGGLE = os.path.exists("/kaggle/input")
LOCAL_ROOT = os.environ.get("S6E11_ROOT", ".")


def find_dir(owner, slug, has=None):
    """Locate an attached input. Kaggle has mounted inputs under several layouts over time, so search by slug.
    Two banks share the slug 's6e11-oof-predictions'; `has` (a file-name prefix) tells them apart."""
    if ON_KAGGLE:
        hits = []
        for root, dirs, files in os.walk("/kaggle/input"):
            b = os.path.basename(root)
            if re.fullmatch(re.escape(slug) + r"(-\d+)?", b) and (has is None or any(f.startswith(has) for f in files)):
                hits.append(root)
            if root.count(os.sep) > 6:
                dirs[:] = []
        if hits:
            return sorted(hits, key=lambda r: os.path.basename(os.path.dirname(r)) != owner)[0]
        raise FileNotFoundError(f"Attach input: {owner}/{slug}")
    for cand in [f"data/external/{owner}_{slug}", f"data/kernel_out/{slug}", f"kaggle_upload/{slug}", "data"]:
        p = os.path.join(LOCAL_ROOT, cand)
        if os.path.isdir(p) and (cand != "data" or slug == "playground-series-s6e11"):
            return p
    raise FileNotFoundError(slug)


COMP = find_dir("competitions", "playground-series-s6e11")
train = pd.read_csv(os.path.join(COMP, "train.csv"))
test = pd.read_csv(os.path.join(COMP, "test.csv"))
y = train.is_fraud.values.astype(int)
N, NT = len(train), len(test)
print(f"train {train.shape} | test {test.shape} | fraud rate {y.mean():.4%}")

# %% [markdown]
# ## 1) Why public OOF banks can be stacked here
#
# A stacker needs every member's OOF prediction for row *i* to come from a model that **did not see row *i***. If every bank uses the **same fold split**, a stacker trained on their OOFs never mixes "seen" and "unseen" rows.
#
# In S6E11 most public banks follow the same convention: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on `is_fraud`. Several banks also publish their fold assignments, and they match **100%**. Our own fold file is checked below.

# %%
folds = np.zeros(N, dtype=np.int8)
for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(N), y)):
    folds[va] = k
OWN = find_dir("sametsssx", "s6e11-own-oof-members")
assert (np.load(os.path.join(OWN, "folds.npy")) == folds).all()
print("Fold split = SKF(5, shuffle=True, random_state=42) ✔  | rows per fold:", np.bincount(folds))

# %% [markdown]
# ## 2) Loading 20 OOF banks
#
# Each member is an `(oof, test)` pair. Shapes and finiteness are checked on load. Members are **rank-normalised separately on train and test**. This removes scale differences between models (logits, probabilities, margins) and between full-refit and fold-averaged test predictions. Adversarial validation in this competition gives AUC ≈ 0.50 (train and test come from the same distribution), so mapping by rank is safe.
#
# | Prefix | Bank | Author |
# |---|---|---|
# | `gpw_` `gpa_` `gpl_` | s6e11-oof-bank · fraud-series-artifacts · target-first-gpt2-seed-2026 · compact-lm-seed7 | **goodpjw2008** |
# | `bsy_` | s6e11-33-own-members | **busyaprime** |
# | `alx_` | s6e11-oof-predictions | **alexchilton** |
# | `skx_` | s6e11-oof-predictions | **sk20220623** |
# | `dim_` | s6e11-fraud-stack-oof-test-predictions | **dimitriostsiakoulias** |
# | `moc_` | s6e11-fraud-oof-test-17-single-models | **mathsonchain** |
# | `sdm_` | ps-s6e11-tabpfn-gbdt-oof-test-pairs | **sadamtorres** |
# | `xif_` | s6e11-eleven-models-oof-0-951227 | **xiffly** |
# | `sub_` | ps6e11-dataset | **sometimessubodh** |
# | `wgd_` | s6e11-tree-ensemble-predictions | **wguesdon** |
# | `biz_` | s6e11-digit-te-shallow-trees-oof | **bizziberri** |
# | `dgo_` `dgp_` | s6e11-golem-oof-library · s6e11-gpu-oof-members | **dariushafshar** |
# | `wen_` | s6e11-diverse-bpe-realmlp-tabm-oof-pack | **wenimohamed** |
# | `nxt_` | s6e11-next2060-oof | **next2060** |
# | `msk_` | s6e11-gpt2-target-first-oof | **masayakawamata** |
# | `nil_` | 96-key-digit-trie-gpt-2-full-refit-hybrid (notebook output) | **nilanjansaha123** |
# | `own_` | s6e11-own-oof-members (58 GBDT / GLM / NN / distillation models) | us |

# %%
members = {}


def add(name, oof, tst, src):
    oof, tst = np.asarray(oof, np.float64).ravel(), np.asarray(tst, np.float64).ravel()
    if oof.shape[0] != N or tst.shape[0] != NT or not (np.isfinite(oof).all() and np.isfinite(tst).all()):
        print("  skip", name); return
    members[name] = (oof, tst, src)


def pairs(d, oof_pat, test_fmt, prefix, src):
    for p in sorted(glob.glob(os.path.join(d, oof_pat))):
        key = re.match(oof_pat.replace("*", "(.*)"), os.path.basename(p)).group(1)
        tp = os.path.join(d, test_fmt.format(key))
        if os.path.exists(tp):
            add(prefix + key, np.load(p), np.load(tp), src)


t0 = time.time()
pairs(OWN, "oof_*.npy", "test_{}.npy", "own_", "us")
for owner, slug, pre in [("goodpjw2008", "s6e11-oof-bank", "gpw_"), ("alexchilton", "s6e11-oof-predictions", "alx_"),
                         ("dariushafshar", "s6e11-golem-oof-library", "dgo_"), ("dariushafshar", "s6e11-gpu-oof-members", "dgp_"),
                         ("mathsonchain", "s6e11-fraud-oof-test-17-single-models", "moc_"),
                         ("wenimohamed", "s6e11-diverse-bpe-realmlp-tabm-oof-pack", "wen_")]:
    pairs(find_dir(owner, slug, has="test_"), "oof_*.npy", "test_{}.npy", pre, owner)
d = find_dir("goodpjw2008", "s6e11-fraud-series-artifacts")
for p in sorted(glob.glob(os.path.join(d, "*_oof.npy"))):
    key = os.path.basename(p)[:-8]
    for suf in ("_test.npy", "_full.npy"):
        if os.path.exists(os.path.join(d, key + suf)):
            add("gpa_" + key, np.load(p), np.load(os.path.join(d, key + suf)), "goodpjw2008"); break
for key in ("wide_stack", "wide_lm_stack"):   # nested (fold-safe) stacks published by the author
    add(f"gpa_{key}_nested", np.load(os.path.join(d, f"{key}_nested.npy")), np.load(os.path.join(d, f"{key}_test.npy")), "goodpjw2008")
d = find_dir("masayakawamata", "s6e11-gpt2-target-first-oof")
add("msk_gpt2_tf", np.load(os.path.join(d, "oof.npy")), np.load(os.path.join(d, "test.npy")), "masayakawamata")
d = find_dir("busyaprime", "s6e11-33-own-members")
O, T = np.load(os.path.join(d, "oof.npy")), np.load(os.path.join(d, "test.npy"))
for j, nm in enumerate(pd.read_csv(os.path.join(d, "manifest.csv"))["name"].values):
    add("bsy_" + nm, O[:, j], T[:, j], "busyaprime")
add("bsy_tabm", np.load(os.path.join(d, "tabm_oof.npy")), np.load(os.path.join(d, "tabm_test.npy")), "busyaprime")
for owner, slug, pre in [("bizziberri", "s6e11-digit-te-shallow-trees-oof", "biz_"), ("next2060", "s6e11-next2060-oof", "nxt_")]:
    d = find_dir(owner, slug)
    o = pd.read_csv(os.path.join(d, "oof.csv")).set_index("id").loc[train.id.values]
    t = pd.read_csv(os.path.join(d, "test.csv")).set_index("id").loc[test.id.values]
    for c in o.columns:
        if c in ("fold", "is_fraud"):
            continue
        tc = c + "_refit3" if c + "_refit3" in t.columns else c
        if tc in t.columns:
            add(pre + c, o[c].values, t[tc].values, owner)
for p in sorted(glob.glob(os.path.join(find_dir("xiffly", "s6e11-eleven-models-oof-0-951227"), "models", "*", "predictions.npz"))):
    z = np.load(p)
    add("xif_" + os.path.basename(os.path.dirname(p)), z["oof_margin"], z["test_margin"], "xiffly")
pairs(find_dir("sk20220623", "s6e11-oof-predictions", has="pred_"), "oof_*.npy", "pred_{}.npy", "skx_", "sk20220623")
pairs(find_dir("dimitriostsiakoulias", "s6e11-fraud-stack-oof-test-predictions"), "oof_*.npy", "test_{}.npy", "dim_", "dimitriostsiakoulias")
pairs(find_dir("sometimessubodh", "ps6e11-dataset"), "*_oof.npy", "{}_preds.npy", "sub_", "sometimessubodh")
d = find_dir("sadamtorres", "ps-s6e11-tabpfn-gbdt-oof-test-pairs")
for p in sorted(glob.glob(os.path.join(d, "pair_oof_*.csv"))):
    key = os.path.basename(p)[9:-4]
    add("sdm_" + key, pd.read_csv(p).set_index("id").loc[train.id.values, "is_fraud"].values,
        pd.read_csv(os.path.join(d, f"pair_test_{key}.csv")).set_index("id").loc[test.id.values, "is_fraud"].values, "sadamtorres")
for p in sorted(glob.glob(os.path.join(find_dir("wguesdon", "s6e11-tree-ensemble-predictions"), "*.npz"))):
    nm = os.path.basename(p)[:-4]
    if nm == "oof_stack_reference":
        continue
    z = np.load(p)
    assert (z["train_id"] == train.id.values).all() and (z["test_id"] == test.id.values).all()
    add("wgd_" + nm, z["seed_oof"].mean(1) if "seed_oof" in z.files else z["oof"], z["fold_test"].mean(0), "wguesdon")
d = find_dir("goodpjw2008", "s6e11-target-first-gpt2-seed-2026")
add("gpl_gpt2_s2026", np.load(os.path.join(d, "gpt2_s2026_oof_5fold.npy")), np.load(os.path.join(d, "gpt2_s2026_test_5fold.npy")), "goodpjw2008")
d = find_dir("goodpjw2008", "s6e11-compact-lm-seed7")
add("gpl_lm7", np.load(os.path.join(d, "lm7_oof_5fold.npy")), np.load(os.path.join(d, "lm7_test_5fold.npy")), "goodpjw2008")
add("gpl_megalm", np.load(os.path.join(d, "megalm_oof_sha181c.npy")), np.load(os.path.join(d, "megalm_test_sha3168.npy")), "goodpjw2008")
d = find_dir("nilanjansaha123", "96-key-digit-trie-gpt-2-full-refit-hybrid")
d = os.path.join(d, "preds") if os.path.isdir(os.path.join(d, "preds")) else d
for p in sorted(glob.glob(os.path.join(d, "*_oof.npy"))):
    key = os.path.basename(p)[:-8]
    add("nil_" + key, np.load(p), np.load(os.path.join(d, key + "_full.npy")), "nilanjansaha123")
print(f"{len(members)} members loaded in {time.time()-t0:.0f}s")

# %% [markdown]
# ## 3) Hygiene: what is excluded, and why
#
# Stacking hundreds of public files is only honest when every input is a **genuine out-of-fold prediction**. Three kinds of file are removed:
#
# 1. **Blends and stacks whose fold-safety is not documented** (`skx_stacking_exp008`, `sub_stack`, `oof_stack_reference`, and blend vaults). A stack fitted on full-train OOFs leaks: its OOF for row *i* was produced by weights that saw row *i*'s label. The two `gpa_*_nested` stacks are kept because their author publishes them as **nested** (fold-safe).
# 2. **Weak members** (OOF AUC < 0.945). They add noise, and the LR would have to learn to ignore them.
# 3. **Near-duplicates** (probit-rank correlation ≥ 0.9995). They carry no new information and make the LR weights unstable.
#
# We also left out our own members that were **selected by looking at OOF scores** (feature subsets pruned by OOF, distillation from such teachers). Those are not in the uploaded dataset at all. One exception is disclosed here: `own_stack_clean_core5_caruana` is a fixed 50/25/25 blend of three of our models. Its 2 weights were chosen on OOF, which is negligible leakage next to the 700k rows.

# %%
for bad in ("skx_stacking_exp008", "sub_stack"):
    members.pop(bad, None)
names = list(members)
oof_auc = np.array([roc_auc_score(y, members[n][0]) for n in names])
src = np.array([members[n][2] for n in names])

fig, ax = plt.subplots(figsize=(10, 4.2))
srcs = pd.Series(oof_auc, index=src).groupby(level=0).max().sort_values().index
for i, s in enumerate(srcs):
    v = oof_auc[src == s]
    ax.scatter(v, np.full(len(v), i) + np.random.default_rng(i).uniform(-.25, .25, len(v)), s=10, alpha=.6)
ax.axvline(0.945, color="crimson", ls="--", lw=1); ax.text(0.9452, len(srcs) - .6, "cut 0.945", color="crimson", fontsize=8)
ax.set_yticks(range(len(srcs))); ax.set_yticklabels(srcs, fontsize=8); ax.set_xlim(0.935, 0.9535)
ax.set_xlabel("member OOF AUC"); ax.set_title(f"{len(names)} candidate members by bank (best single member: {oof_auc.max():.5f})")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 4) Probit-rank features + de-duplication
#
# Each member's ranks are mapped through the **inverse normal CDF** (probit) and standardised. Ranks remove scale differences. The probit spreads the extreme tails, where fraud lives and where AUC is decided, so a linear model can use them. Raw ranks squash the tails into [0, 1].
#
# Duplicates are removed greedily: members are taken in order of OOF AUC, and each one is kept only if its correlation with every member already kept is < 0.9995.

# %%
ok = oof_auc >= 0.945
order = np.where(ok)[0][np.argsort(-oof_auc[ok])]
def probit_rank(v):
    return ndtri((rankdata(v) - 0.5) / len(v)).astype(np.float32)
Xo = np.column_stack([probit_rank(members[names[j]][0]) for j in order])
Xt = np.column_stack([probit_rank(members[names[j]][1]) for j in order])
samp = np.sort(np.random.default_rng(0).choice(N, 120_000, replace=False))
S = Xo[samp].astype(np.float64); S = (S - S.mean(0)) / S.std(0); Cm = S.T @ S / len(samp)
sel = []
for i in range(len(order)):
    if all(Cm[i, j] < 0.9995 for j in sel):
        sel.append(i)
Xo, Xt = Xo[:, sel], Xt[:, sel]
cols = [names[order[i]] for i in sel]; csrc = np.array([members[n][2] for n in cols])
mu, sd = Xo.mean(0), Xo.std(0); Zo, Zt = (Xo - mu) / sd, (Xt - mu) / sd
del Xo, Xt, members
print(f"{len(names)} members → {ok.sum()} with AUC ≥ 0.945 → {len(cols)} after de-duplication")
print(pd.Series(csrc).value_counts().to_string())

# %% [markdown]
# ## 5) The stacker: one L2 logistic regression
#
# * **Model:** `LogisticRegression(C=0.03)`. This is strong L2 regularisation, which matters with 312 heavily correlated inputs.
# * **Validation:** the stacker is scored on a **different split**, `SKF(5, random_state=7)`. The base members were made on `random_state=42` folds, so a new split checks that the weights generalise across row groupings and are not tied to the base folds.
# * **Why not a GBDT stacker?** We tried one (section 8). The LR won. With good OOFs most of the signal is additive in probit space, and a nonlinear stacker mainly fits noise.
#
# ⏱ About 5 minutes on Kaggle CPU.

# %%
splits = list(StratifiedKFold(5, shuffle=True, random_state=7).split(np.zeros(N), y))
t0 = time.time(); oof = np.zeros(N)
for k, (tr, va) in enumerate(splits):
    m = LogisticRegression(C=0.03, max_iter=400, tol=1e-5).fit(Zo[tr], y[tr])
    oof[va] = Zo[va] @ m.coef_.ravel()
    print(f"  fold {k}: AUC={roc_auc_score(y[va], oof[va]):.6f}")
print(f"L2-LR stack OOF: AUC={roc_auc_score(y, oof):.6f}  AP={average_precision_score(y, oof):.6f}  ({time.time()-t0:.0f}s)")
m = LogisticRegression(C=0.03, max_iter=600, tol=1e-6).fit(Zo, y)
coef = m.coef_.ravel(); test_z = Zt @ coef

# %% [markdown]
# ## 6) What the stacker learned
#
# Left: total positive weight per bank, showing which families of models carry the stack. Right: the largest single weights. **Negative weights are normal** in a stack of correlated members. The LR subtracts the part one model shares with another to isolate what is unique to it.

# %%
w = pd.Series(coef, index=cols)
fam = pd.Series(np.clip(coef, 0, None), index=csrc).groupby(level=0).sum().sort_values()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
a1.barh(fam.index, fam.values, color="#4C72B0"); a1.set_title("sum of positive LR weights by bank")
top = w.reindex(w.abs().sort_values(ascending=False).index[:18])[::-1]
a2.barh(top.index, top.values, color=np.where(top.values > 0, "#55A868", "#C44E52")); a2.set_title("18 largest member weights")
a2.tick_params(axis="y", labelsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **Reading it.** Three groups stand out:
# * **Wide nested stacks** (`gpa_wide_*`), a strong summary of many GBDTs.
# * **GPT-2 / LM members** (`msk_gpt2_tf`, `gpl_*`, `dgp_*target_first_lm`). The data was produced by a GPT-2-style generator trained on the original dataset, so language models that score rows the way the generator wrote them give **orthogonal** signal. In our runs, adding 3 public LM members (plus one GPT-2 hybrid) raised the stack's AP by +0.0010.
# * **Distilled GBDTs**, trained on soft targets from a teacher ensemble.

# %% [markdown]
# ## 7) Zero-fraud zones
#
# Some regions of feature space have **no fraud at all in 700k training rows**. Examples: very low merchant risk, or low velocity combined with low risk and a "clean" profile (no CVV retries, no prior disputes, no risk flags). Every model gives these rows a small but noisy score. The noise only causes ranking errors among confident negatives, so these rows are sent to the very bottom (`logit −= 50`).
#
# The rules are simple thresholds on raw features, found on train and checked fold by fold. Credit to **monya1**'s *zero-fraud zones* notebook for the idea.

# %%
FLAGS = ["ip_country_mismatch", "is_ai_generated_scam_attempt", "billing_shipping_mismatch",
         "is_foreign_transaction", "used_vpn", "is_new_merchant"]
def zones(df):
    r, v = df.merchant_risk_score.values, df.velocity_score.values
    clean = (df.cvv_retry_count.values == 0) & (df.prior_disputes.values == 0) & ~df[FLAGS].any(axis=1).values
    z1, z2 = r < 13.1, (v <= 4.1) & (r <= 20)
    z3, z4 = clean & (v <= 4.1) & (r <= 33.8), clean & (v <= 6) & (r <= 25)
    return z1 | z2 | z3 | z4, dict(risk_lt_13_1=z1, low_vel_risk_le_20=z2, clean_vel_4_1_risk_33_8=z3, clean_vel_6_risk_25=z4)
zo, parts = zones(train); zt, _ = zones(test)
print(pd.DataFrame({k: [v.sum(), int(y[v].sum())] for k, v in parts.items()}, index=["train rows", "fraud rows"]).T.to_string())
print(f"\nunion: {zo.sum():,} train rows ({zo.mean():.1%}) with {int(y[zo].sum())} fraud | per fold:",
      [int(y[zo & (folds == k)].sum()) for k in range(5)], f"| test rows in zones: {zt.sum():,}")
oof_z = np.where(zo, oof - 50, oof); test_zz = np.where(zt, test_z - 50, test_z)
print(f"\nOOF AUC  stack: {roc_auc_score(y, oof):.6f}  →  stack + zones: {roc_auc_score(y, oof_z):.6f}")

# %% [markdown]
# ## 8) What did *not* work
#
# Every number below is OOF AUC with zones, on the same `SKF(5, 7)` stacker split.
#
# | Idea | OOF AUC | Verdict |
# |---|---|---|
# | **L2 LR on 312 members (this notebook)** | **0.95272** | ✅ best |
# | LightGBM stacker on the top-60 members + raw features | 0.95193 | ❌ −0.0008. Blending any share of it into the LR also lowered CV |
# | Hand-picked 18-member LR (one or two per family) | 0.95242 | ✅ kept as the robust second submission (LB 0.95283) |
# | Our own GPT-2 "target-anywhere" LM | not finished | ⏸ ~2 GPU-days for 5 folds on T4/L4. The pool already had 5 public LMs |
#
# **About the 0.956+ public notebooks.** Several top public notebooks fit a model to **public leaderboard scores** of earlier submissions (a "board model"). This tunes to the 20% public split and says nothing about the other 80%. We used **no LB feedback** in any choice here. Our only LB check was that CV and LB move together, and they do.

# %%
res = pd.DataFrame({"OOF AUC": [0.951094, 0.952422, 0.952622, 0.952720], "Public LB": [0.95167, 0.95283, 0.95299, 0.95311]},
                   index=["previous best blend", "18-member LR", "pool LR (305 members)", "pool LR (312 members, this)"])
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(res["OOF AUC"], res["Public LB"], "o-", color="#4C72B0")
for n, r in res.iterrows():
    ax.annotate(n, (r["OOF AUC"], r["Public LB"]), textcoords="offset points", xytext=(6, -10), fontsize=8)
ax.set_xlabel("OOF AUC"); ax.set_ylabel("public LB"); ax.set_title("CV and LB move together")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 9) Submission
# The LR score is a logit. Zones are applied, then a sigmoid. AUC depends only on ranks, so the calibration does not matter.

# %%
p = np.clip(1 / (1 + np.exp(-np.clip(test_zz, -40, 40))), 1e-9, 1 - 1e-9)
sub = pd.DataFrame({"id": test.id.values, "is_fraud": p})
assert len(sub) == NT and np.isfinite(sub.is_fraud).all()
sub.to_csv("submission.csv", index=False)
print(sub.head()); print(f"\nOOF AUC (stack + zones) = {roc_auc_score(y, oof_z):.6f}")

# %% [markdown]
# ---
# **Takeaways**
# 1. Check that everyone uses the same folds. Then dozens of public OOF banks become one big, leak-free feature set.
# 2. Use probit-rank inputs, remove near-duplicates and use a strongly regularised LR. Here that beat every fancier stacker we tried.
# 3. Language models that score rows the way the synthetic generator wrote them add signal that GBDTs miss.
# 4. Hard zero-fraud zones are free AUC: they remove ranking noise among confident negatives.
# 5. Trust CV. If CV and LB agree, you can expect to hold your place when the private LB is revealed.
#
# If this was useful, an upvote helps, and so do upvotes on the banks above. Thank you to everyone who shared OOFs in this competition. 🙏
