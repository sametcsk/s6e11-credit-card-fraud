# %% [markdown]
# # S6E11 | Honest Stack v8: 410 OOFs → Newton LR → zero-fraud zones (CV 0.9528 · LB 0.95339)
#
# This is the follow-up to [Honest Stack: 312 OOFs + Zero-Fraud Zones](https://www.kaggle.com/code/sametsssx/s6e11-honest-stack-312-oofs-zero-fraud-zones) (CV 0.95272 · LB 0.95311).
# The idea is the same: stack public out-of-fold banks that share `StratifiedKFold(5, shuffle=True, random_state=42)`, validate everything out-of-fold, then push the zero-fraud zones to the bottom.
#
# | Submission | OOF AUC | Public LB | Private LB |
# |---|---|---|---|
# | v1 notebook: 312-member L2 LR + zones | 0.952720 | 0.95311 | _after deadline_ |
# | **This notebook: v8** | **0.952815** | **0.95339** | _after deadline_ |
#
# The OOF gain is +0.00010 (4 of 5 folds) and the public LB gain is +0.00028. Same direction; the LB gain is larger than CV predicts, so expect some of it to be public-split noise.
#
# **What changed from v1**
# 1. **Bigger, cleaner pool.** About 160 more public members (sameershaikh27, megayak, malyshevdanil/lazyyeou, next2060, yekenot, kiza123123, denpugovkin, nirmalpatel02, zhenruiweng, sylvie23, kanuriviveknag, rishabhbhartiya, sanikamal, ...). Every member must pass a fold fingerprint check. Members with a second-order leak were removed (see section 6).
# 2. **A different stacker.** An exact Newton-Cholesky logistic regression on per-fold ranks, with a positive-class weight. The weight moves the Hessian toward the low-probability band, where most AUC pairs are decided. Five link/weight variants are averaged.
# 3. **Two in-fold distilled students** (LightGBM and XGBoost) trained on the fold's train rows plus test rows soft-labelled by a teacher fitted on that fold's train rows only.
# 4. **30% of goodpjw2008's nested wide LM stack** is added on top, as a convex positive blend.
#
# **This notebook reproduces the last layer** from the saved stacker outputs in the dataset [s6e11-v8-stack-components](https://www.kaggle.com/datasets/sametsssx/s6e11-v8-stack-components). The full pool (≈2 GB of rank matrices from 40 sources) is too large to attach here. The member list with sources is in `v8_members.csv` and in section 7.
#
# Section 6 lists honestly what CV can and cannot verify in this version. Please read it before you copy the weights.

# %%
import os, glob, hashlib
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, average_precision_score
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True) or glob.glob(f"**/{name}", recursive=True)
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]

train = pd.read_csv(find("train.csv"))
test = pd.read_csv(find("test.csv"))
y = train.is_fraud.values.astype(int)
Z = np.load(find("v8_components.npz"))
assert np.array_equal(Z["train_id"], train.id.values) and np.array_equal(Z["test_id"], test.id.values)
N, NT = len(train), len(test)
print(f"train {N:,} rows, test {NT:,} rows, fraud rate {y.mean():.4%}")

# %% [markdown]
# ## 1. Folds and zero-fraud zones
# The members share `StratifiedKFold(5, shuffle=True, random_state=42)`, so every score below is reported per fold on that split.
#
# The zones are @monya1's rules. They hold 39,149 train rows and 0 frauds. A caveat we added after a discussion comment: the thresholds were chosen by looking at all of train. So "0 frauds in every fold" is not independent evidence; it follows from "0 frauds overall". The honest evidence is that the zones moved CV +0.00008 and public LB +0.00007 when we first added them.

# %%
from sklearn.model_selection import StratifiedKFold
FOLDS = np.zeros(N, int)
for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(N), y)):
    FOLDS[va] = k
fidx = [np.where(FOLDS == k)[0] for k in range(5)]

FLAGS = ["ip_country_mismatch", "is_ai_generated_scam_attempt", "billing_shipping_mismatch",
         "is_foreign_transaction", "used_vpn", "is_new_merchant"]
def zones(df):
    r, v = df.merchant_risk_score.values, df.velocity_score.values
    clean = (df.cvv_retry_count.values == 0) & (df.prior_disputes.values == 0) & ~df[FLAGS].any(axis=1).values
    return (r < 13.1) | ((v <= 4.1) & (r <= 20)) | (clean & (((v <= 4.1) & (r <= 33.8)) | ((v <= 6) & (r <= 25))))
zo, zt = zones(train), zones(test)
print(f"zones: {zo.sum():,} train rows ({y[zo].sum()} frauds), {zt.sum():,} test rows")

def score(o, name):
    oz = np.where(zo, o - 50, o)
    fa = [roc_auc_score(y[i], oz[i]) for i in fidx]
    return dict(model=name, pool_auc=roc_auc_score(y, oz), mean_fold=np.mean(fa), ap=average_precision_score(y, oz),
                **{f"f{k}": a for k, a in enumerate(fa)})

# %% [markdown]
# ## 2. The five stacker variants
# Each one is the same Newton-Cholesky logistic regression on the same ~410 members (per-fold ranks), with C = 0.025. They differ in the link applied to the ranks and in the positive-class weight `pw`:
#
# | key | features | pw |
# |---|---|---|
# | `l6` | logit(rank) | 6 |
# | `u6` | log((rank + 0.03) / (1 − rank)), an "upper-tail" logit | 6 |
# | `l10` | logit(rank) | 10 |
# | `h6` | 50/50 probit + logit, each standardised | 6 |
# | `l3` | logit(rank) | 3 |
#
# Why a positive-class weight? Plain log-loss puts most Hessian weight where p is near 0.5. With 1.7% fraud, most AUC pairs are decided much lower, around p = 0.02–0.15. Weighting positives moves the fit there. On this pool, CV rose from pw = 1 → 3 → 6 and fell after 10.

# %%
KEYS = ["l6", "u6", "l10", "h6", "l3"]
W = dict(l6=0.30, u6=0.30, l10=0.15, h6=0.15, l3=0.10)
def zstd(o, t):
    m, s = o.mean(), o.std()
    return (o - m) / s, (t - m) / s
comp = {k: zstd(Z[f"oof_{k}"], Z[f"test_{k}"]) for k in KEYS}
rows = [score(comp[k][0], f"stacker {k}") for k in KEYS]
v8o, v8t = zstd(sum(W[k] * comp[k][0] for k in KEYS), sum(W[k] * comp[k][1] for k in KEYS))
rows.append(score(v8o, "v8 core (weighted 5-variant average)"))
pd.DataFrame(rows).set_index("model").round(6)

# %% [markdown]
# ## 3. Adding the nested wide LM stack
# `gpa_wide_lm_stack_nested` comes from goodpjw2008's [s6e11-fraud-series-artifacts](https://www.kaggle.com/datasets/goodpjw2008/s6e11-fraud-series-artifacts). It is a documented nested stack of ~200 members, including language-model members. As a stacker *input* it got large negative weights, which is a warning sign of second-order fold effects, so it is kept out of the stacker. It is only blended outside, with a positive weight.
#
# The sweep below shows the whole CV curve, not only the chosen point.

# %%
go, gt = Z["oof_gpa_lm"], Z["test_gpa_lm"]
sweep = pd.DataFrame([score((1 - w) * v8o + w * go, f"{int(round(w*100))}% LM stack") for w in np.arange(0, 0.55, 0.05)]).set_index("model")
display(sweep[["pool_auc", "mean_fold", "ap"]].round(6))
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(np.arange(0, 0.55, 0.05) * 100, sweep.pool_auc.values, marker="o")
ax.axvline(30, ls="--", c="grey"); ax.set_xlabel("share of the wide LM stack (%)"); ax.set_ylabel("OOF AUC (+zones)")
ax.set_title("CV is flat between 20% and 35%: the exact share barely matters"); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 4. Final blend and comparison with v1
# v8 = 70% v8 core + 30% LM stack, then zones.

# %%
fo, ft = 0.70 * v8o + 0.30 * go, 0.70 * v8t + 0.30 * gt
res = [score(fo, "v8 (this notebook)")]
try:
    V = np.load(find("v1_stack.npz")); res.append(score(V["oof"], "v1 notebook (312-member LR)"))
except FileNotFoundError:
    pass
res = pd.DataFrame(res).set_index("model")
display(res.round(6))
if len(res) == 2:
    d = res.iloc[0] - res.iloc[1]
    print("per-fold gain over v1:", [f"{d[f'f{k}']:+.5f}" for k in range(5)])

# %% [markdown]
# ## 5. Submission
# Zone rows are pushed strictly below every other row, and the final score is a fractional rank (no ties).

# %%
tz = np.where(zt, ft - 50, ft)
sub = pd.DataFrame({"id": test.id.values, "is_fraud": (rankdata(tz) - 0.5) / NT})
assert len(sub) == 299_984 and sub.is_fraud.between(0, 1).all() and sub.is_fraud.is_unique
assert sub.is_fraud.values[zt].max() < sub.is_fraud.values[~zt].min()
sub.to_csv("submission.csv", index=False)
print("submission.csv written | sha256", hashlib.sha256(open("submission.csv", "rb").read()).hexdigest()[:16])
sub.head()

# %% [markdown]
# ## 6. What CV verifies and what it does not
# We want this to be useful for judging private-LB risk, so here is the full list.
#
# **Verified out-of-fold**
# - The stacker's fold fits are warm-started from the full-data solution. We re-ran one variant from a cold start and got the same OOF AUC (0.952797), so the warm start does not leak.
# - Every member passed the SKF(5, 42) fingerprint check, and each stacker variant is cross-validated on those folds.
# - The +0.00010 OOF gain over v1 holds on 4 of 5 folds (+0.00017, +0.00008, +0.00030, +0.00022, −0.00004).
# - Public LB moved the same way (+0.00028).
#
# **Not verified by CV**
# - **Zone thresholds** were read off all of train, so the zones' small OOF gain is in-sample. On the public LB they moved +0.00007, in line with CV.
# - **Full-refit test predictions.** For about 50 members that published full-data refits, and for our two distilled students, the test column uses the full-refit model, while the OOF column comes from the 5-fold models. This is standard practice, but CV cannot measure it.
# - **Hand-set weights.** The 30/30/15/15/10 variant weights and the 70/30 LM share were set by hand. Our choices between earlier versions were partly informed by their public scores (v6 vs v7), so this version is not completely free of LB feedback. The sweep in section 3 shows that the CV curve is flat around the chosen share.
# - **Distilled students.** This also applies to our three 10-fold distilled members (`own_10f_*_pl_v3`). The teacher for fold k is fitted on that fold's train rows only. But its *test* soft labels come from base models whose test predictions were trained on all of train, fold k included. This is a second-order, test-mediated channel. Removing all five distilled members (the two v7 students and the three 10-fold ones) from the `l6` variant lowers its CV by only 0.000022 (0.952797 → 0.952775). That is the most this channel can be inflating CV. That is the upper bound on what this channel can inflate.
# - **Removed for the same reason:** our own `lgb/xgb_pseudo_distill_v1` members (in the v1 notebook) used a teacher fitted on all folds. They were in v1 of this notebook and are excluded here.
#
# ## 7. Credits
# This is a community stack. If it helps you, please also upvote the banks it is built on.

# %%
M = pd.read_csv(find("v8_members.csv"))
print(f"{len(M)} members in the v8 stacker")
OWNER = {"own": "sametsssx (ours)", "busyaprime": "busyaprime", "sk20220623": "sk20220623", "subodh": "sometimessubodh",
         "gpw_artifacts": "goodpjw2008", "gpw_lm": "goodpjw2008", "megayak_tab": "megayak", "megayak_mlp": "megayak",
         "sameer_rm": "sameershaikh27", "sameer_5f": "sameershaikh27", "sameer_10f": "sameershaikh27", "sameer_dcnn": "sameershaikh27",
         "masaya": "masayakawamata", "masaya_tabpack": "masayakawamata", "nilanjan": "nilanjansaha123", "sadamtorres": "sadamtorres",
         "malyshevdanil": "malyshevdanil", "lazyyeou": "lazyyeou", "xiffly": "xiffly", "wguesdon": "wguesdon", "kiza123123": "kiza123123",
         "yekenot": "yekenot", "rishabhbhartiya": "rishabhbhartiya", "denpugovkin": "denpugovkin", "sylvie23": "sylvie23",
         "nirmalpatel02": "nirmalpatel02", "zhenruiweng": "zhenruiweng", "mayankraaz": "mayankraaz", "muhakabartay": "muhakabartay"}
M["owner"] = [OWNER.get(s, s.split("_")[0]) for s in M.source]
display(M.groupby("owner").agg(members=("name", "size"), best_member_auc=("mean_fold_auc", "max"))
         .sort_values("members", ascending=False).round(5))
