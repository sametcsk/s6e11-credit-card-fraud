"""Adım 8d: 2. final adayı — sade, farklı-aileli küçük stack (aşırı uyum sigortası).

Üyeler elle, aile çeşitliliğine göre seçilir (her aileden en iyi 1-2):
  public nested wide stack'ler, GPT-2 target-first LM, bizim distill v1 + 10f modeller,
  BPE RealMLP/TabM, posterior-BPE, TabPFN-çifti GBDT, resmi TabM.
Stacker: L2 LogReg (probit-rank), CV = SKF(5, seed=7); + zones.
"""
import os, sys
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
PICK = [
    "gpa_wide_lm_stack_nested", "gpa_wide_stack_nested", "msk_gpt2_tf", "dgp_gx_target_first_lm",
    "own_lgb_pseudo_distill_v1", "own_xgb_pseudo_distill_v1", "own_10f_lgb_pl_v3", "own_10f_xgb_pl_v3",
    "own_10f_nested_bm_lgb_full51", "own_10f_rich_glm_full51",
    "wen_weni_tabm_bpe", "wen_weni_realmlp_bpe_v2", "xif_11_posterior_bpe_token",
    "sdm_v6_gb_lgb", "sdm_tabpfn_100k", "dim_m058_tabm_official_j1_k3", "gpw_realmlp_dig", "gpw_ebm_dig_bag",
]
idx = {n: i for i, n in enumerate(mem.name.values)}
missing = [n for n in PICK if n not in idx]
PICK = [n for n in PICK if n in idx]
print("Eksik:", missing, "| kullanılan:", len(PICK), flush=True)
cols = [idx[n] for n in PICK]
R = np.load(os.path.join(P, "oof_rank.npy"), mmap_mode="r")
Xo = ndtri(np.asarray(R[:, cols], dtype=np.float64))
Xt = ndtri(np.load(os.path.join(P, "test_rank.npy"), mmap_mode="r")[:, cols].astype(np.float64))
mu, sd = Xo.mean(0), Xo.std(0)
Zo, Zt = (Xo - mu) / sd, (Xt - mu) / sd

splits = list(StratifiedKFold(5, shuffle=True, random_state=7).split(np.zeros(len(y)), y))
res = {}
for Cc in [0.01, 0.1, 1.0]:
    oof = np.zeros(len(y))
    for tr, va in splits:
        oof[va] = Zo[va] @ LogisticRegression(C=Cc, max_iter=500).fit(Zo[tr], y[tr]).coef_.ravel()
    res[Cc] = oof
    print(f"simple LR C={Cc}: AUC={roc_auc_score(y, oof):.6f} AP={average_precision_score(y, oof):.6f}", flush=True)
Cb = max(res, key=lambda c: roc_auc_score(y, res[c]))
m = LogisticRegression(C=Cb, max_iter=800).fit(Zo, y)
print(pd.Series(m.coef_.ravel(), index=PICK).round(3).sort_values(ascending=False).to_string())

FLAGS = ["ip_country_mismatch", "is_ai_generated_scam_attempt", "billing_shipping_mismatch",
         "is_foreign_transaction", "used_vpn", "is_new_merchant"]
def zones(df):
    r, v = df.merchant_risk_score.values, df.velocity_score.values
    clean = (df.cvv_retry_count.values == 0) & (df.prior_disputes.values == 0) & ~df[FLAGS].any(axis=1).values
    return (r < 13.1) | ((v <= 4.1) & (r <= 20)) | (clean & (((v <= 4.1) & (r <= 33.8)) | ((v <= 6) & (r <= 25))))
tr_df = pd.read_csv(os.path.join(ROOT, "data", "train.csv")); te_df = pd.read_csv(os.path.join(ROOT, "data", "test.csv"))
zo, zt = zones(tr_df), zones(te_df)
oof_z = np.where(zo, res[Cb] - 50, res[Cb])
tz = Zt @ m.coef_.ravel() + m.intercept_[0]
tz = np.where(zt, tz - 50, tz)
print(f"FINAL simple C={Cb} + zones: AUC={roc_auc_score(y, oof_z):.6f} AP={average_precision_score(y, oof_z):.6f}")
p = np.clip(1 / (1 + np.exp(-np.clip(tz, -40, 40))), 1e-9, 1 - 1e-9)
out = os.path.join(ROOT, "submissions", "sub_s8_simple18_lr_zones.csv")
pd.DataFrame({"id": te_df.id.values, "is_fraud": p}).to_csv(out, index=False)
np.save(os.path.join(ROOT, "oof", "train_oof_s8_simple18_lr_zones.npy"), oof_z)
np.save(os.path.join(ROOT, "preds", "test_preds_s8_simple18_lr_zones.npy"), tz)
print("Yazıldı:", out)
