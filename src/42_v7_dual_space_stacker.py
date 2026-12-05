"""Adım 9-v7b (Düşük-RAM Float32): Çok-Uzaylı (Rank + Ham Kalibreli Log-Odds) Genişletilmiş v7 ROC-AUC Stacker.

RAM Optimizasyonu: Her seferinde YALNIZCA tek bir (700k x 414) float32 matrisi (~1.1 GB) tutulur,
işi bitince del + gc.collect() ile serbest bırakılır -> 0 swap, ~55 sn/koşu!
"""
import os, gc, time, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.special import ndtri, logit, expit
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P7 = os.path.join(ROOT, "data", "pool_v7")

train = pd.read_csv(os.path.join(ROOT, "data", "train.csv"))
test  = pd.read_csv(os.path.join(ROOT, "data", "test.csv"))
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

mem7 = pd.read_csv(os.path.join(P7, "members_v7.csv"))
Rf7  = np.load(os.path.join(P7, "oof_rank_fold.npy"), mmap_mode="r")
Rt7  = np.load(os.path.join(P7, "test_rank.npy"), mmap_mode="r")

raw_names = pd.read_csv(os.path.join(P7, "rawlogit_names.csv"))["name"].values
Ro_raw = np.load(os.path.join(P7, "oof_rawlogit.npy"), mmap_mode="r")
Rt_raw = np.load(os.path.join(P7, "test_rawlogit.npy"), mmap_mode="r")

def dedup_from_sample(mat_mmap, cand_idx, scores, is_rank=True, dedup_corr=0.9998):
    order_local = np.argsort(-scores)
    ordered_cols = cand_idx[order_local]
    samp = np.sort(np.random.default_rng(0).choice(N, 120_000, replace=False))
    S = np.asarray(mat_mmap[samp][:, ordered_cols], dtype=np.float64)
    if is_rank:
        S = ndtri(np.clip(S, 1e-6, 1.0 - 1e-6))
    S = (S - S.mean(0)) / (S.std(0) + 1e-12)
    Cm = (S.T @ S) / len(samp)
    sel = []
    for i in range(len(ordered_cols)):
        if all(Cm[i, j] < dedup_corr for j in sel):
            sel.append(i)
    return ordered_cols[sel]

def fit_lr_newton_weighted(X32, yb, reg_base_vec, pos_weight=1.0, theta_init=None, max_iter=9):
    """Memory-frugal exact Newton-Cholesky IRLS (operates directly on float32 X32!)."""
    n, d = X32.shape
    sw = np.where(yb > 0.5, pos_weight, 1.0)
    sw = sw / sw.mean()
    sw32 = sw.astype(np.float32)

    p0 = float(yb.mean())
    pbar = float(np.sum(sw * yb) / np.sum(sw))
    h_scale = (pbar * (1.0 - pbar)) / (p0 * (1.0 - p0))

    Xb32 = np.empty((n, d + 1), dtype=np.float32)
    Xb32[:, :d] = X32
    Xb32[:, d] = 1.0
    yb32 = yb.astype(np.float32, copy=False)

    if theta_init is not None:
        theta = theta_init.copy()
    else:
        theta = np.zeros(d + 1, dtype=np.float64)
        theta[d] = np.log(pbar / (1.0 - pbar))

    reg = np.zeros(d + 1, dtype=np.float64)
    reg[:d] = reg_base_vec * h_scale
    for _ in range(max_iter):
        z = (Xb32 @ theta.astype(np.float32)).astype(np.float64)
        p = expit(z)
        w = sw * np.maximum(p * (1.0 - p), 1e-12)
        grad = (Xb32.T @ (sw32 * (p.astype(np.float32) - yb32))).astype(np.float64) + reg * theta
        # Chunked weighted Gram matrix to keep peak RAM < 200 MB!
        H = np.zeros((d + 1, d + 1), dtype=np.float64)
        sw_root = np.sqrt(w).astype(np.float32)
        bs = 100_000
        for s in range(0, n, bs):
            e = min(n, s + bs)
            chunk = Xb32[s:e] * sw_root[s:e, None]
            H += (chunk.T @ chunk).astype(np.float64)
        H[np.diag_indices(d + 1)] += reg
        step = np.linalg.solve(H, grad)
        theta -= step
        if np.max(np.abs(step)) < 1e-5:
            break
    del Xb32
    return theta[:d], float(theta[d]), theta

def eval_newton_cv(Xo32, Xt32, C_eff, pos_weight=1.0, tag="", save_key=None, save_fold_tests=False):
    t0 = time.time()
    d = Xo32.shape[1]
    reg_vec = np.full(d, 1.0 / C_eff)

    mu_a = Xo32.mean(0, dtype=np.float64).astype(np.float32)
    sd_a = (Xo32.std(0, dtype=np.float64) + 1e-12).astype(np.float32)
    Z_all = (Xo32 - mu_a) / sd_a
    wf, bf, th_full = fit_lr_newton_weighted(Z_all, y_f, reg_vec, pos_weight=pos_weight)
    del Z_all
    tst_full = (((Xt32 - mu_a) / sd_a) @ wf.astype(np.float32)).astype(np.float64) + bf

    oof = np.zeros(N, dtype=np.float64)
    tst_fold_avg = np.zeros(NT, dtype=np.float64)
    fold_tests = []
    fa = []
    for k, (tr, va) in enumerate(splits42):
        Xtr = Xo32[tr]
        mu = Xtr.mean(0, dtype=np.float64).astype(np.float32)
        sd = (Xtr.std(0, dtype=np.float64) + 1e-12).astype(np.float32)
        Ztr = (Xtr - mu) / sd
        del Xtr
        w, b, _ = fit_lr_newton_weighted(Ztr, y_f[tr], reg_vec, pos_weight=pos_weight, theta_init=th_full, max_iter=5)
        del Ztr
        w32 = w.astype(np.float32)
        oof[va] = (((Xo32[va] - mu) / sd) @ w32).astype(np.float64) + b
        tk_pred = (((Xt32 - mu) / sd) @ w32).astype(np.float64) + b
        tst_fold_avg += tk_pred / 5.0
        if save_fold_tests:
            fold_tests.append(tk_pred)
        fa.append(roc_auc_score(y_i[va], np.where(zo[va], oof[va] - 50.0, oof[va])))

    tst = 0.5 * tst_full + 0.5 * tst_fold_avg
    oz = np.where(zo, oof - 50.0, oof)
    pa, mfa, ap = roc_auc_score(y_i, oz), float(np.mean(fa)), average_precision_score(y_i, oz)
    l1w = float(np.sum(np.abs(wf)))
    print(f"  {tag:48s} | poolAUC={pa:.6f} | meanFold={mfa:.6f} | AP={ap:.6f} | sd_r={tst.std()/oof.std():.4f} | L1w={l1w:.1f} | f={[round(x,5) for x in fa]} ({time.time()-t0:.1f}s)", flush=True)
    if save_key:
        np.save(os.path.join(P7, f"meta_{save_key}_oof.npy"), oof)
        np.save(os.path.join(P7, f"meta_{save_key}_tst.npy"), tst)
        np.save(os.path.join(P7, f"meta_{save_key}_tst_full.npy"), tst_full)
        np.save(os.path.join(P7, f"meta_{save_key}_tst_favg.npy"), tst_fold_avg)
        if save_fold_tests:
            np.save(os.path.join(P7, f"meta_{save_key}_fold_tests.npy"), np.stack(fold_tests, axis=0))
    gc.collect()
    return dict(tag=tag, oof=oof, tst=tst, wf=wf, pa=pa, mfa=mfa, ap=ap, fa=fa)

def zstd_pair(o, t):
    mu, sd = o.mean(), o.std() + 1e-12
    return (o - mu) / sd, (t - mu) / sd

def report(name, o):
    oz = np.where(zo, o - 50.0, o)
    fa = [roc_auc_score(y_i[va], oz[va]) for _, va in splits42]
    pa, mfa, ap = roc_auc_score(y_i, oz), float(np.mean(fa)), average_precision_score(y_i, oz)
    print(f"  {name:58s} | poolAUC={pa:.6f} | meanFold={mfa:.6f} | AP={ap:.6f} | f={[round(x,5) for x in fa]}", flush=True)
    return pa, mfa, ap, fa

def make_rank_feat(cols, kind):
    Uo = np.clip(np.asarray(Rf7[:, cols], dtype=np.float32), 1e-6, 1.0 - 1e-6)
    Ut = np.clip(np.asarray(Rt7[:, cols], dtype=np.float32), 1e-6, 1.0 - 1e-6)
    if kind == "logit":
        return logit(Uo).astype(np.float32), logit(Ut).astype(np.float32)
    elif kind == "upper_logit":
        return np.log((Uo + np.float32(0.03)) / (np.float32(1.0) - Uo)).astype(np.float32), np.log((Ut + np.float32(0.03)) / (np.float32(1.0) - Ut)).astype(np.float32)
    elif kind == "hybrid":
        Po = ndtri(Uo).astype(np.float32); Pt = ndtri(Ut).astype(np.float32)
        Lo = logit(Uo).astype(np.float32); Lt = logit(Ut).astype(np.float32)
        sp = Po.std(0, dtype=np.float64).astype(np.float32) + np.float32(1e-12)
        sl = Lo.std(0, dtype=np.float64).astype(np.float32) + np.float32(1e-12)
        return (0.5 * (Po / sp) + 0.5 * (Lo / sl)).astype(np.float32), (0.5 * (Pt / sp) + 0.5 * (Lt / sl)).astype(np.float32)
    raise ValueError(kind)

def main():
    ok_r = mem7.ok42.values & ~mem7.is_nested_meta.values & ~mem7.name.str.contains("pseudo_distill", case=False).values
    cand_r = np.where(ok_r)[0]
    cols_r = dedup_from_sample(Rf7, cand_r, mem7.mean_fold_auc.values[cand_r], is_rank=True, dedup_corr=0.9998)
    print(f"================ SPACE A: v7 RANK POOL ({len(cols_r)} clean deduplicated base models) ================", flush=True)

    Xo, Xt = make_rank_feat(cols_r, "logit")
    ra_l6  = eval_newton_cv(Xo, Xt, C_eff=0.025, pos_weight=6.0,  tag="v7-Rank Logit       pw=6  C=0.025", save_key="v7_rank_l6", save_fold_tests=True)
    ra_l10 = eval_newton_cv(Xo, Xt, C_eff=0.025, pos_weight=10.0, tag="v7-Rank Logit       pw=10 C=0.025", save_key="v7_rank_l10")
    ra_l1  = eval_newton_cv(Xo, Xt, C_eff=0.025, pos_weight=1.0,  tag="v7-Rank Logit       pw=1  C=0.025", save_key="v7_rank_l1", save_fold_tests=True)
    del Xo, Xt; gc.collect()

    Xo, Xt = make_rank_feat(cols_r, "upper_logit")
    ra_u6  = eval_newton_cv(Xo, Xt, C_eff=0.025, pos_weight=6.0,  tag="v7-Rank Upper-Logit pw=6  C=0.025", save_key="v7_rank_u6")
    del Xo, Xt; gc.collect()

    Xo, Xt = make_rank_feat(cols_r, "hybrid")
    ra_h6  = eval_newton_cv(Xo, Xt, C_eff=0.025, pos_weight=6.0,  tag="v7-Rank Hybrid(P+L) pw=6  C=0.025", save_key="v7_rank_h6")
    del Xo, Xt; gc.collect()

    # SPACE B: RAW CALIBRATED LOG-ODDS SPACE
    auc_map = dict(zip(mem7.name.values, mem7.mean_fold_auc.values))
    raw_scores = np.array([auc_map.get(n, 0.94) for n in raw_names])
    sel_raw = dedup_from_sample(Ro_raw, np.arange(len(raw_names)), raw_scores, is_rank=False, dedup_corr=0.9998)
    print(f"\n================ SPACE B: v7 RAW CALIBRATED LOG-ODDS ({len(sel_raw)} models) ================", flush=True)
    Xo_raw = np.asarray(Ro_raw[:, sel_raw], dtype=np.float32)
    Xt_raw = np.asarray(Rt_raw[:, sel_raw], dtype=np.float32)

    rb_p1  = eval_newton_cv(Xo_raw, Xt_raw, C_eff=0.025, pos_weight=1.0,  tag="v7-RawLogOdds pw=1  C=0.025", save_key="v7_raw_pw1", save_fold_tests=True)
    rb_p3  = eval_newton_cv(Xo_raw, Xt_raw, C_eff=0.025, pos_weight=3.0,  tag="v7-RawLogOdds pw=3  C=0.025", save_key="v7_raw_pw3")
    rb_p6  = eval_newton_cv(Xo_raw, Xt_raw, C_eff=0.025, pos_weight=6.0,  tag="v7-RawLogOdds pw=6  C=0.025", save_key="v7_raw_pw6", save_fold_tests=True)
    rb_p10 = eval_newton_cv(Xo_raw, Xt_raw, C_eff=0.025, pos_weight=10.0, tag="v7-RawLogOdds pw=10 C=0.025", save_key="v7_raw_pw10")
    rb_p6s = eval_newton_cv(Xo_raw, Xt_raw, C_eff=0.012, pos_weight=6.0,  tag="v7-RawLogOdds pw=6  C=0.012", save_key="v7_raw_pw6_c012")
    del Xo_raw, Xt_raw; gc.collect()

    print("\n================ DUAL-SPACE EVALUATION (SKF 5, seed=42) ================", flush=True)
    zl6, zl6t   = zstd_pair(ra_l6["oof"], ra_l6["tst"])
    zu6, zu6t   = zstd_pair(ra_u6["oof"], ra_u6["tst"])
    zl10, zl10t = zstd_pair(ra_l10["oof"], ra_l10["tst"])
    zh6, zh6t   = zstd_pair(ra_h6["oof"], ra_h6["tst"])

    zr1, zr1t   = zstd_pair(rb_p1["oof"], rb_p1["tst"])
    zr3, zr3t   = zstd_pair(rb_p3["oof"], rb_p3["tst"])
    zr6, zr6t   = zstd_pair(rb_p6["oof"], rb_p6["tst"])
    zr10, zr10t = zstd_pair(rb_p10["oof"], rb_p10["tst"])

    v7_rank_o, v7_rank_t = zstd_pair(0.35*zl6 + 0.35*zu6 + 0.20*zl10 + 0.10*zh6,
                                     0.35*zl6t + 0.35*zu6t + 0.20*zl10t + 0.10*zh6t)
    v7_raw_o, v7_raw_t   = zstd_pair(0.15*zr1 + 0.25*zr3 + 0.40*zr6 + 0.20*zr10,
                                     0.15*zr1t + 0.25*zr3t + 0.40*zr6t + 0.20*zr10t)

    report("Pure v7-Rank Ensemble (0% RawLogOdds, 0% gpa_lm)", v7_rank_o)
    report("Pure v7-RawLogOdds Ensemble (0% Rank, 0% gpa_lm)", v7_raw_o)
    for w_raw in [0.20, 0.35, 0.50, 0.65, 0.80]:
        bo = (1 - w_raw) * v7_rank_o + w_raw * v7_raw_o
        report(f"DUAL-SPACE: {int((1-w_raw)*100)}% v7-Rank + {int(w_raw*100)}% v7-RawLogOdds (0% gpa_lm)", bo)

    gi = int(np.where(mem7.name.values == "gpa_wide_lm_stack_nested")[0][0])
    go, gt = zstd_pair(logit(np.clip(np.asarray(Rf7[:, gi], dtype=np.float64), 1e-6, 1 - 1e-6)),
                       logit(np.clip(np.asarray(Rt7[:, gi], dtype=np.float64), 1e-6, 1 - 1e-6)))

    print("\n--- DUAL-SPACE + SAFE POSITIVE gpa_wide_lm_stack_nested ---", flush=True)
    best_dual_o, _ = zstd_pair(0.50 * v7_rank_o + 0.50 * v7_raw_o, 0.50 * v7_rank_t + 0.50 * v7_raw_t)
    for wg in [0.10, 0.15, 0.20, 0.25, 0.30]:
        report(f"DUAL(50/50) {int((1-wg)*100)}% + {int(wg*100)}% gpa_wide_lm", (1 - wg) * best_dual_o + wg * go)

    print("\nTop 15 |weights| of v7-RawLogOdds pw=6 C=0.025:")
    ws = pd.Series(rb_p6["wf"], index=raw_names[sel_raw])
    print(ws.reindex(ws.abs().sort_values(ascending=False).index[:15]).round(4).to_string(), flush=True)

if __name__ == "__main__":
    main()
