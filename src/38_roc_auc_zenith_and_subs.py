"""Adım 8-v5 Final: ALL-396 Ultra-Temiz ROC-AUC Tepe Taraması ve Final Şampiyon + Düşük-Varyans Dosyaları.

%100 sızıntısız:
  - Tüm doğrulama exact SKF(5, seed=42) (folds/folds.npy) üzerinde
  - 0 dış meta-stack (gpa_wide_*_nested hariç), 0 sızıntılı pseudo-distill (own_*_pseudo_distill hariç)
  - 0 sızıntılı/budanmış kendi modelimiz
  - Kat-hizalı rank (oof_rank_fold.npy), exact intercept, exact Newton-Cholesky IRLS
  - Kesin baskın zero-fraud zones (1e-9 tie yok — kesirli sıralama tüm iç sıralamayı korur!)

Tarama:
  1. ALL-396 Logit H-scaled pos_weight = 10, 15, 25, 40 (C_eff=0.025) -> gerçek ROC-AUC tepe noktası
  2. Kazanan pw'de C_eff = 0.012, 0.045 (regularizasyon tepesi)
  3. Dönüşüm çeşitliliği: ALL-396 Upper-Logit (log((u+0.03)/(1-u))) & Probit & Hybrid (0.5*probit + 0.5*logit) kazanan pw'de
  4. Medyan-normalize Küme-Dengeli (a=0.35, C_eff=0.012) ultra-düşük varyanslı stacker
  5. İki final submission üretimi + tam bütünlük / korelasyon / 5-fold tutarlılık denetimi:
     - Slot 1: submissions/sub_v5_championship_roc_auc_all396_zones.csv
     - Slot 2: submissions/sub_v5_lowvar_clusterbal_all396_zones.csv
"""
import os, time, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.special import ndtri, logit, expit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "data", "pool_v4")

train = pd.read_csv(os.path.join(ROOT, "data", "train.csv"))
test = pd.read_csv(os.path.join(ROOT, "data", "test.csv"))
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

mem = pd.read_csv(os.path.join(P, "members_v4.csv"))
Rf = np.load(os.path.join(P, "oof_rank_fold.npy"), mmap_mode="r")
Rt = np.load(os.path.join(P, "test_rank.npy"), mmap_mode="r")

def select_all_clean(dedup_corr=0.9998):
    ok = mem.ok42.values & ~mem.is_nested_meta.values & ~mem.name.str.contains("pseudo_distill", case=False).values
    cand = np.where(ok)[0]
    order = cand[np.argsort(-mem.mean_fold_auc.values[cand])]
    samp = np.sort(np.random.default_rng(0).choice(N, 120_000, replace=False))
    S = ndtri(np.clip(np.asarray(Rf[samp][:, order], dtype=np.float64), 1e-6, 1 - 1e-6))
    S = (S - S.mean(0)) / (S.std(0) + 1e-12)
    Cm = (S.T @ S) / len(samp)
    sel = []
    for i in range(len(order)):
        if all(Cm[i, j] < dedup_corr for j in sel):
            sel.append(i)
    cols = order[sel]
    return cols, Cm[np.ix_(sel, sel)]

def fit_lr_newton_weighted(X, yb, reg_base_vec, pos_weight=1.0, theta_init=None, max_iter=9):
    n, d = X.shape
    sw = np.where(yb > 0.5, pos_weight, 1.0)
    sw = sw / sw.mean()
    sw32 = sw.astype(np.float32)

    p0 = float(yb.mean())
    pbar = float(np.sum(sw * yb) / np.sum(sw))
    h_scale = (pbar * (1.0 - pbar)) / (p0 * (1.0 - p0))

    Xb32 = np.empty((n, d + 1), dtype=np.float32)
    Xb32[:, :d] = X.astype(np.float32, copy=False)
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
        Xw = Xb32 * np.sqrt(w).astype(np.float32)[:, None]
        H = (Xw.T @ Xw).astype(np.float64)
        H[np.diag_indices(d + 1)] += reg
        step = np.linalg.solve(H, grad)
        theta -= step
        if np.max(np.abs(step)) < 1e-5:
            break
    return theta[:d], float(theta[d]), theta

def eval_newton_cv(Xo, Xt, reg_base_vec, pos_weight=1.0, tag="", save_key=None):
    t0 = time.time()
    mu_a, sd_a = Xo.mean(0), Xo.std(0) + 1e-12
    wf, bf, th_full = fit_lr_newton_weighted((Xo - mu_a) / sd_a, y_f, reg_base_vec, pos_weight=pos_weight)
    tst = ((Xt - mu_a) / sd_a) @ wf + bf

    oof = np.zeros(N)
    fa = []
    for k, (tr, va) in enumerate(splits42):
        mu, sd = Xo[tr].mean(0), Xo[tr].std(0) + 1e-12
        w, b, _ = fit_lr_newton_weighted((Xo[tr] - mu) / sd, y_f[tr], reg_base_vec, pos_weight=pos_weight, theta_init=th_full, max_iter=5)
        oof[va] = ((Xo[va] - mu) / sd) @ w + b
        fa.append(roc_auc_score(y_i[va], np.where(zo[va], oof[va] - 50, oof[va])))

    oz = np.where(zo, oof - 50, oof)
    pa, mfa, ap = roc_auc_score(y_i, oz), float(np.mean(fa)), average_precision_score(y_i, oz)
    l1w = float(np.sum(np.abs(wf)))
    print(f"  {tag:48s} | poolAUC={pa:.6f} | meanFold={mfa:.6f} | AP={ap:.6f} | sd_r={tst.std()/oof.std():.4f} | L1w={l1w:.1f} | f={[round(x,5) for x in fa]} ({time.time()-t0:.1f}s)", flush=True)
    if save_key:
        np.save(os.path.join(P, f"meta_{save_key}_oof.npy"), oof)
        np.save(os.path.join(P, f"meta_{save_key}_tst.npy"), tst)
    return dict(tag=tag, key=save_key, oof=oof, tst=tst, wf=wf, pa=pa, mfa=mfa, ap=ap, fa=fa, l1w=l1w)

def zstd_pair(o, t):
    mu, sd = o.mean(), o.std() + 1e-12
    return (o - mu) / sd, (t - mu) / sd

def load_pair(key):
    return np.load(os.path.join(P, f"meta_{key}_oof.npy")), np.load(os.path.join(P, f"meta_{key}_tst.npy"))

def eval_blend(name, oof):
    oz = np.where(zo, oof - 50, oof)
    fa = [roc_auc_score(y_i[va], oz[va]) for _, va in splits42]
    pa, mfa, ap = roc_auc_score(y_i, oz), float(np.mean(fa)), average_precision_score(y_i, oz)
    print(f"  {name:58s} | poolAUC={pa:.6f} | meanFold={mfa:.6f} | AP={ap:.6f} | f={[round(x,5) for x in fa]}", flush=True)
    return pa, mfa, ap, fa

def save_final_sub(tag, oof_raw, test_raw):
    oof_z = np.where(zo, oof_raw - 50.0, oof_raw)
    test_z = np.where(zt, test_raw - 50.0, test_raw)
    sub_rank = (rankdata(test_z) - 0.5) / NT
    sub_path = os.path.join(ROOT, "submissions", f"sub_{tag}.csv")
    df_sub = pd.DataFrame({"id": test.id.values, "is_fraud": sub_rank})
    df_sub.to_csv(sub_path, index=False)
    np.save(os.path.join(ROOT, "oof", f"train_oof_{tag}.npy"), oof_z)
    np.save(os.path.join(ROOT, "preds", f"test_preds_{tag}.npy"), test_z)

    # Full sanity assertions
    assert len(df_sub) == NT == 299_984
    assert np.array_equal(df_sub["id"].values, test["id"].values)
    assert np.isfinite(sub_rank).all()
    assert (sub_rank == sub_rank.min()).sum() == 1
    assert sub_rank[zt].max() < sub_rank[~zt].min(), "Zero-zone strict dominance violated!"

    fa = [roc_auc_score(y_i[va], oof_z[va]) for _, va in splits42]
    pa, mfa, ap = roc_auc_score(y_i, oof_z), float(np.mean(fa)), average_precision_score(y_i, oof_z)
    print(f"\n  >>> SAVED & VERIFIED: {sub_path}")
    print(f"      SKF(5,42) poolAUC={pa:.6f} | meanFold={mfa:.6f} | AP={ap:.6f} | f={[round(x,5) for x in fa]}")
    print(f"      rows={len(df_sub):,} | NaNs=0 | min_ties=1 | zone_max={sub_rank[zt].max():.6f} < nonzone_min={sub_rank[~zt].min():.6f}", flush=True)
    return oof_z, test_z, sub_rank, fa, pa, mfa, ap

def main():
    cols, C_mat = select_all_clean(dedup_corr=0.9998)
    d = len(cols)
    names = mem.name.values[cols]
    print(f"=== ALL-CLEAN POOL: {d} 100% LEAK-FREE DEDUPLICATED BASE MODELS ===", flush=True)

    Uo = np.clip(np.asarray(Rf[:, cols], dtype=np.float64), 1e-6, 1 - 1e-6)
    Ut = np.clip(np.asarray(Rt[:, cols], dtype=np.float64), 1e-6, 1 - 1e-6)
    Xo_l, Xt_l = logit(Uo), logit(Ut)
    Xo_p, Xt_p = ndtri(Uo), ndtri(Ut)
    Xo_u, Xt_u = np.log((Uo + 0.03) / (1.0 - Uo)), np.log((Ut + 0.03) / (1.0 - Ut))
    Xo_h, Xt_h = 0.5 * (Xo_p / Xo_p.std(0)) + 0.5 * (Xo_l / Xo_l.std(0)), 0.5 * (Xt_p / Xo_p.std(0)) + 0.5 * (Xt_l / Xo_l.std(0))

    # Load already computed ALL-396 runs from disk
    al1_o, al1_t = load_pair("ucall_logit_pw1")
    al3_o, al3_t = load_pair("ucall_logit_hpw3")
    al6_o, al6_t = load_pair("ucall_logit_hpw6")
    ap1_o, ap1_t = load_pair("ucall_probit_pw1")
    ap3_o, ap3_t = load_pair("ucall_probit_hpw3")

    print("\n--- 1. POS-WEIGHT ZENITH SWEEP ON ALL-396 LOGIT (C_eff=0.025) ---", flush=True)
    eval_blend("Loaded ALL396 Logit pw=1  C_eff=0.025", al1_o)
    eval_blend("Loaded ALL396 Logit pw=3  C_eff=0.025", al3_o)
    eval_blend("Loaded ALL396 Logit pw=6  C_eff=0.025", al6_o)

    pw_runs = {
        1.0: dict(oof=al1_o, tst=al1_t, mfa=np.mean([roc_auc_score(y_i[va], np.where(zo[va], al1_o[va]-50, al1_o[va])) for _, va in splits42])),
        3.0: dict(oof=al3_o, tst=al3_t, mfa=np.mean([roc_auc_score(y_i[va], np.where(zo[va], al3_o[va]-50, al3_o[va])) for _, va in splits42])),
        6.0: dict(oof=al6_o, tst=al6_t, mfa=np.mean([roc_auc_score(y_i[va], np.where(zo[va], al6_o[va]-50, al6_o[va])) for _, va in splits42])),
    }
    for pw in [10.0, 15.0, 25.0, 40.0]:
        pw_runs[pw] = eval_newton_cv(Xo_l, Xt_l, np.full(d, 1.0 / 0.025), pos_weight=pw,
                                     tag=f"ALL396 Logit  H-scaled pw={pw:<4} C_eff=0.025", save_key=f"ucall_logit_hpw{int(pw)}")

    best_pw = max(pw_runs.keys(), key=lambda pw: pw_runs[pw]["mfa"])
    print(f"\n>>> OPTIMAL ROC-AUC POS-WEIGHT ON ALL-396 LOGIT: pw={best_pw} (meanFold={pw_runs[best_pw]['mfa']:.6f})", flush=True)

    print(f"\n--- 2. REGULARIZATION (C_eff) & MULTI-LINK SWEEP AT pw={best_pw} ---", flush=True)
    r_c012 = eval_newton_cv(Xo_l, Xt_l, np.full(d, 1.0 / 0.012), pos_weight=best_pw,
                            tag=f"ALL396 Logit  pw={best_pw:<4} C_eff=0.012 (low-var)", save_key=f"ucall_logit_hpw{int(best_pw)}_c012")
    r_c050 = eval_newton_cv(Xo_l, Xt_l, np.full(d, 1.0 / 0.050), pos_weight=best_pw,
                            tag=f"ALL396 Logit  pw={best_pw:<4} C_eff=0.050", save_key=f"ucall_logit_hpw{int(best_pw)}_c050")
    # Pick best C_eff among 0.012, 0.025, 0.050
    c_map = {0.012: r_c012, 0.025: pw_runs[best_pw], 0.050: r_c050}
    best_c = max(c_map.keys(), key=lambda c: c_map[c]["mfa"])
    print(f">>> OPTIMAL C_eff AT pw={best_pw}: C_eff={best_c} (meanFold={c_map[best_c]['mfa']:.6f})", flush=True)

    # Diverse link functions at (best_pw, best_c)
    r_ul = eval_newton_cv(Xo_u, Xt_u, np.full(d, 1.0 / best_c), pos_weight=best_pw,
                          tag=f"ALL396 Upper-Logit pw={best_pw:<4} C_eff={best_c}", save_key=f"ucall_ulogit_hpw{int(best_pw)}")
    r_pr = eval_newton_cv(Xo_p, Xt_p, np.full(d, 1.0 / best_c), pos_weight=best_pw,
                          tag=f"ALL396 Probit      pw={best_pw:<4} C_eff={best_c}", save_key=f"ucall_probit_hpw{int(best_pw)}")
    r_hy = eval_newton_cv(Xo_h, Xt_h, np.full(d, 1.0 / best_c), pos_weight=best_pw,
                          tag=f"ALL396 Hybrid(P+L) pw={best_pw:<4} C_eff={best_c}", save_key=f"ucall_hybrid_hpw{int(best_pw)}")

    # Cluster-redundancy-balanced low-variance model (gentle a=0.35, C_eff=0.012) for Slot 2 & diversity!
    redund = np.maximum(np.sum(np.maximum(0.0, (C_mat - 0.97) / 0.03) ** 2, axis=1), 1.0)
    r_norm = (redund / np.median(redund)) ** 0.35
    r_cb_pw = eval_newton_cv(Xo_l, Xt_l, r_norm / 0.012, pos_weight=best_pw,
                             tag=f"ALL396 ClusterBal(a=0.35,C=0.012) Logit pw={best_pw}", save_key=f"ucall_cbal_logit_hpw{int(best_pw)}")
    r_cb_p1 = eval_newton_cv(Xo_l, Xt_l, r_norm / 0.012, pos_weight=1.0,
                             tag="ALL396 ClusterBal(a=0.35,C=0.012) Logit pw=1.0", save_key="ucall_cbal_logit_pw1")
    r_cb_pr = eval_newton_cv(Xo_p, Xt_p, r_norm / 0.012, pos_weight=6.0,
                             tag="ALL396 ClusterBal(a=0.35,C=0.012) Probit pw=6", save_key="ucall_cbal_probit_hpw6")

    print("\n--- Top 20 |weights| of Championship Logit Model ---")
    w_best = r_c012["wf"] if best_c == 0.012 else (r_c050["wf"] if best_c == 0.050 else pw_runs[best_pw]["wf"])
    ws = pd.Series(w_best, index=names)
    print(ws.reindex(ws.abs().sort_values(ascending=False).index[:20]).round(4).to_string(), flush=True)

    print("\n--- 3. MULTI-LINK + MULTI-POS-WEIGHT GRAND EVALUATION (SKF 5, seed=42) ---", flush=True)
    # Standardize all candidates cleanly on OOF stats
    z_lbest_o, z_lbest_t = zstd_pair(c_map[best_c]["oof"], c_map[best_c]["tst"])
    z_l1_o, z_l1_t       = zstd_pair(al1_o, al1_t)
    z_l3_o, z_l3_t       = zstd_pair(al3_o, al3_t)
    z_l6_o, z_l6_t       = zstd_pair(al6_o, al6_t)
    z_ul_o, z_ul_t       = zstd_pair(r_ul["oof"], r_ul["tst"])
    z_pr_o, z_pr_t       = zstd_pair(r_pr["oof"], r_pr["tst"])
    z_hy_o, z_hy_t       = zstd_pair(r_hy["oof"], r_hy["tst"])
    z_p3_o, z_p3_t       = zstd_pair(ap3_o, ap3_t)
    z_cbp_o, z_cbp_t     = zstd_pair(r_cb_pw["oof"], r_cb_pw["tst"])
    z_cb1_o, z_cb1_t     = zstd_pair(r_cb_p1["oof"], r_cb_p1["tst"])
    z_cbr_o, z_cbr_t     = zstd_pair(r_cb_pr["oof"], r_cb_pr["tst"])
    z_c012_o, z_c012_t   = zstd_pair(r_c012["oof"], r_c012["tst"])

    cands = [
        ("C1: Only Best Logit (best_pw, best_c)", z_lbest_o, z_lbest_t),
        ("C2: Only Upper-Logit (best_pw)", z_ul_o, z_ul_t),
        ("C3: Only Probit (best_pw)", z_pr_o, z_pr_t),
        ("C4: Only Hybrid(P+L) (best_pw)", z_hy_o, z_hy_t),
        ("C5: 50% Logit(best) + 30% UpperLogit + 20% Probit(best)",
         0.50*z_lbest_o + 0.30*z_ul_o + 0.20*z_pr_o,
         0.50*z_lbest_t + 0.30*z_ul_t + 0.20*z_pr_t),
        ("C6: 40% Logit(best) + 25% UpperLogit + 20% Hybrid + 15% Probit(best)",
         0.40*z_lbest_o + 0.25*z_ul_o + 0.20*z_hy_o + 0.15*z_pr_o,
         0.40*z_lbest_t + 0.25*z_ul_t + 0.20*z_hy_t + 0.15*z_pr_t),
        ("C7: Multi-pw + Multi-link (35%Lbest+20%UL+15%Hyb+15%L6+15%P3)",
         0.35*z_lbest_o + 0.20*z_ul_o + 0.15*z_hy_o + 0.15*z_l6_o + 0.15*z_p3_o,
         0.35*z_lbest_t + 0.20*z_ul_t + 0.15*z_hy_t + 0.15*z_l6_t + 0.15*z_p3_t),
        ("C8: AP-Anchored Championship (30%Lbest+20%UL+20%Hyb+15%L3+10%L1+5%CBal)",
         0.30*z_lbest_o + 0.20*z_ul_o + 0.20*z_hy_o + 0.15*z_l3_o + 0.10*z_l1_o + 0.05*z_cbp_o,
         0.30*z_lbest_t + 0.20*z_ul_t + 0.20*z_hy_t + 0.15*z_l3_t + 0.10*z_l1_t + 0.05*z_cbp_t),
        ("C9: Pure Multi-pw Logit (40%Lbest + 30%L6 + 20%L3 + 10%L1)",
         0.40*z_lbest_o + 0.30*z_l6_o + 0.20*z_l3_o + 0.10*z_l1_o,
         0.40*z_lbest_t + 0.30*z_l6_t + 0.20*z_l3_t + 0.10*z_l1_t),
    ]

    best_cand = None
    for cname, bo, bt in cands:
        pa, mfa, ap, fa = eval_blend(cname, bo)
        if best_cand is None or mfa > best_cand[3]:
            best_cand = (cname, bo, bt, mfa, pa, ap, fa)

    # Low-variance Private LB insurance candidate (Slot 2): C_eff=0.012 + Cluster-Balanced + AP/AUC balanced!
    lowvar_o = 0.35*z_c012_o + 0.30*z_cbp_o + 0.20*z_cbr_o + 0.15*z_cb1_o
    lowvar_t = 0.35*z_c012_t + 0.30*z_cbp_t + 0.20*z_cbr_t + 0.15*z_cb1_t
    eval_blend("SLOT-2 Low-Var ClusterBal (C=0.012, AP+AUC balanced)", lowvar_o)

    print(f"\n================ GENERATING FINAL v5 SUBMISSIONS ================", flush=True)
    print(f"Slot 1 Winner: {best_cand[0]} (meanFold={best_cand[3]:.6f}, poolAUC={best_cand[4]:.6f}, AP={best_cand[5]:.6f})")
    _, _, sub1, fa1, pa1, mfa1, ap1 = save_final_sub("v5_championship_roc_auc_all396_zones", best_cand[1], best_cand[2])
    _, _, sub2, fa2, pa2, mfa2, ap2 = save_final_sub("v5_lowvar_clusterbal_all396_zones", lowvar_o, lowvar_t)

    # Head-to-head 5-fold comparison vs the earlier v3 (0.95311 LB) and simple18 (0.95283 LB)
    v3_oof = np.load(os.path.join(ROOT, "oof", "train_oof_s8_pool_lr_c0.03_zones_v3.npy"))
    v3_fa = [roc_auc_score(y_i[va], v3_oof[va]) for _, va in splits42]
    print("\n================ 5-FOLD HEAD-TO-HEAD vs earlier v3 (0.95311 LB) ================")
    for k in range(5):
        print(f"  Fold {k}: v3={v3_fa[k]:.6f} | v5_champ={fa1[k]:.6f} ({fa1[k]-v3_fa[k]:+.6f}) | v5_lowvar={fa2[k]:.6f} ({fa2[k]-v3_fa[k]:+.6f})")
    print(f"  MEAN : v3={np.mean(v3_fa):.6f} | v5_champ={mfa1:.6f} ({mfa1-np.mean(v3_fa):+.6f}) | v5_lowvar={mfa2:.6f} ({mfa2-np.mean(v3_fa):+.6f})")
    print(f"  POOL : v3={roc_auc_score(y_i, v3_oof):.6f} | v5_champ={pa1:.6f} ({pa1-roc_auc_score(y_i, v3_oof):+.6f}) | v5_lowvar={pa2:.6f} ({pa2-roc_auc_score(y_i, v3_oof):+.6f})")

    v3_sub = pd.read_csv(os.path.join(ROOT, "submissions", "sub_s8_pool_lr_c0.03_zones_v3.csv")).is_fraud.values
    s18_sub = pd.read_csv(os.path.join(ROOT, "submissions", "sub_s8_simple18_lr_zones.csv")).is_fraud.values
    print("\n================ TEST SPEARMAN CORRELATIONS ================")
    print(f"  v5_champ  vs v3       : {spearmanr(sub1, v3_sub).statistic:.6f}")
    print(f"  v5_champ  vs simple18 : {spearmanr(sub1, s18_sub).statistic:.6f}")
    print(f"  v5_champ  vs v5_lowvar: {spearmanr(sub1, sub2).statistic:.6f}")
    print(f"  v5_lowvar vs v3       : {spearmanr(sub2, v3_sub).statistic:.6f}")

if __name__ == "__main__":
    main()
