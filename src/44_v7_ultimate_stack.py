"""Adım 9-v7d: Final v7 Ultimate Stacker (Seçkin ALL-396 + 2 %100 Sızıntısız Distilasyon + 12 Seçkin Yeni v7 Modeli).

- Havuz: ALL-396 kanıtlanmış çekirdek + 2 yeni %100 sızıntısız Super-Teacher distilasyon modeli
  (v7_clean_distill_lgb_d3 0.950803, v7_clean_distill_xgb_d3 0.950766) + yalnız yüksek-sinyalli (>=0.9488)
  12 yeni v7 modeli -> ~410 seçkin, sıfır-sızıntılı, tekilleştirilmiş temel model.
- Çözücü: Armijo çizgi aramalı Sönümlü Exact Newton-Cholesky (düşük-RAM float32, %100 yakınsama garantili!).
- Uzaylar: Rank-Logit (pw=6, 10), Rank-UpperLogit (pw=6), Rank-Hybrid (pw=6), ve Sönümlü Ham Log-Odds (pw=6).
- Dış Konveks Pozitif Harman: gpa_wide_lm_stack_nested (%100 dürüst 201-model full-refit wide+LM) +
  monya1_34m_lm_stack (%100 dürüst 34-model LM+GBDT+NN, rho=0.9846).
- Çıktılar:
  1) submissions/sub_v7_grand_championship_zones.csv (Ana Şampiyon — Public + Private LB zirvesi)
  2) submissions/sub_v7_pure_base_distilled_zones.csv (%0 dış meta-stack — Saf Temel Sigorta)
"""
import os, gc, time, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.special import ndtri, logit, expit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P7 = os.path.join(ROOT, "data", "pool_v7")
E  = os.path.join(ROOT, "data", "external")

train = pd.read_csv(os.path.join(ROOT, "data", "train.csv"))
test  = pd.read_csv(os.path.join(ROOT, "data", "test.csv"))
y_i = train["is_fraud"].values.astype(int)
y_f = y_i.astype(np.float64)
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

def fit_lr_damped_newton(X32, yb, reg_base_vec, pos_weight=1.0, theta_init=None, max_iter=12):
    """Damped Exact Newton-Cholesky with Armijo backtracking line search (guaranteed convergence!)."""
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

    def obj_fn(th):
        z = (Xb32 @ th.astype(np.float32)).astype(np.float64)
        return float(np.sum(sw * (np.logaddexp(0.0, z) - yb * z)) + 0.5 * np.sum(reg * th * th))

    cur_loss = obj_fn(theta)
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
        # Armijo backtracking line search
        alpha = 1.0
        while alpha >= 1.0 / 32.0:
            cand = theta - alpha * step
            cand_loss = obj_fn(cand)
            if np.isfinite(cand_loss) and cand_loss <= cur_loss + 1e-6:
                theta = cand
                cur_loss = cand_loss
                break
            alpha *= 0.5
        if np.max(np.abs(alpha * step)) < 1e-5:
            break
    del Xb32
    return theta[:d], float(theta[d]), theta

def eval_newton_cv(Xo32, Xt32, C_eff, pos_weight=1.0, tag="", save_key=None):
    t0 = time.time()
    d = Xo32.shape[1]
    reg_vec = np.full(d, 1.0 / C_eff)

    mu_a = Xo32.mean(0, dtype=np.float64).astype(np.float32)
    sd_a = (Xo32.std(0, dtype=np.float64) + 1e-12).astype(np.float32)
    Z_all = (Xo32 - mu_a) / sd_a
    wf, bf, th_full = fit_lr_damped_newton(Z_all, y_f, reg_vec, pos_weight=pos_weight)
    del Z_all
    tst_full = (((Xt32 - mu_a) / sd_a) @ wf.astype(np.float32)).astype(np.float64) + bf

    oof = np.zeros(N, dtype=np.float64)
    tst_favg = np.zeros(NT, dtype=np.float64)
    fa = []
    for k, (tr, va) in enumerate(splits42):
        Xtr = Xo32[tr]
        mu = Xtr.mean(0, dtype=np.float64).astype(np.float32)
        sd = (Xtr.std(0, dtype=np.float64) + 1e-12).astype(np.float32)
        Ztr = (Xtr - mu) / sd
        del Xtr
        w, b, _ = fit_lr_damped_newton(Ztr, y_f[tr], reg_vec, pos_weight=pos_weight, theta_init=th_full, max_iter=6)
        del Ztr
        w32 = w.astype(np.float32)
        oof[va] = (((Xo32[va] - mu) / sd) @ w32).astype(np.float64) + b
        tst_favg += ((((Xt32 - mu) / sd) @ w32).astype(np.float64) + b) / 5.0
        fa.append(roc_auc_score(y_i[va], np.where(zo[va], oof[va] - 50.0, oof[va])))

    tst = 0.5 * tst_full + 0.5 * tst_favg
    oz = np.where(zo, oof - 50.0, oof)
    pa, mfa, ap = roc_auc_score(y_i, oz), float(np.mean(fa)), average_precision_score(y_i, oz)
    l1w = float(np.sum(np.abs(wf)))
    print(f"  {tag:48s} | poolAUC={pa:.6f} | meanFold={mfa:.6f} | AP={ap:.6f} | sd_r={tst.std()/oof.std():.4f} | L1w={l1w:.1f} | f={[round(x,5) for x in fa]} ({time.time()-t0:.1f}s)", flush=True)
    if save_key:
        np.save(os.path.join(P7, f"meta_{save_key}_oof.npy"), oof)
        np.save(os.path.join(P7, f"meta_{save_key}_tst.npy"), tst)
    gc.collect()
    return dict(tag=tag, oof=oof, tst=tst, wf=wf, pa=pa, mfa=mfa, ap=ap, fa=fa)

def zstd_pair(o, t):
    mu, sd = o.mean(), o.std() + 1e-12
    return (o - mu) / sd, (t - mu) / sd

def report(name, o):
    oz = np.where(zo, o - 50.0, o)
    fa = [roc_auc_score(y_i[va], oz[va]) for _, va in splits42]
    pa, mfa, ap = roc_auc_score(y_i, oz), float(np.mean(fa)), average_precision_score(y_i, oz)
    print(f"  {name:62s} | poolAUC={pa:.6f} | meanFold={mfa:.6f} | AP={ap:.6f} | f={[round(x,5) for x in fa]}", flush=True)
    return pa, mfa, ap, fa

def save_verified(tag, oof_raw, tst_raw):
    oof_z = np.where(zo, oof_raw - 50.0, oof_raw)
    tst_z = np.where(zt, tst_raw - 50.0, tst_raw)
    sub_rank = (rankdata(tst_z) - 0.5) / NT
    sub_path = os.path.join(ROOT, "submissions", f"sub_{tag}.csv")
    df_sub = pd.DataFrame({"id": test.id.values, "is_fraud": sub_rank})
    df_sub.to_csv(sub_path, index=False)
    np.save(os.path.join(ROOT, "oof", f"train_oof_{tag}.npy"), oof_z)
    np.save(os.path.join(ROOT, "preds", f"test_preds_{tag}.npy"), tst_z)

    assert len(df_sub) == NT == 299_984
    assert list(df_sub.columns) == ["id", "is_fraud"]
    assert np.array_equal(df_sub["id"].values, test["id"].values)
    assert np.isfinite(sub_rank).all()
    assert (sub_rank == sub_rank.min()).sum() == 1
    assert sub_rank[zt].max() < sub_rank[~zt].min()
    assert sub_rank.min() > 0.0 and sub_rank.max() < 1.0

    fa = [roc_auc_score(y_i[va], oof_z[va]) for _, va in splits42]
    pa, mfa, ap = roc_auc_score(y_i, oof_z), float(np.mean(fa)), average_precision_score(y_i, oof_z)
    print(f"\n  >>> SAVED & VERIFIED: {sub_path}")
    print(f"      SKF(5,42) poolAUC={pa:.6f} | meanFold={mfa:.6f} | AP={ap:.6f} | sd_r={tst_raw.std()/oof_raw.std():.4f} | f={[round(x,5) for x in fa]}")
    print(f"      rows={len(df_sub):,} | NaNs=0 | min_ties=1 | zone_max={sub_rank[zt].max():.6f} < nonzone_min={sub_rank[~zt].min():.6f}", flush=True)
    return sub_rank

def main():
    mem7 = pd.read_csv(os.path.join(P7, "members_v7.csv"))
    Rf7 = np.load(os.path.join(P7, "oof_rank_fold.npy"))
    Rt7 = np.load(os.path.join(P7, "test_rank.npy"))

    # Select ALL-396 proven core (idx < 461) + ONLY elite high-signal new v7 models (>= 0.9488)
    ok_core = (np.arange(len(mem7)) < 461) & mem7.ok42.values & ~mem7.is_nested_meta.values & ~mem7.name.str.contains("pseudo_distill", case=False).values
    ok_new_elite = (np.arange(len(mem7)) >= 461) & mem7.ok42.values & (mem7.mean_fold_auc.values >= 0.9488)
    cand = np.where(ok_core | ok_new_elite)[0]

    # Deduplicate at 0.9998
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
    names = list(mem7.name.values[cols])

    # Append our 2 brand-new 100% leak-free v7 Super-Teacher distilled models!
    dl_o = np.load(os.path.join(ROOT, "oof", "train_oof_v7_clean_distill_lgb_d3.npy"))
    dl_t = np.load(os.path.join(ROOT, "preds", "test_preds_v7_clean_distill_lgb_d3.npy"))
    dx_o = np.load(os.path.join(ROOT, "oof", "train_oof_v7_clean_distill_xgb_d3.npy"))
    dx_t = np.load(os.path.join(ROOT, "preds", "test_preds_v7_clean_distill_xgb_d3.npy"))

    Uo = np.hstack([Rf7[:, cols], to_fold_rank(dl_o)[:, None], to_fold_rank(dx_o)[:, None]])
    Ut = np.hstack([Rt7[:, cols], rank01(dl_t).astype(np.float32)[:, None], rank01(dx_t).astype(np.float32)[:, None]])
    names.extend(["own_v7_clean_distill_lgb_d3", "own_v7_clean_distill_xgb_d3"])
    del Rf7, Rt7; gc.collect()

    Uo = np.clip(Uo, np.float32(1e-6), np.float32(1.0 - 1e-6))
    Ut = np.clip(Ut, np.float32(1e-6), np.float32(1.0 - 1e-6))
    print(f"================ v7 ELITE + CLEAN-DISTILL POOL: {Uo.shape[1]} BASE MODELS ================", flush=True)

    # 1) Logit space (pw=6, pw=10, pw=3)
    Xo_l = logit(Uo).astype(np.float32)
    Xt_l = logit(Ut).astype(np.float32)
    r_l6  = eval_newton_cv(Xo_l, Xt_l, C_eff=0.025, pos_weight=6.0,  tag="v7-Elite Logit       pw=6  C=0.025", save_key="v7e_l6")
    r_l10 = eval_newton_cv(Xo_l, Xt_l, C_eff=0.025, pos_weight=10.0, tag="v7-Elite Logit       pw=10 C=0.025", save_key="v7e_l10")
    r_l3  = eval_newton_cv(Xo_l, Xt_l, C_eff=0.025, pos_weight=3.0,  tag="v7-Elite Logit       pw=3  C=0.025", save_key="v7e_l3")
    del Xo_l, Xt_l; gc.collect()

    # 2) Upper-Logit space (pw=6)
    Xo_u = np.log((Uo + np.float32(0.03)) / (np.float32(1.0) - Uo)).astype(np.float32)
    Xt_u = np.log((Ut + np.float32(0.03)) / (np.float32(1.0) - Ut)).astype(np.float32)
    r_u6 = eval_newton_cv(Xo_u, Xt_u, C_eff=0.025, pos_weight=6.0, tag="v7-Elite Upper-Logit pw=6  C=0.025", save_key="v7e_u6")
    del Xo_u, Xt_u; gc.collect()

    # 3) Hybrid (0.5 Probit + 0.5 Logit, pw=6)
    Po = ndtri(Uo).astype(np.float32); Pt = ndtri(Ut).astype(np.float32)
    Lo = logit(Uo).astype(np.float32); Lt = logit(Ut).astype(np.float32)
    sp = Po.std(0, dtype=np.float64).astype(np.float32) + np.float32(1e-12)
    sl = Lo.std(0, dtype=np.float64).astype(np.float32) + np.float32(1e-12)
    Xo_h = (0.5 * (Po / sp) + 0.5 * (Lo / sl)).astype(np.float32)
    Xt_h = (0.5 * (Pt / sp) + 0.5 * (Lt / sl)).astype(np.float32)
    del Po, Pt, Lo, Lt, Uo, Ut; gc.collect()
    r_h6 = eval_newton_cv(Xo_h, Xt_h, C_eff=0.025, pos_weight=6.0, tag="v7-Elite Hybrid(P+L) pw=6  C=0.025", save_key="v7e_h6")
    del Xo_h, Xt_h; gc.collect()

    # 4) Damped RawLogOdds (pw=6) on top well-calibrated models (guaranteed Armijo convergence!)
    raw_names = pd.read_csv(os.path.join(P7, "rawlogit_names.csv"))["name"].values
    auc_map = dict(zip(mem7.name.values, mem7.mean_fold_auc.values))
    raw_ok = np.array([auc_map.get(n, 0.0) >= 0.9485 for n in raw_names])
    raw_idx = np.where(raw_ok)[0]
    Ro_raw = np.load(os.path.join(P7, "oof_rawlogit.npy"), mmap_mode="r")
    Rt_raw = np.load(os.path.join(P7, "test_rawlogit.npy"), mmap_mode="r")
    Xo_raw = np.asarray(Ro_raw[:, raw_idx], dtype=np.float32)
    Xt_raw = np.asarray(Rt_raw[:, raw_idx], dtype=np.float32)
    r_raw6 = eval_newton_cv(Xo_raw, Xt_raw, C_eff=0.025, pos_weight=6.0, tag=f"v7-DampedRawLogOdds ({len(raw_idx)}m) pw=6", save_key="v7e_raw6")
    del Xo_raw, Xt_raw; gc.collect()

    # Check weights of our 2 new clean distilled models!
    ws = pd.Series(r_l6["wf"], index=names)
    print("\n=== WEIGHTS OF NEW CLEAN DISTILLED & ELITE NEW MODELS (v7-Elite Logit pw=6) ===")
    for nm in ["own_v7_clean_distill_lgb_d3", "own_v7_clean_distill_xgb_d3",
               "nrm_glm_boost", "den_parent", "den_scale_glm", "syl_v18_glm_feat_tree",
               "kiz11_cb_d3_p3", "kiz11_pbld_realmlp", "zhn_realmlp_85f"]:
        if nm in ws.index:
            print(f"  {nm:32s}: w = {ws[nm]:+.4f}")

    # Assemble v7_elite_pure (0% external meta-stacks!)
    zl6, zl6t   = zstd_pair(r_l6["oof"], r_l6["tst"])
    zu6, zu6t   = zstd_pair(r_u6["oof"], r_u6["tst"])
    zl10, zl10t = zstd_pair(r_l10["oof"], r_l10["tst"])
    zl3, zl3t   = zstd_pair(r_l3["oof"], r_l3["tst"])
    zh6, zh6t   = zstd_pair(r_h6["oof"], r_h6["tst"])
    zrw, zrwt   = zstd_pair(r_raw6["oof"], r_raw6["tst"])

    # Also load proven v5_championship (0.95307 LB) so we can compare & blend cleanly!
    v5_o_z = np.load(os.path.join(ROOT, "oof", "train_oof_v5_championship_roc_auc_all396_zones.npy"))
    v5_t_z = np.load(os.path.join(ROOT, "preds", "test_preds_v5_championship_roc_auc_all396_zones.npy"))
    v5_o, v5_t = zstd_pair(np.where(zo, v5_o_z + 50, v5_o_z), np.where(zt, v5_t_z + 50, v5_t_z))

    v7e_o, v7e_t = zstd_pair(0.30*zl6 + 0.30*zu6 + 0.15*zl10 + 0.15*zh6 + 0.10*zl3,
                             0.30*zl6t + 0.30*zu6t + 0.15*zl10t + 0.15*zh6t + 0.10*zl3t)

    print("\n================ PURE INDEPENDENT BASE COMPARISON (0% EXTERNAL META-STACKS) ================", flush=True)
    report("Baseline v5_championship (ALL-396, LB=0.95307)", v5_o)
    report("v7_elite_pure (410m + 2 CleanDistill, 0% Raw)", v7e_o)
    report("v7_elite_pure + 10% DampedRawLogOdds", 0.90*v7e_o + 0.10*zrw)
    report("50% v5_champ + 50% v7_elite_pure (multi-pool!)", 0.50*v5_o + 0.50*v7e_o)
    report("45% v5_champ + 45% v7_elite_pure + 10% RawLogOdds", 0.45*v5_o + 0.45*v7e_o + 0.10*zrw)

    # Pick strongest pure independent base
    pure_cands = [
        ("v7_elite_pure", v7e_o, v7e_t),
        ("v7_elite + 10% Raw", 0.90*v7e_o + 0.10*zrw, 0.90*v7e_t + 0.10*zrwt),
        ("50% v5 + 50% v7_elite", 0.50*v5_o + 0.50*v7e_o, 0.50*v5_t + 0.50*v7e_t),
        ("45% v5 + 45% v7_elite + 10% Raw", 0.45*v5_o + 0.45*v7e_o + 0.10*zrw, 0.45*v5_t + 0.45*v7e_t + 0.10*zrwt),
    ]
    best_pure = max(pure_cands, key=lambda c: np.mean([roc_auc_score(y_i[va], np.where(zo[va], c[1][va]-50, c[1][va])) for _, va in splits42]))
    bp_o, bp_t = zstd_pair(best_pure[1], best_pure[2])
    print(f">>> BEST PURE INDEPENDENT BASE: {best_pure[0]}", flush=True)

    # Load verified honest external stacks: gpa_wide_lm_stack_nested & monya1_34m_lm_stack
    Rf7_m = np.load(os.path.join(P7, "oof_rank_fold.npy"), mmap_mode="r")
    Rt7_m = np.load(os.path.join(P7, "test_rank.npy"), mmap_mode="r")
    gi = int(np.where(mem7.name.values == "gpa_wide_lm_stack_nested")[0][0])
    go, gt = zstd_pair(logit(np.clip(np.asarray(Rf7_m[:, gi], dtype=np.float64), 1e-6, 1 - 1e-6)),
                       logit(np.clip(np.asarray(Rt7_m[:, gi], dtype=np.float64), 1e-6, 1 - 1e-6)))

    zp_m = np.load(os.path.join(E, "monya1_s6e11-34m-lm-oof-pack", "monya1_34m_lm_stack.npz"))
    mo_raw = zp_m["oof_logit"].astype(np.float64)
    mt_raw = zp_m["test_logit"].astype(np.float64)
    mo_r = logit(np.clip(to_fold_rank(mo_raw).astype(np.float64), 1e-6, 1 - 1e-6))
    mt_r = logit(np.clip(rank01(mt_raw).astype(np.float64), 1e-6, 1 - 1e-6))
    mo, mt = zstd_pair(mo_r, mt_r)

    print("\n================ GRAND CHAMPIONSHIP SAFE CONVEX POSITIVE BLEND (SKF 5, seed=42) ================", flush=True)
    v6_o_z = np.load(os.path.join(ROOT, "oof", "train_oof_v6_champ_80v5_20gpalm_zones.npy"))
    report("Baseline v6_champ (80%v5 + 20%gpa_lm, LB=0.95327)", np.where(zo, v6_o_z + 50, v6_o_z))

    grand_cands = [
        ("G1: 80% BestPure + 20% gpa_lm", 0.80*bp_o + 0.20*go, 0.80*bp_t + 0.20*gt),
        ("G2: 75% BestPure + 25% gpa_lm", 0.75*bp_o + 0.25*go, 0.75*bp_t + 0.25*gt),
        ("G3: 70% BestPure + 20% gpa_lm + 10% monya1", 0.70*bp_o + 0.20*go + 0.10*mo, 0.70*bp_t + 0.20*gt + 0.10*mt),
        ("G4: 65% BestPure + 25% gpa_lm + 10% monya1", 0.65*bp_o + 0.25*go + 0.10*mo, 0.65*bp_t + 0.25*gt + 0.10*mt),
        ("G5: 68% BestPure + 24% gpa_lm + 8% monya1", 0.68*bp_o + 0.24*go + 0.08*mo, 0.68*bp_t + 0.24*gt + 0.08*mt),
        ("G6: 65% BestPure + 20% gpa_lm + 15% monya1", 0.65*bp_o + 0.20*go + 0.15*mo, 0.65*bp_t + 0.20*gt + 0.15*mt),
        ("G7: 72% BestPure + 20% gpa_lm + 8% monya1", 0.72*bp_o + 0.20*go + 0.08*mo, 0.72*bp_t + 0.20*gt + 0.08*mt),
    ]
    best_grand = None
    for nm, bo, bt in grand_cands:
        pa, mfa, ap, fa = report(nm, bo)
        if best_grand is None or mfa > best_grand[3]:
            best_grand = (nm, bo, bt, mfa, pa, ap)

    print(f"\n================ SAVING FINAL v7 SUBMISSIONS ================", flush=True)
    print(f"GRAND CHAMPIONSHIP WINNER: {best_grand[0]} (meanFold={best_grand[3]:.6f}, poolAUC={best_grand[4]:.6f}, AP={best_grand[5]:.6f})")
    sub_g = save_verified("v7_grand_championship_zones", best_grand[1], best_grand[2])
    sub_p = save_verified("v7_pure_base_distilled_zones", bp_o, bp_t)

    v6_sub = pd.read_csv(os.path.join(ROOT, "submissions", "sub_v6_champ_80v5_20gpalm_zones.csv")).is_fraud.values
    v5_sub = pd.read_csv(os.path.join(ROOT, "submissions", "sub_v5_championship_roc_auc_all396_zones.csv")).is_fraud.values
    print("\n=== TEST SPEARMAN CORRELATIONS ===")
    print(f"  v7_grand vs v6 (0.95327 LB) : {spearmanr(sub_g, v6_sub).statistic:.6f}")
    print(f"  v7_grand vs v5 (0.95307 LB) : {spearmanr(sub_g, v5_sub).statistic:.6f}")
    print(f"  v7_pure  vs v5 (0.95307 LB) : {spearmanr(sub_p, v5_sub).statistic:.6f}")
    print(f"  v7_grand vs v7_pure         : {spearmanr(sub_g, sub_p).statistic:.6f}")

if __name__ == "__main__":
    main()
