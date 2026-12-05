"""Adım 8-v4b: Çok-Amaçlı, Tam Yakınsayan (Newton-Cholesky + Direct-AUC), Kat-Hizalı Honest Stacker.

Tüm doğrulama %100 sıkı nested SKF(5, seed=42) üzerinde yapılır.
Önceki koşuda C=0.01 -> 0.952740, C=0.02 -> 0.952778, C=0.03 -> 0.952791 ile tepeye henüz ulaşılmadı.
Bu koşu:
  A) Newton-Cholesky Probit-Rank (C=0.05, 0.10, 0.20)
  B) Newton-Cholesky Logit-Rank  (C=0.025, 0.06)
  C) Medyan-normalize Küme-Dengeli Probit Newton-LR (C=0.08)
  D) Warm-Start Doğrudan Pairwise ROC-AUC Doğrusal Stacker (PyTorch, ROC AUC kaybı + L2)
  E) Saf Bağımsız Havuz (NO gpa_wide_*_nested) -> Final Slot 2 (Private LB Sigortası)
Her model ara çıktı olarak data/pool_v4/ altına kaydedilir.
"""
import os, time
import numpy as np
import pandas as pd
import torch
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
assert y_i[zo].sum() == 0, "Zero-fraud zones check failed!"
print(f"Zones verified: train {zo.sum():,} (0 fraud) | test {zt.sum():,}", flush=True)

mem = pd.read_csv(os.path.join(P, "members_v4.csv"))
Rf = np.load(os.path.join(P, "oof_rank_fold.npy"), mmap_mode="r")
Rt = np.load(os.path.join(P, "test_rank.npy"), mmap_mode="r")


def select_pool(exclude_nested_meta=False, min_auc=0.945, orth_min_auc=0.940, orth_max_corr=0.965, dedup_corr=0.9995):
    ok = mem.ok42.values.copy()
    if exclude_nested_meta:
        ok &= ~mem.is_nested_meta.values
    cand = np.where(ok & (mem.mean_fold_auc.values >= orth_min_auc))[0]
    order = cand[np.argsort(-mem.mean_fold_auc.values[cand])]
    samp = np.sort(np.random.default_rng(0).choice(N, 120_000, replace=False))
    S = ndtri(np.clip(np.asarray(Rf[samp][:, order], dtype=np.float64), 1e-6, 1 - 1e-6))
    S = (S - S.mean(0)) / (S.std(0) + 1e-12)
    Cm = (S.T @ S) / len(samp)

    top30 = min(30, len(order))
    sel = []
    for i in range(len(order)):
        idx_m = order[i]
        auc_m = mem.mean_fold_auc.values[idx_m]
        if auc_m < min_auc and float(np.max(Cm[i, :top30])) >= orth_max_corr:
            continue
        if all(Cm[i, j] < dedup_corr for j in sel):
            sel.append(i)
    cols = order[sel]
    return cols, Cm[np.ix_(sel, sel)]


def fit_lr_newton(X, yb, reg_vec, max_iter=10):
    """Fast Exact Newton-Cholesky IRLS (float32 BLAS Hessian, float64 linear solve)."""
    n, d = X.shape
    Xb32 = np.empty((n, d + 1), dtype=np.float32)
    Xb32[:, :d] = X.astype(np.float32, copy=False)
    Xb32[:, d] = 1.0
    yb32 = yb.astype(np.float32, copy=False)
    theta = np.zeros(d + 1, dtype=np.float64)
    theta[d] = np.log(yb.mean() / (1.0 - yb.mean()))
    reg = np.zeros(d + 1, dtype=np.float64)
    reg[:d] = reg_vec
    for _ in range(max_iter):
        z = (Xb32 @ theta.astype(np.float32)).astype(np.float64)
        p = expit(z)
        w = np.maximum(p * (1.0 - p), 1e-12)
        grad = (Xb32.T @ (p.astype(np.float32) - yb32)).astype(np.float64) + reg * theta
        Xw = Xb32 * np.sqrt(w).astype(np.float32)[:, None]
        H = (Xw.T @ Xw).astype(np.float64)
        H[np.diag_indices(d + 1)] += reg
        step = np.linalg.solve(H, grad)
        theta -= step
        if np.max(np.abs(step)) < 1e-6:
            break
    return theta[:d], float(theta[d])


def run_cv_newton(Xo, Xt, reg_vec, tag, save_key=None):
    t0 = time.time()
    oof = np.zeros(N, dtype=np.float64)
    fold_ws = []
    f_aucs = []
    for k, (tr, va) in enumerate(splits42):
        mu, sd = Xo[tr].mean(0), Xo[tr].std(0) + 1e-12
        Ztr, Zva = (Xo[tr] - mu) / sd, (Xo[va] - mu) / sd
        w, b = fit_lr_newton(Ztr, y_f[tr], reg_vec)
        fold_ws.append(w)
        oof[va] = Zva @ w + b
        f_aucs.append(roc_auc_score(y_i[va], np.where(zo[va], oof[va] - 50.0, oof[va])))
    mu_a, sd_a = Xo.mean(0), Xo.std(0) + 1e-12
    w_full, b_full = fit_lr_newton((Xo - mu_a) / sd_a, y_f, reg_vec)
    tst = ((Xt - mu_a) / sd_a) @ w_full + b_full
    oof_z = np.where(zo, oof - 50.0, oof)
    p_auc = roc_auc_score(y_i, oof_z)
    mf_auc = float(np.mean(f_aucs))
    ap = average_precision_score(y_i, oof_z)
    print(f"  {tag:48s} | poolAUC={p_auc:.6f} | meanFold={mf_auc:.6f} | AP={ap:.6f} | f={[round(x,5) for x in f_aucs]} ({time.time()-t0:.1f}s)", flush=True)
    if save_key:
        np.save(os.path.join(P, f"meta_{save_key}_oof.npy"), oof)
        np.save(os.path.join(P, f"meta_{save_key}_tst.npy"), tst)
    return dict(tag=tag, oof=oof, tst=tst, w_full=w_full, b_full=b_full, fold_ws=fold_ws, mf_auc=mf_auc, p_auc=p_auc, ap=ap, f_aucs=f_aucs)


def fit_direct_auc_warm(Ztr, ytr, w_init, l2=15.0, steps=120, lr=0.015, seed=42):
    """Warm-started differentiable pairwise ROC-AUC logistic loss + L2 penalty."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pos_idx = np.where(ytr == 1)[0]
    neg_idx = np.where(ytr == 0)[0]
    Zt_pos = torch.from_numpy(Ztr[pos_idx].astype(np.float32))
    w = torch.tensor(w_init, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.AdamW([w], lr=lr, weight_decay=0.0)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    n_pos = len(pos_idx)
    for _ in range(steps):
        opt.zero_grad()
        ni = rng.choice(neg_idx, size=n_pos * 6, replace=False)
        Zt_neg = torch.from_numpy(Ztr[ni].astype(np.float32))
        sp = (Zt_pos @ w).repeat(6)
        sn = Zt_neg @ w
        loss = torch.nn.functional.softplus(-(sp - sn)).mean() + (l2 / n_pos) * 0.5 * (w * w).sum()
        loss.backward()
        opt.step()
        sch.step()
    return w.detach().numpy().astype(np.float64)


def run_cv_direct_auc(Xo, Xt, warm_fold_ws, warm_full_w, l2=15.0, tag="", save_key=None):
    t0 = time.time()
    oof = np.zeros(N, dtype=np.float64)
    tst = np.zeros(NT, dtype=np.float64)
    f_aucs = []
    for k, (tr, va) in enumerate(splits42):
        mu, sd = Xo[tr].mean(0), Xo[tr].std(0) + 1e-12
        Ztr, Zva = (Xo[tr] - mu) / sd, (Xo[va] - mu) / sd
        Zte = (Xt - mu) / sd
        w = fit_direct_auc_warm(Ztr, y_i[tr], warm_fold_ws[k], l2=l2, steps=120, lr=0.012, seed=42 + k)
        oof[va] = Zva @ w
        tst += (Zte @ w) / 5.0
        f_aucs.append(roc_auc_score(y_i[va], np.where(zo[va], oof[va] - 50.0, oof[va])))
    oof_z = np.where(zo, oof - 50.0, oof)
    p_auc = roc_auc_score(y_i, oof_z)
    mf_auc = float(np.mean(f_aucs))
    ap = average_precision_score(y_i, oof_z)
    print(f"  {tag:48s} | poolAUC={p_auc:.6f} | meanFold={mf_auc:.6f} | AP={ap:.6f} | f={[round(x,5) for x in f_aucs]} ({time.time()-t0:.1f}s)", flush=True)
    if save_key:
        np.save(os.path.join(P, f"meta_{save_key}_oof.npy"), oof)
        np.save(os.path.join(P, f"meta_{save_key}_tst.npy"), tst)
    return dict(tag=tag, oof=oof, tst=tst, mf_auc=mf_auc, p_auc=p_auc, ap=ap, f_aucs=f_aucs)


def build_features(cols, kind="probit"):
    Uo = np.clip(np.asarray(Rf[:, cols], dtype=np.float64), 1e-6, 1 - 1e-6)
    Ut = np.clip(np.asarray(Rt[:, cols], dtype=np.float64), 1e-6, 1 - 1e-6)
    return (ndtri(Uo), ndtri(Ut)) if kind == "probit" else (logit(Uo), logit(Ut))


def zstd(o, t):
    mu, sd = o.mean(), o.std() + 1e-12
    return (o - mu) / sd, (t - mu) / sd


def save_strict_dominance_sub(tag, oof_raw, test_raw):
    oof_z = np.where(zo, oof_raw - 50.0, oof_raw)
    test_z = np.where(zt, test_raw - 50.0, test_raw)
    # Fractional ranks preserve 100% of internal ordering inside the 16,730 test zero-zone rows (NO 1e-9 ties!)
    sub_rank = (rankdata(test_z) - 0.5) / NT
    sub_path = os.path.join(ROOT, "submissions", f"sub_{tag}.csv")
    pd.DataFrame({"id": test.id.values, "is_fraud": sub_rank}).to_csv(sub_path, index=False)
    np.save(os.path.join(ROOT, "oof", f"train_oof_{tag}.npy"), oof_z)
    np.save(os.path.join(ROOT, "preds", f"test_preds_{tag}.npy"), test_z)
    f_aucs = [roc_auc_score(y_i[va], oof_z[va]) for _, va in splits42]
    print(f"  >>> SAVED {sub_path}")
    print(f"      SKF(5,42) poolAUC={roc_auc_score(y_i, oof_z):.6f} | meanFold={np.mean(f_aucs):.6f} | AP={average_precision_score(y_i, oof_z):.6f} | f={[round(x,5) for x in f_aucs]} | min_ties={(sub_rank == sub_rank.min()).sum()}", flush=True)
    return oof_z, test_z, sub_rank


def main():
    print("\n================ POOL 1: FULL CLEAN EXPANDED POOL ================", flush=True)
    cols_full, C_full = select_pool(exclude_nested_meta=False)
    names_full = mem.name.values[cols_full]
    print(f"Selected {len(cols_full)} clean deduplicated members", flush=True)

    Xo_p, Xt_p = build_features(cols_full, "probit")
    Xo_l, Xt_l = build_features(cols_full, "logit")

    # A) Probit peak search (we already saw C=0.03 -> 0.952791)
    probit_runs = []
    for Cc in [0.05, 0.10, 0.20]:
        r = run_cv_newton(Xo_p, Xt_p, np.full(len(cols_full), 1.0 / Cc), f"A) Newton Probit-Rank C={Cc}", f"full_probit_c{Cc}")
        probit_runs.append(r)
    best_p = max(probit_runs, key=lambda r: r["mf_auc"])

    # B) Logit peak search (we already saw C=0.012 -> 0.952760, AP=0.544386)
    logit_runs = []
    for Cc in [0.025, 0.06]:
        r = run_cv_newton(Xo_l, Xt_l, np.full(len(cols_full), 1.0 / Cc), f"B) Newton Logit-Rank  C={Cc}", f"full_logit_c{Cc}")
        logit_runs.append(r)
    best_l = max(logit_runs, key=lambda r: r["mf_auc"])

    # C) Median-normalized Cluster-Redundancy-Balanced Probit (cancels L2 multiplicity without over-shrinking!)
    redund = np.maximum(np.sum(np.maximum(0.0, (C_full - 0.97) / 0.03) ** 2, axis=1), 1.0)
    r_norm = (redund / np.median(redund)) ** 0.5
    best_c = run_cv_newton(Xo_p, Xt_p, r_norm / 0.08, "C) Cluster-Bal Probit (norm a=0.5 C=0.08)", "full_cbal_c0.08")

    # D) Warm-started Direct Pairwise ROC-AUC Linear Stacker
    best_d = run_cv_direct_auc(Xo_p, Xt_p, best_p["fold_ws"], best_p["w_full"], l2=12.0, tag="D) Direct Pairwise-AUC Warm-Start l2=12", save_key="full_dauc_l12")

    print("\nTop 20 |weights| (Best Probit Newton-LR):")
    wp = pd.Series(best_p["w_full"], index=names_full)
    print(wp.reindex(wp.abs().sort_values(ascending=False).index[:20]).round(4).to_string(), flush=True)

    print("\n=== MULTI-OBJECTIVE META-ENSEMBLE EVALUATION (SKF 5, seed=42) ===", flush=True)
    po, pt = zstd(best_p["oof"], best_p["tst"])
    lo, lt = zstd(best_l["oof"], best_l["tst"])
    co, ct = zstd(best_c["oof"], best_c["tst"])
    do, dt = zstd(best_d["oof"], best_d["tst"])

    cands = [
        ("Only Best Probit", po, pt),
        ("Only Best Logit", lo, lt),
        ("Only Cluster-Bal", co, ct),
        ("Only Direct-AUC", do, dt),
        ("60% Probit + 40% Logit", 0.60 * po + 0.40 * lo, 0.60 * pt + 0.40 * lt),
        ("50% Probit + 50% Logit", 0.50 * po + 0.50 * lo, 0.50 * pt + 0.50 * lt),
        ("40% Probit + 35% Logit + 25% ClusterBal", 0.40 * po + 0.35 * lo + 0.25 * co, 0.40 * pt + 0.35 * lt + 0.25 * ct),
        ("35% Probit + 30% Logit + 20% ClusterBal + 15% DirectAUC",
         0.35 * po + 0.30 * lo + 0.20 * co + 0.15 * do,
         0.35 * pt + 0.30 * lt + 0.20 * ct + 0.15 * dt),
        ("35% Probit + 35% Logit + 30% DirectAUC",
         0.35 * po + 0.35 * lo + 0.30 * do,
         0.35 * pt + 0.35 * lt + 0.30 * dt),
        ("45% Probit + 35% Logit + 20% DirectAUC",
         0.45 * po + 0.35 * lo + 0.20 * do,
         0.45 * pt + 0.35 * lt + 0.20 * dt),
    ]
    winner = None
    for cname, bo, bt in cands:
        bz = np.where(zo, bo - 50.0, bo)
        f_a = [roc_auc_score(y_i[va], bz[va]) for _, va in splits42]
        pa, mfa, ap = roc_auc_score(y_i, bz), float(np.mean(f_a)), average_precision_score(y_i, bz)
        print(f"  {cname:56s} | poolAUC={pa:.6f} | meanFold={mfa:.6f} | AP={ap:.6f}", flush=True)
        if winner is None or mfa > winner[3]:
            winner = (cname, bo, bt, mfa, pa, ap)

    print(f"\n>>> CHAMPIONSHIP WINNER: {winner[0]} (meanFold={winner[3]:.6f}, poolAUC={winner[4]:.6f}, AP={winner[5]:.6f})", flush=True)
    _, _, sub_champ = save_strict_dominance_sub("v4_championship_clean_expanded_zones", winner[1], winner[2])

    # ==============================================================================
    # POOL 2: PURE INDEPENDENT BASE POOL (0% gpa_wide_*_nested dependency -> Slot 2!)
    # ==============================================================================
    print("\n================ POOL 2: PURE INDEPENDENT BASE POOL (SLOT 2 INSURANCE) ================", flush=True)
    cols_ind, C_ind = select_pool(exclude_nested_meta=True)
    print(f"Pure Independent Pool size: {len(cols_ind)} base models (0 external meta-stacks!)", flush=True)
    Xo_ip, Xt_ip = build_features(cols_ind, "probit")
    Xo_il, Xt_il = build_features(cols_ind, "logit")
    redund_i = np.maximum(np.sum(np.maximum(0.0, (C_ind - 0.97) / 0.03) ** 2, axis=1), 1.0)
    ri_norm = (redund_i / np.median(redund_i)) ** 0.5

    ri_p = run_cv_newton(Xo_ip, Xt_ip, np.full(len(cols_ind), 1.0 / 0.08), "Indep Probit C=0.08", "indep_probit_c0.08")
    ri_l = run_cv_newton(Xo_il, Xt_il, np.full(len(cols_ind), 1.0 / 0.03), "Indep Logit  C=0.03", "indep_logit_c0.03")
    ri_c = run_cv_newton(Xo_ip, Xt_ip, ri_norm / 0.08, "Indep Cluster-Bal norm C=0.08", "indep_cbal_c0.08")
    ri_d = run_cv_direct_auc(Xo_ip, Xt_ip, ri_p["fold_ws"], ri_p["w_full"], l2=12.0, tag="Indep Direct-AUC Warm l2=12", save_key="indep_dauc_l12")

    ip_o, ip_t = zstd(ri_p["oof"], ri_p["tst"])
    il_o, il_t = zstd(ri_l["oof"], ri_l["tst"])
    ic_o, ic_t = zstd(ri_c["oof"], ri_c["tst"])
    id_o, id_t = zstd(ri_d["oof"], ri_d["tst"])
    ind_o = 0.35 * ip_o + 0.30 * il_o + 0.20 * ic_o + 0.15 * id_o
    ind_t = 0.35 * ip_t + 0.30 * il_t + 0.20 * ic_t + 0.15 * id_t
    _, _, sub_indep = save_strict_dominance_sub("v4_pure_independent_base_zones", ind_o, ind_t)

    v3_sub = pd.read_csv(os.path.join(ROOT, "submissions", "sub_s8_pool_lr_c0.03_zones_v3.csv")).is_fraud.values
    s18_sub = pd.read_csv(os.path.join(ROOT, "submissions", "sub_s8_simple18_lr_zones.csv")).is_fraud.values
    print("\n=== TEST SPEARMAN CORRELATIONS ===")
    print(f"  v4_championship vs v3:        {spearmanr(sub_champ, v3_sub).statistic:.6f}")
    print(f"  v4_championship vs simple18:  {spearmanr(sub_champ, s18_sub).statistic:.6f}")
    print(f"  v4_championship vs v4_indep:  {spearmanr(sub_champ, sub_indep).statistic:.6f}")
    print(f"  v4_indep        vs v3:        {spearmanr(sub_indep, v3_sub).statistic:.6f}")


if __name__ == "__main__":
    main()
