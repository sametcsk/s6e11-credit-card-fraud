"""Adım 8-v5: Ultra-Temiz ALL-396 Çok-Seviyeli, Rejim-Kapılı (Level-2 Residual) + ROC-AUC Odaklı Stacker.

%100 sızıntısız doğrulama: tüm katlar exact SKF(5, seed=42) üzerindedir.
Hiçbir dış pre-baked meta-stack (gpa_wide_*_nested) ve hiçbir sızıntılı pseudo-distill
(own_*_pseudo_distill) HAVUZA ALINMAZ.
"""
import os, time, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier, Pool
from scipy.special import ndtri, logit, expit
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

mem = pd.read_csv(os.path.join(P, "members_v4.csv"))
Rf = np.load(os.path.join(P, "oof_rank_fold.npy"), mmap_mode="r")
Rt = np.load(os.path.join(P, "test_rank.npy"), mmap_mode="r")

def select_pool(min_auc=0.0, orth_min_auc=0.0, orth_max_corr=1.0, dedup_corr=0.9998):
    ok = mem.ok42.values & ~mem.is_nested_meta.values & ~mem.name.str.contains("pseudo_distill", case=False).values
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
    return order[sel]

def fit_lr_newton_weighted(X, yb, lam_base, pos_weight=1.0, theta_init=None, max_iter=8):
    n, d = X.shape
    sw = np.where(yb > 0.5, pos_weight, 1.0)
    sw = sw / sw.mean()
    sw32 = sw.astype(np.float32)

    p0 = float(yb.mean())
    pbar = float(np.sum(sw * yb) / np.sum(sw))
    h_scale = (pbar * (1.0 - pbar)) / (p0 * (1.0 - p0))
    lam = lam_base * h_scale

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
    reg[:d] = lam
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

def eval_newton_cv(Xo, Xt, C_eff, pos_weight=1.0, tag="", save_key=None):
    t0 = time.time()
    lam_base = 1.0 / C_eff
    mu_a, sd_a = Xo.mean(0), Xo.std(0) + 1e-12
    wf, bf, th_full = fit_lr_newton_weighted((Xo - mu_a) / sd_a, y_f, lam_base, pos_weight=pos_weight)
    tst = ((Xt - mu_a) / sd_a) @ wf + bf

    oof = np.zeros(N)
    fold_ws = []
    fa = []
    for k, (tr, va) in enumerate(splits42):
        mu, sd = Xo[tr].mean(0), Xo[tr].std(0) + 1e-12
        w, b, _ = fit_lr_newton_weighted((Xo[tr] - mu) / sd, y_f[tr], lam_base, pos_weight=pos_weight, theta_init=th_full, max_iter=5)
        fold_ws.append(w)
        oof[va] = ((Xo[va] - mu) / sd) @ w + b
        fa.append(roc_auc_score(y_i[va], np.where(zo[va], oof[va] - 50, oof[va])))

    oz = np.where(zo, oof - 50, oof)
    pa, mfa, ap = roc_auc_score(y_i, oz), float(np.mean(fa)), average_precision_score(y_i, oz)
    print(f"  {tag:48s} | poolAUC={pa:.6f} | meanFold={mfa:.6f} | AP={ap:.6f} | f={[round(x,5) for x in fa]} ({time.time()-t0:.1f}s)", flush=True)
    if save_key:
        np.save(os.path.join(P, f"meta_{save_key}_oof.npy"), oof)
        np.save(os.path.join(P, f"meta_{save_key}_tst.npy"), tst)
    return dict(tag=tag, oof=oof, tst=tst, wf=wf, th_full=th_full, fold_ws=fold_ws, pa=pa, mfa=mfa, ap=ap, fa=fa)

def report_oof(name, oof):
    oz = np.where(zo, oof - 50, oof)
    fa = [roc_auc_score(y_i[va], oz[va]) for _, va in splits42]
    pa, mfa, ap = roc_auc_score(y_i, oz), float(np.mean(fa)), average_precision_score(y_i, oz)
    print(f"  {name:58s} | poolAUC={pa:.6f} | meanFold={mfa:.6f} | AP={ap:.6f} | f={[round(x,5) for x in fa]}", flush=True)
    return pa, mfa, ap, fa

def zstd_pair(o, t):
    mu, sd = o.mean(), o.std() + 1e-12
    return (o - mu) / sd, (t - mu) / sd

def load_pair(key):
    return np.load(os.path.join(P, f"meta_{key}_oof.npy")), np.load(os.path.join(P, f"meta_{key}_tst.npy"))

def main():
    print("================ PART A: ALL-396 ROC-AUC POS-WEIGHTED NEWTON-LR ================", flush=True)
    cols_all = select_pool(min_auc=0.0, orth_min_auc=0.0, orth_max_corr=1.0, dedup_corr=0.9998)
    print(f"ALL-Clean Pool: {len(cols_all)} deduplicated 100% leak-free models", flush=True)
    Uo_a = np.clip(np.asarray(Rf[:, cols_all], dtype=np.float64), 1e-6, 1 - 1e-6)
    Ut_a = np.clip(np.asarray(Rt[:, cols_all], dtype=np.float64), 1e-6, 1 - 1e-6)
    Xo_p, Xt_p = ndtri(Uo_a), ndtri(Ut_a)
    Xo_l, Xt_l = logit(Uo_a), logit(Ut_a)

    # Load already saved models (instant!)
    p1_372_o, p1_372_t = load_pair("uc372_probit_pw1.0_c0.02")
    l1_372_o, l1_372_t = load_pair("uc_logit_c0.025")
    p3_372_o, p3_372_t = load_pair("uc372_probit_pw3.0_c0.008")
    p8_372_o, p8_372_t = load_pair("uc372_probit_hpw8")
    l3_372_o, l3_372_t = load_pair("uc372_logit_hpw3")
    ap3_o, ap3_t       = load_pair("ucall_probit_hpw3")
    al1_o, al1_t       = load_pair("ucall_logit_pw1")

    # 3 new high-ROI ALL-396 models (~65s each!)
    r_al3 = eval_newton_cv(Xo_l, Xt_l, C_eff=0.025, pos_weight=3.0, tag="ALL396 Logit  H-scaled pw=3 C_eff=0.025", save_key="ucall_logit_hpw3")
    r_al6 = eval_newton_cv(Xo_l, Xt_l, C_eff=0.025, pos_weight=6.0, tag="ALL396 Logit  H-scaled pw=6 C_eff=0.025", save_key="ucall_logit_hpw6")
    r_ap1 = eval_newton_cv(Xo_p, Xt_p, C_eff=0.02,  pos_weight=1.0, tag="ALL396 Probit pw=1.0 C=0.02",            save_key="ucall_probit_pw1")

    # ==================================================================================
    # PART B: STRICTLY NESTED LEVEL-2 NON-LINEAR RESIDUAL REGIME-GATED STACKERS
    # ==================================================================================
    print("\n================ PART B: STRICTLY NESTED LEVEL-2 RESIDUAL STACKERS (ALL-396) ================", flush=True)
    t_f = time.time()
    ok_uc = mem.ok42.values & ~mem.is_nested_meta.values & ~mem.name.str.contains("pseudo_distill", case=False).values
    aucs = mem.mean_fold_auc.values

    def fam_mean(pattern, top_k=10):
        m = ok_uc & mem.name.str.contains(pattern, case=False, regex=True).values & (aucs >= 0.943)
        idx = np.where(m)[0]
        idx = idx[np.argsort(-aucs[idx])[:top_k]]
        fo = ndtri(np.clip(np.asarray(Rf[:, idx], dtype=np.float64), 1e-6, 1 - 1e-6)).mean(1)
        ft = ndtri(np.clip(np.asarray(Rt[:, idx], dtype=np.float64), 1e-6, 1 - 1e-6)).mean(1)
        return fo, ft

    fams = [
        ("fam_lm",      r"gpt2|lm_tf|megalm|digit_transformer|target_first_lm"),
        ("fam_gb10",    r"gb10|v6_gb_|gpa_gb_|glm_boost|glmboost"),
        ("fam_lgb",     r"lgb|lightgbm"),
        ("fam_xgb",     r"xgb"),
        ("fam_cat",     r"cat"),
        ("fam_nn",      r"realmlp|rmlp|tabm|resnet|mlp|dcnn"),
        ("fam_glm",     r"glm_plain|glm_dl|glm_ohk|glm_te|glm_j|logreg|slr|spline"),
        ("fam_ebm",     r"ebm"),
        ("fam_bpe",     r"bpe|posterior|rawdig|token"),
    ]
    fam_o, fam_t = {}, {}
    for fn, pat in fams:
        fam_o[fn], fam_t[fn] = fam_mean(pat, top_k=10)

    top20 = np.where(ok_uc)[0]
    top20 = top20[np.argsort(-aucs[top20])[:20]]
    top20_o = ndtri(np.clip(np.asarray(Rf[:, top20], dtype=np.float64), 1e-6, 1 - 1e-6))
    top20_t = ndtri(np.clip(np.asarray(Rt[:, top20], dtype=np.float64), 1e-6, 1 - 1e-6))

    def build_meta_df(df, f_dict, t20_mat):
        fmat = np.column_stack([f_dict[fn] for fn, _ in fams])
        d = {fn: f_dict[fn].astype(np.float32) for fn, _ in fams}
        d["fam_std"] = fmat.std(1).astype(np.float32)
        d["fam_range"] = (fmat.max(1) - fmat.min(1)).astype(np.float32)
        d["top20_std"] = t20_mat.std(1).astype(np.float32)
        d["lm_minus_gb10"] = (f_dict["fam_lm"] - f_dict["fam_gb10"]).astype(np.float32)
        d["nn_minus_gb10"] = (f_dict["fam_nn"] - f_dict["fam_gb10"]).astype(np.float32)
        d["glm_minus_gb10"] = (f_dict["fam_glm"] - f_dict["fam_gb10"]).astype(np.float32)
        d["ebm_minus_gb10"] = (f_dict["fam_ebm"] - f_dict["fam_gb10"]).astype(np.float32)
        d["cat_minus_lgb"] = (f_dict["fam_cat"] - f_dict["fam_lgb"]).astype(np.float32)
        # Exact train/test regime features
        d["merchant_risk_score"] = df.merchant_risk_score.values.astype(np.float32)
        d["velocity_score"] = df.velocity_score.values.astype(np.float32)
        d["amount_usd"] = df.amount_usd.values.astype(np.float32)
        d["amount_cents"] = (np.round(df.amount_usd.values * 100).astype(np.int64) % 100).astype(np.float32)
        d["hours_since_last_txn"] = df.hours_since_last_txn.values.astype(np.float32)
        d["txn_count_last_24h"] = df.txn_count_last_24h.values.astype(np.float32)
        d["distance_from_home_km"] = df.distance_from_home_km.values.astype(np.float32)
        d["account_balance_usd"] = df.account_balance_usd.values.astype(np.float32)
        d["cvv_retry_count"] = df.cvv_retry_count.values.astype(np.float32)
        d["prior_disputes"] = df.prior_disputes.values.astype(np.float32)
        d["card_age_months"] = df.card_age_months.values.astype(np.float32)
        d["time_of_day_hour"] = df.time_of_day_hour.values.astype(np.float32)
        d["sum_flags"] = df[FLAGS].sum(axis=1).values.astype(np.float32)
        d["is_foreign"] = df.is_foreign_transaction.values.astype(np.float32)
        d["used_vpn"] = df.used_vpn.values.astype(np.float32)
        d["is_ai_scam"] = df.is_ai_generated_scam_attempt.values.astype(np.float32)
        return pd.DataFrame(d)

    M_tr_base = build_meta_df(train, fam_o, top20_o)
    M_te_base = build_meta_df(test, fam_t, top20_t)
    print(f"Built {M_tr_base.shape[1]} base meta+regime features in {time.time()-t_f:.1f}s", flush=True)

    # Warm-start bases from ALL396 Probit pw=1 & Logit pw=1
    thp_all = r_ap1["th_full"]
    mu_l, sd_l = Xo_l.mean(0), Xo_l.std(0) + 1e-12
    _, _, thl_all = fit_lr_newton_weighted((Xo_l - mu_l)/sd_l, y_f, 1.0/0.025, pos_weight=1.0)

    lgb_rounds = [60, 120, 200]
    oof_lgb = {nr: np.zeros(N) for nr in lgb_rounds}
    tst_lgb = {nr: np.zeros(NT) for nr in lgb_rounds}
    oof_cat = {nr: np.zeros(N) for nr in [120, 250]}
    tst_cat = {nr: np.zeros(NT) for nr in [120, 250]}
    oof_lin_ref = np.zeros(N)
    oof_int_lr = np.zeros(N)
    tst_int_lr = np.zeros(NT)

    for k, (tr, va) in enumerate(splits42):
        tk = time.time()
        mup_k, sdp_k = Xo_p[tr].mean(0), Xo_p[tr].std(0) + 1e-12
        wp_k, bp_k, thp_k = fit_lr_newton_weighted((Xo_p[tr]-mup_k)/sdp_k, y_f[tr], 1.0/0.02, 1.0, theta_init=thp_all, max_iter=4)
        mul_k, sdl_k = Xo_l[tr].mean(0), Xo_l[tr].std(0) + 1e-12
        wl_k, bl_k, thl_k = fit_lr_newton_weighted((Xo_l[tr]-mul_k)/sdl_k, y_f[tr], 1.0/0.025, 1.0, theta_init=thl_all, max_iter=4)

        va_p = ((Xo_p[va]-mup_k)/sdp_k) @ wp_k + bp_k
        va_l = ((Xo_l[va]-mul_k)/sdl_k) @ wl_k + bl_k
        init_va = 0.5 * va_p + 0.5 * va_l
        oof_lin_ref[va] = init_va

        te_p_k = ((Xt_p-mup_k)/sdp_k) @ wp_k + bp_k
        te_l_k = ((Xt_l-mul_k)/sdl_k) @ wl_k + bl_k
        init_te_k = 0.5 * te_p_k + 0.5 * te_l_k

        # Exact inner 4-fold nested OOF on tr (warm-started -> 3 Newton iterations each!)
        inner_p = np.zeros(len(tr))
        inner_l = np.zeros(len(tr))
        f_tr = FOLDS[tr]
        for j in range(5):
            if j == k:
                continue
            itr = np.where(f_tr != j)[0]
            iva = np.where(f_tr == j)[0]
            g_itr, g_iva = tr[itr], tr[iva]
            mp, sp = Xo_p[g_itr].mean(0), Xo_p[g_itr].std(0) + 1e-12
            wp, bp, _ = fit_lr_newton_weighted((Xo_p[g_itr]-mp)/sp, y_f[g_itr], 1.0/0.02, 1.0, theta_init=thp_k, max_iter=3)
            inner_p[iva] = ((Xo_p[g_iva]-mp)/sp) @ wp + bp
            ml, sl = Xo_l[g_itr].mean(0), Xo_l[g_itr].std(0) + 1e-12
            wl, bl, _ = fit_lr_newton_weighted((Xo_l[g_itr]-ml)/sl, y_f[g_itr], 1.0/0.025, 1.0, theta_init=thl_k, max_iter=3)
            inner_l[iva] = ((Xo_l[g_iva]-ml)/sl) @ wl + bl
        init_tr = 0.5 * inner_p + 0.5 * inner_l

        Xtr_m = M_tr_base.iloc[tr].copy()
        Xtr_m["lin_init"] = init_tr.astype(np.float32)
        Xtr_m["probit_minus_logit"] = (inner_p - inner_l).astype(np.float32)

        Xva_m = M_tr_base.iloc[va].copy()
        Xva_m["lin_init"] = init_va.astype(np.float32)
        Xva_m["probit_minus_logit"] = (va_p - va_l).astype(np.float32)

        Xte_m = M_te_base.copy()
        Xte_m["lin_init"] = init_te_k.astype(np.float32)
        Xte_m["probit_minus_logit"] = (te_p_k - te_l_k).astype(np.float32)

        # L2-A: Residual LightGBM
        dtr = lgb.Dataset(Xtr_m, label=y_i[tr], init_score=init_tr)
        bst = lgb.train(
            dict(objective="binary", learning_rate=0.015, max_depth=2, num_leaves=4,
                 min_child_samples=600, subsample=0.7, subsample_freq=1, colsample_bytree=0.5,
                 reg_alpha=10.0, reg_lambda=150.0, n_jobs=-1, seed=100+k, verbose=-1),
            dtr, num_boost_round=max(lgb_rounds)
        )
        for nr in lgb_rounds:
            oof_lgb[nr][va] = init_va + bst.predict(Xva_m, num_iteration=nr, raw_score=True)
            tst_lgb[nr] += (init_te_k + bst.predict(Xte_m, num_iteration=nr, raw_score=True)) / 5.0

        # L2-B: Residual CatBoost
        p_tr = Pool(Xtr_m, y_i[tr], baseline=init_tr)
        p_va = Pool(Xva_m, baseline=init_va)
        p_te = Pool(Xte_m, baseline=init_te_k)
        cb = CatBoostClassifier(iterations=250, learning_rate=0.02, depth=3, l2_leaf_reg=150.0,
                                random_seed=200+k, verbose=0, thread_count=-1)
        cb.fit(p_tr)
        for nr in [120, 250]:
            oof_cat[nr][va] = cb.predict(p_va, prediction_type="RawFormulaVal", ntree_end=nr)
            tst_cat[nr] += cb.predict(p_te, prediction_type="RawFormulaVal", ntree_end=nr) / 5.0

        # L2-C: Residual Smooth Regime-Interaction Newton-LR
        def make_inter(df_m, z0):
            cols_int = ["fam_std", "top20_std", "lm_minus_gb10", "nn_minus_gb10", "glm_minus_gb10",
                        "probit_minus_logit", "merchant_risk_score", "velocity_score", "sum_flags", "is_ai_scam"]
            A = df_m[cols_int].values.astype(np.float64)
            z0c = z0[:, None]
            return np.column_stack([z0c, z0c**2, np.tanh(z0c/3.0), A, A * np.tanh(z0c/3.0)])
        Itr = make_inter(Xtr_m, init_tr)
        Iva = make_inter(Xva_m, init_va)
        Ite = make_inter(Xte_m, init_te_k)
        mi, si = Itr.mean(0), Itr.std(0) + 1e-12
        wi, bi, _ = fit_lr_newton_weighted((Itr - mi)/si, y_f[tr], lam_base=50.0, pos_weight=1.0)
        oof_int_lr[va] = ((Iva - mi)/si) @ wi + bi
        tst_int_lr += (((Ite - mi)/si) @ wi + bi) / 5.0

        print(f"  Outer Fold {k} done in {time.time()-tk:.1f}s | Lin={roc_auc_score(y_i[va], np.where(zo[va], init_va-50, init_va)):.6f} "
              f"| +LGB120={roc_auc_score(y_i[va], np.where(zo[va], oof_lgb[120][va]-50, oof_lgb[120][va])):.6f} "
              f"| +CAT250={roc_auc_score(y_i[va], np.where(zo[va], oof_cat[250][va]-50, oof_cat[250][va])):.6f} "
              f"| +IntLR={roc_auc_score(y_i[va], np.where(zo[va], oof_int_lr[va]-50, oof_int_lr[va])):.6f}", flush=True)

    print("\n=== LEVEL-2 RESIDUAL SUMMARY (STRICTLY NESTED SKF 5, seed=42) ===", flush=True)
    report_oof("Base Linear (50%ALL-Probit + 50%ALL-Logit)", oof_lin_ref)
    for nr in lgb_rounds:
        report_oof(f"L2-A Residual LGBM (nr={nr})", oof_lgb[nr])
        np.save(os.path.join(P, f"meta_l2_lgb{nr}_oof.npy"), oof_lgb[nr])
        np.save(os.path.join(P, f"meta_l2_lgb{nr}_tst.npy"), tst_lgb[nr])
    for nr in [120, 250]:
        report_oof(f"L2-B Residual CatBoost (nr={nr})", oof_cat[nr])
        np.save(os.path.join(P, f"meta_l2_cat{nr}_oof.npy"), oof_cat[nr])
        np.save(os.path.join(P, f"meta_l2_cat{nr}_tst.npy"), tst_cat[nr])
    report_oof("L2-C Residual Regime-Interaction LR", oof_int_lr)
    np.save(os.path.join(P, "meta_l2_intlr_oof.npy"), oof_int_lr)
    np.save(os.path.join(P, "meta_l2_intlr_tst.npy"), tst_int_lr)

    # ==================================================================================
    # PART C: FOLD-STANDARDIZED DIRECT PAIRWISE ROC-AUC (import torch HERE only!)
    # ==================================================================================
    print("\n================ PART C: FOLD-STANDARDIZED DIRECT PAIRWISE ROC-AUC (ALL-396) ================", flush=True)
    import torch
    t0 = time.time()
    oof_dauc = np.zeros(N)
    tst_dauc = np.zeros(NT)
    for k, (tr, va) in enumerate(splits42):
        mu, sd = Xo_l[tr].mean(0), Xo_l[tr].std(0) + 1e-12
        Ztr, Zva, Zte = (Xo_l[tr]-mu)/sd, (Xo_l[va]-mu)/sd, (Xt_l-mu)/sd
        torch.manual_seed(42 + k)
        rng = np.random.default_rng(42 + k)
        pos_idx = np.where(y_i[tr] == 1)[0]
        neg_idx = np.where(y_i[tr] == 0)[0]
        Zt_pos = torch.from_numpy(Ztr[pos_idx].astype(np.float32))
        w = torch.tensor(r_al3["fold_ws"][k], dtype=torch.float32, requires_grad=True)
        opt = torch.optim.AdamW([w], lr=0.008, weight_decay=0.0)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100, eta_min=0.0004)
        n_pos = len(pos_idx)
        for _ in range(100):
            opt.zero_grad()
            ni = rng.choice(neg_idx, size=n_pos * 6, replace=False)
            Zt_neg = torch.from_numpy(Ztr[ni].astype(np.float32))
            sp = (Zt_pos @ w).repeat(6)
            sn = Zt_neg @ w
            loss = torch.nn.functional.softplus(-(sp - sn)).mean() + (35.0 / n_pos) * 0.5 * (w * w).sum()
            loss.backward()
            opt.step()
            sch.step()
        wn = w.detach().numpy().astype(np.float64)
        tr_pred = Ztr @ wn
        m_p, s_p = tr_pred.mean(), tr_pred.std() + 1e-12
        oof_dauc[va] = (Zva @ wn - m_p) / s_p
        tst_dauc += ((Zte @ wn - m_p) / s_p) / 5.0
    report_oof(f"ALL396 Direct Pairwise-AUC Logit (fold-std, {time.time()-t0:.0f}s)", oof_dauc)
    np.save(os.path.join(P, "meta_ucall_dauc_fs_oof.npy"), oof_dauc)
    np.save(os.path.join(P, "meta_ucall_dauc_fs_tst.npy"), tst_dauc)

    # ==================================================================================
    # PART D: GRAND MULTI-LEVEL ENSEMBLE EVALUATION
    # ==================================================================================
    print("\n================ PART D: GRAND MULTI-LEVEL ENSEMBLE EVALUATION ================", flush=True)
    best_lgb_nr = max(lgb_rounds, key=lambda nr: np.mean([roc_auc_score(y_i[va], np.where(zo[va], oof_lgb[nr][va]-50, oof_lgb[nr][va])) for _, va in splits42]))
    best_cat_nr = max([120, 250], key=lambda nr: np.mean([roc_auc_score(y_i[va], np.where(zo[va], oof_cat[nr][va]-50, oof_cat[nr][va])) for _, va in splits42]))

    z_ap1, _ = zstd_pair(r_ap1["oof"], r_ap1["tst"])
    z_ap3, _ = zstd_pair(ap3_o, ap3_t)
    z_al1, _ = zstd_pair(al1_o, al1_t)
    z_al3, _ = zstd_pair(r_al3["oof"], r_al3["tst"])
    z_al6, _ = zstd_pair(r_al6["oof"], r_al6["tst"])
    z_372_p3, _ = zstd_pair(p3_372_o, p3_372_t)
    z_372_l3, _ = zstd_pair(l3_372_o, l3_372_t)
    z_lgb, _ = zstd_pair(oof_lgb[best_lgb_nr], tst_lgb[best_lgb_nr])
    z_cat, _ = zstd_pair(oof_cat[best_cat_nr], tst_cat[best_cat_nr])
    z_int, _ = zstd_pair(oof_int_lr, tst_int_lr)
    z_da, _  = zstd_pair(oof_dauc, tst_dauc)

    z_lin = 0.15*z_ap1 + 0.15*z_ap3 + 0.15*z_al1 + 0.25*z_al3 + 0.10*z_al6 + 0.10*z_372_p3 + 0.10*z_372_l3

    for nm, b in [
        ("ALL396 Pure Multi-Link + PosWeight Linear", z_lin),
        (f"Only L2 Residual LGBM ({best_lgb_nr})", z_lgb),
        (f"Only L2 Residual CatBoost ({best_cat_nr})", z_cat),
        ("Only L2 Regime-Interaction LR", z_int),
        ("Only ALL396 Direct Pairwise-AUC (fold-std)", z_da),
        ("50% Lin + 25% L2-LGB + 25% L2-CAT", 0.50*z_lin + 0.25*z_lgb + 0.25*z_cat),
        ("40% Lin + 20% L2-LGB + 20% L2-CAT + 10% IntLR + 10% DAUC", 0.40*z_lin + 0.20*z_lgb + 0.20*z_cat + 0.10*z_int + 0.10*z_da),
        ("35% Lin + 25% L2-LGB + 25% L2-CAT + 15% DAUC", 0.35*z_lin + 0.25*z_lgb + 0.25*z_cat + 0.15*z_da),
        ("60% Lin + 15% L2-LGB + 15% L2-CAT + 10% DAUC", 0.60*z_lin + 0.15*z_lgb + 0.15*z_cat + 0.10*z_da),
        ("70% Lin + 15% L2-CAT + 15% DAUC", 0.70*z_lin + 0.15*z_cat + 0.15*z_da),
    ]:
        report_oof(nm, b)

if __name__ == "__main__":
    main()
