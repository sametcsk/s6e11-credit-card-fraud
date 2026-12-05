"""Colab Pro v2 (RealMLP-v2 use_ls=False + TabM-v2 kalibreli) çıkarımı, teşhisi ve
6-Aileli Süper Öğretmen (LGBM-HPO + XGB-HPO + CatBoost-p41 + Spline-LogReg-p41 + RealMLP-v2 + TabM-v2) değerlendirmesi!
"""
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from utils import DATA_DIR, FOLDS_DIR, OOF_DIR, PREDS_DIR, eval_binary, save_oof_and_preds, save_submission
from features_token27 import safe_logit

ZIP_V2 = Path(r"<LOCAL_PATH>")


def main():
    with zipfile.ZipFile(ZIP_V2) as zf:
        print("ZIP v2 içeriği:", zf.namelist())
        for name in zf.namelist():
            dst = (OOF_DIR if name.startswith("train_oof") else PREDS_DIR) / name
            dst.write_bytes(zf.read(name))
            print("  Çıkarıldı ->", dst.name)

    y = pd.read_csv(DATA_DIR / "train.csv", usecols=["is_fraud"])["is_fraud"].astype(int).values
    test_ids = pd.read_csv(DATA_DIR / "test.csv", usecols=["id"])["id"].values
    folds = np.load(FOLDS_DIR / "folds.npy")

    lgb_hpo = np.load(OOF_DIR / "train_oof_lgb_s7_optuna_v1.npy")
    z_lgb = safe_logit(lgb_hpo)

    print("\n================ COLAB PRO v2 NN TEŞHİSİ ================")
    for m in ["realmlp_pruned41_v2", "tabm_pruned41_v2"]:
        o = np.load(OOF_DIR / f"train_oof_{m}.npy")
        t = np.load(PREDS_DIR / f"test_preds_{m}.npy")
        print(f"\n=== {m} ===")
        print(
            f"FULL OOF AUC={roc_auc_score(y, o):.6f} | AP={average_precision_score(y, o):.6f} | "
            f"min={o.min():.3e} mean={o.mean():.6f} max={o.max():.5f} nan={np.isnan(o).sum()}"
        )
        print(f"TEST     min={t.min():.3e} mean={t.mean():.6f} max={t.max():.5f} nan={np.isnan(t).sum()}")
        fold_aucs = []
        for k in range(5):
            idx = folds == k
            ak = roc_auc_score(y[idx], o[idx])
            fold_aucs.append(ak)
            print(f"  Kat {k}: AUC={ak:.6f} | AP={average_precision_score(y[idx], o[idx]):.6f} | mean={o[idx].mean():.6f}")
        print(f"  5-Kat Ortalama AUC = {np.mean(fold_aucs):.6f}")
        zm = safe_logit(o)
        print(f"  Logit Corr vs LGBM-HPO = {np.corrcoef(z_lgb, zm)[0,1]:.5f}")
        for w in [0.10, 0.20, 0.30]:
            b = (1.0 - w) * z_lgb + w * zm
            pb = 1.0 / (1.0 + np.exp(-np.clip(b, -30, 30)))
            print(f"  Blend LGBM-HPO({1-w:.2f}) + {m}({w:.2f}): AUC={roc_auc_score(y, pb):.6f} | AP={average_precision_score(y, pb):.6f}")

    # =========================================================================
    # 6-AİLELİ SÜPER ÖĞRETMEN & TEMİZ L1 ENSEMBLE DEĞERLENDİRMESİ
    # =========================================================================
    print("\n================ 6-AİLELİ YENİ L1 HAVUZU ================")
    pool_names = [
        "lgb_s7_optuna_v1",
        "xgb_s7_optuna_v1",
        "cat_s7_pruned41_d3",
        "logreg_s7_pruned41",
        "realmlp_pruned41_v2",
        "tabm_pruned41_v2",
        "nn_resnet_token_te_v1",
        "lgb_r4_gpt2_token_parts_d2",
        "cat_token27_d3",
        "logreg_spline_token_te_v1",
    ]
    avail = [n for n in pool_names if (OOF_DIR / f"train_oof_{n}.npy").exists()]
    oofs = {n: np.load(OOF_DIR / f"train_oof_{n}.npy") for n in avail}
    preds = {n: np.load(PREDS_DIR / f"test_preds_{n}.npy") for n in avail}
    zoofs = {n: safe_logit(oofs[n]) for n in avail}
    zpreds = {n: safe_logit(preds[n]) for n in avail}

    for n in avail:
        m = eval_binary(y, oofs[n])
        r = np.corrcoef(z_lgb, zoofs[n])[0, 1]
        print(f"  {n:30s} | AUC={m['auc']:.6f} | AP={m['ap']:.6f} | r_lgb={r:.5f}")

    # Korelasyon matrisi (6 ana aile)
    core6 = [n for n in [
        "lgb_s7_optuna_v1", "xgb_s7_optuna_v1", "cat_s7_pruned41_d3",
        "logreg_s7_pruned41", "realmlp_pruned41_v2", "tabm_pruned41_v2"
    ] if n in avail]
    print(f"\nCore-6 Ana Aile ({len(core6)} model) Logit Korelasyon Matrisi:")
    corr_df = pd.DataFrame({n[:12]: zoofs[n] for n in core6}).corr()
    print(corr_df.round(4).to_string())

    # 1) 0-Parametreli Eşit Logit Ortalaması (Core-6 Süper Öğretmen)
    z_eq6 = np.mean([zoofs[n] for n in core6], axis=0)
    p_eq6 = 1.0 / (1.0 + np.exp(-np.clip(z_eq6, -30, 30)))
    m_eq6 = eval_binary(y, p_eq6)
    wins_eq6 = sum(
        roc_auc_score(y[folds == k], p_eq6[folds == k]) > roc_auc_score(y[folds == k], lgb_hpo[folds == k])
        for k in range(5)
    )
    print(f"\n>>> [Core-6 Eşit Logit (0 param — YENİ SÜPER ÖĞRETMEN)] AUC={m_eq6['auc']:.6f} | AP={m_eq6['ap']:.6f} | wins_vs_lgbHPO={wins_eq6}/5")

    # 2) Saf 5-kat OOF Caruana (CV-içi, sıfır sızıntı!)
    cand = core6
    Z_oof = np.column_stack([zoofs[n] for n in cand])
    Z_tst = np.column_stack([zpreds[n] for n in cand])
    caruana_oof = np.zeros(len(y), dtype=np.float64)
    caruana_tst = np.zeros(len(test_ids), dtype=np.float64)
    w_all = []
    for k in range(5):
        tr_i = np.where(folds != k)[0]
        va_i = np.where(folds == k)[0]
        # Greedy Caruana (20 adım, ham logit)
        counts = np.zeros(len(cand), dtype=np.int32)
        cur_sum = np.zeros(len(tr_i), dtype=np.float64)
        for step in range(1, 21):
            best_j, best_a = 0, -1.0
            for j in range(len(cand)):
                a = roc_auc_score(y[tr_i], (cur_sum + Z_oof[tr_i, j]) / step)
                if a > best_a:
                    best_a, best_j = a, j
            counts[best_j] += 1
            cur_sum += Z_oof[tr_i, best_j]
        w = counts / counts.sum()
        w_all.append(w)
        z_va = Z_oof[va_i] @ w
        z_te = Z_tst @ w
        caruana_oof[va_i] = 1.0 / (1.0 + np.exp(-np.clip(z_va, -30, 30)))
        caruana_tst += (1.0 / (1.0 + np.exp(-np.clip(z_te, -30, 30)))) / 5.0
    w_mean = np.mean(w_all, axis=0)
    m_car = eval_binary(y, caruana_oof)
    print(f">>> [Core-6 Caruana (CV-içi, 0 sızıntı)]               AUC={m_car['auc']:.6f} | AP={m_car['ap']:.6f}")
    print("    Ortalama Ağırlıklar:", {cand[i]: round(float(w_mean[i]), 3) for i in range(len(cand))})

    # 3) Damıtılmış v1 (0.95133 LB) + yeni RealMLP-v2 / TabM-v2 hızlı ön izleme
    if (OOF_DIR / "train_oof_distill_lgb_xgb_50_50.npy").exists():
        z_d1 = safe_logit(np.load(OOF_DIR / "train_oof_distill_lgb_xgb_50_50.npy"))
        t_d1 = safe_logit(np.load(PREDS_DIR / "test_preds_distill_lgb_xgb_50_50.npy"))
        z_nn2 = 0.5 * zoofs["realmlp_pruned41_v2"] + 0.5 * zoofs["tabm_pruned41_v2"]
        t_nn2 = 0.5 * zpreds["realmlp_pruned41_v2"] + 0.5 * zpreds["tabm_pruned41_v2"]
        for w in [0.10, 0.15, 0.20, 0.25]:
            pb = 1.0 / (1.0 + np.exp(-np.clip((1 - w) * z_d1 + w * z_nn2, -30, 30)))
            mb = eval_binary(y, pb)
            print(f"    Ön izleme: Distill-v1({1-w:.2f}) + (RealMLP2+TabM2)({w:.2f}) -> AUC={mb['auc']:.6f} | AP={mb['ap']:.6f}")


if __name__ == "__main__":
    main()
