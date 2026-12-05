"""Adım 8: 3 Model Ailesi (LightGBM + Spline-LogReg + PyTorch ResNet) —
Deotte Logit+L2 Stacker vs CV-İçi Doğrudan ROC-AUC Optimizasyonu (Caruana / Hill Climbing) [K10][D4].
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from utils import (
    DATA_DIR, FOLDS_DIR, OOF_DIR, PREDS_DIR, eval_binary,
    save_oof_and_preds, save_submission
)


def safe_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-15, 1.0 - 1e-15)
    return np.clip(np.log(pc / (1.0 - pc)), -30.0, 30.0)


def logit_zscore_per_fold(oof: np.ndarray, pred: np.ndarray, folds: np.ndarray):
    """Katlar arası ölçek kaymasını (özellikle NN'de) düzeltmek için kat-bazlı logit standardizasyonu (sızıntısız)."""
    z_o = safe_logit(oof)
    z_p = safe_logit(pred)
    z_o_norm = np.empty_like(z_o)
    for k in range(5):
        idx = folds == k
        z_o_norm[idx] = (z_o[idx] - z_o[idx].mean()) / (z_o[idx].std() + 1e-12)
    z_p_norm = (z_p - z_p.mean()) / (z_p.std() + 1e-12)
    return z_o_norm, z_p_norm


def caruana_cv(names, Xo, Xt, y, folds, n_steps=60):
    """Kılavuz [K10]: Her katta yalnız eğitim katında Caruana (with replacement) seç,
    doğrulama katında değerlendir — %100 sızıntısız ROC-AUC optimizasyonu!"""
    oof = np.zeros(len(y), dtype=np.float64)
    pred = np.zeros(len(Xt), dtype=np.float64)
    w_total = np.zeros(len(names), dtype=np.float64)

    for k in range(5):
        tr_i = folds != k
        va_i = folds == k
        X_tr, y_tr = Xo[tr_i], y[tr_i]
        sel = []
        best = 0.0
        running_sum = np.zeros(len(y_tr), dtype=np.float64)
        for step in range(1, n_steps + 1):
            scores = []
            for j in range(len(names)):
                cand = (running_sum + X_tr[:, j]) / step
                scores.append((eval_binary(y_tr, cand)["auc"], j))
            s_best, j_best = max(scores)
            if s_best <= best + 1e-7:
                break
            sel.append(j_best)
            running_sum += X_tr[:, j_best]
            best = s_best
        w = np.bincount(sel, minlength=len(names)).astype(np.float64) / len(sel)
        w_total += w / 5.0
        oof[va_i] = Xo[va_i] @ w
        pred += (Xt @ w) / 5.0
    return oof, pred, eval_binary(y, oof), w_total


def logreg_stack_cv(names, Xo, Xt, y, folds, C=0.1):
    oof = np.zeros(len(y), dtype=np.float64)
    pred = np.zeros(len(Xt), dtype=np.float64)
    coef_acc = np.zeros(len(names), dtype=np.float64)
    for k in range(5):
        tr_i = folds != k
        va_i = folds == k
        sc = StandardScaler().fit(Xo[tr_i])
        m = LogisticRegression(C=C, max_iter=3000)
        m.fit(sc.transform(Xo[tr_i]), y[tr_i])
        oof[va_i] = m.predict_proba(sc.transform(Xo[va_i]))[:, 1]
        pred += m.predict_proba(sc.transform(Xt))[:, 1] / 5.0
        coef_acc += m.coef_.ravel() / 5.0
    return oof, pred, eval_binary(y, oof), coef_acc


def main():
    train = pd.read_csv(DATA_DIR / "train.csv", usecols=["is_fraud"])
    test = pd.read_csv(DATA_DIR / "test.csv", usecols=["id"])
    y = train["is_fraud"].astype(int).values
    folds = np.load(FOLDS_DIR / "folds.npy")

    # Seçilmiş 3-Aileli Dengeli Havuz (LGBM çeşitleri + Spline-LogReg + PyTorch ResNet)
    selected_3fam = [
        "lgb_r4_gpt2_token_parts_d2",          # Aile 1a: LGBM şampiyon (depth=2)
        "lgb_r5_token27_plus_counts",          # Aile 1b: LGBM AP rekoru
        "lgb_r5_token27_plus_bpe_strings",     # Aile 1c: LGBM + BPE stringler
        "lgb_r5_base_margin_over_logreg",      # Aile 1d: LGBM boosting over residuals
        "lgb_r4_gpt2_token_parts_d1",          # Aile 1e: LGBM depth=1 (saf toplamsal)
        "lgb_r4_gpt2_token_parts_d3",          # Aile 1f: LGBM depth=3
        "lgb_r5_token27_m10",                  # Aile 1g: LGBM m=10
        "lgb_r4_gpt2_token_parts_d2_in10_m30", # Aile 1h: LGBM in10 m=30
        "lgb_shallow_fe3_forensics",           # Aile 1i: LGBM orijinal/snap/oran (çok farklı özellikler!)
        "logreg_spline_token_te_v1",           # Aile 2:  Spline + Logit Token-TE LogReg
        "nn_resnet_token_te_v1",               # Aile 3:  PyTorch Wide&Deep Tabular ResNet
    ]

    oofs = [np.load(OOF_DIR / f"train_oof_{n}.npy") for n in selected_3fam]
    preds = [np.load(PREDS_DIR / f"test_preds_{n}.npy") for n in selected_3fam]

    # Önce NN kat-bazlı logit z-score etkisi
    nn_z_o, nn_z_p = logit_zscore_per_fold(oofs[-1], preds[-1], folds)
    print(f"PyTorch ResNet -> ham OOF AUC: {eval_binary(y, oofs[-1])['auc']:.6f} | kat-zscore logit AUC: {eval_binary(y, nn_z_o)['auc']:.6f}")

    # 3 ana şampiyon (her aileden 1'er tane!)
    core3_idx = [0, 9, 10]
    core3_names = [selected_3fam[i] for i in core3_idx]
    Xo_core3 = np.column_stack([safe_logit(oofs[i]) for i in core3_idx])
    Xt_core3 = np.column_stack([safe_logit(preds[i]) for i in core3_idx])
    print("\n--- A) 3 ANA AİLE (1 LGBM + 1 LogReg + 1 PyTorch NN) ---")
    for C in (1.0, 0.1, 0.01):
        so, sp, sm, cf = logreg_stack_cv(core3_names, Xo_core3, Xt_core3, y, folds, C=C)
        print(f"  Core-3 LogReg Stack (C={C:<4}) -> AUC = {sm['auc']:.6f} | AP = {sm['ap']:.6f} | coef={np.round(cf, 3)}")
    co, cp, cm, cw = caruana_cv(core3_names, Xo_core3, Xt_core3, y, folds, n_steps=50)
    print(f"  Core-3 Caruana (CV-içi AUC)  -> AUC = {cm['auc']:.6f} | AP = {cm['ap']:.6f} | w={dict(zip(core3_names, np.round(cw, 3)))}")

    # 11 Dengeli 3-Aileli Havuz
    Xo_11 = np.column_stack([safe_logit(o) for o in oofs])
    Xt_11 = np.column_stack([safe_logit(p) for p in preds])
    # Kat-bazlı normalize edilmiş logit matrisi (NN ölçek kaymasını gidermek için!)
    Xo_11z = np.column_stack([logit_zscore_per_fold(o, p, folds)[0] for o, p in zip(oofs, preds)])
    Xt_11z = np.column_stack([logit_zscore_per_fold(o, p, folds)[1] for o, p in zip(oofs, preds)])

    print("\n--- B) 11 DENGELİ 3-AİLELİ HAVUZ ---")
    best_auc, best_oof, best_pred, best_name = 0.0, None, None, None
    for tag, Xo_m, Xt_m in [("logit", Xo_11, Xt_11), ("logit_foldnorm", Xo_11z, Xt_11z)]:
        for C in (1.0, 0.1, 0.01, 0.003):
            so, sp, sm, cf = logreg_stack_cv(selected_3fam, Xo_m, Xt_m, y, folds, C=C)
            print(f"  11-Model LogReg ({tag:14s}, C={C:<5}) -> AUC = {sm['auc']:.6f} | AP = {sm['ap']:.6f}")
            if sm["auc"] > best_auc:
                best_auc, best_oof, best_pred, best_name = sm["auc"], so, sp, f"stack3fam_lr_{tag}_C{str(C).replace('.','')}"
        co, cp, cm, cw = caruana_cv(selected_3fam, Xo_m, Xt_m, y, folds, n_steps=80)
        print(f"  11-Model Caruana ({tag:14s})        -> AUC = {cm['auc']:.6f} | AP = {cm['ap']:.6f}")
        w_dict = {n: round(float(w), 3) for n, w in zip(selected_3fam, cw) if w > 0}
        print(f"    Caruana ağırlıkları: {w_dict}")
        if cm["auc"] > best_auc:
            best_auc, best_oof, best_pred, best_name = cm["auc"], co, cp, f"stack3fam_caruana_{tag}"

    # Caruana çıktısı logit ölçeğindeyse olasılığa çevir (sigmoid)
    if best_pred.min() < 0 or best_pred.max() > 1:
        best_oof_prob = 1.0 / (1.0 + np.exp(-np.clip(best_oof, -30, 30)))
        best_pred_prob = 1.0 / (1.0 + np.exp(-np.clip(best_pred, -30, 30)))
    else:
        best_oof_prob, best_pred_prob = best_oof, best_pred

    m_final = eval_binary(y, best_oof_prob)
    print(f"\n==> EN İYİ 3-AİLELİ STACK: {best_name} | OOF AUC = {m_final['auc']:.6f} | OOF AP = {m_final['ap']:.6f}")
    save_oof_and_preds(best_name, best_oof_prob, best_pred_prob)
    save_submission(best_name, test["id"], best_pred_prob)


if __name__ == "__main__":
    main()
