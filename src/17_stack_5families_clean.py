"""Adım 8 (Temiz & Dürüst): 5 Farklı Model Ailesi (LGBM + XGBoost + CatBoost + Spline-LogReg + PyTorch ResNet).
Sıfır 2. derece sızıntı (base_margin HARİÇ!), sıfır foldnorm şişirmesi (yalnız ham logit & rank)! [K10][D4]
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


def caruana_cv(names, Xo, Xt, y, folds, n_steps=60):
    oof = np.zeros(len(y), dtype=np.float64)
    pred = np.zeros(len(Xt), dtype=np.float64)
    w_total = np.zeros(len(names), dtype=np.float64)
    for k in range(5):
        tr_i = folds != k
        va_i = folds == k
        X_tr, y_tr = Xo[tr_i], y[tr_i]
        sel, best = [], 0.0
        running = np.zeros(len(y_tr), dtype=np.float64)
        for step in range(1, n_steps + 1):
            sc = [(eval_binary(y_tr, (running + X_tr[:, j]) / step)["auc"], j) for j in range(len(names))]
            s_best, j_best = max(sc)
            if s_best <= best + 1e-7:
                break
            sel.append(j_best)
            running += X_tr[:, j_best]
            best = s_best
        w = np.bincount(sel, minlength=len(names)).astype(np.float64) / len(sel)
        w_total += w / 5.0
        oof[va_i] = Xo[va_i] @ w
        pred += (Xt @ w) / 5.0
    return oof, pred, eval_binary(y, oof), w_total


def main():
    train = pd.read_csv(DATA_DIR / "train.csv", usecols=["is_fraud"])
    test = pd.read_csv(DATA_DIR / "test.csv", usecols=["id"])
    y = train["is_fraud"].astype(int).values
    folds = np.load(FOLDS_DIR / "folds.npy")

    # YALNIZ %100 TEMİZ, SIZINTISIZ L1 MODELLER (base_margin HARİÇ!)
    clean_pool = [
        # Aile 1: LightGBM
        "lgb_r4_gpt2_token_parts_d2",
        "lgb_r5_token27_plus_counts",
        "lgb_r5_token27_plus_bpe_strings",
        "lgb_r5_token27_m10",
        "lgb_r4_gpt2_token_parts_d2_in10_m30",
        "lgb_r4_gpt2_token_parts_d1",
        "lgb_r4_gpt2_token_parts_d3",
        "lgb_shallow_fe3_forensics",
        # Aile 2: XGBoost
        "xgb_token27_d2",
        "xgb_token27_d3",
        "xgb_token27_d2_mb255",
        # Aile 3: CatBoost
        "cat_token27_d3",
        "cat_token27_d4",
        # Aile 4: Doğrusal (B-Spline + Logit Token-TE)
        "logreg_spline_token_te_v1",
        # Aile 5: PyTorch Wide&Deep Tabular ResNet
        "nn_resnet_token_te_v1",
    ]
    # Mevcut olanları al (esnek)
    avail = [n for n in clean_pool if (OOF_DIR / f"train_oof_{n}.npy").exists()]
    oofs = [np.load(OOF_DIR / f"train_oof_{n}.npy") for n in avail]
    preds = [np.load(PREDS_DIR / f"test_preds_{n}.npy") for n in avail]

    print("=" * 74)
    print(f"TEMİZ 5-AİLELİ HAVUZ ({len(avail)} MODEL) — TEKİL SKORLAR")
    print("=" * 74)
    for n, o in zip(avail, oofs):
        m = eval_binary(y, o)
        print(f"  {n:36s} | OOF AUC = {m['auc']:.6f} | AP = {m['ap']:.6f}")

    # A) HER AİLEDEN EN İYİ 1 ŞAMPİYON (CORE-5 — EN DÜŞÜK OVERFIT RİSKİ!)
    core5_candidates = [
        "lgb_r4_gpt2_token_parts_d2",
        "xgb_token27_d2",
        "cat_token27_d3" if "cat_token27_d3" in avail else None,
        "logreg_spline_token_te_v1",
        "nn_resnet_token_te_v1",
    ]
    # CatBoost d3 vs d4 hangisi iyiyse onu seç
    if "cat_token27_d3" in avail and "cat_token27_d4" in avail:
        a3 = eval_binary(y, oofs[avail.index("cat_token27_d3")])["auc"]
        a4 = eval_binary(y, oofs[avail.index("cat_token27_d4")])["auc"]
        core5_candidates[2] = "cat_token27_d3" if a3 >= a4 else "cat_token27_d4"
    core5 = [n for n in core5_candidates if n in avail]
    c5_idx = [avail.index(n) for n in core5]

    Xo_c5 = np.column_stack([safe_logit(oofs[i]) for i in c5_idx])
    Xt_c5 = np.column_stack([safe_logit(preds[i]) for i in c5_idx])

    print("\n" + "=" * 74)
    print(f"A) CORE-5 (HER AİLEDEN 1 ŞAMPİYON: {core5})")
    print("=" * 74)
    # Korelasyon matrisi
    corr_df = pd.DataFrame(np.corrcoef([oofs[i] for i in c5_idx]), index=core5, columns=core5).round(4)
    print("Korelasyon matrisi:\n", corr_df.to_string())

    best_auc, best_oof, best_pred, best_name = 0.0, None, None, None

    # Eşit logit ortalaması (hiç parametre öğrenmez — 0 overfit!)
    eq_o, eq_p = Xo_c5.mean(axis=1), Xt_c5.mean(axis=1)
    m_eq = eval_binary(y, eq_o)
    print(f"\n  Core-5 Eşit Logit Ort.       -> AUC = {m_eq['auc']:.6f} | AP = {m_eq['ap']:.6f}")

    # Eşit Rank ortalaması [K10]
    r_o = np.mean([rankdata(oofs[i]) / len(y) for i in c5_idx], axis=0)
    r_p = np.mean([rankdata(preds[i]) / len(test) for i in c5_idx], axis=0)
    m_rk = eval_binary(y, r_o)
    print(f"  Core-5 Eşit Rank Ort.        -> AUC = {m_rk['auc']:.6f} | AP = {m_rk['ap']:.6f}")

    for C in (1.0, 0.1, 0.01, 0.003):
        so, sp, sm, cf = logreg_stack_cv(core5, Xo_c5, Xt_c5, y, folds, C=C)
        print(f"  Core-5 LogReg Stack (C={C:<5}) -> AUC = {sm['auc']:.6f} | AP = {sm['ap']:.6f} | coef={np.round(cf, 3)}")
        if sm["auc"] > best_auc:
            best_auc, best_oof, best_pred, best_name = sm["auc"], so, sp, f"stack_clean_core5_lr_C{str(C).replace('.','')}"

    co, cp, cm, cw = caruana_cv(core5, Xo_c5, Xt_c5, y, folds, n_steps=60)
    print(f"  Core-5 Caruana (ham logit)   -> AUC = {cm['auc']:.6f} | AP = {cm['ap']:.6f} | w={dict(zip(core5, np.round(cw, 3)))}")
    if cm["auc"] > best_auc:
        best_auc, best_oof, best_pred, best_name = cm["auc"], co, cp, "stack_clean_core5_caruana"

    # B) TÜM TEMİZ HAVUZ (ham logit)
    Xo_all = np.column_stack([safe_logit(o) for o in oofs])
    Xt_all = np.column_stack([safe_logit(p) for p in preds])
    print("\n" + "=" * 74)
    print(f"B) TÜM TEMİZ 5-AİLELİ HAVUZ ({len(avail)} MODEL, HAM LOGİT)")
    print("=" * 74)
    for C in (1.0, 0.1, 0.01, 0.003, 0.001):
        so, sp, sm, cf = logreg_stack_cv(avail, Xo_all, Xt_all, y, folds, C=C)
        print(f"  Clean-{len(avail)} LogReg (C={C:<5}) -> AUC = {sm['auc']:.6f} | AP = {sm['ap']:.6f}")
        if sm["auc"] > best_auc:
            best_auc, best_oof, best_pred, best_name = sm["auc"], so, sp, f"stack_clean_all_lr_C{str(C).replace('.','')}"
            best_cf = (avail, cf)

    co, cp, cm, cw = caruana_cv(avail, Xo_all, Xt_all, y, folds, n_steps=80)
    print(f"  Clean-{len(avail)} Caruana          -> AUC = {cm['auc']:.6f} | AP = {cm['ap']:.6f}")
    print("    Ağırlıklar:", {n: round(float(w), 3) for n, w in zip(avail, cw) if w > 0})
    if cm["auc"] > best_auc:
        best_auc, best_oof, best_pred, best_name = cm["auc"], co, cp, "stack_clean_all_caruana"

    # Olasılık ölçeğine çevir (Caruana logit döndürür)
    if best_pred.min() < 0 or best_pred.max() > 1:
        best_oof = 1.0 / (1.0 + np.exp(-np.clip(best_oof, -30, 30)))
        best_pred = 1.0 / (1.0 + np.exp(-np.clip(best_pred, -30, 30)))

    mf = eval_binary(y, best_oof)
    print(f"\n==> EN İYİ TEMİZ 5-AİLELİ STACK: {best_name} | OOF AUC = {mf['auc']:.6f} | OOF AP = {mf['ap']:.6f}")
    save_oof_and_preds(best_name, best_oof, best_pred)
    save_submission(best_name, test["id"], best_pred)


if __name__ == "__main__":
    main()
