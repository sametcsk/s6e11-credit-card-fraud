"""Adım 8B Değerlendirme: Damıtılmış LGBM-PL + XGB-PL ve 5-Aileli Temiz Karışımlar [D5]."""
import numpy as np
import pandas as pd
from scipy.special import logit
from utils import (
    DATA_DIR, FOLDS_DIR, OOF_DIR, PREDS_DIR, eval_binary,
    save_oof_and_preds, save_submission
)


def L(arr):
    return logit(np.clip(arr, 1e-7, 1.0 - 1e-7))


def S(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def load(name):
    return np.load(OOF_DIR / f"train_oof_{name}.npy"), np.load(PREDS_DIR / f"test_preds_{name}.npy")


def main():
    y = pd.read_csv(DATA_DIR / "train.csv", usecols=["is_fraud"])["is_fraud"].astype(int).values
    test = pd.read_csv(DATA_DIR / "test.csv", usecols=["id"])
    folds = np.load(FOLDS_DIR / "folds.npy")

    lgb_pl_o, lgb_pl_p = load("lgb_pseudo_distill_v1")
    xgb_pl_o, xgb_pl_p = load("xgb_pseudo_distill_v1")
    lgb_o, lgb_p = load("lgb_r4_gpt2_token_parts_d2")
    xgb_o, xgb_p = load("xgb_token27_d2")
    cat_o, cat_p = load("cat_token27_d3")
    lr_o, lr_p = load("logreg_spline_token_te_v1")
    nn_o, nn_p = load("nn_resnet_token_te_v1")

    print("--- TEKİL DAMITILMIŞ ÖĞRENCİLER ---")
    print("lgb_pseudo_distill_v1:", eval_binary(y, lgb_pl_o))
    print("xgb_pseudo_distill_v1:", eval_binary(y, xgb_pl_o))
    print("Korelasyon (LGBM-PL vs XGB-PL): OOF =", round(float(np.corrcoef(lgb_pl_o, xgb_pl_o)[0, 1]), 5),
          "| TEST =", round(float(np.corrcoef(lgb_pl_p, xgb_pl_p)[0, 1]), 5))
    print("Korelasyon (XGB-PL vs baz LGBM): OOF =", round(float(np.corrcoef(xgb_pl_o, lgb_o)[0, 1]), 5),
          "| TEST =", round(float(np.corrcoef(xgb_pl_p, lgb_p)[0, 1]), 5))

    combos = {
        "1) 50% LGBM-PL + 50% XGB-PL (saf damıtılmış GBDT)": (
            0.50 * L(lgb_pl_o) + 0.50 * L(xgb_pl_o),
            0.50 * L(lgb_pl_p) + 0.50 * L(xgb_pl_p),
        ),
        "2) 35% LGBM-PL + 35% XGB-PL + 20% LGBM + 10% Cat": (
            0.35 * L(lgb_pl_o) + 0.35 * L(xgb_pl_o) + 0.20 * L(lgb_o) + 0.10 * L(cat_o),
            0.35 * L(lgb_pl_p) + 0.35 * L(xgb_pl_p) + 0.20 * L(lgb_p) + 0.10 * L(cat_p),
        ),
        "3) 35% LGBM-PL + 35% XGB-PL + 15% LogReg + 15% NN": (
            0.35 * L(lgb_pl_o) + 0.35 * L(xgb_pl_o) + 0.15 * L(lr_o) + 0.15 * L(nn_o),
            0.35 * L(lgb_pl_p) + 0.35 * L(xgb_pl_p) + 0.15 * L(lr_p) + 0.15 * L(nn_p),
        ),
        "4) 30% LGBM-PL + 30% XGB-PL + 15% LGBM + 10% LR + 10% NN + 5% Cat": (
            0.30 * L(lgb_pl_o) + 0.30 * L(xgb_pl_o) + 0.15 * L(lgb_o) + 0.10 * L(lr_o) + 0.10 * L(nn_o) + 0.05 * L(cat_o),
            0.30 * L(lgb_pl_p) + 0.30 * L(xgb_pl_p) + 0.15 * L(lgb_p) + 0.10 * L(lr_p) + 0.10 * L(nn_p) + 0.05 * L(cat_p),
        ),
    }

    print("\n--- DAMITILMIŞ KARIŞIMLAR ---")
    base_k = [eval_binary(y[folds == k], lgb_o[folds == k])["auc"] for k in range(5)]
    for nm, (zo, zp) in combos.items():
        m = eval_binary(y, S(zo))
        wins = sum(eval_binary(y[folds == k], zo[folds == k])["auc"] > base_k[k] for k in range(5))
        print(f"  {nm:68s} | AUC={m['auc']:.6f} | AP={m['ap']:.6f} | wins_vs_lgb={wins}/5")

    zo1, zp1 = combos["1) 50% LGBM-PL + 50% XGB-PL (saf damıtılmış GBDT)"]
    save_oof_and_preds("distill_lgb_xgb_50_50", S(zo1), S(zp1))
    save_submission("distill_lgb_xgb_50_50", test["id"], S(zp1))

    zo3, zp3 = combos["3) 35% LGBM-PL + 35% XGB-PL + 15% LogReg + 15% NN"]
    save_oof_and_preds("distill_all_families_v1", S(zo3), S(zp3))
    save_submission("distill_all_families_v1", test["id"], S(zp3))


if __name__ == "__main__":
    main()
