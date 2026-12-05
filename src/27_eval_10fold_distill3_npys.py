"""10-Fold full51 Damıtma v3 (.npy) OOF ve test dosyalarını projeye kopyalayıp %100 sıfır-sızıntı CV analizi yapar."""
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score, average_precision_score
from utils import DATA_DIR, OOF_DIR, PREDS_DIR, SUB_DIR, eval_binary, save_submission
from features_token27 import safe_logit

TEMP_DIR = Path(r"<LOCAL_PATH>")
PAIRS = [
    ("oof_10f_lgb_pl_v3.npy", "pred_10f_lgb_pl_v3.npy", "10f_lgb_pl_v3"),
    ("oof_10f_xgb_pl_v3.npy", "pred_10f_xgb_pl_v3.npy", "10f_xgb_pl_v3"),
    ("oof_10f_cat_pl_v3.npy", "pred_10f_cat_pl_v3.npy", "10f_cat_pl_v3"),
]


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def main():
    y = pd.read_csv(DATA_DIR / "train.csv", usecols=["is_fraud"])["is_fraud"].astype(int).values
    test_ids = pd.read_csv(DATA_DIR / "test.csv", usecols=["id"])["id"]

    oofs, preds = {}, {}
    print("=== 10-FOLD full51 DAMITMA v3 (%100 SIFIR SIZINTI — KAT-BAZLI TEST ÖĞRETMENİ!) ===")
    for ofn, pfn, name in PAIRS:
        src_o, src_p = TEMP_DIR / ofn, TEMP_DIR / pfn
        dst_o, dst_p = OOF_DIR / f"train_oof_{name}.npy", PREDS_DIR / f"test_preds_{name}.npy"
        if src_o.exists():
            shutil.copy2(src_o, dst_o)
        if src_p.exists():
            shutil.copy2(src_p, dst_p)
        oofs[name] = np.load(dst_o)
        preds[name] = np.load(dst_p)
        m = eval_binary(y, oofs[name])
        print(f"  {name:18s} | OOF AUC={m['auc']:.6f} | OOF AP={m['ap']:.6f} | mean_oof={oofs[name].mean():.5f} | mean_tst={preds[name].mean():.5f}")

    zl, pl = safe_logit(oofs["10f_lgb_pl_v3"]), safe_logit(preds["10f_lgb_pl_v3"])
    zx, px = safe_logit(oofs["10f_xgb_pl_v3"]), safe_logit(preds["10f_xgb_pl_v3"])
    zc, pc = safe_logit(oofs["10f_cat_pl_v3"]), safe_logit(preds["10f_cat_pl_v3"])

    print("\nLogit Korelasyon Matrisi (10f Damıtma v3):")
    print(pd.DataFrame({"LGB-PL": zl, "XGB-PL": zx, "Cat-PL": zc}).corr().round(5).to_string())

    print("\n--- KARIŞIM KARŞILAŞTIRMASI ---")
    combos = [
        ("50% LGB + 50% XGB", 0.50 * zl + 0.50 * zx),
        ("40% LGB + 40% XGB + 20% Cat", 0.40 * zl + 0.40 * zx + 0.20 * zc),
        ("45% LGB + 45% XGB + 10% Cat", 0.45 * zl + 0.45 * zx + 0.10 * zc),
        ("35% LGB + 45% XGB + 20% Cat", 0.35 * zl + 0.45 * zx + 0.20 * zc),
        ("34% LGB + 33% XGB + 33% Cat", (zl + zx + zc) / 3.0),
    ]
    for label, z in combos:
        m = eval_binary(y, sig(z))
        print(f"  {label:32s} | OOF AUC={m['auc']:.6f} | OOF AP={m['ap']:.6f}")

    # Çapraz-kat (10-Fold v3 + 5-Fold v1 + 5-Fold Nested BaseMargin!)
    zv1 = safe_logit(np.load(OOF_DIR / "train_oof_distill_lgb_xgb_50_50.npy"))
    tv1 = safe_logit(np.load(PREDS_DIR / "test_preds_distill_lgb_xgb_50_50.npy"))
    zbm = safe_logit(np.load(OOF_DIR / "train_oof_lgb_full51_nested_basemargin_v1.npy"))
    tbm = safe_logit(np.load(PREDS_DIR / "test_preds_lgb_full51_nested_basemargin_v1.npy"))

    z10 = 0.40 * zl + 0.40 * zx + 0.20 * zc
    t10 = 0.40 * pl + 0.40 * px + 0.20 * pc
    print("\n--- ÇAPRAZ-KAT & NESTED BASE-MARGIN EKLEMELERİ ---")
    for label, zo, zt in [
        ("80% 10f-3GBDT + 20% 5f-v1", 0.80 * z10 + 0.20 * zv1, 0.80 * t10 + 0.20 * tv1),
        ("85% 10f-3GBDT + 15% Nested-BM", 0.85 * z10 + 0.15 * zbm, 0.85 * t10 + 0.15 * tbm),
        ("70% 10f-3GBDT + 15% 5f-v1 + 15% Nested-BM", 0.70 * z10 + 0.15 * zv1 + 0.15 * zbm, 0.70 * t10 + 0.15 * tv1 + 0.15 * tbm),
    ]:
        m = eval_binary(y, sig(zo))
        print(f"  {label:42s} | OOF AUC={m['auc']:.6f} | OOF AP={m['ap']:.6f}")


if __name__ == "__main__":
    main()
