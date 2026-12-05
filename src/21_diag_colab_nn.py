"""Colab Pro'dan gelen RealMLP ve TabM .zip dosyalarını çıkarıp ayrıntılı teşhis yapar."""
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from utils import DATA_DIR, FOLDS_DIR, OOF_DIR, PREDS_DIR
from features_token27 import safe_logit

ZIP_PATH = Path(r"<LOCAL_PATH>")


def main():
    with zipfile.ZipFile(ZIP_PATH) as zf:
        print("ZIP içeriği:", zf.namelist())
        for name in zf.namelist():
            dst = (OOF_DIR if name.startswith("train_oof") else PREDS_DIR) / name
            dst.write_bytes(zf.read(name))
            print("  Çıkarıldı ->", dst)

    y = pd.read_csv(DATA_DIR / "train.csv", usecols=["is_fraud"])["is_fraud"].astype(int).values
    folds = np.load(FOLDS_DIR / "folds.npy")
    lgb = np.load(OOF_DIR / "train_oof_lgb_r4_gpt2_token_parts_d2.npy")
    nn_old = np.load(OOF_DIR / "train_oof_nn_resnet_token_te_v1.npy")
    p_l = safe_logit(lgb)

    for m in ["realmlp_token27_v1", "tabm_token27_v1"]:
        o = np.load(OOF_DIR / f"train_oof_{m}.npy")
        t = np.load(PREDS_DIR / f"test_preds_{m}.npy")
        print(f"\n=== {m} ===")
        print(
            f"FULL OOF AUC={roc_auc_score(y, o):.6f} | AP={average_precision_score(y, o):.6f} | "
            f"min={o.min():.4e} mean={o.mean():.6f} max={o.max():.6f} nan={np.isnan(o).sum()}"
        )
        print(
            f"TEST     min={t.min():.4e} mean={t.mean():.6f} max={t.max():.6f} nan={np.isnan(t).sum()}"
        )
        for k in range(5):
            idx = folds == k
            ok = o[idx]
            print(
                f"  Kat {k}: AUC={roc_auc_score(y[idx], ok):.6f} | AP={average_precision_score(y[idx], ok):.6f} | "
                f"mean={ok.mean():.6f} | p01={np.quantile(ok, 0.01):.3e} | p50={np.quantile(ok, 0.50):.3e} | "
                f"p99={np.quantile(ok, 0.99):.4f} | frac_lt_1e-5={(ok < 1e-5).mean():.4f}"
            )
        p_m = safe_logit(o)
        corr_lgb = np.corrcoef(p_l, p_m)[0, 1]
        corr_nn = np.corrcoef(safe_logit(nn_old), p_m)[0, 1]
        rank_lgb = pd.Series(lgb).corr(pd.Series(o), method="spearman")
        print(f"  Logit Corr vs LGBM = {corr_lgb:.5f} | Rank Corr vs LGBM = {rank_lgb:.5f} | vs Old NN = {corr_nn:.5f}")
        for w in [0.05, 0.10, 0.15, 0.20, 0.25]:
            b = (1.0 - w) * p_l + w * p_m
            pb = 1.0 / (1.0 + np.exp(-np.clip(b, -30, 30)))
            print(f"  Blend LGBM({1-w:.2f}) + {m}({w:.2f}): AUC={roc_auc_score(y, pb):.6f} | AP={average_precision_score(y, pb):.6f}")


if __name__ == "__main__":
    main()
