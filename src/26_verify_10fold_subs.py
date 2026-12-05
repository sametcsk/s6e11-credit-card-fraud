"""Colab Pro 10-Fold full51 v3 submission dosyalarını projeye kopyalar, sağlık ve korelasyon kontrolü yapar."""
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from utils import DATA_DIR, SUB_DIR
from features_token27 import safe_logit

TEMP_DIR = Path(r"<LOCAL_PATH>")
FILES = [
    "sub_10fold_full51_clean_l1_super6.csv",
    "sub_10fold_full51_distill3_lgb_xgb_5050.csv",
    "sub_10fold_full51_distill3_lgb_xgb_cat.csv",
    "sub_10fold_full51_distill3_super6_blend.csv",
]


def main():
    test_ids = pd.read_csv(DATA_DIR / "test.csv", usecols=["id"])["id"].values
    ref_df = pd.read_csv(SUB_DIR / "sub_distill_lgb_xgb_50_50.csv")
    z_ref = safe_logit(ref_df["is_fraud"].values)

    loaded = {}
    print("=== 10-FOLD full51 v3 SUBMISSION SAĞLIK & KORELASYON KONTROLÜ ===")
    for fn in FILES:
        src = TEMP_DIR / fn
        dst = SUB_DIR / fn
        if src.exists():
            shutil.copy2(src, dst)
        assert dst.exists(), f"Dosya bulunamadı: {dst}"
        df = pd.read_csv(dst)
        p = df["is_fraud"].values
        assert df.shape == (299984, 2), f"Hatalı şekil: {df.shape}"
        assert np.array_equal(df["id"].values, test_ids), "ID sırası uyuşmuyor!"
        assert not np.isnan(p).any() and np.isfinite(p).all(), "NaN veya Inf var!"
        r = np.corrcoef(z_ref, safe_logit(p))[0, 1]
        loaded[fn] = p
        print(
            f"  [OK] {fn:46s} | min={p.min():.6f} mean={p.mean():.6f} max={p.max():.6f} | r_vs_095133={r:.5f}"
        )

    # Ek bonus: 75% 10-Fold 3-GBDT (LGB+XGB+Cat) + 25% 5-Fold 0.95133 lideri (farklı kat şemaları karışımı!)
    z_10f_3gbdt = safe_logit(loaded["sub_10fold_full51_distill3_lgb_xgb_cat.csv"])
    p_cross = 1.0 / (1.0 + np.exp(-np.clip(0.75 * z_10f_3gbdt + 0.25 * z_ref, -30.0, 30.0)))
    out_cross = SUB_DIR / "sub_mega_10fold3gbdt_75_plus_5foldv1_25.csv"
    pd.DataFrame({"id": test_ids, "is_fraud": p_cross}).to_csv(out_cross, index=False)
    print(f"\n  [BONUS] {out_cross.name} yazıldı | mean={p_cross.mean():.6f} | r_vs_095133={np.corrcoef(z_ref, safe_logit(p_cross))[0,1]:.5f}")


if __name__ == "__main__":
    main()
