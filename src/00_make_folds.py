"""Adım 0–1: Metrik doğrulama ve tüm modeller için ortak folds.npy oluşturma."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from utils import DATA_DIR, FOLDS_DIR, eval_binary


def main():
    train_path = DATA_DIR / "train.csv"
    if not train_path.exists():
        raise FileNotFoundError(f"train.csv bulunamadı: {train_path}")

    train = pd.read_csv(train_path)
    target_col = "is_fraud"
    if target_col not in train.columns:
        target_col = train.columns[-1]
        print(f"Uyarı: 'is_fraud' yok, son sütun hedef kabul edildi: {target_col}")

    y = train[target_col].values
    print(f"Train şekli: {train.shape}")
    print(f"Hedef '{target_col}' pozitif oranı: {y.mean():.6f} ({int(y.sum()):,} / {len(y):,})")

    # Adım 0: Metrik davranışı hızlı simülasyonu [K6]
    rng = np.random.default_rng(42)
    rand_pred = rng.random(len(y))
    print("Rastgele tahmin ->", eval_binary(y, rand_pred))
    print("Mükemmel tahmin ->", eval_binary(y, y.astype(float)))
    # ROC AUC sıralama metriği olduğundan pozitif monoton ölçekleme sonucu değiştirmez:
    noisy = y * 0.6 + rand_pred * 0.4
    print("Sıra değişmezlik testi (p vs p^2):",
          round(eval_binary(y, noisy)["auc"], 6), "vs", round(eval_binary(y, noisy**2)["auc"], 6))

    # Adım 1: Ortak 5-kat StratifiedKFold [K7][D4]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = np.zeros(len(train), dtype=np.int8)
    for fold, (_, val_idx) in enumerate(skf.split(train, y)):
        folds[val_idx] = fold
        print(f"  Kat {fold}: n={len(val_idx):,} | pozitif oran={y[val_idx].mean():.6f}")

    out_path = FOLDS_DIR / "folds.npy"
    np.save(out_path, folds)
    print(f"\nOrtak kat dosyası kaydedildi: {out_path}")


if __name__ == "__main__":
    main()
