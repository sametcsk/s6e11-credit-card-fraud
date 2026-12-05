"""Ortak yardımcı fonksiyonlar: seed, bellek azaltma, metrik, OOF/pred kaydı."""
from pathlib import Path
import os
import random
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FOLDS_DIR = ROOT / "folds"
OOF_DIR = ROOT / "oof"
PREDS_DIR = ROOT / "preds"
SUB_DIR = ROOT / "submissions"

for d in (DATA_DIR, FOLDS_DIR, OOF_DIR, PREDS_DIR, SUB_DIR):
    d.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int = 42) -> None:
    """Tüm rastgelelik kaynaklarını sabitler [K8]."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def reduce_mem_usage(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Sayısal tipleri aralığına göre küçültür. KURAL [K8]: FE'den SONRA uygula!"""
    start_mem = df.memory_usage(deep=True).sum() / 1024**2
    for col in df.columns:
        col_type = df[col].dtype
        if pd.api.types.is_numeric_dtype(col_type) and not pd.api.types.is_bool_dtype(col_type):
            c_min, c_max = df[col].min(), df[col].max()
            if pd.api.types.is_integer_dtype(col_type):
                for dtype in (np.int8, np.int16, np.int32, np.int64):
                    if c_min > np.iinfo(dtype).min and c_max < np.iinfo(dtype).max:
                        df[col] = df[col].astype(dtype)
                        break
            else:
                if c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
    end_mem = df.memory_usage(deep=True).sum() / 1024**2
    if verbose:
        print(f"Bellek: {start_mem:.1f} MB -> {end_mem:.1f} MB (%{(1 - end_mem / start_mem) * 100:.1f} tasarruf)")
    return df


def eval_binary(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """S6E11 ana metriği (ROC AUC) + dengesiz hedef destek metriği (AP) [K6]."""
    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "ap": float(average_precision_score(y_true, y_prob)),
    }


def save_oof_and_preds(name: str, oof: np.ndarray, preds: np.ndarray) -> None:
    """Standart Deotte adlandırmasıyla OOF ve test tahminlerini diske yazar [D2][D4]."""
    oof_path = OOF_DIR / f"train_oof_{name}.npy"
    pred_path = PREDS_DIR / f"test_preds_{name}.npy"
    np.save(oof_path, oof.astype(np.float64))
    np.save(pred_path, preds.astype(np.float64))
    print(f"Kaydedildi: {oof_path.name} ve {pred_path.name}")


def save_submission(name: str, test_ids: pd.Series, preds: np.ndarray, target_col: str = "is_fraud") -> Path:
    """Gönderim dosyasını oluşturur ve temel sağlık kontrollerini yapar."""
    assert len(test_ids) == len(preds), "ID ve tahmin uzunlukları uyuşmuyor!"
    assert not np.isnan(preds).any(), "Tahminlerde NaN var!"
    assert np.isfinite(preds).all(), "Tahminlerde Inf var!"
    sub = pd.DataFrame({"id": test_ids.values, target_col: preds})
    out_path = SUB_DIR / f"sub_{name}.csv"
    sub.to_csv(out_path, index=False)
    print(f"Submission yazıldı: {out_path} | şekil={sub.shape} | min={preds.min():.6f}, mean={preds.mean():.6f}, max={preds.max():.6f}")
    return out_path
