"""Adım 2.5: Hedef Analizi (Onodera kuralı [K9]), Tek Değişkenli AUC [FS §6] ve Etkileşim Testi [D3]."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from utils import DATA_DIR, FOLDS_DIR


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    folds = np.load(FOLDS_DIR / "folds.npy")
    y = train["is_fraud"].astype(int).values
    base_rate = y.mean()
    features = [c for c in train.columns if c not in ("id", "is_fraud")]
    cat_cols = [c for c in features if train[c].dtype == "object"]
    bool_cols = [c for c in features if train[c].dtype == "bool"]
    num_cols = [c for c in features if c not in cat_cols and c not in bool_cols]

    print("=" * 72)
    print(f"1) RİSK BAYRAKLARI (BOOL) -> FRAUD ORANI VE LIFT (Taban oran: %{base_rate*100:.3f})")
    print("=" * 72)
    for c in bool_cols:
        g = train.groupby(c)["is_fraud"].agg(["count", "mean"])
        r_false = g.loc[False, "mean"] if False in g.index else np.nan
        r_true = g.loc[True, "mean"] if True in g.index else np.nan
        n_true = int(g.loc[True, "count"]) if True in g.index else 0
        lift = r_true / base_rate if pd.notna(r_true) else np.nan
        print(f"  {c:30s} | True sayısı: {n_true:6,d} | False: %{r_false*100:5.2f} -> True: %{r_true*100:6.2f} | Lift: {lift:5.2f}x")

    print("\n" + "=" * 72)
    print("2) SAYISAL ÖZELLİKLER: ÖZET + TEK DEĞİŞKENLİ ROC AUC [FS §6]")
    print("=" * 72)
    num_rows = []
    for c in num_cols:
        s = train[c]
        raw_auc = roc_auc_score(y, s)
        direction = "+" if raw_auc >= 0.5 else "-"
        auc_abs = max(raw_auc, 1.0 - raw_auc)
        # Ondalık yapı kontrolü [D3]
        if pd.api.types.is_float_dtype(s):
            frac = np.abs(s - np.round(s))
            pct_int = float((frac < 1e-9).mean() * 100)
        else:
            pct_int = 100.0
        num_rows.append({
            "col": c, "uni_AUC": round(auc_abs, 5), "yön": direction,
            "min": round(float(s.min()), 2), "medyan": round(float(s.median()), 2),
            "p99": round(float(s.quantile(0.99)), 2), "max": round(float(s.max()), 2),
            "tam_sayı%": round(pct_int, 1)
        })
    print(pd.DataFrame(num_rows).sort_values("uni_AUC", ascending=False).to_string(index=False))

    print("\n" + "=" * 72)
    print("3) KATEGORİK ÖZELLİKLER -> KATEGORİ BAZLI FRAUD ORANI")
    print("=" * 72)
    for c in cat_cols:
        g = train.groupby(c)["is_fraud"].agg(["count", "mean"]).sort_values("mean", ascending=False)
        g["fraud%"] = (g["mean"] * 100).round(2)
        g["lift"] = (g["mean"] / base_rate).round(2)
        print(f"\n  [{c}]")
        print(g[["count", "fraud%", "lift"]].to_string())

    print("\n" + "=" * 72)
    print("4) ETKİLEŞİM DERİNLİĞİ TESTİ (Deotte [D3]: max_depth=1 vs 2 vs 4 vs 6)")
    print("   Kat 0 doğrulama setinde hızlı tarama: max_depth=1 en iyiyse etkileşim az!")
    print("=" * 72)
    X = train[features].copy()
    for c in cat_cols:
        X[c] = X[c].astype("category")
    tr_idx = folds != 0
    va_idx = folds == 0
    for depth in (1, 2, 4, 6, 8):
        leaves = min(2**depth, 63)
        m = lgb.LGBMClassifier(
            n_estimators=1500, learning_rate=0.05,
            max_depth=depth, num_leaves=leaves,
            colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
            n_jobs=-1, random_state=42, verbose=-1
        )
        m.fit(
            X.iloc[tr_idx], y[tr_idx],
            eval_set=[(X.iloc[va_idx], y[va_idx])],
            callbacks=[lgb.early_stopping(50, verbose=False)]
        )
        p = m.predict_proba(X.iloc[va_idx])[:, 1]
        print(f"  max_depth={depth} (num_leaves={leaves:2d}) -> Kat-0 AUC = {roc_auc_score(y[va_idx], p):.6f} | best_iter={m.best_iteration_}")


if __name__ == "__main__":
    main()
