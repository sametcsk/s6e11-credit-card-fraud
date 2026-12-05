"""Adım 2: Kapsamlı EDA, Adversarial Validation ve Sentetik-Orijinal Adli Bilişim."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from utils import DATA_DIR


def load_original_if_exists() -> pd.DataFrame | None:
    for cand in sorted(DATA_DIR.glob("*.csv")):
        if cand.name not in ("train.csv", "test.csv", "sample_submission.csv"):
            print(f"Orijinal veri adayı bulundu: {cand.name}")
            return pd.read_csv(cand)
    return None


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    orig = load_original_if_exists()

    target_col = "is_fraud" if "is_fraud" in train.columns else train.columns[-1]
    id_col = "id" if "id" in train.columns else None
    features = [c for c in train.columns if c not in (target_col, id_col)]

    print("\n" + "=" * 70)
    print("1) GENEL BAKIŞ")
    print("=" * 70)
    print(f"Train: {train.shape} | Test: {test.shape}")
    if orig is not None:
        print(f"Orijinal: {orig.shape} | Orijinal sütunlar: {list(orig.columns)}")
    print(f"Hedef '{target_col}' dağılımı:\n{train[target_col].value_counts(dropna=False)}")
    print(f"Pozitif oran: {train[target_col].mean():.6f} (%{train[target_col].mean() * 100:.3f})")

    print("\n" + "=" * 70)
    print("2) DEĞİŞKEN ÖZETİ (TİP, EKSİK, KARDİNALİTE, ÇARPIKLIK, TEST YENİ ETİKET)")
    print("=" * 70)
    rows = []
    for c in features:
        s_tr, s_te = train[c], test[c]
        na_tr = s_tr.isna().mean()
        na_te = s_te.isna().mean()
        nunique_tr = s_tr.nunique(dropna=True)
        nunique_te = s_te.nunique(dropna=True)
        is_num = pd.api.types.is_numeric_dtype(s_tr) and not pd.api.types.is_bool_dtype(s_tr)
        skew = float(s_tr.skew()) if is_num and nunique_tr > 2 else np.nan
        # Sabit / yarı-sabit kontrolü [FS §3]
        top_freq = float(s_tr.value_counts(normalize=True, dropna=False).iloc[0])
        # Testte görülmemiş değer sayısı [FE §4.2, §8.4]
        unseen = len(set(s_te.dropna().unique()) - set(s_tr.dropna().unique()))
        # Eksiklik hedefle ilişkili mi? (MNAR) [FE §4.1]
        na_tgt_diff = np.nan
        if na_tr > 0:
            na_tgt_diff = float(train.loc[s_tr.isna(), target_col].mean() - train.loc[s_tr.notna(), target_col].mean())
        rows.append({
            "col": c, "dtype": str(s_tr.dtype),
            "na_tr%": round(na_tr * 100, 2), "na_te%": round(na_te * 100, 2),
            "na_tgt_diff": round(na_tgt_diff, 4) if not np.isnan(na_tgt_diff) else None,
            "nuniq_tr": nunique_tr, "nuniq_te": nunique_te, "unseen_te": unseen,
            "top_freq%": round(top_freq * 100, 1),
            "skew": round(skew, 2) if not np.isnan(skew) else None,
        })
    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False))

    # Kopya sütun kontrolü [FS §3.3]
    dup_pairs = []
    for i, c1 in enumerate(features):
        for c2 in features[i + 1:]:
            if train[c1].equals(train[c2]):
                dup_pairs.append((c1, c2))
    print(f"\nBirebir kopya sütun çiftleri: {dup_pairs}")

    # Nadir etiket (< %1 ve < %5) + yüksek korelasyon [FE §4.3, FS §4]
    cat_cols = [c for c in features if train[c].dtype == "object" or str(train[c].dtype) == "category"]
    num_cols = [c for c in features if c not in cat_cols]
    print(f"\nKategorik ({len(cat_cols)}): {cat_cols}")
    print(f"Sayısal/Bool ({len(num_cols)}): {num_cols}")
    for c in cat_cols:
        vc = train[c].value_counts(normalize=True)
        rare_1 = int((vc < 0.01).sum())
        rare_5 = int((vc < 0.05).sum())
        print(f"  {c}: {len(vc)} kategori | <1%: {rare_1}, <5%: {rare_5} | ilk 5: {vc.head(5).round(3).to_dict()}")

    if len(num_cols) > 1:
        corr = train[num_cols].corr().abs()
        high_corr = []
        for i, c1 in enumerate(num_cols):
            for c2 in num_cols[i + 1:]:
                v = corr.loc[c1, c2]
                if pd.notna(v) and v >= 0.8:
                    high_corr.append((c1, c2, round(float(v), 4)))
        print(f"\nYüksek korelasyonlu sayısal çiftler (|r| >= 0.80): {high_corr}")

    # ID-hedef ve satır sırası sızıntı kontrolü [K1][K7]
    if id_col is not None:
        id_auc = roc_auc_score(train[target_col], train[id_col])
        print(f"\nID -> Hedef tek başına ROC AUC: {id_auc:.5f} (0.50'den uzaksa sıra/zaman sinyali!)")

    print("\n" + "=" * 70)
    print("3) ADVERSARIAL VALIDATION (Train=0 vs Test=1, ID HARİÇ) [K7]")
    print("=" * 70)
    # 700k + 300k = 1M satır; hız için 100k + 100k dengeli örneklemle LightGBM
    n_sample = min(100_000, len(train), len(test))
    X_adv = pd.concat([
        train[features].sample(n_sample, random_state=42),
        test[features].sample(n_sample, random_state=42),
    ], ignore_index=True)
    y_adv = np.r_[np.zeros(n_sample, dtype=int), np.ones(n_sample, dtype=int)]
    for c in cat_cols:
        X_adv[c] = X_adv[c].astype("category")

    adv_model = lgb.LGBMClassifier(
        n_estimators=200, learning_rate=0.05, num_leaves=31,
        subsample_for_bin=100_000, colsample_bytree=0.8,
        n_jobs=-1, random_state=42, verbose=-1
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    p_adv = cross_val_predict(adv_model, X_adv, y_adv, cv=cv, method="predict_proba")[:, 1]
    adv_auc = roc_auc_score(y_adv, p_adv)
    adv_model.fit(X_adv, y_adv)
    imp = pd.Series(adv_model.booster_.feature_importance(importance_type="gain"), index=features).sort_values(ascending=False)
    print(f"Adversarial ROC AUC = {adv_auc:.5f}  (~0.50: aynı dağılım, >=0.80: ALARM)")
    print("En ayırt edici 5 sütun (gain):", imp.head(5).round(1).to_dict())

    if orig is not None:
        print("\n" + "=" * 70)
        print("4) SENTETİK vs ORİJİNAL ADLİ BİLİŞİM [D3]")
        print("=" * 70)
        common_cols = [c for c in features if c in orig.columns]
        print(f"Ortak özellik sayısı: {len(common_cols)} / {len(features)}")
        missing_in_orig = [c for c in features if c not in orig.columns]
        if missing_in_orig:
            print(f"Orijinalde olmayan (veya adı farklı) sütunlar: {missing_in_orig}")
        for c in common_cols:
            tr_vals = set(train[c].dropna().unique())
            or_vals = set(orig[c].dropna().unique())
            overlap = len(tr_vals & or_vals) / max(len(tr_vals), 1)
            in_orig_row_pct = train[c].isin(or_vals).mean() * 100
            print(f"  {c:28s} | uniq(tr/orig)={len(tr_vals):7d}/{len(or_vals):7d} | train satırlarının %{in_orig_row_pct:5.1f}'i orijinal değerde")


if __name__ == "__main__":
    main()
