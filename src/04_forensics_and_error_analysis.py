"""Adım 2.6 + 3.5: Sentetik-Orijinal Adli Bilişim [D3] ve Baseline Hata Analizi [K7][K8]."""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from utils import DATA_DIR, OOF_DIR


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    orig = pd.read_csv(DATA_DIR / "credit_card_fraud_2026.csv")
    oof = np.load(OOF_DIR / "train_oof_lgb_shallow_v1_5seed.npy")

    features = [c for c in train.columns if c not in ("id", "is_fraud")]
    bool_cols = [c for c in features if train[c].dtype == "bool"]
    cat_cols = [c for c in features if train[c].dtype == "object"]
    num_cols = [c for c in features if c not in cat_cols and c not in bool_cols]

    print("=" * 74)
    print("1) ORİJİNAL VERİ SETİ (credit_card_fraud_2026.csv) GENEL BAKIŞ [D3]")
    print("=" * 74)
    print(f"Orijinal şekil: {orig.shape}")
    print(f"Orijinal sütunlar: {list(orig.columns)}")
    orig_only = [c for c in orig.columns if c not in train.columns]
    train_only = [c for c in features if c not in orig.columns]
    print(f"Sadece orijinalde olanlar: {orig_only}")
    print(f"Sadece train'de olanlar:   {train_only}")

    # Hedef sütunu bul
    orig_target = "is_fraud" if "is_fraud" in orig.columns else orig.columns[-1]
    print(f"Orijinal hedef '{orig_target}' dağılımı:\n{orig[orig_target].value_counts(dropna=False)}")
    print(f"Orijinal pozitif oranı: %{orig[orig_target].mean()*100:.3f} (Train: %{train['is_fraud'].mean()*100:.3f})")

    common = [c for c in features if c in orig.columns]
    print("\n" + "=" * 74)
    print("2) SENTETİK vs ORİJİNAL DEĞER ÖRTÜŞMESİ VE DAĞILIM KIYASI [D3]")
    print("=" * 74)
    rows = []
    for c in common:
        s_tr, s_or = train[c], orig[c]
        # Bool / int tip eşitleme (orig'de 0/1 gelmiş olabilir)
        if s_tr.dtype == "bool" and s_or.dtype != "bool":
            s_or_cmp = s_or.astype(bool)
        else:
            s_or_cmp = s_or
        tr_u = set(s_tr.dropna().unique())
        or_u = set(s_or_cmp.dropna().unique())
        pct_in_orig = float(s_tr.isin(or_u).mean() * 100)
        te_in_orig = float(test[c].isin(or_u).mean() * 100)
        tr_mean = float(s_tr.mean()) if c not in cat_cols else np.nan
        or_mean = float(s_or_cmp.mean()) if c not in cat_cols else np.nan
        tr_std = float(s_tr.std()) if c not in cat_cols else np.nan
        or_std = float(s_or_cmp.std()) if c not in cat_cols else np.nan
        rows.append({
            "col": c, "u_tr": len(tr_u), "u_orig": len(or_u),
            "tr_in_orig%": round(pct_in_orig, 1),
            "te_in_orig%": round(te_in_orig, 1),
            "mean_tr": round(tr_mean, 3) if pd.notna(tr_mean) else None,
            "mean_orig": round(or_mean, 3) if pd.notna(or_mean) else None,
            "std_tr": round(tr_std, 2) if pd.notna(tr_std) else None,
            "std_orig": round(or_std, 2) if pd.notna(or_std) else None,
        })
    print(pd.DataFrame(rows).to_string(index=False))

    # Orijinal veri üzerinde 5-fold derinlik testi [D3]
    print("\n" + "=" * 74)
    print("3) ORİJİNAL VERİDE SİNYAL KARMAŞIKLIĞI TESTİ (max_depth=1..6, 5-Fold) [D3]")
    print("=" * 74)
    Xo = orig[common].copy()
    yo = orig[orig_target].astype(int).values
    for c in cat_cols:
        if c in Xo.columns:
            Xo[c] = Xo[c].astype("category")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for depth in (1, 2, 4, 6):
        leaves = min(2**depth, 63)
        o_oof = np.zeros(len(Xo))
        for tr_i, va_i in skf.split(Xo, yo):
            m = lgb.LGBMClassifier(
                n_estimators=2000, learning_rate=0.03,
                max_depth=depth, num_leaves=leaves,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                n_jobs=-1, random_state=42, verbose=-1
            )
            m.fit(
                Xo.iloc[tr_i], yo[tr_i],
                eval_set=[(Xo.iloc[va_i], yo[va_i])],
                callbacks=[lgb.early_stopping(80, verbose=False)]
            )
            o_oof[va_i] = m.predict_proba(Xo.iloc[va_i])[:, 1]
        print(f"  Orijinal veri max_depth={depth} (leaves={leaves:2d}) -> 5-Fold AUC = {roc_auc_score(yo, o_oof):.6f}")

    # HATA ANALİZİ & NON-MONOTON ÖRÜNTÜLER [K7][K8]
    print("\n" + "=" * 74)
    print("4) BASELINE HATA ANALİZİ (lgb_shallow_v1_5seed: FN vs TP ve Risk Bayrağı Toplamı)")
    print("=" * 74)
    train["oof"] = oof
    train["risk_sum"] = train[bool_cols].sum(axis=1)
    print("\nRisk bayrağı toplamına (risk_sum) göre fraud oranı:")
    g_rs = train.groupby("risk_sum")["is_fraud"].agg(["count", "mean"])
    g_rs["fraud%"] = (g_rs["mean"] * 100).round(2)
    print(g_rs[["count", "fraud%"]].to_string())

    print("\nSaate (time_of_day_hour) göre fraud oranı (döngüsel/gece etkisi var mı?):")
    g_hr = train.groupby("time_of_day_hour")["is_fraud"].mean() * 100
    print(" ".join([f"{h:02d}h:{v:.2f}%" for h, v in g_hr.items()]))

    print("\nHaftanın gününe (day_of_week) göre fraud oranı:")
    g_dw = train.groupby("day_of_week")["is_fraud"].mean() * 100
    print(" ".join([f"g{d}:{v:.2f}%" for d, v in g_dw.items()]))

    print("\ncvv_retry_count ve prior_disputes kırılımı:")
    for c in ("cvv_retry_count", "prior_disputes", "txn_count_last_24h"):
        g = train.groupby(c)["is_fraud"].agg(["count", "mean"])
        g["fraud%"] = (g["mean"] * 100).round(2)
        print(f"  [{c}]: " + ", ".join([f"{k}:{row['fraud%']:.2f}%(n={int(row['count'])})" for k, row in g.iterrows()]))

    # En sert hatalar: FN (gerçek fraud ama oof < 0.02) vs TP (oof > 0.50) vs FP (y=0, oof > 0.50)
    fn = train[(train["is_fraud"] == 1) & (train["oof"] < 0.02)]
    tp = train[(train["is_fraud"] == 1) & (train["oof"] >= 0.50)]
    fp = train[(train["is_fraud"] == 0) & (train["oof"] >= 0.50)]
    tn = train[(train["is_fraud"] == 0) & (train["oof"] < 0.02)]
    print(f"\nHata grupları -> FN(y=1,p<0.02): {len(fn):,} | TP(y=1,p>=0.5): {len(tp):,} | FP(y=0,p>=0.5): {len(fp):,} | TN(y=0,p<0.02): {len(tn):,}")
    comp_cols = ["merchant_risk_score", "velocity_score", "cvv_retry_count", "customer_age",
                 "txn_count_last_24h", "hours_since_last_txn", "amount_usd", "account_balance_usd",
                 "distance_from_home_km", "prior_disputes", "risk_sum"]
    comp = pd.DataFrame({
        "TN_mean": tn[comp_cols].mean(),
        "FN_mean(kaçan!)": fn[comp_cols].mean(),
        "TP_mean": tp[comp_cols].mean(),
        "FP_mean(yanlış!)": fp[comp_cols].mean(),
    }).round(2)
    print("\nHata gruplarının ortalama profili:")
    print(comp.to_string())


if __name__ == "__main__":
    main()
