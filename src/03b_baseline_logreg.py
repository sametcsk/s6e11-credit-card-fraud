"""Adım 3C: Doğrusal Baseline (Lojistik Regresyon — Modele Göre Ön İşleme: log1p + Scale + OHE) [FE Ek A][K8]."""
import time
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from utils import (
    DATA_DIR, FOLDS_DIR, OOF_DIR, seed_everything, eval_binary, save_oof_and_preds
)


def main():
    t0 = time.time()
    seed_everything(42)
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    folds = np.load(FOLDS_DIR / "folds.npy")

    y = train["is_fraud"].astype(int).values
    features = [c for c in train.columns if c not in ("id", "is_fraud")]
    cat_cols = [c for c in features if train[c].dtype == "object"]
    bool_cols = [c for c in features if train[c].dtype == "bool"]
    # Çarpık sayısallar (Adım 2 EDA'dan: skew > 1.0 ve pozitif/sıfır) [FE §11]
    skew_cols = [
        "amount_usd", "account_balance_usd", "hours_since_last_txn",
        "distance_from_home_km", "cvv_retry_count", "prior_disputes"
    ]
    other_num_cols = [c for c in features if c not in cat_cols and c not in bool_cols and c not in skew_cols]

    X = train[features].copy()
    X_test = test[features].copy()
    for c in bool_cols:
        X[c] = X[c].astype(np.float32)
        X_test[c] = X_test[c].astype(np.float32)

    # Döngüsel sin/cos eklemeden önce saf doğrusal baseline [FE §15'i sonra tek değişiklikle test edeceğiz]
    pre = ColumnTransformer([
        ("skew_num", Pipeline([
            ("log1p", FunctionTransformer(lambda a: np.log1p(np.maximum(a, 0)))),
            ("scaler", StandardScaler()),
        ]), skew_cols),
        ("other_num", StandardScaler(), other_num_cols),
        ("bools", "passthrough", bool_cols),
        ("cats", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), cat_cols),
    ])

    oof = np.zeros(len(X), dtype=np.float64)
    preds = np.zeros(len(X_test), dtype=np.float64)
    fold_aucs = []

    for k in range(5):
        tr_idx = folds != k
        va_idx = folds == k
        # Her şey eğitim katında fit edilir — sıfır sızıntı [FE §19][K7]
        pipe = Pipeline([
            ("pre", pre),
            ("clf", LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")),
        ])
        pipe.fit(X.iloc[tr_idx], y[tr_idx])
        oof[va_idx] = pipe.predict_proba(X.iloc[va_idx])[:, 1]
        preds += pipe.predict_proba(X_test)[:, 1] / 5.0
        m = eval_binary(y[va_idx], oof[va_idx])
        fold_aucs.append(m["auc"])
        print(f"  Kat {k}: AUC = {m['auc']:.6f}")

    overall = eval_binary(y, oof)
    print(f"--> LogReg Baseline 5-Fold OOF AUC = {overall['auc']:.6f} | OOF AP = {overall['ap']:.6f} | süre = {time.time()-t0:.1f} sn")
    save_oof_and_preds("logreg_base_v1", oof, preds)

    # LightGBM baseline ile korelasyon kontrolü [D4]
    lgb_oof_path = OOF_DIR / "train_oof_lgb_base_v1.npy"
    if lgb_oof_path.exists():
        lgb_oof = np.load(lgb_oof_path)
        corr = float(np.corrcoef(oof, lgb_oof)[0, 1])
        print(f"LogReg vs LightGBM OOF korelasyonu: {corr:.5f}")


if __name__ == "__main__":
    main()
