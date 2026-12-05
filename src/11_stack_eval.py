"""Adım 8 (Ön Değerlendirme): Deotte 2026 Logit + L2 LogReg Stacker (Mevcut Tüm OOF Havuzu) [D4]."""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from utils import (
    DATA_DIR, FOLDS_DIR, OOF_DIR, PREDS_DIR, eval_binary, save_submission
)


def safe_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-15, 1.0 - 1e-15)
    return np.clip(np.log(pc / (1.0 - pc)), -30.0, 30.0)


def run_stack(names, Xo, Xt, y, folds, C=0.01):
    oof = np.zeros(len(y), dtype=np.float64)
    pred = np.zeros(len(Xt), dtype=np.float64)
    coef_acc = np.zeros(len(names), dtype=np.float64)
    for k in range(5):
        tr_i = folds != k
        va_i = folds == k
        sc = StandardScaler().fit(Xo[tr_i])
        m = LogisticRegression(C=C, max_iter=3000, solver="lbfgs")
        m.fit(sc.transform(Xo[tr_i]), y[tr_i])
        oof[va_i] = m.predict_proba(sc.transform(Xo[va_i]))[:, 1]
        pred += m.predict_proba(sc.transform(Xt))[:, 1] / 5.0
        coef_acc += m.coef_.ravel() / 5.0
    return oof, pred, eval_binary(y, oof), coef_acc


def main():
    train = pd.read_csv(DATA_DIR / "train.csv", usecols=["is_fraud"])
    test = pd.read_csv(DATA_DIR / "test.csv", usecols=["id"])
    y = train["is_fraud"].astype(int).values
    folds = np.load(FOLDS_DIR / "folds.npy")

    oof_files = sorted(OOF_DIR.glob("train_oof_*.npy"))
    names, oofs, preds = [], [], []
    print(f"Toplam bulunan OOF dosyası: {len(oof_files)}\n")
    rows = []
    for p in oof_files:
        name = p.name[len("train_oof_"):-4]
        pred_p = PREDS_DIR / f"test_preds_{name}.npy"
        if not pred_p.exists():
            continue
        o = np.load(p)
        pr = np.load(pred_p)
        m = eval_binary(y, o)
        names.append(name)
        oofs.append(o)
        preds.append(pr)
        rows.append((name, m["auc"], m["ap"]))

    df_m = pd.DataFrame(rows, columns=["model", "OOF_AUC", "OOF_AP"]).sort_values("OOF_AUC", ascending=False)
    print("En iyi 12 tekil model:")
    print(df_m.head(12).to_string(index=False))

    Xo_all = np.column_stack([safe_logit(o) for o in oofs])
    Xt_all = np.column_stack([safe_logit(pr) for pr in preds])

    print("\n" + "=" * 72)
    print("DEOTTE 2026 LOGIT + L2 LOGREG STACKER — TÜM HAVUZ")
    print("=" * 72)
    best_auc, best_pred, best_tag = 0.0, None, None
    for C in (1.0, 0.1, 0.01, 0.003, 0.001):
        so, sp, sm, coef = run_stack(names, Xo_all, Xt_all, y, folds, C=C)
        print(f"  Tümü ({len(names):2d} model) | C={C:<6} -> OOF AUC = {sm['auc']:.6f} | AP = {sm['ap']:.6f}")
        if sm["auc"] > best_auc:
            best_auc, best_pred, best_tag = sm["auc"], sp, f"stack_all_C{str(C).replace('.','')}"
            best_coef = coef

    # Sadece güçlü modeller (OOF AUC >= 0.9495) alt kümesi testi
    strong_idx = [i for i, (_, auc, _) in enumerate(rows) if auc >= 0.9495]
    strong_names = [names[i] for i in strong_idx]
    print(f"\nGüçlü alt küme (AUC >= 0.9495, {len(strong_names)} model):")
    for C in (1.0, 0.1, 0.01, 0.003, 0.001):
        so, sp, sm, coef = run_stack(strong_names, Xo_all[:, strong_idx], Xt_all[:, strong_idx], y, folds, C=C)
        print(f"  Güçlü ({len(strong_names):2d} model) | C={C:<6} -> OOF AUC = {sm['auc']:.6f} | AP = {sm['ap']:.6f}")
        if sm["auc"] > best_auc:
            best_auc, best_pred, best_tag = sm["auc"], sp, f"stack_strong_C{str(C).replace('.','')}"
            best_coef = coef
            best_names_for_coef = strong_names
    else:
        if "best_names_for_coef" not in locals():
            best_names_for_coef = names

    print(f"\n==> EN İYİ STACK: {best_tag} | OOF AUC = {best_auc:.6f}")
    top_c = sorted(zip(best_names_for_coef, best_coef), key=lambda z: -abs(z[1]))[:10]
    print("En büyük 10 katsayı (standartlaştırılmış logit girdisi):", [(n, round(float(c), 3)) for n, c in top_c])


if __name__ == "__main__":
    main()
