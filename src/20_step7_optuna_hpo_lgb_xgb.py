"""Adım 7: Optuna TPE HPO [K9] — LightGBM ve XGBoost (Budanmış Token27 Çekirdeği).
Kurallar:
  - 27 Token TE 5 kat için 1 kez RAM'e önbelleklenir (sıfır tekrar hesap).
  - Optuna TPE (18 deneme LGBM + 15 deneme XGBoost), hızlı 2-kat (Kat 0 + Kat 4) tarama yapar.
  - En iyi konfigürasyonlar TAM 5-KAT CV (early_stopping=200) ile eğitilip oof/ ve preds/'e kaydedilir.
"""
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
import optuna
from sklearn.metrics import roc_auc_score
from utils import (
    DATA_DIR, FOLDS_DIR, seed_everything, eval_binary, save_oof_and_preds
)
from features_token27 import build_token27_keys, compute_fold_nested_te

optuna.logging.set_verbosity(optuna.logging.WARNING)

# Adım 6 OOF Permütasyon Denetiminden çıkan budama listeleri [FS]
DROP_PERM_LE0 = [
    "time_of_day_hour", "te_frac_velocity_score", "day_of_week",
    "distance_from_home_km", "te_div100_account_balance_usd", "te_int_distance_from_home_km",
]
DROP_BOT10 = DROP_PERM_LE0 + [
    "card_age_months", "account_balance_usd",
    "te_frac_merchant_risk_score", "te_account_balance_usd",
]


def get_keep_cols(all_cols, feat_set):
    if feat_set == "pruned41":
        drop = set(DROP_BOT10)
    elif feat_set == "pruned45":
        drop = set(DROP_PERM_LE0)
    else:
        drop = set()
    return [c for c in all_cols if c not in drop]


def main():
    seed_everything(42)
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    orig = pd.read_csv(DATA_DIR / "credit_card_fraud_2026.csv")
    folds = np.load(FOLDS_DIR / "folds.npy")

    y = train["is_fraud"].astype(int).values
    features = [c for c in train.columns if c not in ("id", "is_fraud")]
    cat_cols = [c for c in features if train[c].dtype == "object"]

    X_base = train[features].copy()
    Xt_base = test[features].copy()
    for c in cat_cols:
        X_base[c] = X_base[c].astype("category")
        Xt_base[c] = pd.Categorical(Xt_base[c], categories=X_base[c].cat.categories)

    print("1) 27 Token TE 5 kat verisi RAM'e hazırlanıyor...", flush=True)
    t0 = time.time()
    k_tr = build_token27_keys(train, orig)
    k_te = build_token27_keys(test, orig)
    folds_data = []
    for k in range(5):
        tr_i = np.where(folds != k)[0]
        va_i = np.where(folds == k)[0]
        tr_te, va_te, te_te = compute_fold_nested_te(k_tr, k_te, y, tr_i, va_i, smooth=20.0, seed=42 + k)
        folds_data.append({
            "tr_i": tr_i, "va_i": va_i,
            "X_tr": pd.concat([X_base.iloc[tr_i].reset_index(drop=True), tr_te], axis=1),
            "X_va": pd.concat([X_base.iloc[va_i].reset_index(drop=True), va_te], axis=1),
            "X_te": pd.concat([Xt_base.reset_index(drop=True), te_te], axis=1),
        })
    all_cols = list(folds_data[0]["X_tr"].columns)
    print(f"   Hazır ({len(all_cols)} sütun) | {time.time()-t0:.1f}s", flush=True)

    SEARCH_FOLDS = [0, 4]  # Dengeli + en zor kat (2.5x hızlı tarama, 5 katta son doğrulama)

    # =========================================================================
    # BÖLÜM 1: LIGHTGBM OPTUNA TPE (18 DENEME) [K9]
    # =========================================================================
    print("\n=== BÖLÜM 1: LIGHTGBM OPTUNA TPE HPO (18 Deneme, Kat 0+4) ===", flush=True)

    def lgb_objective(trial):
        feat_set = trial.suggest_categorical("feat_set", ["full51", "pruned45", "pruned41"])
        keep = get_keep_cols(all_cols, feat_set)
        max_depth = trial.suggest_categorical("max_depth", [2, 3])
        num_leaves = 4 if max_depth == 2 else trial.suggest_int("num_leaves", 5, 8)
        params = dict(
            objective="binary",
            metric="auc",
            learning_rate=trial.suggest_float("learning_rate", 0.025, 0.07, log=True),
            max_depth=max_depth,
            num_leaves=num_leaves,
            min_child_samples=trial.suggest_int("min_child_samples", 20, 250),
            subsample=trial.suggest_float("subsample", 0.65, 0.95),
            subsample_freq=1,
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.55, 0.95),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 15.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
            max_bin=trial.suggest_categorical("max_bin", [255, 511]),
            n_jobs=-1,
            verbose=-1,
        )
        aucs = []
        for k in SEARCH_FOLDS:
            fd = folds_data[k]
            dtr = lgb.Dataset(fd["X_tr"][keep], label=y[fd["tr_i"]])
            dva = lgb.Dataset(fd["X_va"][keep], label=y[fd["va_i"]], reference=dtr)
            bst = lgb.train(
                dict(params, seed=42 + k), dtr, num_boost_round=5000,
                valid_sets=[dva], callbacks=[lgb.early_stopping(150, verbose=False)],
            )
            p_va = bst.predict(fd["X_va"][keep], num_iteration=bst.best_iteration)
            aucs.append(roc_auc_score(y[fd["va_i"]], p_va))
        mean_auc = float(np.mean(aucs))
        print(
            f"  [LGB Trial {trial.number:02d}] 2-Fold AUC={mean_auc:.6f} | feat={feat_set} "
            f"d={max_depth} l={num_leaves} lr={params['learning_rate']:.3f} mcs={params['min_child_samples']} "
            f"cs={params['colsample_bytree']:.2f} ss={params['subsample']:.2f} "
            f"a={params['reg_alpha']:.2f} lam={params['reg_lambda']:.2f} bin={params['max_bin']}",
            flush=True,
        )
        return mean_auc

    study_lgb = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=6),
    )
    # Bilinen iyi baz konfigürasyonları başlangıç noktası olarak ekle
    study_lgb.enqueue_trial({
        "feat_set": "pruned41", "max_depth": 2, "learning_rate": 0.05,
        "min_child_samples": 50, "subsample": 0.8, "colsample_bytree": 0.8,
        "reg_alpha": 0.01, "reg_lambda": 0.1, "max_bin": 255,
    })
    study_lgb.enqueue_trial({
        "feat_set": "pruned45", "max_depth": 2, "learning_rate": 0.04,
        "min_child_samples": 100, "subsample": 0.8, "colsample_bytree": 0.7,
        "reg_alpha": 1.0, "reg_lambda": 5.0, "max_bin": 255,
    })
    study_lgb.optimize(lgb_objective, n_trials=18)

    bp_lgb = study_lgb.best_params
    print(f"\n>>> LGBM EN İYİ 2-KAT AUC = {study_lgb.best_value:.6f} | params = {bp_lgb}", flush=True)

    # En iyi LGBM'i TAM 5-KAT CV (2-seed ortalamalı, early_stopping=200) ile eğit ve kaydet!
    print("\n--- En İyi LGBM Tam 5-Kat CV (2-Seed) ---", flush=True)
    keep_lgb = get_keep_cols(all_cols, bp_lgb["feat_set"])
    lgb_final_params = dict(
        objective="binary", metric="auc",
        learning_rate=bp_lgb["learning_rate"],
        max_depth=bp_lgb["max_depth"],
        num_leaves=4 if bp_lgb["max_depth"] == 2 else bp_lgb["num_leaves"],
        min_child_samples=bp_lgb["min_child_samples"],
        subsample=bp_lgb["subsample"], subsample_freq=1,
        colsample_bytree=bp_lgb["colsample_bytree"],
        reg_alpha=bp_lgb["reg_alpha"], reg_lambda=bp_lgb["reg_lambda"],
        max_bin=bp_lgb["max_bin"],
        n_jobs=-1, verbose=-1,
    )
    oof_lgb = np.zeros(len(y), dtype=np.float64)
    pred_lgb = np.zeros(len(test), dtype=np.float64)
    SEEDS_LGB = [42, 2026]
    t_l = time.time()
    for k in range(5):
        fd = folds_data[k]
        dtr = lgb.Dataset(fd["X_tr"][keep_lgb], label=y[fd["tr_i"]])
        dva = lgb.Dataset(fd["X_va"][keep_lgb], label=y[fd["va_i"]], reference=dtr)
        for s in SEEDS_LGB:
            bst = lgb.train(
                dict(lgb_final_params, seed=s + k), dtr, num_boost_round=7000,
                valid_sets=[dva], callbacks=[lgb.early_stopping(200, verbose=False)],
            )
            oof_lgb[fd["va_i"]] += bst.predict(fd["X_va"][keep_lgb], num_iteration=bst.best_iteration) / len(SEEDS_LGB)
            pred_lgb += bst.predict(fd["X_te"][keep_lgb], num_iteration=bst.best_iteration) / (5.0 * len(SEEDS_LGB))
        print(f"  LGBM-HPO Kat {k}: AUC={roc_auc_score(y[fd['va_i']], oof_lgb[fd['va_i']]):.6f}", flush=True)
    ml = eval_binary(y, oof_lgb)
    print(f"--> [lgb_s7_optuna_v1] 5-Fold OOF AUC={ml['auc']:.6f} | AP={ml['ap']:.6f} | {time.time()-t_l:.1f}s", flush=True)
    save_oof_and_preds("lgb_s7_optuna_v1", oof_lgb, pred_lgb)

    # =========================================================================
    # BÖLÜM 2: XGBOOST OPTUNA TPE (14 DENEME) [K9]
    # =========================================================================
    print("\n=== BÖLÜM 2: XGBOOST OPTUNA TPE HPO (14 Deneme, Kat 0+4) ===", flush=True)

    def xgb_objective(trial):
        feat_set = trial.suggest_categorical("feat_set", ["full51", "pruned45", "pruned41"])
        keep = get_keep_cols(all_cols, feat_set)
        max_depth = trial.suggest_categorical("max_depth", [2, 3])
        params = dict(
            objective="binary:logistic",
            eval_metric="auc",
            tree_method="hist",
            enable_categorical=True,
            n_estimators=5000,
            early_stopping_rounds=150,
            learning_rate=trial.suggest_float("learning_rate", 0.025, 0.07, log=True),
            max_depth=max_depth,
            min_child_weight=trial.suggest_float("min_child_weight", 3.0, 80.0, log=True),
            subsample=trial.suggest_float("subsample", 0.65, 0.95),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.55, 0.95),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 15.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 0.5, 40.0, log=True),
            max_bin=trial.suggest_categorical("max_bin", [255, 512, 1024]),
            n_jobs=-1,
        )
        aucs = []
        for k in SEARCH_FOLDS:
            fd = folds_data[k]
            m = xgb.XGBClassifier(**params, random_state=42 + k)
            m.fit(
                fd["X_tr"][keep], y[fd["tr_i"]],
                eval_set=[(fd["X_va"][keep], y[fd["va_i"]])],
                verbose=False,
            )
            p_va = m.predict_proba(fd["X_va"][keep])[:, 1]
            aucs.append(roc_auc_score(y[fd["va_i"]], p_va))
        mean_auc = float(np.mean(aucs))
        print(
            f"  [XGB Trial {trial.number:02d}] 2-Fold AUC={mean_auc:.6f} | feat={feat_set} "
            f"d={max_depth} lr={params['learning_rate']:.3f} mcw={params['min_child_weight']:.1f} "
            f"cs={params['colsample_bytree']:.2f} ss={params['subsample']:.2f} "
            f"a={params['reg_alpha']:.2f} lam={params['reg_lambda']:.2f} bin={params['max_bin']}",
            flush=True,
        )
        return mean_auc

    study_xgb = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=100, n_startup_trials=5),
    )
    study_xgb.enqueue_trial({
        "feat_set": "pruned41", "max_depth": 2, "learning_rate": 0.04,
        "min_child_weight": 15.0, "subsample": 0.8, "colsample_bytree": 0.8,
        "reg_alpha": 0.1, "reg_lambda": 3.0, "max_bin": 512,
    })
    study_xgb.optimize(xgb_objective, n_trials=14)

    bp_xgb = study_xgb.best_params
    print(f"\n>>> XGBOOST EN İYİ 2-KAT AUC = {study_xgb.best_value:.6f} | params = {bp_xgb}", flush=True)

    # En iyi XGBoost'u TAM 5-KAT CV (2-seed ortalamalı, early_stopping=200) ile eğit ve kaydet!
    print("\n--- En İyi XGBoost Tam 5-Kat CV (2-Seed) ---", flush=True)
    keep_xgb = get_keep_cols(all_cols, bp_xgb["feat_set"])
    xgb_final_params = dict(
        objective="binary:logistic", eval_metric="auc",
        tree_method="hist", enable_categorical=True,
        n_estimators=7000, early_stopping_rounds=200,
        learning_rate=bp_xgb["learning_rate"],
        max_depth=bp_xgb["max_depth"],
        min_child_weight=bp_xgb["min_child_weight"],
        subsample=bp_xgb["subsample"],
        colsample_bytree=bp_xgb["colsample_bytree"],
        reg_alpha=bp_xgb["reg_alpha"],
        reg_lambda=bp_xgb["reg_lambda"],
        max_bin=bp_xgb["max_bin"],
        n_jobs=-1,
    )
    oof_xgb = np.zeros(len(y), dtype=np.float64)
    pred_xgb = np.zeros(len(test), dtype=np.float64)
    SEEDS_XGB = [42, 2026]
    t_x = time.time()
    for k in range(5):
        fd = folds_data[k]
        for s in SEEDS_XGB:
            m = xgb.XGBClassifier(**xgb_final_params, random_state=s + k)
            m.fit(
                fd["X_tr"][keep_xgb], y[fd["tr_i"]],
                eval_set=[(fd["X_va"][keep_xgb], y[fd["va_i"]])],
                verbose=False,
            )
            oof_xgb[fd["va_i"]] += m.predict_proba(fd["X_va"][keep_xgb])[:, 1] / len(SEEDS_XGB)
            pred_xgb += m.predict_proba(fd["X_te"][keep_xgb])[:, 1] / (5.0 * len(SEEDS_XGB))
        print(f"  XGB-HPO Kat {k}: AUC={roc_auc_score(y[fd['va_i']], oof_xgb[fd['va_i']]):.6f}", flush=True)
    mx = eval_binary(y, oof_xgb)
    print(f"--> [xgb_s7_optuna_v1] 5-Fold OOF AUC={mx['auc']:.6f} | AP={mx['ap']:.6f} | {time.time()-t_x:.1f}s", flush=True)
    save_oof_and_preds("xgb_s7_optuna_v1", oof_xgb, pred_xgb)

    # En iyi parametreleri JSON olarak kaydet (Damıtma v2 ve 10-Fold doğrudan kullansın!)
    import json
    with open(DATA_DIR.parent / "best_hpo_params.json", "w", encoding="utf-8") as f:
        json.dump({"lgb": bp_lgb, "xgb": bp_xgb, "lgb_cv": ml, "xgb_cv": mx}, f, indent=2)
    print("En iyi HPO parametreleri best_hpo_params.json dosyasına kaydedildi!", flush=True)


if __name__ == "__main__":
    main()
