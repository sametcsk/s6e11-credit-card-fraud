"""Adım 8e: Doğrusal olmayan stacker — LightGBM, havuz üyeleri (probit-rank) + ham özellikler.

LR stack (v3) üyeleri tek ağırlıkla toplar; LGBM "hangi bölgede hangi üye güvenilir" etkileşimini öğrenebilir.
Üye seçimi 32 ile aynı filtre + kopya temizliği; sonra tam LR'de |katsayı|'ya göre en iyi TOPK üye.
(Seçim tam veride yapılan LR'ye dayanır: hafif seçim yanlılığı, LR katsayısı sıralaması sadece süzgeç.)
CV: SKF(5, seed=7) — v3 ile aynı bölme, böylece v3 OOF ile harman ağırlığı aynı katlarda ölçülür.
Erken durdurma: her katın train kısmından ayrılan %10 iç doğrulama (va hiç görülmez).
"""
import os, sys, time
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "data", "pool")
TOPK = int(sys.argv[1]) if len(sys.argv) > 1 else 60
tr_df = pd.read_csv(os.path.join(ROOT, "data", "train.csv")); te_df = pd.read_csv(os.path.join(ROOT, "data", "test.csv"))
y = tr_df.is_fraud.values.astype(int)
mem = pd.read_csv(os.path.join(P, "members.csv"))
BAD = ("p41", "pruned41", "super5", "stack3fam", "foldnorm", "v2_plus_v1", "distill_v2", "super_teacher_v2", "s8_")
ok = (mem.oof_auc.values >= 0.945) & ~np.array([n.startswith("own_") and any(b in n for b in BAD) for n in mem.name])
order = np.where(ok)[0][np.argsort(-mem.oof_auc.values[ok])]
R = np.load(os.path.join(P, "oof_rank.npy"), mmap_mode="r")
samp = np.sort(np.random.default_rng(0).choice(len(y), 120_000, replace=False))
S = ndtri(np.asarray(R[samp][:, order], dtype=np.float64)); S = (S - S.mean(0)) / S.std(0)
Cm = (S.T @ S) / len(samp); sel = []
for i in range(len(order)):
    if all(Cm[i, j] < 0.9995 for j in sel):
        sel.append(i)
cols = order[sel]
Xo = ndtri(np.asarray(R[:, cols], dtype=np.float64)); Xt = ndtri(np.load(os.path.join(P, "test_rank.npy"))[:, cols].astype(np.float64))
mu, sd = Xo.mean(0), Xo.std(0)
Zo, Zt = ((Xo - mu) / sd).astype(np.float32), ((Xt - mu) / sd).astype(np.float32)
del Xo, Xt
t = time.time()
coef = LogisticRegression(C=0.03, max_iter=400, tol=1e-5).fit(Zo, y).coef_.ravel()
top = np.argsort(-np.abs(coef))[:TOPK]
names = list(mem.name.values[cols][top])
print(f"kopyasız {len(cols)} -> TOPK {TOPK} ({time.time()-t:.0f}s)", flush=True)

RAW = [c for c in te_df.columns if c != "id" and pd.api.types.is_numeric_dtype(te_df[c])]
Fo = np.hstack([Zo[:, top], tr_df[RAW].values.astype(np.float32)])
Ft = np.hstack([Zt[:, top], te_df[RAW].values.astype(np.float32)])
fnames = [f"m{i}" for i in range(TOPK)] + RAW
del Zo, Zt

PAR = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=500, feature_fraction=0.5,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, max_bin=255, verbose=-1, num_threads=20, seed=0)
splits = list(StratifiedKFold(5, shuffle=True, random_state=7).split(np.zeros(len(y)), y))
oof = np.zeros(len(y)); tst = np.zeros(len(Ft)); its = []
for k, (tr, va) in enumerate(splits):
    t = time.time()
    a, b = train_test_split(tr, test_size=0.1, stratify=y[tr], random_state=k)
    m = lgb.train(PAR, lgb.Dataset(Fo[a], y[a], feature_name=fnames), 4000,
                  valid_sets=[lgb.Dataset(Fo[b], y[b], feature_name=fnames)],
                  callbacks=[lgb.early_stopping(200, verbose=False)])
    oof[va] = m.predict(Fo[va], raw_score=True); tst += rankdata(m.predict(Ft, raw_score=True)) / len(Ft) / 5
    its.append(m.best_iteration)
    print(f"kat {k}: AUC={roc_auc_score(y[va], oof[va]):.6f} it={m.best_iteration} ({time.time()-t:.0f}s)", flush=True)
print(f"LGB stack OOF: AUC={roc_auc_score(y, oof):.6f} AP={average_precision_score(y, oof):.6f}")
imp = pd.Series(m.feature_importance("gain"), index=names + RAW).sort_values(ascending=False)
print(imp.head(15).round(0).to_string())

FLAGS = ["ip_country_mismatch", "is_ai_generated_scam_attempt", "billing_shipping_mismatch",
         "is_foreign_transaction", "used_vpn", "is_new_merchant"]
def zones(df):
    r, v = df.merchant_risk_score.values, df.velocity_score.values
    clean = (df.cvv_retry_count.values == 0) & (df.prior_disputes.values == 0) & ~df[FLAGS].any(axis=1).values
    return (r < 13.1) | ((v <= 4.1) & (r <= 20)) | (clean & (((v <= 4.1) & (r <= 33.8)) | ((v <= 6) & (r <= 25))))
zo, zt = zones(tr_df), zones(te_df)

# v3 ile harman (probit-rank uzayında, aynı katlar). v3 dosyaları zones -50 içeriyor; rank'te zararsız, sonda zones tekrar.
v3o = np.load(os.path.join(ROOT, "oof", "train_oof_s8_pool_lr_zones_v3.npy"))
v3t = np.load(os.path.join(ROOT, "preds", "test_preds_s8_pool_lr_zones_v3.npy"))
pr = lambda v: ndtri((rankdata(v) - 0.5) / len(v))
Lo, Vo = pr(oof), pr(v3o); Lt, Vt = ndtri(np.clip(tst - 0.5 / len(Ft), 1e-7, 1 - 1e-7)), pr(v3t)
print(f"v3 OOF AUC={roc_auc_score(y, v3o):.6f} | corr(LGB, v3)={np.corrcoef(Lo, Vo)[0,1]:.5f}")
best = (0, roc_auc_score(y, np.where(zo, Vo - 50, Vo)))
for w in np.arange(0.1, 1.01, 0.1):
    b = (1 - w) * Vo + w * Lo
    auc = roc_auc_score(y, np.where(zo, b - 50, b))
    print(f"  w_lgb={w:.1f}: AUC={auc:.6f}")
    if auc > best[1]:
        best = (w, auc)
w = best[0]
print(f"EN İYİ w_lgb={w:.1f} AUC(+zones)={best[1]:.6f}  (v3 +zones: {roc_auc_score(y, np.where(zo, Vo - 50, Vo)):.6f})")
bt = (1 - w) * Vt + w * Lt; bt = np.where(zt, bt - 50, bt)
p = np.clip(1 / (1 + np.exp(-np.clip(bt, -40, 40))), 1e-9, 1 - 1e-9)
out = os.path.join(ROOT, "submissions", f"sub_s8_v3_lgbstack_top{TOPK}_w{w:.1f}_zones.csv")
pd.DataFrame({"id": te_df.id.values, "is_fraud": p}).to_csv(out, index=False)
np.save(os.path.join(ROOT, "oof", f"train_oof_s8_lgbstack_top{TOPK}.npy"), oof)
np.save(os.path.join(ROOT, "preds", f"test_preds_s8_lgbstack_top{TOPK}.npy"), tst)
print("Yazıldı:", out)
