"""Adım 3+4+7: Model Ailesi #3 — PyTorch Residual Tabular NN (RealMLP tarzı ön işleme:
RobustScaler + Smooth Clipping + Rank/Log + Logit(27 GPT-2 Token TE) + SiLU ResNet + CosineAnnealing) [D2][D3][D5].
"""
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler, StandardScaler, OneHotEncoder, QuantileTransformer
from utils import (
    DATA_DIR, FOLDS_DIR, OOF_DIR, seed_everything, eval_binary, save_oof_and_preds
)

EXACT7 = [
    "merchant_risk_score", "velocity_score", "customer_age",
    "amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"
]
FLOAT6 = [
    "merchant_risk_score", "velocity_score", "amount_usd",
    "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"
]


def safe_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def smooth_clip(x: np.ndarray, c: float = 3.0) -> np.ndarray:
    """RealMLP smooth clipping: aykırıları yumuşakça kırpar [Yol Haritası s.9]."""
    return x / np.sqrt(1.0 + (x / c) ** 2)


def snap_to_orig(vals: np.ndarray, orig_sorted: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(orig_sorted, vals)
    idx_r = np.clip(idx, 0, len(orig_sorted) - 1)
    idx_l = np.clip(idx - 1, 0, len(orig_sorted) - 1)
    choose_l = np.abs(vals - orig_sorted[idx_l]) <= np.abs(vals - orig_sorted[idx_r])
    return np.where(choose_l, orig_sorted[idx_l], orig_sorted[idx_r])


def build_token_keys(df: pd.DataFrame, orig: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in EXACT7:
        out[c] = df[c].astype(str)
    for c in FLOAT6:
        parts = df[c].astype(str).str.split(".", n=1, expand=True)
        out[f"int_{c}"] = parts[0]
        out[f"frac_{c}"] = parts[1].fillna("0")
    for c in ("amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km"):
        orig_vals = np.sort(orig[c].dropna().unique())
        out[f"snap_{c}"] = pd.Series(snap_to_orig(df[c].values, orig_vals), index=df.index).astype(str)
    for c in ("amount_usd", "account_balance_usd"):
        out[f"div10_{c}"] = (np.floor(df[c].values / 10.0)).astype(np.int64).astype(str)
        out[f"div100_{c}"] = (np.floor(df[c].values / 100.0)).astype(np.int64).astype(str)
    return out


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + 0.5 * self.block(x)


class TabularResNet(nn.Module):
    """Residual Tabular MLP + doğrudan doğrusal skip (wide & deep — toplamsal veride çok güçlü!)."""
    def __init__(self, in_dim: int, hidden: int = 192, dropout: float = 0.2):
        super().__init__()
        self.wide = nn.Linear(in_dim, 1)
        self.in_proj = nn.Linear(in_dim, hidden)
        self.b1 = ResBlock(hidden, dropout)
        self.b2 = ResBlock(hidden, dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        h = self.in_proj(x)
        h = self.b1(h)
        h = self.b2(h)
        return (self.wide(x) + self.head(h)).squeeze(-1)


def train_fold_nn(X_tr, y_tr, X_va, y_va, X_te, seed=42, epochs=18, batch_size=2048, lr=2e-3):
    seed_everything(seed)
    torch.set_num_threads(min(16, torch.get_num_threads()))
    model = TabularResNet(X_tr.shape[1], hidden=192, dropout=0.25)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    loss_fn = nn.BCEWithLogitsLoss()

    ds_tr = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32)))
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=False)

    X_va_t = torch.from_numpy(X_va)
    X_te_t = torch.from_numpy(X_te)

    best_auc = -1.0
    best_va_prob = None
    best_state = None

    for ep in range(epochs):
        model.train()
        for bx, by in dl_tr:
            opt.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = loss_fn(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_logits = []
            for i in range(0, len(X_va_t), 8192):
                va_logits.append(model(X_va_t[i:i+8192]).numpy())
            va_p = 1.0 / (1.0 + np.exp(-np.clip(np.concatenate(va_logits), -30, 30)))
            auc = eval_binary(y_va, va_p)["auc"]
            if auc > best_auc:
                best_auc = auc
                best_va_prob = va_p
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_logits = []
        for i in range(0, len(X_te_t), 8192):
            te_logits.append(model(X_te_t[i:i+8192]).numpy())
        te_p = 1.0 / (1.0 + np.exp(-np.clip(np.concatenate(te_logits), -30, 30)))
    return best_va_prob, te_p, best_auc


def main():
    t0 = time.time()
    seed_everything(42)
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    orig = pd.read_csv(DATA_DIR / "credit_card_fraud_2026.csv")
    folds = np.load(FOLDS_DIR / "folds.npy")

    y = train["is_fraud"].astype(int).values
    features = [c for c in train.columns if c not in ("id", "is_fraud")]
    cat_cols = [c for c in features if train[c].dtype == "object"]
    bool_cols = [c for c in features if train[c].dtype == "bool"]
    num_cols = [c for c in features if c not in cat_cols and c not in bool_cols]
    skew_cols = [
        "amount_usd", "account_balance_usd", "hours_since_last_txn",
        "distance_from_home_km", "cvv_retry_count", "prior_disputes"
    ]

    k_tr = build_token_keys(train, orig)
    k_te = build_token_keys(test, orig)
    key_names = list(k_tr.columns)

    # Ham sayısalların log1p kopyaları (NN girişi için [D2][D3])
    X_num_tr = train[num_cols].astype(np.float32).values
    X_num_te = test[num_cols].astype(np.float32).values
    X_log_tr = np.log1p(np.maximum(train[skew_cols].astype(np.float32).values, 0.0))
    X_log_te = np.log1p(np.maximum(test[skew_cols].astype(np.float32).values, 0.0))
    X_bool_tr = train[bool_cols].astype(np.float32).values
    X_bool_te = test[bool_cols].astype(np.float32).values

    smooth = 20.0
    oof = np.zeros(len(train), dtype=np.float64)
    preds = np.zeros(len(test), dtype=np.float64)

    print("=" * 72)
    print("MODEL AİLESİ #3: PyTorch Wide&Deep Tabular ResNet (2-Seed / Kat, RealMLP Ön İşleme)")
    print("=" * 72)

    for k in range(5):
        tk = time.time()
        tr_i = np.where(folds != k)[0]
        va_i = np.where(folds == k)[0]
        y_tr, y_va = y[tr_i], y[va_i]
        prior = float(y_tr.mean())

        # 1) Sızıntısız Nested 5-Kat Logit(Token-TE)
        inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42 + k)
        inner_splits = list(inner_skf.split(tr_i, y_tr))
        tr_lte = np.empty((len(tr_i), len(key_names)), dtype=np.float32)
        va_lte = np.empty((len(va_i), len(key_names)), dtype=np.float32)
        te_lte = np.empty((len(test), len(key_names)), dtype=np.float32)

        for j, col in enumerate(key_names):
            s_tr = k_tr[col].iloc[tr_i].values
            s_va = k_tr[col].iloc[va_i].values
            s_te = k_te[col].values

            oof_cnt = np.zeros(len(tr_i), dtype=np.float64)
            oof_sum = np.zeros(len(tr_i), dtype=np.float64)
            for itr, iva in inner_splits:
                st = pd.DataFrame({"k": s_tr[itr], "y": y_tr[itr]}).groupby("k")["y"].agg(["count", "sum"])
                oof_cnt[iva] = pd.Series(s_tr[iva]).map(st["count"]).fillna(0.0).values
                oof_sum[iva] = pd.Series(s_tr[iva]).map(st["sum"]).fillna(0.0).values

            st_full = pd.DataFrame({"k": s_tr, "y": y_tr}).groupby("k")["y"].agg(["count", "sum"])
            va_cnt = pd.Series(s_va).map(st_full["count"]).fillna(0.0).values
            va_sum = pd.Series(s_va).map(st_full["sum"]).fillna(0.0).values
            te_cnt = pd.Series(s_te).map(st_full["count"]).fillna(0.0).values
            te_sum = pd.Series(s_te).map(st_full["sum"]).fillna(0.0).values

            tr_lte[:, j] = safe_logit((oof_sum + smooth * prior) / (oof_cnt + smooth))
            va_lte[:, j] = safe_logit((va_sum + smooth * prior) / (va_cnt + smooth))
            te_lte[:, j] = safe_logit((te_sum + smooth * prior) / (te_cnt + smooth))

        # 2) RealMLP tarzı ön işleme (tamamı tr_i üzerinde fit!)
        # Robust + Smooth Clipping (sayısallar + log) + RankGauss (QuantileTransformer) + StandardScaler (Logit-TE) + OHE
        num_concat_tr = np.hstack([X_num_tr[tr_i], X_log_tr[tr_i]])
        num_concat_va = np.hstack([X_num_tr[va_i], X_log_tr[va_i]])
        num_concat_te = np.hstack([X_num_te, X_log_te])

        rs = RobustScaler().fit(num_concat_tr)
        n_tr = smooth_clip(rs.transform(num_concat_tr)).astype(np.float32)
        n_va = smooth_clip(rs.transform(num_concat_va)).astype(np.float32)
        n_te = smooth_clip(rs.transform(num_concat_te)).astype(np.float32)

        qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=100_000, random_state=42 + k)
        qt.fit(X_num_tr[tr_i])
        q_tr = np.clip(qt.transform(X_num_tr[tr_i]), -4.0, 4.0).astype(np.float32)
        q_va = np.clip(qt.transform(X_num_tr[va_i]), -4.0, 4.0).astype(np.float32)
        q_te = np.clip(qt.transform(X_num_te), -4.0, 4.0).astype(np.float32)

        sc_te = StandardScaler().fit(tr_lte)
        t_tr = smooth_clip(sc_te.transform(tr_lte), c=4.0).astype(np.float32)
        t_va = smooth_clip(sc_te.transform(va_lte), c=4.0).astype(np.float32)
        t_te = smooth_clip(sc_te.transform(te_lte), c=4.0).astype(np.float32)

        ohe = OneHotEncoder(drop=None, handle_unknown="ignore", sparse_output=False).fit(train[cat_cols].iloc[tr_i])
        c_tr = ohe.transform(train[cat_cols].iloc[tr_i]).astype(np.float32)
        c_va = ohe.transform(train[cat_cols].iloc[va_i]).astype(np.float32)
        c_te = ohe.transform(test[cat_cols]).astype(np.float32)

        X_fit = np.hstack([n_tr, q_tr, t_tr, X_bool_tr[tr_i], c_tr])
        X_val = np.hstack([n_va, q_va, t_va, X_bool_tr[va_i], c_va])
        X_tst = np.hstack([n_te, q_te, t_te, X_bool_te, c_te])

        # Kat başına 2 seed ortalaması (NN varyansını düşürmek için [D2][D5])
        va_p1, te_p1, a1 = train_fold_nn(X_fit, y_tr, X_val, y_va, X_tst, seed=42 + k * 10)
        va_p2, te_p2, a2 = train_fold_nn(X_fit, y_tr, X_val, y_va, X_tst, seed=1042 + k * 10)
        va_p = 0.5 * (va_p1 + va_p2)
        te_p = 0.5 * (te_p1 + te_p2)

        oof[va_i] = va_p
        preds += te_p / 5.0
        m_k = eval_binary(y_va, va_p)
        print(f"  Kat {k} (dim={X_fit.shape[1]}): s1={a1:.6f}, s2={a2:.6f} -> 2-seed AUC = {m_k['auc']:.6f} | AP = {m_k['ap']:.6f} | {time.time()-tk:.1f}s")

    m = eval_binary(y, oof)
    print(f"\n--> PyTorch Wide&Deep ResNet 5-Fold OOF AUC = {m['auc']:.6f} | OOF AP = {m['ap']:.6f} | toplam {time.time()-t0:.1f}s")
    save_oof_and_preds("nn_resnet_token_te_v1", oof, preds)

    lgb_oof = np.load(OOF_DIR / "train_oof_lgb_r4_gpt2_token_parts_d2.npy")
    lr_oof = np.load(OOF_DIR / "train_oof_logreg_spline_token_te_v1.npy")
    print(f"Korelasyon -> vs LGBM: {np.corrcoef(oof, lgb_oof)[0,1]:.5f} | vs LogReg: {np.corrcoef(oof, lr_oof)[0,1]:.5f}")


if __name__ == "__main__":
    main()
