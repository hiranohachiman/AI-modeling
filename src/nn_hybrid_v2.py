"""拡張版 V3-Tower Hybrid NN (nn_hybrid_v2.py): ハイパラ探索対応アーキテクチャ.

既存 nn_hybrid.py からの拡張ポイント (すべてハイパラ探索対象):
  1. 正規化 (LayerNorm / none) & 残差ブロック (Residual MLP)
  2. 二塔結合方式:
       - "dot"       : user(a) * brand(b) (従来)
       - "cosine"    : L2-normalized user(a) * brand(b) * learnable_scale
       - "rich"      : [u*b, |u-b|, u+b] の射影結合 (交互作用表現力アップ)
  3. 損失関数:
       - "bce"       : 純 BCEWithLogitsLoss
       - "qcenter"   : 設問内中心化 BCE (設問内順位特化)
       - "dual"      : (1 - w_qc) * BCE + w_qc * QCenter + w_lu * User-ListNet
  4. 最適化: AdamW + weight_decay (1e-4 〜 5e-2) + OneCycleLR / CosineAnnealingLR + label_smoothing + grad_clip
  5. 高速キャッシュ対応: 前処理済み fold データを受け取って 1 試行 30 秒で L2 5-fold 評価が可能!
"""
from __future__ import annotations

import gc
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import expit

from bilinear import _qfeats
from brand_features import NUM, attach
from data import ART, CFG, FILES, question_meta, target_matrices
from features import build_long
from folds import splits as make_splits
from metric import competition_score
from model_lgb import assemble, base_rates, build_train, fix_rel_reference, recenter, train_qinfo
from slice_eval import evaluate_oof_slices

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
CAT_COLS = ("q_type", "q_category")
S8_EXTRAS = (
    "ae", "cmtarg", "fam", "indiv", "indiv2", "indiv2c", "inv", "lsim",
    "notype", "nousvd", "p2emb", "prof", "pscat", "relfix", "scitem", "sty", "tight", "uhalf",
)


def _act(name: str) -> nn.Module:
    return nn.SiLU() if name == "silu" else nn.GELU()


class ResMLPBlock(nn.Module):
    def __init__(self, d: int, drop: float, norm: bool, act: str):
        super().__init__()
        layers: list[nn.Module] = []
        if norm:
            layers.append(nn.LayerNorm(d))
        layers += [nn.Linear(d, d), _act(act), nn.Dropout(drop), nn.Linear(d, d), nn.Dropout(drop)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class HybridNetV2(nn.Module):
    def __init__(
        self, n_num: int, n_type: int, n_cat: int, d_user: int, d_brand: int,
        h: int = 192, k: int = 48, tower_h: int = 128,
        drop: float = 0.45, tower_drop: float = 0.55, in_drop: float = 0.10,
        norm: bool = True, residual: bool = True, act: str = "silu",
        tower_mode: str = "cosine",
    ):
        super().__init__()
        self.tower_mode = tower_mode
        self.emb_t = nn.Embedding(n_type + 1, 6)
        self.emb_c = nn.Embedding(n_cat + 1, 10)

        p_in = n_num + 16
        p_layers: list[nn.Module] = [nn.Dropout(in_drop), nn.Linear(p_in, h)]
        if norm:
            p_layers.append(nn.LayerNorm(h))
        p_layers += [_act(act), nn.Dropout(drop)]
        self.pair_in = nn.Sequential(*p_layers)
        self.pair_res = ResMLPBlock(h, drop, norm, act) if residual else nn.Identity()
        p_out: list[nn.Module] = [nn.Linear(h, h // 2)]
        if norm:
            p_out.append(nn.LayerNorm(h // 2))
        p_out += [_act(act), nn.Dropout(drop)]
        self.pair_out = nn.Sequential(*p_out)

        u_layers: list[nn.Module] = [nn.Dropout(tower_drop), nn.Linear(d_user, tower_h)]
        if norm:
            u_layers.append(nn.LayerNorm(tower_h))
        u_layers += [_act(act), nn.Dropout(drop), nn.Linear(tower_h, k)]
        self.user = nn.Sequential(*u_layers)

        b_layers: list[nn.Module] = [nn.Linear(d_brand, tower_h)]
        if norm:
            b_layers.append(nn.LayerNorm(tower_h))
        b_layers += [_act(act), nn.Dropout(drop), nn.Linear(tower_h, k)]
        self.brand = nn.Sequential(*b_layers)

        if tower_mode == "cosine":
            self.scale = nn.Parameter(torch.tensor(3.0))
            t_dim = k
        elif tower_mode == "rich":
            t_dim = k * 2
        else:
            t_dim = k

        head_in = h // 2 + t_dim
        h_layers: list[nn.Module] = [nn.Linear(head_in, 64)]
        if norm:
            h_layers.append(nn.LayerNorm(64))
        h_layers += [_act(act), nn.Dropout(drop * 0.5), nn.Linear(64, 1)]
        self.head = nn.Sequential(*h_layers)

    def forward(self, xn, xt, xc, a, b) -> torch.Tensor:
        p = self.pair_out(self.pair_res(self.pair_in(torch.cat([xn, self.emb_t(xt), self.emb_c(xc)], dim=1))))
        u = self.user(a)
        v = self.brand(b)
        if self.tower_mode == "cosine":
            u = F.normalize(u, dim=-1)
            v = F.normalize(v, dim=-1)
            inter = (u * v) * self.scale
        elif self.tower_mode == "rich":
            inter = torch.cat([u * v, torch.abs(u - v)], dim=-1)
        else:
            inter = u * v
        return self.head(torch.cat([p, inter], dim=1)).squeeze(1)


def prepare_fold_cache(train_qids: list[str], valid_qids: list[str] | None, test_mode: bool = False) -> dict:
    """1 回だけ特徴・二塔行列を構築して GPU/CPU 再利用用 dict にまとめる。"""
    from super_prof_v3 import item_matrix_v3 as item_matrix, load_prof_v3 as load_prof
    from llm_sim import load_sim

    Xtr, tr, tr_q = build_train(train_qids, True, True, True, extras=S8_EXTRAS)
    if test_mode:
        tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str})
        va = pd.read_csv(FILES["test"]).rename(columns={"QuestionID": "qid"})
        va_q = tq.set_index("qid")[["wave", "n_choices", "qtype", "train_category", "brand_name", "picat", "scale", "test_category"]].rename(
            columns={"train_category": "category"}
        )
        _, base_va = base_rates(tr_q, va_q, True)
        Xva = assemble(va[["SampleID", "qid"]], va_q, train_qids, True, base_va, True, tr_q, extras=S8_EXTRAS)
    else:
        assert valid_qids is not None
        va_q = train_qinfo(valid_qids)
        _, base_va = base_rates(tr_q, va_q, True)
        va = build_long(valid_qids)
        Xva = assemble(va, va_q, train_qids, True, base_va, True, tr_q, extras=S8_EXTRAS)
    Xva = fix_rel_reference(Xva, Xtr, len(Xtr) // 2)

    cats = sorted(tr_q["category"].dropna().unique())
    qtypes = sorted(tr_q["qtype"].unique())
    tq_att = attach(tr_q.copy())
    M = tq_att[["b_" + f for f in NUM]].astype(float)
    mu, sd = M.mean(), M.std().replace(0, 1)

    Zi, _ = item_matrix()
    items = list(Zi.columns)
    sim_df = load_sim()
    sim = {t: list(zip(g["neighbor"], g["weight"])) for t, g in sim_df.groupby("target")}
    train_bnames = sorted(set(tr_q["brand_name"].str.replace("_企業認知", "", regex=False)))
    train_bpos = {b: i for i, b in enumerate(train_bnames)}
    prof_df = load_prof()
    prof = {
        b: pd.Series(g["weight"].values, index=g["item"].values).reindex(items).fillna(0.0).values.astype(np.float32)
        for b, g in prof_df.groupby("brand")
    }

    # User matrix
    _, _, yord = target_matrices()
    A_df = yord[train_qids]
    A_df = (A_df - A_df.mean()).fillna(0.0)
    Z_u = Zi.clip(-4, 4).reindex(A_df.index).fillna(0.0)
    M_u = pd.concat([A_df, Z_u], axis=1)
    A = M_u.values.astype(np.float32)
    users = pd.Index(M_u.index)
    n_resp = A_df.shape[1]

    def _bmat(q: pd.DataFrame, base: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        B0 = _qfeats(q, base, cats, qtypes, mu, sd)
        W = np.zeros((len(q), len(items)), np.float32)
        S = np.zeros((len(q), len(train_bnames)), np.float32)
        for i, (_, row) in enumerate(q.iterrows()):
            bname = str(row["brand_name"]).replace("_企業認知", "")
            w = prof.get(bname)
            if w is not None:
                W[i] = w
            g = sim.get(bname)
            if g is not None:
                for nb, wt in g:
                    j = train_bpos.get(nb)
                    if j is not None and nb != bname:
                        S[i, j] += wt
                if S[i].sum() > 0:
                    S[i] /= S[i].sum()
        return np.hstack([B0, W]).astype(np.float32), np.hstack([B0, W, S]).astype(np.float32)

    base_tr, _ = base_rates(tr_q, tr_q, True)
    base_x, _ = base_rates(tr_q, tr_q, True, xcat_train=True)
    B_nosim, B_sim = _bmat(tr_q, base_tr)
    Bx_nosim, Bx_sim = _bmat(tr_q, base_x)
    Bva_nosim, Bva_sim = _bmat(va_q, base_va)

    bcode = np.array([q.split("_")[-1] for q in train_qids])
    qcat = tr_q.loc[train_qids, "category"].values
    own_mask = np.ones((len(tr_q), A.shape[1]), np.float32)
    same_mask = np.ones_like(own_mask)
    for j, q in enumerate(tr_q.index):
        own_mask[j, :n_resp] = (bcode != q.split("_")[-1]).astype(np.float32)
        c = tr_q.at[q, "category"]
        same_mask[j, :n_resp] = own_mask[j, :n_resp] * (~((qcat == c) & pd.notna(c))).astype(np.float32)

    # Numeric pair features (standardized strictly on Xtr!)
    num_cols = [c for c in Xtr.columns if c not in ("SampleID", "qid") + CAT_COLS]
    Xtr_n = Xtr[num_cols].astype("float32")
    na_cols = [c for c in num_cols if Xtr_n[c].isna().any()]
    med = Xtr_n.median()
    Ftr = Xtr_n.fillna(med)
    mean_n, std_n = Ftr.mean(), Ftr.std().replace(0, 1)
    type_vocab = {t: i + 1 for i, t in enumerate(qtypes)}
    cat_vocab = {c: i + 1 for i, c in enumerate(cats)}

    def _enc(Xdf: pd.DataFrame):
        Xn = Xdf[num_cols].astype("float32")
        Fn = ((Xn.fillna(med) - mean_n) / std_n).clip(-6, 6).values.astype(np.float32)
        parts = [Fn] + ([Xn[na_cols].isna().values.astype(np.float32)] if na_cols else [])
        xt = Xdf["q_type"].astype(object).map(type_vocab).fillna(0).astype(np.int64).values
        xc = Xdf["q_category"].astype(object).map(cat_vocab).fillna(0).astype(np.int64).values
        return np.hstack(parts), xt, xc

    xn_tr, xt_tr, xc_tr = _enc(Xtr)
    xn_va, xt_va, xc_va = _enc(Xva)
    qpos_tr = {q: i for i, q in enumerate(tr_q.index)}
    qpos_va = {q: i for i, q in enumerate(va_q.index)}

    return {
        "n_type": len(qtypes), "n_cat": len(cats),
        "A": A, "own_mask": own_mask, "same_mask": same_mask,
        "B_nosim": B_nosim, "Bx_nosim": Bx_nosim, "Bva_nosim": Bva_nosim,
        "B_sim": B_sim, "Bx_sim": Bx_sim, "Bva_sim": Bva_sim,
        "xn_tr": xn_tr, "xt_tr": xt_tr, "xc_tr": xc_tr,
        "ui_tr": users.get_indexer(Xtr["SampleID"]),
        "qi_tr": Xtr["qid"].map(qpos_tr).values.astype(np.int64),
        "xcat_tr": Xtr["q_xcat"].values.astype(bool),
        "y_tr": tr["y"].values.astype(np.float32),
        "xn_va": xn_va, "xt_va": xt_va, "xc_va": xc_va,
        "ui_va": users.get_indexer(Xva["SampleID"]),
        "qi_va": Xva["qid"].map(qpos_va).values.astype(np.int64),
        "va_meta": va[["RowID", "SampleID", "qid"]].copy() if test_mode else va[["SampleID", "qid", "y"]].copy(),
        "base_va": base_va,
    }


def train_predict_from_cache(cache: dict, cfg: dict, seeds: int = 1) -> np.ndarray:
    """キャッシュ済み fold で指定ハイパラ cfg のモデルを seeds 回学習・平均予測 (recenter 済み) を返す。"""
    sim_in = bool(cfg.get("sim_in", False))
    B = cache["B_sim"] if sim_in else cache["B_nosim"]
    Bx = cache["Bx_sim"] if sim_in else cache["Bx_nosim"]
    Bva = cache["Bva_sim"] if sim_in else cache["Bva_nosim"]

    A_t = torch.tensor(cache["A"], device=DEVICE)
    B_t = torch.tensor(B, device=DEVICE)
    Bx_t = torch.tensor(Bx, device=DEVICE)
    own_t = torch.tensor(cache["own_mask"], device=DEVICE)
    same_t = torch.tensor(cache["same_mask"], device=DEVICE)
    xn_t = torch.tensor(cache["xn_tr"], device=DEVICE)
    xt_t = torch.tensor(cache["xt_tr"], device=DEVICE)
    xc_t = torch.tensor(cache["xc_tr"], device=DEVICE)
    ui_t = torch.tensor(cache["ui_tr"], device=DEVICE)
    qi_t = torch.tensor(cache["qi_tr"], device=DEVICE)
    xcat_t = torch.tensor(cache["xcat_tr"], device=DEVICE)
    y_t = torch.tensor(cache["y_tr"], device=DEVICE)

    n = len(cache["y_tr"])
    batch = int(cfg.get("batch", 2048))
    epochs = int(cfg.get("epochs", 6))
    lr = float(cfg.get("lr", 1e-3))
    wd = float(cfg.get("wd", 5e-3))
    loss_mode = str(cfg.get("loss_mode", "bce"))
    w_qc = float(cfg.get("w_qc", 0.35))
    ls = float(cfg.get("label_smooth", 0.0))
    sched_type = str(cfg.get("sched", "onecycle"))

    use_qgroups = loss_mode in ("qcenter", "dual")
    gkey = (cache["qi_tr"] * 2 + cache["xcat_tr"].astype(np.int64))
    groups = [np.where(gkey == k)[0] for k in np.unique(gkey)] if use_qgroups else None

    pr_ens = np.zeros(len(cache["xn_va"]), dtype=np.float64)
    for s in range(seeds):
        seed = 100 + s * 37
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = HybridNetV2(
            cache["xn_tr"].shape[1], cache["n_type"], cache["n_cat"],
            cache["A"].shape[1], B.shape[1],
            h=int(cfg.get("h", 192)), k=int(cfg.get("k", 48)),
            tower_h=int(cfg.get("tower_h", 128)),
            drop=float(cfg.get("drop", 0.45)),
            tower_drop=float(cfg.get("tower_drop", 0.55)),
            in_drop=float(cfg.get("in_drop", 0.10)),
            norm=bool(cfg.get("norm", True)),
            residual=bool(cfg.get("residual", True)),
            act=str(cfg.get("act", "silu")),
            tower_mode=str(cfg.get("tower_mode", "cosine")),
        ).to(DEVICE)

        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        est_steps = epochs * ((n + batch - 1) // batch + (50 if use_qgroups else 0))
        if sched_type == "cosine":
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        else:
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(est_steps, 10), pct_start=0.15)

        g = torch.Generator(device="cpu").manual_seed(seed)
        net.train()
        for _ in range(epochs):
            if use_qgroups:
                order = torch.randperm(len(groups), generator=g).numpy()
                batches, cur = [], []
                for gi in order:
                    cur.append(groups[gi])
                    if sum(len(c) for c in cur) >= batch:
                        batches.append(torch.tensor(np.concatenate(cur), device=DEVICE))
                        cur = []
                if cur:
                    batches.append(torch.tensor(np.concatenate(cur), device=DEVICE))
            else:
                perm = torch.randperm(n, generator=g).to(DEVICE)
                batches = [perm[i:i + batch] for i in range(0, n, batch)]

            for idx in batches:
                u, q, xcf = ui_t[idx], qi_t[idx], xcat_t[idx]
                mask = torch.where(xcf[:, None], same_t[q], own_t[q])
                a = A_t[u] * mask
                b = torch.where(xcf[:, None], Bx_t[q], B_t[q])
                out = net(xn_t[idx], xt_t[idx], xc_t[idx], a, b)
                yb = y_t[idx]
                if ls > 0.0:
                    yb = yb * (1.0 - ls) + 0.5 * ls

                if loss_mode == "bce":
                    loss = F.binary_cross_entropy_with_logits(out, yb)
                else:
                    key = q * 2 + xcf.long()
                    uniq, inv = torch.unique(key, return_inverse=True)
                    cnt = torch.zeros(len(uniq), device=DEVICE).index_add_(0, inv, torch.ones_like(out))
                    zmean = torch.zeros(len(uniq), device=DEVICE).index_add_(0, inv, out) / cnt
                    ymean = (torch.zeros(len(uniq), device=DEVICE).index_add_(0, inv, y_t[idx]) / cnt).clamp(0.01, 0.99)
                    out_qc = out - zmean[inv] + torch.logit(ymean[inv])
                    loss_qc = F.binary_cross_entropy_with_logits(out_qc, yb)
                    if loss_mode == "qcenter":
                        loss = loss_qc
                    else:
                        loss = (1.0 - w_qc) * F.binary_cross_entropy_with_logits(out, yb) + w_qc * loss_qc

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                if sched_type == "onecycle" and sched._step_count < sched.total_steps:
                    sched.step()
            if sched_type == "cosine":
                sched.step()

        net.eval()
        Bva_t = torch.tensor(Bva, device=DEVICE)
        outs = []
        with torch.no_grad():
            for i in range(0, len(cache["xn_va"]), 16384):
                sl = slice(i, i + 16384)
                a = A_t[torch.tensor(cache["ui_va"][sl], device=DEVICE)]
                b = Bva_t[torch.tensor(cache["qi_va"][sl], device=DEVICE)]
                z = net(
                    torch.tensor(cache["xn_va"][sl], device=DEVICE),
                    torch.tensor(cache["xt_va"][sl], device=DEVICE),
                    torch.tensor(cache["xc_va"][sl], device=DEVICE),
                    a, b,
                )
                outs.append(z.cpu().numpy())
        pr_ens += expit(np.concatenate(outs)) / seeds
        del net, opt, sched, Bva_t

    del A_t, B_t, Bx_t, own_t, same_t, xn_t, xt_t, xc_t, ui_t, qi_t, xcat_t, y_t
    gc.collect()
    if DEVICE.type == "mps":
        torch.mps.empty_cache()

    return recenter(np.clip(pr_ens, 1e-4, 1.0 - 1e-4), cache["va_meta"]["qid"], cache["base_va"], alpha=1.0)
