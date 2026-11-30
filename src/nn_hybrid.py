"""ハイブリッド NN: ペア特徴 MLP + 二塔(回答者タワー × ブランドタワー)

  logit(y_ij) = head([ MLP_pair(x_ij),  u_i ⊙ v_j ])
    x_ij : LightGBM と同じ組み立て済みペア特徴(model_lgb.assemble; lsim/fam/prof/kNN 転移など)を標準化
           q_type / q_category は埋め込み
    u_i  : 回答者タワー(学習設問への回答ベクトル(自ブランド・xcat では同カテゴリをマスク) + プロファイル 286 項目)
    v_j  : ブランドタワー(属性・カテゴリ・qtype・ベース率 logit + LLM プロファイル重み 286 項目)

木モデルと帰納バイアスが異なるアンサンブル要員。双線形モデルの非線形拡張でもある(u⊙v の線形結合が双線形項)。
torch(MPS/CPU)。学習 1 fold 数分。

  python nn_hybrid.py --levels L3                 # 検証
  python nn_hybrid.py --test --seeds 3 --tag nnh  # テスト予測 → artifacts/testpred_nnh.parquet
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.special import expit

from bilinear import _qfeats
from brand_features import NUM, attach
from data import ART, CFG, FILES, question_meta, target_matrices
from features import build_long
from folds import Split
import os
from model_lgb import assemble, base_rates, build_train, fix_rel_reference, train_qinfo
if os.environ.get("V3_TOWER", "0") == "1":
    from super_prof_v3 import item_matrix_v3 as item_matrix, load_prof_v3 as load_prof
else:
    from llm_prof import load_prof
    from profile_items import item_matrix

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
CAT_COLS = ("q_type", "q_category")
# LightGBM 二値と同じ(自分の回答を含む回答者特徴は外す)。NN_EXTRAS 環境変数で上書き可(例: ...,pscat)
EXTRAS = tuple(os.environ.get("NN_EXTRAS", "fam,lsim,prof,nousvd,notype").split(","))


class Net(nn.Module):
    def __init__(self, n_num: int, n_type: int, n_cat: int, d_user: int, d_brand: int, h: int = 256, k: int = 64, drop: float = 0.2,
                 tower: bool = True, tower_drop: float = 0.3, in_drop: float = 0.0):
        super().__init__()
        self.tower = tower
        self.emb_t = nn.Embedding(n_type + 1, 4); self.emb_c = nn.Embedding(n_cat + 1, 8)
        self.pair = nn.Sequential(nn.Dropout(in_drop), nn.Linear(n_num + 12, h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, h // 2), nn.GELU(), nn.Dropout(drop))
        if tower:
            self.user = nn.Sequential(nn.Dropout(tower_drop), nn.Linear(d_user, 128), nn.GELU(), nn.Dropout(drop), nn.Linear(128, k))
            self.brand = nn.Sequential(nn.Linear(d_brand, 128), nn.GELU(), nn.Dropout(drop), nn.Linear(128, k))
        self.head = nn.Sequential(nn.Linear(h // 2 + (k if tower else 0), 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, xn, xt, xc, a, b):
        p = self.pair(torch.cat([xn, self.emb_t(xt), self.emb_c(xc)], 1))
        if self.tower:
            p = torch.cat([p, self.user(a) * self.brand(b)], 1)
        return self.head(p).squeeze(1)


class Hybrid:
    def __init__(self, train_qids: list[str], epochs: int = 8, lr: float = 1e-3, batch: int = 4096, wd: float = 1e-5,
                 seed: int = 0, h: int = 256, k: int = 64, drop: float = 0.2, tower: bool = True, tower_drop: float = 0.3,
                 drop_usvd: bool = False, sim_in: bool = False, qcenter: bool = False, in_drop: float = 0.0):
        self.train_qids = list(train_qids)
        self.epochs, self.lr, self.batch, self.wd, self.seed, self.h, self.k, self.drop = epochs, lr, batch, wd, seed, h, k, drop
        self.tower, self.tower_drop, self.drop_usvd, self.sim_in, self.qcenter, self.in_drop = tower, tower_drop, drop_usvd, sim_in, qcenter, in_drop

    # ---- 回答者タワー入力: 回答ベクトル(中心化, 未回答 0) + プロファイル z
    def _user_matrix(self) -> tuple[np.ndarray, pd.Index, int]:
        _, _, yord = target_matrices()
        A = yord[self.train_qids]
        A = (A - A.mean()).fillna(0.0)
        Z, _ = item_matrix()
        Z = Z.clip(-4, 4).reindex(A.index).fillna(0.0)
        M = pd.concat([A, Z], axis=1)
        return M.values.astype(np.float32), M.index, A.shape[1]

    # ---- ブランドタワー入力: 属性 + LLM プロファイル重み
    def _brand_matrix(self, q: pd.DataFrame, base: pd.Series) -> np.ndarray:
        B = _qfeats(q, base, self.cats, self.qtypes, self.mu, self.sd)
        W = np.zeros((len(q), len(self.items)), np.float32)
        S = np.zeros((len(q), len(self.train_bnames)), np.float32)
        for i, (qid, row) in enumerate(q.iterrows()):
            bname = str(row["brand_name"]).replace("_企業認知", "")
            w = self.prof.get(bname)
            if w is not None:
                W[i] = w
            g = self.sim.get(bname)
            if g is not None:
                for nb, wt in g:
                    j = self.train_bpos.get(nb)
                    if j is not None and nb != bname:
                        S[i, j] += wt
                if S[i].sum() > 0:
                    S[i] /= S[i].sum()
        parts = [B, W] + ([S] if self.sim_in else [])
        return np.hstack(parts)

    def _prep_pairs(self, X: pd.DataFrame, fit: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if fit:
            self.num_cols = [c for c in X.columns if c not in ("SampleID", "qid") + CAT_COLS
                             and not (self.drop_usvd and c.startswith("u_svd"))]
            Xn = X[self.num_cols].astype("float32")
            self.na_cols = [c for c in self.num_cols if Xn[c].isna().any()]
            self.med = Xn.median()
            F = Xn.fillna(self.med)
            self.mean, self.std = F.mean(), F.std().replace(0, 1)
            self.type_vocab = {t: i + 1 for i, t in enumerate(self.qtypes)}
            self.cat_vocab = {c: i + 1 for i, c in enumerate(self.cats)}
        Xn = X[self.num_cols].astype("float32")
        F = ((Xn.fillna(self.med) - self.mean) / self.std).clip(-6, 6)
        parts = [F.values.astype(np.float32)]
        if self.na_cols:
            parts.append(Xn[self.na_cols].isna().values.astype(np.float32))
        xt = X["q_type"].astype(object).map(self.type_vocab).fillna(0).astype(np.int64).values
        xc = X["q_category"].astype(object).map(self.cat_vocab).fillna(0).astype(np.int64).values
        return np.hstack(parts), xt, xc

    def fit(self, tr_q: pd.DataFrame, Xtr: pd.DataFrame, y: np.ndarray, eval_fn=None):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        self.cats = sorted(tr_q["category"].dropna().unique()); self.qtypes = sorted(tr_q["qtype"].unique())
        tq = attach(tr_q.copy()); M = tq[["b_" + f for f in NUM]].astype(float)
        self.mu, self.sd = M.mean(), M.std().replace(0, 1)
        Zi, catalog = item_matrix(); self.items = list(Zi.columns)
        from llm_sim import load_sim
        sim = load_sim()
        self.sim = {t: list(zip(g["neighbor"], g["weight"])) for t, g in sim.groupby("target")}
        self.train_bnames = sorted(set(tr_q["brand_name"].str.replace("_企業認知", "", regex=False)))
        self.train_bpos = {b: i for i, b in enumerate(self.train_bnames)}
        prof = load_prof()
        self.prof = {b: pd.Series(g["weight"].values, index=g["item"].values).reindex(self.items).fillna(0.0).values.astype(np.float32)
                     for b, g in prof.groupby("brand")}
        A, users, n_resp = self._user_matrix(); self.users = pd.Index(users); self.A = A
        base_tr, _ = base_rates(tr_q, tr_q, True); base_x, _ = base_rates(tr_q, tr_q, True, xcat_train=True)
        B = self._brand_matrix(tr_q, base_tr); Bx = self._brand_matrix(tr_q, base_x)
        qpos = {q: i for i, q in enumerate(tr_q.index)}
        # 回答ベクトルのマスク(自ブランド列 / xcat 行では同カテゴリ列も)
        bcode = np.array([q.split("_")[-1] for q in self.train_qids]); qcat = tr_q.loc[self.train_qids, "category"].values
        own_mask = np.ones((len(tr_q), A.shape[1]), np.float32); same_mask = np.ones_like(own_mask)
        for j, q in enumerate(tr_q.index):
            own_mask[j, :n_resp] = (bcode != q.split("_")[-1]).astype(np.float32)
            c = tr_q.at[q, "category"]
            same_mask[j, :n_resp] = own_mask[j, :n_resp] * (~((qcat == c) & pd.notna(c))).astype(np.float32)
        xn, xt, xc = self._prep_pairs(Xtr, fit=True)
        ui = self.users.get_indexer(Xtr["SampleID"]); qi = Xtr["qid"].map(qpos).values; xcat = Xtr["q_xcat"].values.astype(bool)
        n = len(y)
        self.net = Net(xn.shape[1], len(self.qtypes), len(self.cats), A.shape[1], B.shape[1], self.h, self.k, self.drop, self.tower, self.tower_drop, self.in_drop).to(DEVICE)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        steps = self.epochs * ((n + self.batch - 1) // self.batch + (400 if self.qcenter else 0))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps, pct_start=0.15)
        A_t = torch.tensor(A, device=DEVICE); B_t = torch.tensor(B, device=DEVICE); Bx_t = torch.tensor(Bx, device=DEVICE)
        own_t = torch.tensor(own_mask, device=DEVICE); same_t = torch.tensor(same_mask, device=DEVICE)
        xn_t = torch.tensor(xn, device=DEVICE); xt_t = torch.tensor(xt, device=DEVICE); xc_t = torch.tensor(xc, device=DEVICE)
        ui_t = torch.tensor(ui, device=DEVICE); qi_t = torch.tensor(qi, device=DEVICE); xcat_t = torch.tensor(xcat, device=DEVICE)
        y_t = torch.tensor(y.astype(np.float32), device=DEVICE)
        lossf = nn.BCEWithLogitsLoss()
        self.net.train()
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        # qcenter: 設問(×xcat)ごとに行をまとめたバッチにし、ロジットを設問内で中心化 + 設問の実測水準を足して BCE。
        # 設問内の順位だけを学習する(設問クエリ LambdaRank の NN 版)。予測の水準は無意味なのでブレンドではランク構成として扱う。
        gkey = (qi.astype(np.int64) * 2 + xcat.astype(np.int64))
        groups = [np.where(gkey == k)[0] for k in np.unique(gkey)] if self.qcenter else None
        for ep in range(self.epochs):
            tot = 0.0
            if self.qcenter:
                order = torch.randperm(len(groups), generator=g).numpy()
                batches = []
                cur = []
                for gi in order:
                    cur.append(groups[gi])
                    if sum(len(c) for c in cur) >= self.batch:
                        batches.append(torch.tensor(np.concatenate(cur), device=DEVICE)); cur = []
                if cur:
                    batches.append(torch.tensor(np.concatenate(cur), device=DEVICE))
            else:
                perm = torch.randperm(n, generator=g).to(DEVICE)
                batches = [perm[s:s + self.batch] for s in range(0, n, self.batch)]
            for idx in batches:
                u, q, xcf = ui_t[idx], qi_t[idx], xcat_t[idx]
                mask = torch.where(xcf[:, None], same_t[q], own_t[q])
                a = A_t[u] * mask
                b = torch.where(xcf[:, None], Bx_t[q], B_t[q])
                out = self.net(xn_t[idx], xt_t[idx], xc_t[idx], a, b)
                if self.qcenter:
                    key = q * 2 + xcf.long()
                    uniq, inv = torch.unique(key, return_inverse=True)
                    cnt = torch.zeros(len(uniq), device=DEVICE).index_add_(0, inv, torch.ones_like(out))
                    zmean = torch.zeros(len(uniq), device=DEVICE).index_add_(0, inv, out) / cnt
                    ymean = (torch.zeros(len(uniq), device=DEVICE).index_add_(0, inv, y_t[idx]) / cnt).clamp(0.01, 0.99)
                    out = out - zmean[inv] + torch.logit(ymean[inv])
                loss = lossf(out, y_t[idx])
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                tot += loss.item() * len(idx)
            msg = f"    epoch {ep + 1}/{self.epochs} loss={tot / n:.4f}"
            if eval_fn is not None:
                msg += f"  valid={eval_fn(self):.4f}"; self.net.train()
            print(msg, flush=True)
        return self

    @torch.no_grad()
    def predict(self, X: pd.DataFrame, q: pd.DataFrame, base: pd.Series) -> np.ndarray:
        self.net.eval()
        B = self._brand_matrix(q, base); qpos = {k: i for i, k in enumerate(q.index)}
        xn, xt, xc = self._prep_pairs(X, fit=False)
        ui = self.users.get_indexer(X["SampleID"]); qi = X["qid"].map(qpos).values
        A_t = torch.tensor(self.A, device=DEVICE); B_t = torch.tensor(B, device=DEVICE)
        out = []
        for s in range(0, len(X), 16384):
            sl = slice(s, s + 16384)
            a = A_t[torch.tensor(ui[sl], device=DEVICE)]; b = B_t[torch.tensor(qi[sl], device=DEVICE)]
            z = self.net(torch.tensor(xn[sl], device=DEVICE), torch.tensor(xt[sl], device=DEVICE), torch.tensor(xc[sl], device=DEVICE), a, b)
            out.append(z.cpu().numpy())
        return expit(np.concatenate(out))


def predict_factory(seeds: int = 1, watch: bool = False, **kw):
    def _fn(sp: Split) -> pd.DataFrame:
        Xtr, tr, tr_q = build_train(sp.train_qids, True, True, True, extras=EXTRAS)
        va_q = train_qinfo(sp.valid_qids); _, base_va = base_rates(tr_q, va_q, True)
        va = build_long(sp.valid_qids)
        Xva = assemble(va, va_q, sp.train_qids, True, base_va, True, tr_q, extras=EXTRAS)
        if "relfix" in EXTRAS:      # *_rel の基準を学習設問集合での回答者平均に固定(model_lgb.fix_rel_reference)
            Xva = fix_rel_reference(Xva, Xtr, len(Xtr) // 2)
        out = va[["SampleID", "qid"]].copy(); pr = np.zeros(len(va))
        eval_fn = None
        if watch:   # エポックごとの検証スコア(診断用。モデル選択には使わない)
            from metric import competition_score
            def eval_fn(m):
                return competition_score(va.assign(pred=m.predict(Xva, va_q, base_va))).gmean
        for s in range(seeds):
            m = Hybrid(sp.train_qids, seed=s, **kw).fit(tr_q, Xtr, tr["y"].values, eval_fn=eval_fn)
            pr += m.predict(Xva, va_q, base_va) / seeds
        out["pred"] = pr
        return out
    return _fn


if __name__ == "__main__":
    from lb import run_experiment
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", nargs="+", default=["L3"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--h", type=int, default=256)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--tower_drop", type=float, default=0.3)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--name", default=None)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--tag", default="nnh")
    ap.add_argument("--watch", action="store_true", help="エポックごとに検証スコアを表示(診断)")
    ap.add_argument("--drop_usvd", action="store_true", help="学習行で自分の回答を含む SVD 因子(u_svd*)を MLP 入力から外す")
    ap.add_argument("--sim_in", action="store_true", help="ブランドタワー入力に LLM 類似ブランド重み(学習ブランド軸)を加える")
    ap.add_argument("--in_drop", type=float, default=0.0, help="ペア特徴の入力ドロップアウト")
    ap.add_argument("--qcenter", action="store_true", help="設問内中心化ロス(設問クエリ LambdaRank の NN 版)")
    ap.add_argument("--no_tower", action="store_true", help="二塔項を使わずペア特徴 MLP のみ")
    a = ap.parse_args()
    kw = dict(epochs=a.epochs, lr=a.lr, wd=a.wd, h=a.h, k=a.k, drop=a.drop, tower=not a.no_tower, tower_drop=a.tower_drop, drop_usvd=a.drop_usvd, sim_in=a.sim_in, qcenter=a.qcenter, in_drop=a.in_drop)
    print("device:", DEVICE)
    if a.test:
        meta = question_meta(); all_q = meta["qid"].tolist()
        Xtr, tr, tr_q = build_train(all_q, True, True, True, extras=EXTRAS)
        test = pd.read_csv(FILES["test"]).rename(columns={"QuestionID": "qid"})
        tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str})
        te_q = tq.set_index("qid")[["wave", "n_choices", "qtype", "train_category", "brand_name", "picat", "scale", "test_category"]].rename(
            columns={"train_category": "category"})
        _, base_te = base_rates(tr_q, te_q, True)
        Xte = assemble(test[["SampleID", "qid"]], te_q, all_q, True, base_te, True, tr_q, extras=EXTRAS)
        Xte_cur = None
        if "relfix" in EXTRAS:
            if os.environ.get("RELFIX_SAVE_CUR"):   # 比較用: 同じ学習済みモデルで従来基準の予測も testpred_{tag}__cur に保存
                Xte_cur = Xte
            Xte = fix_rel_reference(Xte, Xtr, len(Xtr) // 2)
        assert list(Xtr.columns) == list(Xte.columns)
        pr = np.zeros(len(test)); pr_cur = np.zeros(len(test))
        for s in range(a.seeds):
            m = Hybrid(all_q, seed=s, **kw).fit(tr_q, Xtr, tr["y"].values)
            pr += m.predict(Xte, te_q, base_te) / a.seeds
            if Xte_cur is not None:
                pr_cur += m.predict(Xte_cur, te_q, base_te) / a.seeds
            print(f"seed {s} done", flush=True)
        if Xte_cur is not None:
            pd.DataFrame({"RowID": test["RowID"], "SampleID": test["SampleID"], "qid": test["qid"], "pred": pr_cur}).to_parquet(ART / f"testpred_{a.tag}__cur.parquet")
        pd.DataFrame({"RowID": test["RowID"], "SampleID": test["SampleID"], "qid": test["qid"], "pred": pr}).to_parquet(ART / f"testpred_{a.tag}.parquet")
        print("saved", ART / f"testpred_{a.tag}.parquet", pr.min().round(3), pr.mean().round(3), pr.max().round(3))
    else:
        name = a.name or f"nnh_ep{a.epochs}"
        run_experiment(name, predict_factory(seeds=a.seeds, watch=a.watch, **kw), levels=tuple(a.levels), notes=f"ハイブリッド NN(ペア特徴 MLP + 二塔) {kw}")
