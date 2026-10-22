"""双線形(二塔)モデル: logit(y_ij) = (a_i ⊙ m_ij)ᵀ W b_j

  a_i : 回答者 i の学習設問への回答ベクトル(順序スコア、列平均で中心化、未回答=0)+ 切片
  b_j : 設問 j のブランド属性(数値・カテゴリ one-hot・qtype one-hot・校正ベース率 logit)+ 切片
  m_ij: 学習時は自ブランド(両波)の列をマスク(本番=未知ブランドの条件)。xcat 複製では同カテゴリ列もマスク
  W   : 学習設問 × 属性 の重み(属性ごとに「回答者の回答ベクトルのどの重み付き和が効くか」を学習)

kNN 転移(属性空間近傍 k 本の平均)と違い、全学習設問を属性ごとに学習した重みで使う。GBM と情報源が異なる
アンサンブル要員として使う。numpy + Adam(数十秒/fold)。

  python bilinear.py --levels L3            # 検証
  python bilinear.py --test --tag bil       # テスト予測 → artifacts/testpred_bil.parquet
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from brand_features import NUM, attach
from data import ART, CFG, FILES, question_meta, target_matrices
from features import QTYPE_FALLBACK, build_long
from folds import Split
from model_lgb import base_rates, train_qinfo


def _qfeats(q: pd.DataFrame, base: pd.Series, cats: list[str], qtypes: list[str], mu: pd.Series, sd: pd.Series) -> np.ndarray:
    q = attach(q.copy())
    num = ((q[["b_" + f for f in NUM]].astype(float) - mu) / sd).fillna(0).values
    cat = np.stack([(q["category"].values == c).astype(float) for c in cats], 1)
    qt = q["qtype"].map(lambda t: t if t in qtypes else QTYPE_FALLBACK.get(t, t)).values
    qty = np.stack([(qt == t).astype(float) for t in qtypes], 1)
    lb = logit(np.clip(base.loc[q.index].values.astype(float), 0.01, 0.99))[:, None]
    return np.hstack([np.ones((len(q), 1)), num, cat, qty, lb]).astype(np.float32)


class Bilinear:
    def __init__(self, train_qids: list[str], l2: float = 1e-3, lr: float = 0.01, epochs: int = 12, batch: int = 8192,
                 xcat: bool = True, seed: int = 0, profile: str = ""):
        self.train_qids = list(train_qids)
        self.l2, self.lr, self.epochs, self.batch, self.xcat, self.seed = l2, lr, epochs, batch, xcat, seed
        self.profile = profile   # 回答者プロファイル列のプレフィックス(カンマ区切り。例 "s_PI_CAT_,s_PS_CAT_")

    # ---- 回答者側
    def _user_matrix(self) -> tuple[np.ndarray, pd.Index]:
        _, _, yord = target_matrices()
        A = yord[self.train_qids]
        A = (A - A.mean()).fillna(0.0)
        parts = [pd.DataFrame({"_const": 1.0}, index=A.index), A]
        if self.profile:
            from features import static_user_features
            st = static_user_features().reindex(A.index)
            cols = [c for c in st.columns if any(c.startswith(p) for p in self.profile.split(","))]
            P = st[cols].astype(float)
            P = ((P - P.mean()) / P.std().replace(0, 1)).fillna(0.0)
            parts.append(P)
        A = pd.concat(parts, axis=1)
        return A.values.astype(np.float32), A.index

    def fit(self, tr_q: pd.DataFrame):
        rng = np.random.default_rng(self.seed)
        A, users = self._user_matrix()
        self.users = pd.Index(users)
        self.cats = sorted(tr_q["category"].dropna().unique())
        self.qtypes = sorted(tr_q["qtype"].unique())
        tq = attach(tr_q.copy())
        M = tq[["b_" + f for f in NUM]].astype(float)
        self.mu, self.sd = M.mean(), M.std().replace(0, 1)
        base_tr, _ = base_rates(tr_q, tr_q, True)
        base_x, _ = base_rates(tr_q, tr_q, True, xcat_train=True)
        B = _qfeats(tr_q, base_tr, self.cats, self.qtypes, self.mu, self.sd)
        Bx = _qfeats(tr_q, base_x, self.cats, self.qtypes, self.mu, self.sd)
        qpos = {q: i for i, q in enumerate(tr_q.index)}
        # マスク: 自ブランド列 / 同カテゴリ列(A の列 0 は切片なので +1)
        bcode = np.array([q.split("_")[-1] for q in self.train_qids])
        qcat = tr_q.loc[self.train_qids, "category"].values
        own = {q: np.where(bcode == q.split("_")[-1])[0] + 1 for q in tr_q.index}
        same = {q: np.where((qcat == tr_q.loc[q, "category"]) & pd.notna(tr_q.loc[q, "category"]))[0] + 1 for q in tr_q.index}
        long = build_long(self.train_qids)
        ui = self.users.get_indexer(long["SampleID"]); qi = long["qid"].map(qpos).values; y = long["y"].values.astype(np.float32)
        rows = [(ui, qi, y, 0)]
        if self.xcat:
            rows.append((ui, qi, y, 1))
        UI = np.concatenate([r[0] for r in rows]); QI = np.concatenate([r[1] for r in rows])
        Y = np.concatenate([r[2] for r in rows]); XC = np.concatenate([np.full(len(r[0]), r[3]) for r in rows])
        n, d = A.shape; L = B.shape[1]
        W = np.zeros((d, L), np.float32); mW = np.zeros_like(W); vW = np.zeros_like(W)
        b1, b2, eps, t = 0.9, 0.999, 1e-8, 0
        qids_arr = np.array(list(tr_q.index))
        own_mask = np.zeros((len(tr_q), d), np.float32); same_mask = np.zeros((len(tr_q), d), np.float32)
        for j, q in enumerate(qids_arr):
            own_mask[j, own[q]] = 1; same_mask[j, same[q]] = 1
        for ep in range(self.epochs):
            perm = rng.permutation(len(Y))
            for s in range(0, len(Y), self.batch):
                idx = perm[s:s + self.batch]
                u, q, yy, xc = UI[idx], QI[idx], Y[idx], XC[idx]
                mask = 1 - np.where(xc[:, None] == 1, np.maximum(own_mask[q], same_mask[q]), own_mask[q])
                Am = A[u] * mask
                Bq = np.where(xc[:, None] == 1, Bx[q], B[q])
                S = Am @ W
                z = (S * Bq).sum(1)
                g = (expit(z) - yy) / len(idx)
                gW = Am.T @ (g[:, None] * Bq) + self.l2 * W
                t += 1
                mW = b1 * mW + (1 - b1) * gW; vW = b2 * vW + (1 - b2) * gW * gW
                W -= self.lr * (mW / (1 - b1 ** t)) / (np.sqrt(vW / (1 - b2 ** t)) + eps)
        self.W, self.A = W, A
        return self

    def predict(self, pairs: pd.DataFrame, q: pd.DataFrame, base: pd.Series) -> np.ndarray:
        B = _qfeats(q, base, self.cats, self.qtypes, self.mu, self.sd)
        qpos = {k: i for i, k in enumerate(q.index)}
        u = self.users.get_indexer(pairs["SampleID"]); j = pairs["qid"].map(qpos).values
        S = self.A @ self.W                       # 本番は学習設問を全て使える(未知ブランドの列は無い)
        return expit((S[u] * B[j]).sum(1))


def predict_factory(**kw):
    def _fn(sp: Split) -> pd.DataFrame:
        tr_q = train_qinfo(sp.train_qids); va_q = train_qinfo(sp.valid_qids)
        _, base_va = base_rates(tr_q, va_q, True)
        m = Bilinear(sp.train_qids, **kw).fit(tr_q)
        va = build_long(sp.valid_qids)
        out = va[["SampleID", "qid"]].copy(); out["pred"] = m.predict(out, va_q, base_va)
        return out
    return _fn


if __name__ == "__main__":
    from lb import run_experiment
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", nargs="+", default=["L3"])
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--no_xcat", action="store_true")
    ap.add_argument("--profile", default="", help='回答者プロファイル列プレフィックス 例 "s_PI_CAT_,s_PS_CAT_"')
    ap.add_argument("--name", default=None)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--tag", default="bil")
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    kw = dict(l2=a.l2, lr=a.lr, epochs=a.epochs, xcat=not a.no_xcat, profile=a.profile)
    if a.test:
        meta = question_meta(); all_q = meta["qid"].tolist(); tr_q = train_qinfo(all_q)
        test = pd.read_csv(FILES["test"]).rename(columns={"QuestionID": "qid"})
        tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str})
        te_q = tq.set_index("qid")[["wave", "n_choices", "qtype", "train_category", "brand_name", "picat", "scale"]].rename(
            columns={"train_category": "category"})
        _, base_te = base_rates(tr_q, te_q, True)
        pr = np.zeros(len(test))
        for s in range(a.seeds):
            pr += Bilinear(all_q, seed=s, **kw).fit(tr_q).predict(test[["SampleID", "qid"]], te_q, base_te) / a.seeds
        pd.DataFrame({"RowID": test["RowID"], "SampleID": test["SampleID"], "qid": test["qid"], "pred": pr}).to_parquet(ART / f"testpred_{a.tag}.parquet")
        print("saved", ART / f"testpred_{a.tag}.parquet", pr.min().round(3), pr.mean().round(3), pr.max().round(3))
    else:
        name = a.name or f"bil_l2{a.l2}_ep{a.epochs}"
        run_experiment(name, predict_factory(**kw), levels=tuple(a.levels), notes=f"双線形モデル {kw}")
