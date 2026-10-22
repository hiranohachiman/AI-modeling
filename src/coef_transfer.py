"""係数転移モデル(アンサンブル要員): 「回答の転移」ではなく「係数の転移」。

  1. 学習側の各設問 k について、回答者プロファイル(profile_items の 286 項目 + 回答スタイル)→ y_k のロジスティック回帰を当てる(β_k)。
  2. 未知ブランド j の係数は、LLM 類似ブランド重み(llm_sim)と属性 kNN で学習ブランドの β を加重平均して作る(β_j = Σ w_jk β_k)。
  3. z_ij = x_i・β_j を予測スコアとする(水準は持たないのでブレンドでは rank 構成として扱う)。

既存メンバー(LGB/NN は回答の転移特徴 x_knn/x_lsim を入力にする、双線形は低ランク)と帰納バイアスが異なる。

  python coef_transfer.py --levels L3 L2 L1 --name coef1
  python coef_transfer.py --test --tag coef
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from brand_features import NUM, attach
from data import ART, CFG, FILES, question_meta, target_matrices
from features import build_long
from folds import Split
from llm_sim import load_sim
from model_lgb import train_qinfo
from profile_items import item_matrix


class CoefTransfer:
    def __init__(self, train_qids: list[str], C: float = 0.05, k_attr: int = 5, w_sim: float = 0.7, use_resp: bool = True,
                 resp_scale: float = 1.0):
        self.train_qids, self.C, self.k_attr, self.w_sim = train_qids, C, k_attr, w_sim
        self.use_resp, self.resp_scale = use_resp, resp_scale

    def _user_matrix(self, exclude_brand: str | None = None) -> np.ndarray:
        """プロファイル項目 + 回答スタイル + 学習ブランドへの回答(中心化、欠損 0)。学習設問 k 用には自ブランドの列を 0 にし、
        スタイルも自ブランド抜きで計算する(列の並びは固定なので係数ベクトルが揃う)。"""
        _, ybin, yord = target_matrices()
        qs = self.train_qids if exclude_brand is None else [q for q in self.train_qids if not q.endswith("_" + exclude_brand)]
        yb, yo = ybin[qs], yord[qs]
        style = np.column_stack([yb.mean(1).fillna(0.2), yo.mean(1).fillna(0.5), yo.std(1).fillna(0.3)])
        R = self.R.copy()
        if exclude_brand is not None and self.use_resp:
            own = [i for i, q in enumerate(self.train_qids) if q.endswith("_" + exclude_brand)]
            R[:, own] = 0.0
        parts = [self.Z, (style - self.style_mu) / self.style_sd] + ([R] if self.use_resp else [])
        return np.column_stack(parts).astype(np.float32)

    def fit(self, tr_q: pd.DataFrame):
        _, ybin, yord = target_matrices()
        Z, _ = item_matrix()
        Z = Z.clip(-4, 4).reindex(ybin.index).fillna(0.0)
        self.users = ybin.index
        self.Z = Z.values.astype(np.float32)
        yb, yo = ybin[self.train_qids], yord[self.train_qids]
        self.R = (yo - yo.mean()).fillna(0.0).values.astype(np.float32) * self.resp_scale
        s = np.column_stack([yb.mean(1).fillna(0.2), yo.mean(1).fillna(0.5), yo.std(1).fillna(0.3)])
        self.style_mu, self.style_sd = s.mean(0), s.std(0) + 1e-6
        # 設問ごとのロジスティック回帰
        self.beta: dict[str, np.ndarray] = {}
        cache: dict[str, np.ndarray] = {}
        for q in self.train_qids:
            b = q.split("_")[-1]
            if b not in cache:
                cache[b] = self._user_matrix(exclude_brand=b)
            X = cache[b]
            y = ybin[q]
            m = y.notna().values
            yy = y.values[m]
            if yy.min() == yy.max():
                continue
            clf = LogisticRegression(C=self.C, max_iter=300).fit(X[m], yy)
            self.beta[q] = clf.coef_[0].astype(np.float32)
        # ブランド単位の係数(両波平均)
        tq = tr_q.copy(); tq["brand_code"] = [q.split("_")[-1] for q in tq.index]
        self.brand_beta = {}
        for b, g in tq.groupby("brand_code"):
            bs = [self.beta[q] for q in g.index if q in self.beta]
            if bs:
                self.brand_beta[b] = np.mean(bs, 0)
        self.brand_name = {b: str(g["brand_name"].iloc[0]).replace("_企業認知", "") for b, g in tq.groupby("brand_code")}
        self.name_to_code = {v: k for k, v in self.brand_name.items()}
        self.brand_cat = {b: g["category"].iloc[0] for b, g in tq.groupby("brand_code")}
        # 属性 kNN 用
        tb = attach(tq.drop_duplicates("brand_code").set_index("brand_code"))
        self.attr_codes = tb.index.tolist()
        A = tb[["b_" + f for f in NUM]].astype(float)
        self.attr_mu, self.attr_sd = A.mean(), A.std().replace(0, 1)
        self.attr = ((A - self.attr_mu) / self.attr_sd).fillna(0).values
        sim = load_sim()
        self.sim = {t: list(zip(g["neighbor"], g["weight"])) for t, g in sim.groupby("target")}
        self.Xfull = self._user_matrix()
        return self

    def _coef_for(self, qid: str, row: pd.Series, exclude_same_cat: bool) -> np.ndarray:
        own = qid.split("_")[-1]
        bname = str(row["brand_name"]).replace("_企業認知", "")
        cat = row.get("category")
        ok = lambda b: b != own and b in self.brand_beta and not (exclude_same_cat and pd.notna(cat) and self.brand_cat.get(b) == cat)
        # LLM 類似ブランド
        w_sim: dict[str, float] = {}
        for nb, wt in self.sim.get(bname, []):
            b = self.name_to_code.get(nb)
            if b is not None and ok(b):
                w_sim[b] = w_sim.get(b, 0.0) + wt
        # 属性 kNN
        qa = attach(pd.DataFrame([row]).assign(brand_name=row["brand_name"]))
        v = ((qa[["b_" + f for f in NUM]].astype(float).iloc[0] - self.attr_mu) / self.attr_sd).fillna(0).values
        d = np.sqrt(((self.attr - v) ** 2).sum(1))
        order = [self.attr_codes[i] for i in np.argsort(d) if ok(self.attr_codes[i])][: self.k_attr]
        w_knn = {b: 1.0 / len(order) for b in order}
        beta = np.zeros_like(next(iter(self.brand_beta.values())))
        if w_sim:
            tot = sum(w_sim.values())
            beta += self.w_sim * sum(self.brand_beta[b] * (w / tot) for b, w in w_sim.items())
            beta += (1 - self.w_sim) * sum(self.brand_beta[b] * w for b, w in w_knn.items())
        else:
            beta += sum(self.brand_beta[b] * w for b, w in w_knn.items())
        return beta

    def predict(self, pairs: pd.DataFrame, q: pd.DataFrame, exclude_same_cat: bool = False) -> np.ndarray:
        B = np.stack([self._coef_for(qid, row, exclude_same_cat) for qid, row in q.iterrows()])
        qpos = {k: i for i, k in enumerate(q.index)}
        u = self.users.get_indexer(pairs["SampleID"]); j = pairs["qid"].map(qpos).values
        z = (self.Xfull[u] * B[j]).sum(1)
        return expit(z)


def predict_factory(**kw):
    def _fn(sp: Split) -> pd.DataFrame:
        tr_q = train_qinfo(sp.train_qids); va_q = train_qinfo(sp.valid_qids)
        m = CoefTransfer(sp.train_qids, **kw).fit(tr_q)
        va = build_long(sp.valid_qids)
        out = va[["SampleID", "qid"]].copy(); out["pred"] = m.predict(out, va_q)
        return out
    return _fn


if __name__ == "__main__":
    from lb import run_experiment
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", nargs="+", default=["L3"])
    ap.add_argument("--C", type=float, default=0.05)
    ap.add_argument("--k_attr", type=int, default=5)
    ap.add_argument("--w_sim", type=float, default=0.7)
    ap.add_argument("--no_resp", action="store_true", help="学習ブランドへの回答を回答者特徴に使わない(プロファイルのみ)")
    ap.add_argument("--resp_scale", type=float, default=1.0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--tag", default="coef")
    a = ap.parse_args()
    kw = dict(C=a.C, k_attr=a.k_attr, w_sim=a.w_sim, use_resp=not a.no_resp, resp_scale=a.resp_scale)
    if a.test:
        meta = question_meta(); all_q = meta["qid"].tolist(); tr_q = train_qinfo(all_q)
        test = pd.read_csv(FILES["test"]).rename(columns={"QuestionID": "qid"})
        tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str})
        te_q = tq.set_index("qid")[["wave", "n_choices", "qtype", "train_category", "brand_name", "picat", "scale"]].rename(columns={"train_category": "category"})
        pr = CoefTransfer(all_q, **kw).fit(tr_q).predict(test[["SampleID", "qid"]], te_q)
        pd.DataFrame({"RowID": test["RowID"], "SampleID": test["SampleID"], "qid": test["qid"], "pred": pr}).to_parquet(ART / f"testpred_{a.tag}.parquet")
        print("saved", ART / f"testpred_{a.tag}.parquet", pr.min().round(3), pr.mean().round(3), pr.max().round(3))
    else:
        run_experiment(a.name or f"coef_C{a.C}", predict_factory(**kw), levels=tuple(a.levels), notes=f"係数転移モデル {kw}")
