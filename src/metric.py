"""公式指標: 回答者ごとのROC-AUCの平均 と 設問ごとのROC-AUCの平均 の相乗平均。

undefined (群内が全て0または全て1) の扱いは引数で切替:
  - "skip": 平均から除外 (既定)
  - "half": 0.5 として平均に含める
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Mann-Whitney による AUC。同順位は平均ランク。未定義なら nan。"""
    y = np.asarray(y, dtype=float)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def grouped_auc(df: pd.DataFrame, by: str, y: str = "y", p: str = "pred") -> pd.Series:
    out = {}
    for k, g in df.groupby(by, sort=False):
        out[k] = fast_auc(g[y].values, g[p].values)
    return pd.Series(out, name=f"auc_by_{by}")


@dataclass
class Score:
    auc_user: float
    auc_question: float
    n_user: int
    n_question: int
    n_user_undefined: int
    n_question_undefined: int

    @property
    def gmean(self) -> float:
        return float(np.sqrt(self.auc_user * self.auc_question))

    def as_dict(self) -> dict:
        return {
            "auc_user": round(self.auc_user, 5),
            "auc_question": round(self.auc_question, 5),
            "gmean": round(self.gmean, 5),
            "n_user": self.n_user,
            "n_question": self.n_question,
            "n_user_undef": self.n_user_undefined,
            "n_q_undef": self.n_question_undefined,
        }

    def __str__(self) -> str:
        return (f"gmean={self.gmean:.4f}  (user={self.auc_user:.4f} [n={self.n_user}, undef={self.n_user_undefined}], "
                f"question={self.auc_question:.4f} [n={self.n_question}, undef={self.n_question_undefined}])")


def competition_score(df: pd.DataFrame, y: str = "y", p: str = "pred",
                      user_col: str = "SampleID", q_col: str = "qid",
                      undefined: str = "skip") -> Score:
    """df: ロング形式 (SampleID, qid, y, pred)。y は 0/1。"""
    au = grouped_auc(df, user_col, y, p)
    aq = grouped_auc(df, q_col, y, p)
    nu_undef, nq_undef = int(au.isna().sum()), int(aq.isna().sum())
    if undefined == "half":
        au, aq = au.fillna(0.5), aq.fillna(0.5)
    else:
        au, aq = au.dropna(), aq.dropna()
    return Score(float(au.mean()), float(aq.mean()), len(au), len(aq), nu_undef, nq_undef)


def per_group_tables(df: pd.DataFrame, y: str = "y", p: str = "pred") -> tuple[pd.Series, pd.Series]:
    """診断用: 回答者別AUC・設問別AUC の Series を返す。"""
    return grouped_auc(df, "SampleID", y, p), grouped_auc(df, "qid", y, p)


if __name__ == "__main__":
    rng = np.random.RandomState(0)
    n = 10000
    d = pd.DataFrame({"SampleID": rng.randint(0, 100, n), "qid": rng.randint(0, 20, n)})
    d["y"] = (rng.rand(n) < 0.3).astype(int)
    d["pred"] = d["y"] * 0.5 + rng.rand(n)
    print(competition_score(d))
    from sklearn.metrics import roc_auc_score
    g = d[d.SampleID == 0]
    assert abs(fast_auc(g.y.values, g.pred.values) - roc_auc_score(g.y, g.pred)) < 1e-9
    print("fast_auc == sklearn OK")
