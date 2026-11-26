"""Semantic Similarity Rating (SSR) 特徴量.

論文 arXiv:2510.08338 の方式で、ペルソナ自由文回答と Likert アンカーの
埋め込みコサイン類似度から得た期待評点(EV) / P(r>=4) を、
回答者のペルソナ所属ソフト重みで展開する。

入力: config/llm_ssr/ssr_ev_*.csv (brand × persona)
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "config" / "llm_ssr"
PERS = ROOT / "config" / "llm_persona"

# 学習設問での cluster_y〜ssr 相関が高いペルソナ(パイロット 12 中の上位)
BEST_PERSONAS = ("P56", "P23", "P10", "P33", "P13", "P32", "P53", "P05")


@lru_cache(maxsize=8)
def load_ssr(kind: str = "ev_ruri", personas: tuple[str, ...] | None = None) -> pd.DataFrame:
    """kind: ev_ruri / ev_e5 / p4_ruri / p4_e5 / ens (ruri+e5 平均)"""
    if kind == "ens":
        a = pd.read_csv(DIR / "ssr_ev_ruri.csv")
        b = pd.read_csv(DIR / "ssr_ev_e5.csv")
        a["brand"] = a["brand"].astype(str).str.strip()
        b["brand"] = b["brand"].astype(str).str.strip()
        pcols = [c for c in a.columns if c.startswith("P")]
        out = a[["id", "brand_code", "brand"]].copy()
        for c in pcols:
            out[c] = 0.5 * (a[c].astype(float) + b[c].astype(float))
    else:
        path = DIR / f"ssr_{kind}.csv"
        out = pd.read_csv(path)
        out["brand"] = out["brand"].astype(str).str.strip()
    if personas:
        keep = ["id", "brand_code", "brand"] + [p for p in personas if p in out.columns]
        out = out[keep]
    # 同一ブランドが複数設問(例: 企業認知)で重複しうる → 先頭を採用
    return out.drop_duplicates("brand").set_index("brand")


def ssr_features(
    pairs: pd.DataFrame,
    qinfo: pd.DataFrame,
    kind: str = "ev_ruri",
    personas: tuple[str, ...] | None = BEST_PERSONAS,
) -> pd.DataFrame:
    """x_ssr / x_ssr_hard を返す。"""
    R = load_ssr(kind, personas=personas)
    pcols = [c for c in R.columns if c.startswith("P")]
    A = pd.read_parquet(PERS / "assign.parquet")
    W = A[pcols].copy()
    W = W.div(W.sum(axis=1).replace(0, np.nan), axis=0).fillna(1.0 / max(len(pcols), 1))

    X = pairs[["SampleID", "qid"]].copy()
    out_soft, out_hard = {}, {}
    cache: dict[str, tuple[pd.Series, pd.Series]] = {}
    for qid, row in qinfo.iterrows():
        b = str(row["brand_name"]).replace("_企業認知", "").strip()
        if b not in R.index:
            continue
        if b not in cache:
            r = R.loc[b, pcols].astype(float)
            soft = pd.Series(W.values @ r.values, index=W.index)
            hard = A["hard"].map(r.to_dict())
            cache[b] = (soft, hard)
        soft, hard = cache[b]
        sub = X[X["qid"] == qid]
        out_soft.update(dict(zip(sub.index, soft.reindex(sub["SampleID"].values).values)))
        out_hard.update(dict(zip(sub.index, hard.reindex(sub["SampleID"].values).values)))
    X["x_ssr"] = pd.Series(out_soft).reindex(X.index).astype("float32")
    X["x_ssr_hard"] = pd.Series(out_hard).reindex(X.index).astype("float32")
    return X
