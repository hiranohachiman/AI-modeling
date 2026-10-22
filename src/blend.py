"""保存済み OOF(artifacts/oof/{name}__{level}.parquet)を使ったブレンド評価。

  python blend.py L3 lgb_v2_xcat_bin lgb_v2_xcat_rank            # 等重みランク平均
  python blend.py L3 lgb_v2_xcat_bin:2 lgb_v2_xcat_rank:1        # 重み付き
  python blend.py L3 lgb_v2_xcat_bin lgb_v2_xcat_rank --grid     # 2モデルの重みを格子探索

fold ごとにランク正規化してから加重平均し、perfold 指標(主指標)で評価する。
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from data import ART
from metric import competition_score


def load(name: str, level: str) -> pd.DataFrame:
    return pd.read_parquet(ART / "oof" / f"{name}__{level}.parquet")


def rank_in_fold(df: pd.DataFrame, col: str = "pred") -> pd.Series:
    return df.groupby("fold")[col].rank(pct=True)


def blend_score(frames: list[pd.DataFrame], weights: list[float]) -> tuple[float, float, float]:
    base = frames[0][["SampleID", "qid", "y", "fold"]].copy()
    acc = np.zeros(len(base))
    for f, w in zip(frames, weights):
        m = base.merge(f[["SampleID", "qid", "pred", "fold"]], on=["SampleID", "qid", "fold"], how="left")
        acc += w * rank_in_fold(m).values
    base["pred"] = acc / sum(weights)
    us, qs, gs = [], [], []
    for _, g in base.groupby("fold"):
        s = competition_score(g)
        us.append(s.auc_user); qs.append(s.auc_question); gs.append(s.gmean)
    return float(np.mean(us)), float(np.mean(qs)), float(np.mean(gs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("level")
    ap.add_argument("models", nargs="+", help="name または name:weight")
    ap.add_argument("--grid", action="store_true")
    a = ap.parse_args()
    names, ws = [], []
    for m in a.models:
        n, _, w = m.partition(":")
        names.append(n); ws.append(float(w) if w else 1.0)
    frames = [load(n, a.level) for n in names]
    for n, f in zip(names, frames):
        u, q, g = blend_score([f], [1.0])
        print(f"{n:40s} user={u:.4f} question={q:.4f} gmean={g:.4f}")
    if a.grid and len(frames) == 2:
        print("\n重み格子(model0 の重み):")
        for w0 in np.linspace(0, 1, 11):
            u, q, g = blend_score(frames, [w0, 1 - w0])
            print(f"  w0={w0:.1f}: user={u:.4f} question={q:.4f} gmean={g:.4f}")
    else:
        u, q, g = blend_score(frames, ws)
        print(f"\n{'BLEND ' + str(ws):40s} user={u:.4f} question={q:.4f} gmean={g:.4f}")
