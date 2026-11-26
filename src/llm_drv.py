"""LLM による「購入の決め手タイプ」ラベル(config/llm_drv/drv_*.csv、PROMPT.md 参照)から作る回答者×設問の交互作用特徴。

ブランド側: 消費価値観 9 軸 + 購買チャネル 10 軸の重み(−3〜3、複数 LLM の平均)。
回答者側: 各軸に対応する調査項目(axes.csv の items、SEN_xx / CH_xx)の z スコア平均。
特徴: x_drv_<axis> = w_brand[axis] × z_user[axis](軸ごと)、x_drv_val / x_drv_ch = 群内の和(|w| で正規化)、x_drv = 全体の和。

  python llm_drv.py   # 学習側設問で各特徴と回答の相関を表示
"""
from __future__ import annotations

import glob
import os
from functools import lru_cache

import numpy as np
import pandas as pd

from data import CFG
from profile_items import item_matrix

DIR = CFG / "llm_drv"


@lru_cache(maxsize=None)
def axes() -> pd.DataFrame:
    a = pd.read_csv(DIR / "axes.csv")
    a["items"] = a["items"].str.split(";")
    return a.set_index("axis")


def load_drv(models: tuple[str, ...] | None = None) -> pd.DataFrame:
    """brand → 軸重み(モデル平均)。"""
    ax = list(axes().index)
    parts = []
    for f in sorted(glob.glob(str(DIR / "drv_*.csv"))):
        name = os.path.basename(f)[4:-4]
        if models and name not in models:
            continue
        d = pd.read_csv(f)
        d.columns = [c.strip() for c in d.columns]
        d["brand"] = d["brand"].astype(str).str.strip()
        for c in ax:
            d[c] = pd.to_numeric(d.get(c), errors="coerce").fillna(0.0).clip(-3, 3)
        parts.append(d.groupby("brand")[ax].mean())
    if not parts:
        return pd.DataFrame(columns=ax)
    return pd.concat(parts).groupby(level=0).mean()


@lru_cache(maxsize=None)
def user_axes() -> pd.DataFrame:
    """SampleID × 軸: 対応項目の z スコア平均(欠損は 0)。"""
    Z, _ = item_matrix()
    Z = Z.clip(-4, 4)
    out = {}
    for axis, row in axes().iterrows():
        cols = [c for c in row["items"] if c in Z.columns]
        out[axis] = Z[cols].mean(1).fillna(0.0) if cols else pd.Series(0.0, index=Z.index)
    U = pd.DataFrame(out)
    # 群内で回答者平均を引く(「何にでも当てはまる」と答える回答スタイルを除き、どの軸が相対的に強いかにする)。
    # 価値観 9 軸は互いに 0.1〜0.4 の正相関を持つ
    for grp in ("value", "channel"):
        cols = [a for a in U.columns if axes().loc[a, "group"] == grp]
        U[cols] = U[cols].sub(U[cols].mean(1), axis=0)
    return (U - U.mean()) / U.std().replace(0, 1)


DRV_COLS: tuple[str, ...] = ("x_drv", "x_drv_val", "x_drv_ch")


def llm_drv_features(pairs: pd.DataFrame, qinfo: pd.DataFrame, per_axis: bool = True) -> pd.DataFrame:
    U = user_axes()
    W = load_drv()
    ax = axes()
    val_ax = [a for a in ax.index if ax.loc[a, "group"] == "value"]
    ch_ax = [a for a in ax.index if ax.loc[a, "group"] == "channel"]
    X = pairs[["SampleID", "qid"]].copy()
    cols = list(DRV_COLS) + ([f"x_drv_{a}" for a in ax.index] if per_axis else [])
    cache: dict[str, pd.DataFrame] = {}
    out = []
    for qid, row in qinfo.iterrows():
        b = str(row["brand_name"]).replace("_企業認知", "")
        if b not in cache:
            if b in W.index:
                w = W.loc[b]
                P = U * w.values[None, :]                       # 軸ごとの積
                f = pd.DataFrame(index=U.index)
                f["x_drv"] = P.sum(1) / max(np.abs(w).sum(), 1e-6)
                f["x_drv_val"] = P[val_ax].sum(1) / max(np.abs(w[val_ax]).sum(), 1e-6)
                f["x_drv_ch"] = P[ch_ax].sum(1) / max(np.abs(w[ch_ax]).sum(), 1e-6)
                if per_axis:
                    for a in ax.index:
                        f[f"x_drv_{a}"] = P[a]
            else:
                f = pd.DataFrame(np.nan, index=U.index, columns=cols)
            cache[b] = f.astype("float32")
        f = cache[b]
        sub = X[X["qid"] == qid]
        out.append(f.reindex(sub["SampleID"].values).set_index(sub.index))
    F = pd.concat(out).sort_index()
    return pd.concat([X, F], axis=1)


if __name__ == "__main__":
    from data import question_meta, target_matrices, to_long
    from scipy.stats import pearsonr
    meta = question_meta().set_index("qid")
    _, ybin, _ = target_matrices()
    pairs = to_long(ybin)
    F = llm_drv_features(pairs, meta)
    print("ブランド被覆:", F["x_drv"].notna().mean().round(3), " モデル:", [os.path.basename(f) for f in glob.glob(str(DIR / "drv_*.csv"))])
    m = F.merge(pairs, on=["SampleID", "qid"])
    for c in [c for c in F.columns if c.startswith("x_drv")]:
        rs = [pearsonr(g[c], g["y"])[0] for q, g in m.groupby("qid") if g[c].notna().all() and g[c].std() > 0 and g["y"].nunique() > 1]
        if rs:
            print(f"{c:22s} 設問内相関 平均 {np.mean(rs):+.3f}  (|r|>0.05 の設問 {np.mean(np.abs(rs) > 0.05):.0%})")
