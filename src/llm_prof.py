"""LLM が指定した「ブランド → 回答者プロファイル項目の重み」(config/llm_prof/prof_*.csv)によるスコア特徴。

  llm_prof_features(pairs, qinfo) → x_prof(重み付き和 / Σ|w|), x_prof_pi(PI/PS 項目のみ), x_prof_dem(その他項目のみ), q_prof_n

複数モデルの出力は (brand, item) ごとに重みを平均(欠けているモデルは 0 扱いにせず、出したモデル間の平均)。
ブランド属性(属性表の静的値)と違い、回答者ごとに値が変わる「回答者×設問」特徴。
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from data import CFG
from profile_items import item_matrix

DIR = CFG / "llm_prof"


def load_prof(models: tuple[str, ...] | None = None) -> pd.DataFrame:
    """brand, item, weight(モデル平均)"""
    _, catalog = item_matrix()
    valid = set(catalog.index)
    parts = []
    for f in sorted(glob.glob(str(DIR / "prof_*.csv"))):
        name = os.path.basename(f)[5:-4]
        if models and name not in models:
            continue
        s = pd.read_csv(f)
        s.columns = [c.strip().lower() for c in s.columns]
        s["brand"] = s["brand"].astype(str).str.strip(); s["item"] = s["item"].astype(str).str.strip()
        s["weight"] = pd.to_numeric(s["weight"], errors="coerce").clip(-3, 3)
        s = s.dropna(subset=["weight"])
        s = s[s["item"].isin(valid) & (s["weight"] != 0)].drop_duplicates(["brand", "item"])
        s["model"] = name
        parts.append(s)
    if not parts:
        return pd.DataFrame(columns=["brand", "item", "weight"])
    s = pd.concat(parts)
    n_models = s["model"].nunique()
    # モデル間で平均。出したモデルが少ない項目は重みを薄める(合意の無い項目を弱く)
    agg = s.groupby(["brand", "item"]).agg(weight=("weight", "sum"), n=("model", "nunique")).reset_index()
    agg["weight"] = agg["weight"] / n_models
    return agg[["brand", "item", "weight"]]


def llm_prof_features(pairs: pd.DataFrame, qinfo: pd.DataFrame) -> pd.DataFrame:
    Z, catalog = item_matrix()
    Z = Z.clip(-4, 4)       # 希少な二値項目の z スコアが巨大になり和を支配するのを防ぐ
    prof = load_prof()
    X = pairs[["SampleID", "qid"]].copy()
    idx = pd.MultiIndex.from_frame(X[["SampleID", "qid"]])
    by_b = {b: g for b, g in prof.groupby("brand")}
    # 項目グループ別スコア(学習ブランドでの検証では、グループを分けて線形結合すると単独 0.693 → 0.712 に上がる。PI と販路の寄与が大きい)
    gmask = {g: catalog.index.str.startswith(pre) for g, pre in GROUPS.items()}
    gmask["oth"] = ~np.logical_or.reduce(list(gmask.values()))
    cols: dict[str, dict] = {k: {} for k in ("x_prof",) + tuple(f"x_prof_{g}" for g in gmask)}
    n_items = {}
    cache: dict[str, tuple[dict, int]] = {}
    for qid, row in qinfo.iterrows():
        bname = str(row["brand_name"]).replace("_企業認知", "")
        n_items[qid] = 0
        if bname not in by_b:
            continue
        if bname not in cache:
            g = by_b[bname]
            w = pd.Series(g["weight"].values, index=g["item"].values).reindex(Z.columns).fillna(0.0)
            d = {"x_prof": pd.Series(Z.values @ w.values / max(np.abs(w).sum(), 1e-6), index=Z.index)}
            for gname, m in gmask.items():
                wg = w.where(m, 0.0); s = np.abs(wg).sum()
                d[f"x_prof_{gname}"] = pd.Series(Z.values @ wg.values / s, index=Z.index) if s > 0 else None
            cache[bname] = (d, int((w != 0).sum()))
        d, n = cache[bname]
        n_items[qid] = n
        for k, v in d.items():
            if v is not None:
                cols[k][qid] = v
    for name, c in cols.items():
        X[name] = pd.DataFrame(c).stack(future_stack=True).reindex(idx).values.astype("float32") if c else np.nan
    X["q_prof_n"] = X["qid"].map(n_items).astype("float32")
    return X


GROUPS = {"pi": ("PI_",), "ps": ("PS_",), "ch": ("CH_", "DRUGSTORE_USER", "CONVENIENCE_FREQ", "DEPT_USER"), "sym": ("SYM_",)}
PROF_COLS = ("x_prof",) + tuple(f"x_prof_{g}" for g in list(GROUPS) + ["oth"])


if __name__ == "__main__":
    _, catalog = item_matrix()
    valid = set(catalog.index)
    targets = set(pd.read_csv(DIR / "targets.csv")["brand"])
    for f in sorted(glob.glob(str(DIR / "prof_*.csv"))):
        s = pd.read_csv(f); s.columns = [c.strip().lower() for c in s.columns]
        bad_i = sorted(set(s["item"].astype(str).str.strip()) - valid)
        bad_b = sorted(set(s["brand"].astype(str).str.strip()) - targets)
        miss_b = sorted(targets - set(s["brand"].astype(str).str.strip()))
        print(f"{os.path.basename(f)}: {len(s)}行  ブランド{s['brand'].nunique()}  項目綴り不一致{len(bad_i)} {bad_i[:6]}  "
              f"ブランド綴り不一致{len(bad_b)} {bad_b[:4]}  抜け{len(miss_b)} {miss_b[:4]}  重み分布 {s['weight'].value_counts().sort_index().to_dict()}")
    p = load_prof()
    print("合算後:", len(p), "行, ブランド", p["brand"].nunique(), " 平均項目数", round(p.groupby("brand").size().mean(), 1))
    print("よく使われる項目:", p.groupby("item")["weight"].apply(lambda w: np.abs(w).sum()).sort_values(ascending=False).head(15).round(1).to_dict())
