"""LLM が推定した「ブランド × 性別×年代セグメント」の肯定率(config/llm_seg/seg_*.csv)による特徴。

  llm_seg_features(pairs, qinfo) → x_seg(回答者セグメントの logit 肯定率 − ブランド 8 セグメント平均 logit),
                                   x_seg_sex(性別差), x_seg_age(年代傾き)
複数モデルは logit 平均。絶対水準はベース率側で扱うので、ここでは相対差だけを使う。
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
from scipy.special import logit

from data import CFG, load_main

DIR = CFG / "llm_seg"
SEGS = ["M20", "M30", "M40", "M50", "F20", "F30", "F40", "F50"]


def load_seg(models: tuple[str, ...] | None = None) -> pd.DataFrame:
    """index=brand, columns=SEGS(logit, モデル平均)"""
    parts = []
    for f in sorted(glob.glob(str(DIR / "seg_*.csv"))):
        name = os.path.basename(f)[4:-4]
        if models and name not in models:
            continue
        s = pd.read_csv(f)
        s.columns = [c.strip() for c in s.columns]
        s["brand"] = s["brand"].astype(str).str.strip()
        s = s.drop_duplicates("brand").set_index("brand")[SEGS].apply(pd.to_numeric, errors="coerce").clip(0.005, 0.995)
        parts.append(logit(s))
    if not parts:
        return pd.DataFrame(columns=SEGS)
    return pd.concat(parts).groupby(level=0).mean()


def user_segments() -> pd.Series:
    m = load_main().set_index("SampleID")
    sex = np.where(m["SEX_CD"] == 2, "F", "M")
    dec = (pd.to_numeric(m["AGE"], errors="coerce").clip(20, 59) // 10 * 10).astype(int).astype(str)
    return pd.Series([f"{a}{b}" for a, b in zip(sex, dec)], index=m.index)


def llm_seg_features(pairs: pd.DataFrame, qinfo: pd.DataFrame) -> pd.DataFrame:
    S = load_seg()
    useg = user_segments()
    X = pairs[["SampleID", "qid"]].copy()
    X["_seg"] = X["SampleID"].map(useg)
    bname = qinfo["brand_name"].astype(str).str.replace("_企業認知", "", regex=False)
    X["_b"] = X["qid"].map(bname)
    # ブランド別: セグメント logit − 平均、性別差(F−M 平均)、年代傾き(50−20 平均)
    rel = S.sub(S.mean(axis=1), axis=0)
    sexd = S[["F20", "F30", "F40", "F50"]].mean(axis=1) - S[["M20", "M30", "M40", "M50"]].mean(axis=1)
    aged = S[["M50", "F50"]].mean(axis=1) - S[["M20", "F20"]].mean(axis=1)
    long = rel.stack().rename("x_seg").reset_index(); long.columns = ["_b", "_seg", "x_seg"]
    X = X.merge(long, on=["_b", "_seg"], how="left")
    X["x_seg_sex"] = X["_b"].map(sexd).astype("float32")
    X["x_seg_age"] = X["_b"].map(aged).astype("float32")
    X["x_seg"] = X["x_seg"].astype("float32")
    return X.drop(columns=["_seg", "_b"])


if __name__ == "__main__":
    targets = set(pd.read_csv(DIR / "targets.csv")["brand"])
    for f in sorted(glob.glob(str(DIR / "seg_*.csv"))):
        s = pd.read_csv(f); s.columns = [c.strip() for c in s.columns]
        miss = sorted(targets - set(s["brand"].astype(str).str.strip()))
        print(f"{os.path.basename(f)}: {len(s)}行  抜け{len(miss)} {miss[:4]}  列{list(s.columns)}")
        print(s[SEGS].describe().loc[["mean", "min", "max"]].round(3).to_string())
    S = load_seg()
    print("合算:", S.shape)
    print(user_segments().value_counts().sort_index().to_dict())
