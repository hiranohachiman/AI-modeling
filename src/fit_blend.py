"""ブレンド重みを学習データ(OOF 予測)から算出する。

  python fit_blend.py --oof rkq_prof4 ex5_prof_sim4 bil_noxcat --rank rkq_prof4 --alpha 0.5 --out blend_params.json

手順(規定「後処理のパラメータは学習データをもとに算出したものに限る」への対応):
  1. 各構成の OOF 予測(artifacts/oof/{name}__{level}.parquet, L1/L2/L3)を設問内相対 logit にする
  2. 重みの格子(合計 1、刻み 0.1)ごとに加重平均し、設問水準は blend_sub.py と同じ recenter(alpha) で付ける
  3. L1/L2/L3 の perfold gmean の平均が最大の重みを採用し、artifacts/{out} に保存する
blend_sub.py は --params_file でこのファイルを読む。alpha は 2 水準(校正ベース率・二値構成の平均水準)の単純平均 0.5 を既定とする。
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from data import ART
from folds import splits
from metric import competition_score
from model_lgb import base_rates, recenter, train_qinfo

LEVELS = ["L1", "L2", "L3"]


def base_tables() -> dict:
    out = {}
    for lv in LEVELS:
        for sp in splits(lv):
            _, b = base_rates(train_qinfo(sp.train_qids), train_qinfo(sp.valid_qids), True)
            out[(lv, sp.fold)] = b
    return out


def load_level(names: list[str], lv: str) -> pd.DataFrame:
    base = None
    for n in names:
        d = pd.read_parquet(ART / "oof" / f"{n}__{lv}.parquet")[["SampleID", "qid", "y", "fold", "pred"]]
        d[n] = np.clip(d["pred"].astype(float), 1e-4, 1 - 1e-4)
        d = d.drop(columns="pred")
        base = d if base is None else base.merge(d[["SampleID", "qid", "fold", n]], on=["SampleID", "qid", "fold"])
    return base


def blend_score(d: pd.DataFrame, names: list[str], rank: list[str], w: np.ndarray, alpha: float, bases: dict, lv: str) -> float:
    w = w / w.sum()
    key = d["fold"].astype(str) + "_" + d["qid"].astype(str)
    Z = logit(d[names]); Zc = Z - Z.groupby(key.values).transform("mean")
    z = (Zc.values * w[None, :]).sum(1)
    bin_names = [n for n in names if n not in rank]
    wb = np.array([w[names.index(n)] for n in bin_names])
    ref = (d[bin_names].values * wb[None, :]).sum(1) / wb.sum()
    lvl = logit(np.clip(pd.Series(ref).groupby(key.values).transform("mean").values, 1e-4, 1 - 1e-4))
    d = d.assign(p=expit(z + lvl))
    gs = []
    for f, g in d.groupby("fold"):
        g = g.copy()
        g["p"] = recenter(g["p"].values, g["qid"], bases[(lv, f)], alpha, ref=ref[g.index.values]) if alpha > 0 else g["p"].values
        gs.append(competition_score(g, p="p").gmean)
    return float(np.mean(gs))


def main(names: list[str], rank: list[str], alpha: float, out: str, step: float, levels: list[str]) -> None:
    global LEVELS
    LEVELS = levels
    bases = base_tables()
    data = {lv: load_level(names, lv).reset_index(drop=True) for lv in LEVELS}
    n = int(round(1 / step))
    grid = [np.array(w, float) / n for w in itertools.product(range(n + 1), repeat=len(names)) if sum(w) == n and all(w[i] > 0 for i, m in enumerate(names) if m not in rank)]
    rows = []
    for w in grid:
        r = {"w": tuple(np.round(w, 3))}
        for lv in LEVELS:
            r[lv] = blend_score(data[lv], names, rank, w, alpha, bases, lv)
        r["mean"] = float(np.mean([r[lv] for lv in LEVELS]))
        rows.append(r)
    df = pd.DataFrame(rows).sort_values("mean", ascending=False)
    pd.set_option("display.width", 200)
    print(df.head(10).round(4).to_string(index=False))
    best = df.iloc[0]
    params = {"configs": names, "rank_configs": rank, "weights": [float(x) for x in best["w"]], "alpha": alpha,
              "oof_gmean": {lv: round(float(best[lv]), 5) for lv in LEVELS}, "procedure": "grid search (step=%g) maximizing mean perfold gmean over %s OOF" % (step, "/".join(LEVELS))}
    (ART / out).write_text(json.dumps(params, ensure_ascii=False, indent=2))
    print("保存:", ART / out, params)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", nargs="+", required=True, help="OOF 名(artifacts/oof/{name}__L*.parquet)")
    ap.add_argument("--rank", nargs="*", default=[], help="ランク目的関数の構成(設問水準を持たない)")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--out", default="blend_params.json")
    ap.add_argument("--levels", nargs="+", default=LEVELS)
    a = ap.parse_args()
    main(a.oof, a.rank, a.alpha, a.out, a.step, a.levels)
