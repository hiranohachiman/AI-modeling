"""基準線を内部LBに登録する。

  const            : 定数 (gmean 0.5 相当)
  random           : 乱数
  user_rate        : 回答者yes率のみ(可視設問から計算) → 回答者別AUCは0.5付近、設問別AUCの単体性能
  brand_oracle     : 設問ベース率(検証設問の正解を使う参照値) → 設問別AUCは0.5付近
  brand_est        : ベース率を category×qtype の学習側平均で推定
  additive_oracle  : logit(user_rate) + logit(brand_oracle)  ← 加法モデルの上限
  additive_est     : logit(user_rate) + logit(brand_est)     ← 外部知識なしの現実的な加法基準
  ceiling_wave     : 同ブランド1波目の生スコアで2波目を予測(参照値。fold と無関係に2波目設問のみで計算)

実行: python run_baselines.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logit

from data import question_meta, target_matrices
from features import build_long, question_features, user_response_features
from folds import Split
from lb import run_experiment
from metric import competition_score


def _frame(sp: Split) -> pd.DataFrame:
    return build_long(sp.valid_qids)[["SampleID", "qid"]]


def p_const(sp: Split) -> pd.DataFrame:
    d = _frame(sp); d["pred"] = 0.5; return d


def p_random(sp: Split) -> pd.DataFrame:
    d = _frame(sp); d["pred"] = np.random.RandomState(sp.fold).rand(len(d)); return d


def _user_rate(sp: Split) -> pd.Series:
    u = user_response_features(sp.train_qids, n_svd=0)["u_yes_rate"]
    return u.fillna(u.mean())  # 可視設問を1問も答えていない回答者は全体平均


def p_user_rate(sp: Split) -> pd.DataFrame:
    d = _frame(sp); d["pred"] = d["SampleID"].map(_user_rate(sp)).values; return d


def p_brand_oracle(sp: Split) -> pd.DataFrame:
    d = _frame(sp)
    q = question_features(sp.train_qids, sp.valid_qids)
    d["pred"] = d["qid"].map(q["q_base_oracle"]).values; return d


def p_brand_est(sp: Split) -> pd.DataFrame:
    d = _frame(sp)
    q = question_features(sp.train_qids, sp.valid_qids)
    d["pred"] = d["qid"].map(q["q_base_est"]).values; return d


def _additive(sp: Split, col: str) -> pd.DataFrame:
    d = _frame(sp)
    q = question_features(sp.train_qids, sp.valid_qids)
    u = _user_rate(sp)
    lu = logit(np.clip(d["SampleID"].map(u).values, 0.01, 0.99))
    lq = logit(np.clip(d["qid"].map(q[col]).values, 0.01, 0.99))
    d["pred"] = lu + lq
    return d


def p_additive_oracle(sp: Split) -> pd.DataFrame:
    return _additive(sp, "q_base_oracle")


def p_additive_est(sp: Split) -> pd.DataFrame:
    return _additive(sp, "q_base_est")


def ceiling_wave() -> None:
    """参照値: 同ブランド1波目の生スコア(+設問ベース率オラクル)で2波目を予測。"""
    raw, ybin, yord = target_matrices()
    meta = question_meta()
    w1 = meta[meta.wave == 1].set_index("brand_code")["qid"]
    w2 = meta[meta.wave == 2].set_index("brand_code")["qid"]
    common = w1.index.intersection(w2.index)
    truth = build_long(w2[common].tolist())
    p = yord[w1[common].tolist()].copy(); p.columns = w2[common].tolist()
    pl = p.stack(future_stack=True).dropna().rename("pred"); pl.index.names = ["SampleID", "qid"]
    d = truth.merge(pl.reset_index(), on=["SampleID", "qid"], how="inner")
    s1 = competition_score(d)
    base = ybin[w2[common].tolist()].mean()
    d["pred"] = d["pred"] * 1.5 + logit(np.clip(d["qid"].map(base).values, 0.01, 0.99))
    s2 = competition_score(d)
    print(f"[ceiling] 1波目生スコア→2波目            : {s1}")
    print(f"[ceiling] 1波目生スコア+ベース率→2波目     : {s2}")
    from lb import _append
    import time
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    _append([
        {"timestamp": ts, "name": "ceiling_wave1_raw", "level": "REF", "method": "pooled", **s1.as_dict(),
         "notes": "同ブランド1波目の生スコアで2波目を予測(2波目設問のみ)"},
        {"timestamp": ts, "name": "ceiling_wave1_raw+base", "level": "REF", "method": "pooled", **s2.as_dict(),
         "notes": "同上 + 設問ベース率(オラクル)"},
    ])


if __name__ == "__main__":
    ceiling_wave()
    for name, fn in [
        ("const", p_const), ("random", p_random),
        ("user_rate", p_user_rate), ("brand_oracle", p_brand_oracle), ("brand_est", p_brand_est),
        ("additive_oracle", p_additive_oracle), ("additive_est", p_additive_est),
    ]:
        run_experiment(name, fn, notes="baseline", verbose=False)
    from lb import show
    pd.set_option("display.width", 200)
    print(show(method="pooled").to_string(index=False))
