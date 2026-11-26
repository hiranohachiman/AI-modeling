"""セッション抜き(extra "sessout"): 行の設問と同じ調査日に聴取された学習設問を、回答由来の特徴の可視集合から除く。

背景: 設問文の調査日(MM/DD)= 1 回の配信(セッション)。学習 188 問は 43 日に分かれ、同じ日には同カテゴリのブランド群が
  まとめて聴取されている。同じ日に答えたブランド同士は回答の相関が高い(同カテゴリ・同日 0.61 / 波をまたぐと 0.49)。
  学習行の転移特徴(x_knn / x_fam / x_lsim)と同タイプ yes 率(sty_t)は同じブロックの兄弟ブランドへの「同じ日の回答」を
  含むので、学習時の予測力が過大になる(特徴単独の設問内 AUC: x_lsim_bin 0.871 → 同日を除くと 0.836)。
  テスト 138 問のうち 85 問は同じ調査日の学習設問が無く、兄弟ブランドへの回答はすべて別セッションのもの。
  → 学習行でも「行の調査日と同じ日の学習設問」を除いて特徴を作り、学習とテストの条件を揃える。

対象: 類似ブランド転移(knn_transfer / family_features / llm_sim_features)、回答スタイル(style_features / half_user_features)。
  u_yes_rate など全設問の集計(同じ日の設問は 188 問中 4〜5 問)はそのまま。

SESSOUT_ROWS=all(既定): 学習行・検証行・テスト行すべてで同じ日の学習設問を除く。
SESSOUT_ROWS=train     : 学習行だけ除く(検証/テスト行は同じ日の学習設問への回答も使う)。
"""
from __future__ import annotations

import os
from functools import lru_cache

import pandas as pd

from data import CFG, question_meta


@lru_cache(maxsize=None)
def date_map() -> pd.Series:
    """qid → 調査日(MM/DD)。学習設問(question_meta)とテスト設問(test_questions.csv)の両方。"""
    tr = question_meta().set_index("qid")["survey_date"].astype(str)
    te = pd.read_csv(CFG / "test_questions.csv").set_index("qid")["survey_date"].astype(str)
    return pd.concat([tr, te[~te.index.isin(tr.index)]])


def row_mode() -> str:
    return os.environ.get("SESSOUT_ROWS", "all")


def date_groups(qids: list[str], train_qids) -> dict:
    """設問を「除外する調査日」ごとにまとめる。None = 除外なし(調査日不明、または SESSOUT_ROWS=train のときの検証/テスト設問)。"""
    dm = date_map()
    tr = set(train_qids)
    only_train = row_mode() == "train"
    out: dict = {}
    for q in qids:
        d = dm.get(q)
        key = None if (d is None or pd.isna(d) or d == "nan" or (only_train and q not in tr)) else d
        out.setdefault(key, []).append(q)
    return out


def visible(train_qids: list[str], d) -> list[str]:
    """調査日 d の設問を除いた学習設問(d=None ならそのまま)。"""
    if d is None:
        return list(train_qids)
    dm = date_map()
    return [q for q in train_qids if dm.get(q) != d]


def by_date(fn, pairs: pd.DataFrame, qinfo: pd.DataFrame, train_q: pd.DataFrame, **kw) -> pd.DataFrame:
    """fn(pairs, qinfo, train_q, **kw) を調査日ごとに呼ぶ(その日の学習設問を train_q から除く)。行順は保証しない(merge で使う)。"""
    present = set(pairs["qid"].unique())
    parts = []
    for d, qs in date_groups([q for q in qinfo.index if q in present], train_q.index).items():
        sub = pairs.loc[pairs["qid"].isin(qs), ["SampleID", "qid"]]
        vis = train_q if d is None else train_q.loc[visible(list(train_q.index), d)]
        parts.append(fn(sub, qinfo.loc[qs], vis, **kw))
    return pd.concat(parts, ignore_index=True)


def style_by_date(pairs: pd.DataFrame, qinfo: pd.DataFrame, train_qids: list[str]) -> pd.DataFrame:
    """style_features を調査日ごとに呼ぶ。半分割の割り当て・学習行の判定は元の train_qids のまま(half_qids)。"""
    from style_features import style_features
    present = list(pairs["qid"].unique())
    parts = []
    for d, qs in date_groups(present, train_qids).items():
        sub = pairs.loc[pairs["qid"].isin(qs), ["SampleID", "qid"]]
        parts.append(style_features(sub, qinfo, visible(train_qids, d), half_qids=train_qids))
    return pd.concat(parts, ignore_index=True)
