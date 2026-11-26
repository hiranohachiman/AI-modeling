"""検証分割。全て「設問(ブランド)を抜く」分割で、回答者は常に全員が学習・検証の両方に現れる。

  L1: ランダムブランド KFold(楽観値)
  L2: カテゴリ GroupKFold(現実値)
  L3: 固定ホールドアウト(テスト模倣)
  LM: 混在検証(1 つのモデルで「未知カテゴリ」と「既知カテゴリの新しいブロック」を同時に予測する。テストの構成に最も近い)
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import pandas as pd

from data import CFG, question_meta


@dataclass
class Split:
    level: str
    fold: int
    train_qids: list[str]
    valid_qids: list[str]


def load_folds() -> pd.DataFrame:
    f = pd.read_csv(CFG / "folds.csv", dtype={"brand_code": str})
    return question_meta().merge(f, on="brand_code", how="left")


LM_WHOLE = ("appliance",)      # 複数ブロックあっても丸ごと未知カテゴリ役にするカテゴリ(買いたい系の未知カテゴリを検証に含めるため)


@lru_cache(maxsize=None)
def lm_folds(n_folds: int = 3) -> dict:
    """LM 用の brand_code → fold。ブロック = 同カテゴリ内で調査日を共有するブランドの連結成分(同じ日にまとめて聴取された兄弟)。
    ブロックが 1 つしか無いカテゴリと LM_WHOLE のカテゴリは丸ごと検証側に出る(未知カテゴリ役)。複数ブロックのカテゴリはブロックごとに別の fold へ
    (既知カテゴリだが同じ調査日の兄弟は学習側に無い = テストの既知カテゴリ設問の大半と同じ条件)。
    未知役・既知役それぞれ、設問数の多いブロックから順に、その役の設問数が最も少ない fold に入れる。"""
    m = question_meta()
    single, multi = [], []
    for c, g in m.groupby("category"):
        brands = sorted(g["brand_code"].unique()); parent = {b: b for b in brands}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        for _, h in g.groupby("survey_date"):
            bs = sorted(h["brand_code"].unique())
            for b in bs[1:]:
                parent[find(b)] = find(bs[0])
        comp: dict = {}
        for b in brands:
            comp.setdefault(find(b), []).append(b)
        if c in LM_WHOLE:
            comp = {brands[0]: brands}
        blocks = sorted(comp.values(), key=lambda bs: (-int(g["brand_code"].isin(bs).sum()), bs[0]))
        (single if len(blocks) == 1 else multi).append((c, [(bs, int(g["brand_code"].isin(bs).sum())) for bs in blocks]))
    out: dict = {}
    for group in (single, multi):
        cnt = [0] * n_folds
        for c, blocks in sorted(group, key=lambda t: (-sum(n for _, n in t[1]), t[0])):
            used: set = set()
            for bs, n in blocks:
                cand = [k for k in range(n_folds) if k not in used] or list(range(n_folds))
                k = min(cand, key=lambda j: (cnt[j], j))
                used.add(k); cnt[k] += n
                for b in bs:
                    out[b] = k
    return out


def splits(level: str) -> list[Split]:
    m = load_folds()
    out: list[Split] = []
    if level in ("L1", "L2"):
        col = "fold_l1" if level == "L1" else "fold_l2"
        for k in sorted(m[col].unique()):
            va = m.loc[m[col] == k, "qid"].tolist()
            tr = m.loc[m[col] != k, "qid"].tolist()
            out.append(Split(level, int(k), tr, va))
    elif level == "LM":
        fo = m["brand_code"].map(lm_folds())
        for k in sorted(fo.unique()):
            out.append(Split(level, int(k), m.loc[fo != k, "qid"].tolist(), m.loc[fo == k, "qid"].tolist()))
    elif level == "L3":
        va = m.loc[m["l3_holdout"] == 1, "qid"].tolist()
        tr = m.loc[m["l3_holdout"] != 1, "qid"].tolist()
        out.append(Split(level, 0, tr, va))
    else:
        raise ValueError(level)
    return out


if __name__ == "__main__":
    for lv in ("L1", "L2", "L3", "LM"):
        for s in splits(lv):
            print(lv, s.fold, "train", len(s.train_qids), "valid", len(s.valid_qids))
