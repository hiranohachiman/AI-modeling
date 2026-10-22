"""検証分割。全て「設問(ブランド)を抜く」分割で、回答者は常に全員が学習・検証の両方に現れる。

  L1: ランダムブランド KFold(楽観値)
  L2: カテゴリ GroupKFold(現実値)
  L3: 固定ホールドアウト(テスト模倣)
"""
from __future__ import annotations

from dataclasses import dataclass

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


def splits(level: str) -> list[Split]:
    m = load_folds()
    out: list[Split] = []
    if level in ("L1", "L2"):
        col = "fold_l1" if level == "L1" else "fold_l2"
        for k in sorted(m[col].unique()):
            va = m.loc[m[col] == k, "qid"].tolist()
            tr = m.loc[m[col] != k, "qid"].tolist()
            out.append(Split(level, int(k), tr, va))
    elif level == "L3":
        va = m.loc[m["l3_holdout"] == 1, "qid"].tolist()
        tr = m.loc[m["l3_holdout"] != 1, "qid"].tolist()
        out.append(Split(level, 0, tr, va))
    else:
        raise ValueError(level)
    return out


if __name__ == "__main__":
    for lv in ("L1", "L2", "L3"):
        for s in splits(lv):
            print(lv, s.fold, "train", len(s.train_qids), "valid", len(s.valid_qids))
