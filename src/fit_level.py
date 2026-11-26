"""設問水準の決め方(ブレンド後処理の alpha)を学習データの OOF から算出する。

  水準: logit(設問平均の目標) = alpha·logit(校正ベース率) + (1−alpha)·logit(モデルの生の設問平均)     (blend_sub.py の recenter と同じ)

背景: artifacts/oof/*.parquet の二値 LGB 系 OOF は再センタリング済み(水準 = ベース率)で保存されているため、
  そこからは「モデルの生の水準をどれだけ混ぜるか」を評価できない。ここでは基準構成 1 本(二値 LGB、relfix あり)の
  再センタリング前の OOF 予測(artifacts/oof_raw/)を使い、テストの構成に合わせた混合セットで alpha を比べる。

混合セット(回答者ごとに 188 問がそろう。指標は本番と同じ 回答者 AUC と設問 AUC の相乗平均):
  L2 の 5 fold(カテゴリ群)のうち 2〜3 個を「学習に無いカテゴリ」とみなす全 20 通り。それぞれについて
    未知カテゴリの設問                … L2(カテゴリ抜き)の予測
    既知カテゴリ・サブカテゴリは新規   … サブカテゴリ持ち出し(M0 = 既知カテゴリ扱い)の予測(茶・水・美容サプリ・スキンケア・冷蔵庫・格安通信の 54 問)
    それ以外の既知カテゴリ             … L1(ブランド抜き)の予測
  テスト 138 問は 未知カテゴリ 70 / 既知だが新サブカテゴリ(飲料・美容)58 / その他 10。

  python fit_level.py            → artifacts/level_alpha.json({"alpha": ..., "table": ...})
  blend_sub.py ... --alpha_file level_alpha.json   で --params_file の alpha を上書きする
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from data import ART
from folds import splits
from metric import competition_score
from model_lgb import recenter

RAW = ART / "oof_raw"
GRID = [round(0.05 * i, 2) for i in range(21)]      # 0, 0.05, ..., 1.0


def _leveled(S: pd.DataFrame, alpha: float) -> np.ndarray:
    cl = lambda p: np.clip(p, 1e-4, 1 - 1e-4)
    qm = S.groupby("qid")["raw"].transform("mean").values
    tgt = pd.Series(expit(alpha * logit(cl(S["base_rate"].values)) + (1 - alpha) * logit(cl(qm))), index=S["qid"].values)
    return recenter(S["raw"].values, S["qid"], tgt[~tgt.index.duplicated()], 1.0)


def main() -> None:
    S1 = pd.read_parquet(RAW / "base_relfix__L1.parquet"); S2 = pd.read_parquet(RAW / "base_relfix__L2.parquet")
    SC = pd.read_parquet(RAW / "base_relfix__subcat.parquet")
    assert S1.qid.nunique() == 188 and S2.qid.nunique() == 188
    sub_q = set(SC.qid.unique())
    fold_q = {sp.fold: set(sp.valid_qids) for sp in splits("L2")}
    P1 = {a: _leveled(S1, a) for a in GRID}; P2 = {a: _leveled(S2, a) for a in GRID}; PS = {a: _leveled(SC, a) for a in GRID}
    combos = [c for r in (2, 3) for c in itertools.combinations(sorted(fold_q), r)]
    rows = []
    for c in combos:
        unk = set().union(*[fold_q[f] for f in c])
        m2 = S2.qid.isin(unk).values                            # 未知カテゴリ役
        ms = (~SC.qid.isin(unk)).values                         # 新サブカテゴリ役(未知側に入ったカテゴリの分は除く)
        m1 = (~S1.qid.isin(unk) & ~S1.qid.isin(sub_q)).values   # その他の既知カテゴリ
        D = pd.concat([S2.loc[m2, ["SampleID", "qid", "y"]], SC.loc[ms, ["SampleID", "qid", "y"]], S1.loc[m1, ["SampleID", "qid", "y"]]], ignore_index=True)
        r = {"unknown_folds": "".join(map(str, c)), "n_unknown": int(S2.loc[m2, "qid"].nunique()), "n_newsub": int(SC.loc[ms, "qid"].nunique()),
             "n_other": int(S1.loc[m1, "qid"].nunique())}
        for a in GRID:
            D["p"] = np.concatenate([P2[a][m2], PS[a][ms], P1[a][m1]])
            s = competition_score(D, p="p"); r[f"a{a}"] = s.gmean; r[f"u{a}"] = s.auc_user
        rows.append(r)
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    show = [a for a in GRID if round(a * 20) % 5 == 0]
    print(R[["unknown_folds", "n_unknown", "n_newsub", "n_other"] + [f"a{a}" for a in show]].round(4).to_string(index=False))
    tab = {a: float(R[f"a{a}"].mean()) for a in GRID}
    best = max(tab, key=tab.get)
    print("\n混合セット 20 通りの平均 gmean(回答者 AUC):")
    for a in GRID:
        d = R[f"a{a}"] - R["a0.5"]
        print(f"  alpha={a:4.2f}: {tab[a]:.5f} ({R[f'u{a}'].mean():.5f})   alpha=0.5 との差 {d.mean():+.5f}  良化 {int((d > 0).sum())}/{len(d)}  最小 {d.min():+.4f}")
    print(f"→ alpha = {best}")
    out = {"alpha": best, "table_mean_gmean": {str(a): round(v, 5) for a, v in tab.items()},
           "wins_vs_0.5": {str(a): int((R[f"a{a}"] > R["a0.5"]).sum()) for a in GRID}, "n_sets": len(R),
           "procedure": "基準構成(二値 LGB, relfix)の再センタリング前 OOF(artifacts/oof_raw)で、L2 の fold 2〜3 個を未知カテゴリ役にした混合セット 20 通り"
                        "(未知 = L2 予測、新サブカテゴリ = サブカテゴリ持ち出し予測、他 = L1 予測)の平均 gmean が最大の alpha を 0.05 刻みの格子から選ぶ"}
    (ART / "level_alpha.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("保存:", ART / "level_alpha.json")


if __name__ == "__main__":
    main()
