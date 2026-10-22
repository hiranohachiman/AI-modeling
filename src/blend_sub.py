"""複数構成のテスト予測(artifacts/testpred_{tag}.parquet)をブレンドして提出ファイルにする。

  python blend_sub.py OUT_TAG tagA tagB [tagC ...] [--weights 1 1 1] [--recenter 0.5] [--rank_tags rkq_fam]
  python blend_sub.py OUT_TAG tagA tagB tagC --params_file blend_params.json   # 重み・alpha・ランク構成を fit_blend.py の算出結果から読む

testpred_*.parquet には再センタリング前の生の予測確率が入っている前提(predict_test.py --recenter 0 で作る)。
ランク系(--rank_tags)は設問内の水準が無意味なので、全構成を「設問内相対 logit」にしてから加重平均し、
設問水準は recenter(alpha) で ベース率^alpha × 二値構成の平均水準^(1-alpha) に合わせる。
alpha=1 なら水準は校正ベース率のみ、alpha=0.5 は 2 水準の単純平均(既定)。
重みは手で指定せず、fit_blend.py が学習データ(OOF)から算出した blend_params.json を --params_file で渡す(規定対応)。
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from data import ART, CFG, FILES, question_meta
from model_lgb import base_rates, recenter, train_qinfo
from predict_test import to_unit


def test_base() -> pd.Series:
    meta = question_meta()
    tr_q = train_qinfo(meta["qid"].tolist())
    tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str})
    te_q = tq.set_index("qid")[["wave", "n_choices", "qtype", "train_category", "brand_name", "picat", "scale"]].rename(
        columns={"train_category": "category"})
    _, base_te = base_rates(tr_q, te_q, True)
    return base_te


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_tag")
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    ap.add_argument("--recenter", type=float, default=0.0, help="設問水準をベース率へ寄せる強さ alpha(0〜1)")
    ap.add_argument("--rank_tags", nargs="*", default=[], help="ランク目的関数の構成(水準を持たない)")
    ap.add_argument("--lvl_tags", nargs="*", default=None, help="設問水準の参照に使う構成(省略時はランク以外の全て)")
    ap.add_argument("--params_file", default=None, help="fit_blend.py の出力(artifacts/ 内)。重み・alpha・ランク構成の位置をここから取る")
    a = ap.parse_args()
    if a.params_file:
        prm = json.loads((ART / a.params_file).read_text())
        assert len(prm["weights"]) == len(a.tags), "params_file の構成数と tags の数が違う"
        a.weights = prm["weights"]; a.recenter = prm["alpha"]
        a.rank_tags = [a.tags[prm["configs"].index(c)] for c in prm["rank_configs"]]   # OOF 名 → 同じ位置のテスト tag
        print("ブレンドパラメータ(学習データから算出):", prm)
    w = np.array(a.weights or [1.0] * len(a.tags), float)
    assert len(w) == len(a.tags)
    sample = pd.read_csv(FILES["sample"])
    P = {}
    for t in a.tags:
        p = pd.read_parquet(ART / f"testpred_{t}.parquet")
        assert (p["RowID"].values == sample["RowID"].values).all(), f"{t}: RowID 順が違う"
        P[t] = np.clip(p["pred"].values.astype(float), 1e-4, 1 - 1e-4)
    qids = p["qid"]
    P = pd.DataFrame(P)
    bin_tags = a.lvl_tags if a.lvl_tags else [t for t in a.tags if t not in a.rank_tags]
    Z = logit(P)
    Zc = Z - Z.groupby(qids.values).transform("mean")               # 設問内相対 logit
    z = (Zc.values * w[None, :]).sum(1) / w.sum()
    if bin_tags:
        wb = np.array([w[a.tags.index(t)] for t in bin_tags])
        ref = (P[bin_tags].values * wb[None, :]).sum(1) / wb.sum()  # 二値構成の確率平均(設問水準の参照)
        lvl = logit(np.clip(pd.Series(ref).groupby(qids.values).transform("mean").values, 1e-4, 1 - 1e-4))
    else:
        assert a.recenter >= 1.0, "ランク構成のみの場合は --recenter 1.0 が必要"
        ref, lvl = None, 0.0
    pred = expit(z + lvl)                                            # 水準=二値構成の平均水準
    if a.recenter > 0:
        pred = recenter(pred, qids, test_base(), a.recenter, ref=ref)
    sub = pd.DataFrame({"RowID": sample["RowID"], "target": to_unit(pred)})
    out = ART / f"submission_{a.out_tag}.csv"
    sub.to_csv(out, index=False)
    print("出力:", out, sub.shape, " 範囲:", round(sub.target.min(), 3), "-", round(sub.target.max(), 3), " 欠損:", int(sub.target.isna().sum()))
    print("構成間のスピアマン相関:\n", P.corr(method="spearman").round(4).to_string())
    chk = pd.DataFrame({"SampleID": p["SampleID"], "qid": qids, "pred": pred})
    print("回答者内で138設問の予測値ユニーク数(中央値):", chk.groupby("SampleID")["pred"].nunique().median())
    qm = chk.groupby("qid")["pred"].mean()
    bt = test_base()
    print("設問平均 vs 校正ベース率: 相関=%.3f  平均絶対差=%.3f" % (np.corrcoef(qm, bt.loc[qm.index])[0, 1], np.abs(qm - bt.loc[qm.index]).mean()))
