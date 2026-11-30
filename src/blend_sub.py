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
    ap.add_argument("--lvl_equal", action="store_true", help="設問水準の参照(lvl_tags)を等重みで平均する(並びの重みを変えても水準を変えない)")
    ap.add_argument("--params_file", default=None, help="fit_blend.py の出力(artifacts/ 内)。重み・alpha・ランク構成の位置をここから取る")
    ap.add_argument("--stage2", default=None, help="picat_stage2.py fit の出力(artifacts/ 内)。未知カテゴリ設問の PI_CAT 後段補正(係数は学習データの OOF から算出)")
    ap.add_argument("--sess", default=None, help="session_fix.py fit の出力(artifacts/ 内)。同じ調査日に聴取された学習ブランドへの回答による後段補正(係数は学習データの OOF から算出)")
    ap.add_argument("--resp", default=None, help="resp_level.py fit の出力(artifacts/ 内)。回答者ごとの全体的な高さをプロファイル側へ寄せる後段補正(γ は学習データの交差検証予測から算出)")
    ap.add_argument("--ps", default=None, help="same_brand_ps.py fit の出力(artifacts/ 内)。同社学習ブランドの PS による後段補正(係数は学習データの OOF から算出)")
    ap.add_argument("--alpha_file", default=None, help="fit_level.py の出力(artifacts/ 内)。設問水準の alpha をここの値(再センタリング前の OOF から算出)で上書きする")
    ap.add_argument("--ref_tags", nargs="*", default=None,
                    help="設問水準の参照(非ランク構成の確率平均)だけを別の構成群から取る。tags と同じ並び・同じ数で渡す(設問内の並びは tags、水準は ref_tags)")
    ap.add_argument("--norm_model_std", action="store_true",
                    help="設問内相対 logit をモデル全体の標準偏差で割って揃えてから加重平均する(モデル間スケール差を解消)")
    a = ap.parse_args()
    if a.params_file:
        prm = json.loads((ART / a.params_file).read_text())
        assert len(prm["weights"]) == len(a.tags), "params_file の構成数と tags の数が違う"
        a.weights = prm["weights"]; a.recenter = prm["alpha"]
        a.rank_tags = [a.tags[prm["configs"].index(c)] for c in prm["rank_configs"]]   # OOF 名 → 同じ位置のテスト tag
        print("ブレンドパラメータ(学習データから算出):", prm)
    if a.alpha_file:
        a.recenter = float(json.loads((ART / a.alpha_file).read_text())["alpha"])
        print(f"設問水準の alpha = {a.recenter}({a.alpha_file}: 再センタリング前の OOF から算出)")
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
    if a.norm_model_std:
        # ランク/二値/順序/NN 間で設問内 logit の分散が最大 1.7 倍違うため、モデル単位の std で揃えて平均する
        m_stds = Zc.std(axis=0).replace(0, 1.0)
        ref_std = float(m_stds[bin_tags].mean()) if bin_tags else float(m_stds.mean())
        Zc = Zc.div(m_stds, axis=1) * ref_std
        print("norm_model_std 適用: 元std=", m_stds.round(3).to_dict(), "基準std=", round(ref_std, 3))
    z = (Zc.values * w[None, :]).sum(1) / w.sum()
    if bin_tags:
        wb = np.ones(len(bin_tags)) if a.lvl_equal else np.array([w[a.tags.index(t)] for t in bin_tags])
        Pl = P
        if a.ref_tags:                                              # 水準の参照だけ別の構成群(同じ並び)から取る
            assert len(a.ref_tags) == len(a.tags), "ref_tags は tags と同じ数で渡す"
            Pl = {}
            for t, rt in zip(a.tags, a.ref_tags):
                if t in bin_tags:
                    pr = pd.read_parquet(ART / f"testpred_{rt}.parquet")
                    assert (pr["RowID"].values == sample["RowID"].values).all(), f"{rt}: RowID 順が違う"
                    Pl[t] = np.clip(pr["pred"].values.astype(float), 1e-4, 1 - 1e-4)
            Pl = pd.DataFrame(Pl)
            print("設問水準の参照:", [rt for t, rt in zip(a.tags, a.ref_tags) if t in bin_tags])
        ref = (Pl[bin_tags].values * wb[None, :]).sum(1) / wb.sum()  # 二値構成の確率平均(設問水準の参照)
        lvl = logit(np.clip(pd.Series(ref).groupby(qids.values).transform("mean").values, 1e-4, 1 - 1e-4))
    else:
        assert a.recenter >= 1.0, "ランク構成のみの場合は --recenter 1.0 が必要"
        ref, lvl = None, 0.0
    pred = expit(z + lvl)                                            # 水準=二値構成の平均水準
    if a.recenter > 0:
        pred = recenter(pred, qids, test_base(), a.recenter, ref=ref)
    if a.stage2:
        from picat_stage2 import apply_test
        pred = apply_test(pred, p["SampleID"], qids, a.stage2)
    if a.sess:
        from session_fix import apply_test as apply_sess
        pred = apply_sess(pred, p["SampleID"], qids, a.sess)
    if a.ps:
        from same_brand_ps import apply_to_pred as apply_ps
        pred = apply_ps(pred, p["SampleID"], qids, a.ps)
    if a.resp:
        from resp_level import apply_test as apply_resp
        pred = apply_resp(pred, p["SampleID"], qids, a.resp)
    import os
    if os.environ.get("SAVE_PRED"):                                  # 単調変換前の確率を保存(lb_probe.py の入力)
        pd.DataFrame({"RowID": sample["RowID"], "SampleID": p["SampleID"].values, "qid": qids.values, "p": pred}).to_parquet(os.environ["SAVE_PRED"], index=False)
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
