"""後段補正: 未知カテゴリの設問で、カテゴリ購入意向(PI_CAT)の「使い残し」を足す。

    logit(p') = logit(p) + b[qtype] · x_picat_rel        (対象設問のみ。設問ごとの平均確率は補正前に戻すので水準は変えない)

  x_picat_rel = 設問に対応する PI_CAT 項目の平均 − その回答者の学習設問全体での平均(relfix と同じ基準)
  対象        = 学習側に同カテゴリが無い設問(q_xcat=1)のうち、qtype が QTYPES に含まれ、PI_CAT 対応があるもの

係数 b は学習データだけから算出する(規定: 後処理のパラメータは学習データから算出したものに限る):
  現行ブレンド(blend_params_*.json)の L2 = カテゴリ抜き OOF 予測を offset にしたロジスティック回帰で、
  同じ qtype・PI_CAT 対応ありの学習設問に対する x_picat_rel の係数を求める(= 未知カテゴリ条件でモデルが使い切れていない分)。
  既知カテゴリ(L1)では使い残しがほぼ 0 なので補正しない。

背景: モデルは qtype を特徴に持たず(notype)、未知カテゴリでは PI_CAT の効き方を全カテゴリ平均で学ぶ。
  「買いたい」型(美容・飲料)は効き方が平均より強く、カテゴリを丸ごと抜くと美容でも飲料でも同じ向きに使い残しが出る。

  python picat_stage2.py fit --params_file blend_params_sty.json [--qtypes buy]      → artifacts/picat_stage2.json(係数と交差検証の結果)
  blend_sub.py ... --stage2 picat_stage2.json                                          → テストのブレンド結果に適用
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from data import ART, CFG, question_meta


def _fit_offset(z: np.ndarray, y: np.ndarray, off: np.ndarray, l2: float = 1e-3, iters: int = 50) -> float:
    """logit(p) = off + b·z の b(ニュートン法、ごく弱い L2)。"""
    b = 0.0
    for _ in range(iters):
        p = expit(off + b * z)
        g = float(z @ (y - p)) - l2 * b
        h = float((z * z * p * (1 - p)).sum()) + l2
        step = g / h; b += step
        if abs(step) < 1e-8:
            break
    return b


def keep_level(l: np.ndarray, key: np.ndarray, qm: np.ndarray, iters: int = 8) -> np.ndarray:
    """logit l を設問ごとに平行移動して、設問平均の確率を qm(行ごとに持つ、設問内で一定)に合わせる。"""
    tgt = logit(np.clip(qm, 1e-4, 1 - 1e-4)); delta = np.zeros(len(l))
    for _ in range(iters):
        m = np.clip(pd.Series(expit(l + delta)).groupby(key).transform("mean").values, 1e-4, 1 - 1e-4)
        delta = delta + tgt - logit(m)
    return expit(l + delta)


def _picat_long(meta: pd.DataFrame) -> pd.DataFrame:
    """(SampleID, qid, x_picat)。2 値の PI 項目は 1/0 に直した値(CAT_SCALE=pibin)で作る。"""
    import category_map as cm
    old = os.environ.get("CAT_SCALE")
    os.environ["CAT_SCALE"] = "pibin"
    try:
        a = cm.affinity_features(meta)[["SampleID", "qid", "x_picat"]]
    finally:
        if old is None:
            os.environ.pop("CAT_SCALE", None)
        else:
            os.environ["CAT_SCALE"] = old
    return a


def _train_picat() -> pd.DataFrame:
    """学習 188 設問の x_picat を回答者×設問の表で返す(PI_CAT 対応なしの設問は欠損)。"""
    a = _picat_long(question_meta())
    return a.pivot(index="SampleID", columns="qid", values="x_picat")


def oof_blend_l2(params_file: str, alpha_file: str | None = None) -> pd.DataFrame:
    """現行ブレンドの L2 OOF 予測(blend_sub.py と同じ手順: 設問内相対 logit の加重平均 → 水準 → 再センタリング)。"""
    import fit_blend
    from model_lgb import recenter
    prm = json.loads((ART / params_file).read_text())
    names, rank, w, alpha = prm["configs"], prm["rank_configs"], np.array(prm["weights"], float), prm["alpha"]
    if alpha_file:
        alpha = float(json.loads((ART / alpha_file).read_text())["alpha"])
    fit_blend.LEVELS = ["L2"]
    bases = fit_blend.base_tables()
    d = fit_blend.load_level(names, "L2").reset_index(drop=True)
    w = w / w.sum()
    key = d["fold"].astype(str) + "_" + d["qid"].astype(str)
    Z = logit(d[names]); Zc = Z - Z.groupby(key.values).transform("mean")
    z = (Zc.values * w[None, :]).sum(1)
    bn = [n for n in names if n not in rank]; wb = np.array([w[names.index(n)] for n in bn])
    ref = (d[bn].values * wb[None, :]).sum(1) / wb.sum()
    lvl = logit(np.clip(pd.Series(ref).groupby(key.values).transform("mean").values, 1e-4, 1 - 1e-4))
    p = expit(z + lvl); out = np.zeros(len(d))
    for f, g in d.groupby("fold"):
        idx = g.index.values
        out[idx] = recenter(p[idx], g["qid"], bases[("L2", f)], alpha, ref=ref[idx])
    return d[["SampleID", "qid", "y", "fold"]].assign(p=out)


def fit(params_file: str, qtypes: list[str], out: str, alpha_file: str | None = None) -> dict:
    from folds import splits
    from metric import competition_score, fast_auc
    meta = question_meta().set_index("qid")
    D = oof_blend_l2(params_file, alpha_file)
    P = _train_picat()
    # x_picat_rel: その fold の学習設問での回答者平均との差(relfix と同じ基準)
    rel = np.full(len(D), np.nan)
    x_all = P.stack(future_stack=True).reindex(pd.MultiIndex.from_frame(D[["SampleID", "qid"]])).values
    for sp in splits("L2"):
        m = (D["fold"] == sp.fold).values
        ref = P[sp.train_qids].mean(axis=1)
        rel[m] = x_all[m] - D.loc[m, "SampleID"].map(ref).values
    D["rel"] = rel
    D["qt"] = D["qid"].map(meta["qtype"]); D["cat"] = D["qid"].map(meta["category"])
    D["l0"] = logit(np.clip(D["p"].values, 1e-5, 1 - 1e-5))
    D["key"] = D["fold"].astype(str) + "_" + D["qid"].astype(str)
    D["qm"] = D.groupby("key")["p"].transform("mean")
    pd.set_option("display.width", 220)
    print("=== L2 OOF での設問タイプ別の使い残し(PI_CAT 対応がある設問、全 fold をまとめて推定)")
    rows = []
    for t, g in D[D.rel.notna()].groupby("qt"):
        rows.append({"qtype": t, "設問数": g.key.nunique(), "カテゴリ": ",".join(sorted(g.cat.unique())), "b": _fit_offset(g.rel.values, g.y.values.astype(float), g.l0.values)})
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    coef, cv = {}, {}
    D["p2"] = D["p"].values
    for t in qtypes:
        tgt = (D.qt == t) & D.rel.notna()
        coef[t] = _fit_offset(D.loc[tgt, "rel"].values, D.loc[tgt, "y"].values.astype(float), D.loc[tgt, "l0"].values)
        # 交差検証: 他の fold(= 他のカテゴリ)だけで b を出し、その fold に当てる
        bs = {}
        for f in sorted(D.fold.unique()):
            tr = tgt & (D.fold != f); va = tgt & (D.fold == f)
            if va.sum() == 0:
                continue
            if tr.sum() == 0:
                bs[int(f)] = None; continue
            b = _fit_offset(D.loc[tr, "rel"].values, D.loc[tr, "y"].values.astype(float), D.loc[tr, "l0"].values); bs[int(f)] = round(b, 4)
            g = D[va]
            D.loc[va, "p2"] = keep_level(g.l0.values + b * g.rel.values, g.key.values, g.qm.values)
        qa = []
        for (c, k), h in D[tgt].groupby(["cat", "key"]):
            qa.append({"cat": c, "a0": fast_auc(h.y.values, h.p.values), "a1": fast_auc(h.y.values, h.p2.values)})
        Q = pd.DataFrame(qa); Q["d"] = Q.a1 - Q.a0
        T = Q.groupby("cat").agg(設問数=("d", "size"), 補正前=("a0", "mean"), 補正後=("a1", "mean"), 差=("d", "mean"), 上がった割合=("d", lambda x: float((x > 0).mean())))
        print(f"\n=== qtype={t}: 係数 b = {coef[t]:+.4f}(全 fold)。交差検証の係数 {bs}")
        print("--- 対象カテゴリの設問 AUC(他カテゴリから出した係数を当てた場合)"); print(T.round(4).to_string())
        cv[t] = {"b_by_fold": bs, "question_auc": {c: {"n": int(r.設問数), "before": round(float(r.補正前), 5), "after": round(float(r.補正後), 5)} for c, r in T.iterrows()}}
    s0 = [competition_score(g, p="p") for _, g in D.groupby("fold")]; s1 = [competition_score(g, p="p2") for _, g in D.groupby("fold")]
    g0, g1 = float(np.mean([s.gmean for s in s0])), float(np.mean([s.gmean for s in s1]))
    print("\n=== L2 perfold gmean(交差検証の補正): %.5f → %.5f (%+.5f)  回答者 AUC %+.5f / 設問 AUC %+.5f" % (
        g0, g1, g1 - g0, np.mean([s.auc_user for s in s1]) - np.mean([s.auc_user for s in s0]),
        np.mean([s.auc_question for s in s1]) - np.mean([s.auc_question for s in s0])))
    print("fold 別:", [(round(a.gmean, 4), round(b.gmean - a.gmean, 4)) for a, b in zip(s0, s1)])
    res = {"coef": {t: round(float(v), 5) for t, v in coef.items()}, "blend_params": params_file, "alpha_file": alpha_file,
           "oof_L2_gmean_cv": {"before": round(g0, 5), "after": round(g1, 5)}, "cv": cv,
           "procedure": "現行ブレンドの L2(カテゴリ抜き)OOF を offset にしたロジスティック回帰で、qtype ごとに x_picat_rel の係数を算出(PI_CAT 対応がある学習設問)。"
                        "テストでは学習側に同カテゴリが無く同じ qtype で PI_CAT 対応がある設問にだけ足し、設問平均の確率は補正前に戻す"}
    (ART / out).write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print("保存:", ART / out)
    return res


def apply_test(pred: np.ndarray, sample_ids: pd.Series, qids: pd.Series, stage2_file: str) -> np.ndarray:
    """テストのブレンド結果(再センタリング後の確率)に補正を当てる。対象外の設問の値は変えない。"""
    prm = json.loads((ART / stage2_file).read_text())
    tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str})
    te_meta = tq[["qid", "brand_name", "train_category", "picat", "scale"]].rename(columns={"train_category": "category"})
    xt = _picat_long(te_meta).set_index(["SampleID", "qid"])["x_picat"]
    ref = _train_picat().mean(axis=1)                       # 回答者の学習 188 設問での平均
    x = xt.reindex(pd.MultiIndex.from_arrays([sample_ids.values, qids.values])).values
    rel = x - sample_ids.map(ref).values
    info = tq.set_index("qid")
    xcat = qids.map(info["train_category"].isna()).values.astype(bool)
    qt = qids.map(info["qtype"]).values
    b = np.array([prm["coef"].get(t, 0.0) for t in qt]) * xcat
    only = [c for c in os.environ.get("STAGE2_ONLY_CATS", "").split(",") if c]
    if only:        # 切り分け用(診断): 指定した test_category の設問だけに当てる
        b = b * qids.map(info["test_category"]).isin(only).values
        print("  STAGE2_ONLY_CATS:", only)
    b = np.where(np.isnan(rel), 0.0, b); rel = np.nan_to_num(rel)
    p = np.clip(np.asarray(pred, float), 1e-5, 1 - 1e-5)
    qm = pd.Series(p).groupby(qids.values).transform("mean").values
    out = p.copy()
    m = b != 0
    out[m] = keep_level(logit(p[m]) + b[m] * rel[m], qids.values[m], qm[m])
    tgt = pd.DataFrame({"qid": qids.values[m]}).drop_duplicates().merge(tq[["qid", "brand_name", "test_category", "qtype"]], on="qid")
    print(f"後段補正(stage2): 係数 {prm['coef']}  対象 {len(tgt)} 問 / {qids.nunique()} 問")
    print("  対象カテゴリ:", tgt.groupby("test_category").size().to_dict())
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit"])
    ap.add_argument("--params_file", default="blend_params_sty.json")
    ap.add_argument("--qtypes", nargs="+", default=["buy"])
    ap.add_argument("--out", default="picat_stage2.json")
    ap.add_argument("--alpha_file", default=None, help="fit_level.py の出力。ブレンドの水準 alpha をこの値にして係数を出す(blend_sub.py --alpha_file と組で使う)")
    a = ap.parse_args()
    fit(a.params_file, a.qtypes, a.out, a.alpha_file)
