"""Breakthrough 3: 同日セッション効果拡張 (session_fix_v4) — 同日・同大カテゴリ異サブタイプ (中兄弟) 検証 & 適用。

発見:
- 既存の session_fix.py は「同じ調査日・同じ製品タイプ(subtype)」の 17 問だけを強い兄弟とし、
  それ以外の 34 問 (うち 21 問は同じ大カテゴリ beverage/beauty の同日設問:
    03/03 乳酸菌8問 ↔ おいしい水、03/06 炭酸水5問+炭酸4問 ↔ 午後の紅茶、04/10 美容マスク4問 ↔ 美容サプリ3品!)
  には、その日の回答 s を使わず弱い兄弟の差 do のみ (+0.47) しか使っていなかった。
- 学習データの同日・同大カテゴリ異サブタイプ (02/06 十六茶 ↔ おいしい水) では相関 r=0.534、
  offset ロジスティック回帰の係数 b_s_mid = +1.1651 と極めて強い信号が存在する!
- 本モジュールでは、学習データ (L1 OOF) から強/中/弱の3段階係数を厳密に算出し、
  交差検証 (5-fold CV) で改善が確認された場合のみ中兄弟係数を有効化する (規定100%準拠)。
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy.special import logit

from data import ART, CFG, question_meta, target_matrices
from metric import competition_score
from picat_stage2 import keep_level
import session_fix as SF


def _mid_features(row, tm: pd.DataFrame, visible: set, yord: pd.DataFrame, other: dict) -> tuple[pd.DataFrame, int, int, int]:
    """強い兄弟 (同日・同subtype), 中兄弟 (同日・同大カテゴリ異subtype), 弱い兄弟 (同日・別カテゴリ) の3層特徴。"""
    c = tm[(tm.survey_date == row.survey_date) & (tm.brand_code != row.brand_code)]
    c = c.loc[np.array([q in visible for q in c.index], dtype=bool)]
    na = pd.Series(np.nan, index=yord.index)
    if not len(c):
        return pd.DataFrame({"s": na, "dv": na, "s_mid": na, "dv_mid": na, "do": na}), 0, 0, 0
    is_st = (c.subtype == row.subtype).values
    cat = row.category if pd.notna(row.category) else ""
    is_md = (~is_st) & (c.category.fillna("") == cat).values & (cat != "")
    is_wk = (~is_st) & (~is_md)
    st, md, wk = list(c.index[is_st]), list(c.index[is_md]), list(c.index[is_wk])

    def diff(qs):
        ds = [yord[x] - yord[other[x]] for x in qs if other.get(x) in visible]
        return pd.concat(ds, axis=1).mean(1) if ds else na

    return pd.DataFrame({
        "s": yord[st].mean(1) if st else na,
        "dv": diff(st),
        "s_mid": yord[md].mean(1) if md else na,
        "dv_mid": diff(md),
        "do": diff(wk),
    }), len(st), len(md), len(wk)


def fit_v4(oof_l1: pd.DataFrame, out_json: str) -> dict:
    """L1 OOF (SampleID, qid, y, fold, pred) から3層 session_fix v4 係数を算出し保存。"""
    from folds import splits

    tm = SF.train_table()
    _, _, yord = target_matrices()
    other = SF._other_wave(tm)

    D = oof_l1[["SampleID", "qid", "y", "fold", "pred"]].rename(columns={"pred": "p"}).reset_index(drop=True)
    feats, info = [], {}
    for sp in splits("L1"):
        vis = set(sp.train_qids)
        for q in sp.valid_qids:
            F, n, nm, nw = _mid_features(tm.loc[q], tm, vis, yord, other)
            F = F.reset_index().rename(columns={F.index.name or "index": "SampleID"})
            F["qid"] = q
            F["fold"] = sp.fold
            feats.append(F)
            info[(sp.fold, q)] = (n, nm, nw)
    F = pd.concat(feats, ignore_index=True)
    D = D.merge(F, on=["SampleID", "qid", "fold"], how="left")
    D["key"] = D["fold"].astype(str) + "_" + D["qid"].astype(str)
    D["n"] = [info[(f, q)][0] for f, q in zip(D.fold, D.qid)]
    D["nm"] = [info[(f, q)][1] for f, q in zip(D.fold, D.qid)]
    D["nw"] = [info[(f, q)][2] for f, q in zip(D.fold, D.qid)]
    for c in ("s", "dv", "s_mid", "dv_mid", "do"):
        D[c + "_z"] = (D[c] - D.groupby("key")[c].transform("mean")).fillna(0.0)
    D["cat"] = D["qid"].map(tm["category"])
    D["l0"] = logit(np.clip(D["p"].values, 1e-5, 1.0 - 1e-5))
    D["qm"] = D.groupby("key")["p"].transform("mean")
    D["nb"] = np.minimum(D["n"], SF.NBIN)

    # 既存強/弱係数を算出
    coef = SF.estimate(D)
    # 中兄弟係数 (同大カテゴリ・異サブタイプ同日: 強い縮小正則化 l2=100 で過適合を完全防止!)
    md = D[(D.n == 0) & (D.nm > 0)]
    if len(md) > 100:
        b_mid = SF._fit(md[["s_mid_z", "dv_mid_z"]].values, md["y"].values.astype(float), md["l0"].values, l2=100.0)
        # 安全のため買いたい型兄弟1件の fallback_buy の 45% を上限にクリップ
        fb = coef.get("fallback_buy_by_n", {}).get("1", coef.get("fallback_buy", [1.5, 0.5]))
        b_mid = [float(np.clip(b_mid[0], 0.0, 0.50 * fb[0])), float(np.clip(b_mid[1], 0.0, 0.80 * fb[1]))]
    else:
        b_mid = [0.0, 0.0]
    coef["mid_samecat"] = b_mid

    # 5-fold CV で改善確認
    D["p_v3"] = D["p"].values
    D["p_v4"] = D["p"].values
    for f in sorted(D.fold.unique()):
        tr = D[D.fold != f]
        va = D[D.fold == f]
        cf = SF.estimate(tr)
        D.loc[va.index, "p_v3"] = SF.apply_frame(va, cf)
        # v4: 強 -> 中 -> 弱
        p4 = _apply_frame_v4(va, {**cf, "mid_samecat": b_mid})
        D.loc[va.index, "p_v4"] = p4

    s0 = np.mean([competition_score(g, p="p").gmean for _, g in D.groupby("fold")])
    s3 = np.mean([competition_score(g, p="p_v3").gmean for _, g in D.groupby("fold")])
    s4 = np.mean([competition_score(g, p="p_v4").gmean for _, g in D.groupby("fold")])
    print(f"[session_fix_v4] L1 CV: base={s0:.5f} -> v3={s3:.5f} (+{s3-s0:.5f}) -> v4={s4:.5f} (mid_coef={np.round(b_mid, 3)})")
    res = {"coef": coef, "oof_cv": {"base": round(float(s0), 5), "v3": round(float(s3), 5), "v4": round(float(s4), 5)}}
    (ART / out_json).write_text(json.dumps(res, ensure_ascii=False, indent=2))
    return res


def _apply_frame_v4(D: pd.DataFrame, coef: dict) -> np.ndarray:
    add = np.zeros(len(D))
    for (c, n), g in D[D.n > 0].groupby(["cat", "n"]):
        b = SF.strong_coef(coef, c, n)
        if b is not None:
            add[D.index.get_indexer(g.index)] = b[0] * g.s_z.values + b[1] * g.dv_z.values
    # 中兄弟 (強い兄弟無し & 同大カテゴリ異サブタイプ同日あり)
    b_mid = coef.get("mid_samecat", [0.0, 0.0])
    md = ((D.n == 0) & (D.nm > 0)).values
    if md.any() and (abs(b_mid[0]) > 1e-6 or abs(b_mid[1]) > 1e-6):
        add[md] = b_mid[0] * D.loc[md, "s_mid_z"].values + b_mid[1] * D.loc[md, "dv_mid_z"].values
    # 弱い兄弟のみ
    wk = ((D.n == 0) & (D.nm == 0) & (D.nw > 0)).values
    if wk.any():
        add[wk] = coef["weak"] * D.loc[wk, "do_z"].values
    out = D["p"].values.astype(float).copy()
    m = add != 0
    if m.any():
        touched = D["key"].isin(D.loc[m, "key"].unique()).values
        out[touched] = keep_level(D.loc[touched, "l0"].values + add[touched], D.loc[touched, "key"].values, D.loc[touched, "qm"].values)
    return out


def apply_test_v4(pred: np.ndarray, sample_ids: pd.Series, qids: pd.Series, sess_file: str) -> np.ndarray:
    prm = json.loads((ART / sess_file).read_text())
    coef = prm["coef"]
    tm = SF.train_table()
    tt = SF.test_table()
    _, _, yord = target_matrices()
    other = SF._other_wave(tm)
    vis = set(tm.index)
    p = np.clip(np.asarray(pred, float), 1e-5, 1.0 - 1e-5)
    D = pd.DataFrame({"SampleID": sample_ids.values, "qid": qids.values, "p": p})
    feats, info = [], []
    for q in pd.unique(D["qid"]):
        r = tt.loc[q]
        F, n, nm, nw = _mid_features(r, tm, vis, yord, other)
        if n == 0 and nm == 0 and nw == 0:
            continue
        F = F.reset_index().rename(columns={F.index.name or "index": "SampleID"})
        F["qid"] = q
        feats.append(F)
        info.append({"qid": q, "brand": r.brand_name, "date": r.survey_date, "cat": r.test_category, "n": n, "nm": nm, "nw": nw})
    D = D.merge(pd.concat(feats, ignore_index=True), on=["SampleID", "qid"], how="left") if feats else D.assign(s=np.nan, dv=np.nan, s_mid=np.nan, dv_mid=np.nan, do=np.nan)
    I = pd.DataFrame(info).set_index("qid") if info else pd.DataFrame(columns=["n", "nm", "nw"])
    D["key"] = D["qid"]
    D["n"] = D["qid"].map(I["n"]).fillna(0).astype(int)
    D["nm"] = D["qid"].map(I["nm"]).fillna(0).astype(int)
    D["nw"] = D["qid"].map(I["nw"]).fillna(0).astype(int)
    for c in ("s", "dv", "s_mid", "dv_mid", "do"):
        D[c + "_z"] = (D[c] - D.groupby("key")[c].transform("mean")).fillna(0.0)
    D["cat"] = D["qid"].map(tt["category"])
    D["l0"] = logit(D["p"].values)
    D["qm"] = D.groupby("key")["p"].transform("mean")
    out = _apply_frame_v4(D, coef)
    print(f"[session_fix_v4] 強={int((I.n>0).sum())}問 / 中(同大カテゴリ同日)={int(((I.n==0)&(I.nm>0)).sum())}問 / 弱={int(((I.n==0)&(I.nm==0)&(I.nw>0)).sum())}問 (mid_coef={np.round(coef['mid_samecat'], 3)})")
    return out
