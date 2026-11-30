"""条件付きアンサンブル OOF (artifacts/oof/{prefix}__L{1,2}.parquet) から
4 種類の OOF 準拠後処理パラメータを厳密 CV 検証付きで一括算出する。

  1. session_fix      : 同日調査兄弟回答補正 (L1 OOF 5-fold CV)
  2. same_brand_ps v2 : 同一メーカー・同シリーズ学習 PS 補正 (L1 OOF 3グループ LOO-CV, 10問)
  3. picat_stage2     : 未知カテゴリ PI_CAT 使い残し補正 (L2 OOF CV)
  4. resp_level       : 回答者全体レベル hu-u 縮小補正 (L1/L2 Mix-70 グリッド探索)

出力される JSON は既存 blend_sub.py / fit_blend_cond.py predict と 100% 互換。
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import logit

from data import ART, load_main, question_meta, target_matrices
from eval_mix import eval_mix, eval_perfold
from folds import splits
from metric import competition_score, fast_auc


def _load_oof(prefix: str, level: str) -> pd.DataFrame:
    d = pd.read_parquet(ART / "oof" / f"{prefix}__{level}.parquet").reset_index(drop=True)
    if "p" not in d.columns:
        d["p"] = np.clip(d["pred"].to_numpy(dtype=float), 1e-5, 1.0 - 1e-5)
    return d[["SampleID", "qid", "y", "fold", "p"]].copy()


def fit_session_fix(d1: pd.DataFrame, prefix: str) -> dict:
    import session_fix as SF
    tm = SF.train_table()
    _, _, yord = target_matrices()
    sc = SF.strong_categories(tm)
    other = SF._other_wave(tm)

    feats, info = [], {}
    for sp in splits("L1"):
        vis = set(sp.train_qids)
        for q in sp.valid_qids:
            F, n, nw = SF.question_features(tm.loc[q], tm, vis, yord, sc, other)
            F = F.reset_index().rename(columns={F.index.name or "index": "SampleID"})
            F["qid"] = q
            F["fold"] = sp.fold
            feats.append(F)
            info[(sp.fold, q)] = (n, nw)
    F = pd.concat(feats, ignore_index=True)
    D = d1.merge(F, on=["SampleID", "qid", "fold"], how="left")
    D["key"] = D["fold"].astype(str) + "_" + D["qid"].astype(str)
    D["n"] = [info[(f, q)][0] for f, q in zip(D.fold, D.qid)]
    D["nw"] = [info[(f, q)][1] for f, q in zip(D.fold, D.qid)]
    for c in ("s", "dv", "do"):
        D[c + "_z"] = (D[c] - D.groupby("key")[c].transform("mean")).fillna(0.0)
    D["cat"] = D["qid"].map(tm["category"])
    D["qt"] = D["qid"].map(tm["qtype"])
    D["l0"] = logit(np.clip(D["p"].values, 1e-5, 1.0 - 1e-5))
    D["qm"] = D.groupby("key")["p"].transform("mean")
    D["nb"] = np.minimum(D["n"], SF.NBIN)

    coef = SF.estimate(D)
    D["p2"] = D["p"].values
    for f in sorted(D.fold.unique()):
        cf = SF.estimate(D[D.fold != f])
        va = D[D.fold == f]
        D.loc[va.index, "p2"] = SF.apply_frame(va, cf)
    s0 = [competition_score(g, p="p") for _, g in D.groupby("fold")]
    s1 = [competition_score(g, p="p2") for _, g in D.groupby("fold")]
    g0, g1 = float(np.mean([s.gmean for s in s0])), float(np.mean([s.gmean for s in s1]))
    du = float(np.mean([s.auc_user for s in s1]) - np.mean([s.auc_user for s in s0]))
    dq = float(np.mean([s.auc_question for s in s1]) - np.mean([s.auc_question for s in s0]))
    print(f"\n[1/4 session_fix] L1 perfold CV: {g0:.5f} -> {g1:.5f} ({g1 - g0:+.5f} | u={du:+.5f}, q={dq:+.5f})", flush=True)
    out_p = ART / f"session_fix_{prefix}.json"
    res = {
        "coef": coef,
        "blend_prefix": prefix,
        "level": "L1",
        "oof_gmean_cv": {"before": round(g0, 5), "after": round(g1, 5), "d_user": round(du, 5), "d_question": round(dq, 5)},
    }
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"  saved -> {out_p}", flush=True)
    return res, D[["SampleID", "qid", "y", "fold"]].assign(pred=D["p2"].values)


def fit_same_brand_ps(d1: pd.DataFrame, prefix: str) -> dict:
    import same_brand_ps as SB
    main = load_main().set_index("SampleID")
    meta = question_meta().set_index("qid")
    D = d1.copy().reset_index(drop=True)
    D["qt"] = D.qid.map(meta.qtype)
    D["brand"] = D.qid.map(meta.brand_code)
    D["wave"] = D.qid.map(meta.wave).astype(int)
    D["key"] = D.fold.astype(str) + "_" + D.qid
    D["l0"] = logit(np.clip(D.p.values, 1e-5, 1.0 - 1e-5))
    D["qm"] = D.groupby("key").p.transform("mean")

    F = D[D.qt == "favor"].copy().reset_index(drop=True)
    xs, xo = np.full(len(F), np.nan), np.full(len(F), np.nan)
    for (b, w), idx in F.groupby(["brand", "wave"]).groups.items():
        rows = np.asarray(idx)
        sid = F.SampleID.values[rows]
        xs[rows] = SB._ps(main, b, w, sid)
        xo[rows] = SB._ps(main, b, 3 - w, sid)
    F["x_same"], F["x_other"] = xs, xo

    other = SB._fit_cv(F, "x_other")
    mc = SB._fit_custom_pairs(D, main, [("PI_01_B00003526", "B00005851"), ("PI_02_B00003526", "B00005851")])
    sb = SB._fit_custom_pairs(D, main, [
        ("PI_01_B00004991", "B00004995"), ("PI_02_B00004991", "B00004995"),
        ("PI_01_B00004995", "B00004991"), ("PI_02_B00004995", "B00004991"),
    ])
    print(f"\n[2/4 same_brand_ps v2]", flush=True)
    print(f"  favor      : b={other['b']:+.4f} q_auc {other['q_auc_before']:.4f} -> {other['q_auc_after_cv']:.4f} ({other['n_q_up']}/{other['n_q']})", flush=True)
    print(f"  maker_car  : b={mc['b']:+.4f} q_auc {mc['q_auc_before']:.4f} -> {mc['q_auc_after_cv']:.4f} ({mc['n_q_up']}/{mc['n_q']})", flush=True)
    print(f"  series_buy : b={sb['b']:+.4f} q_auc {sb['q_auc_before']:.4f} -> {sb['q_auc_after_cv']:.4f} ({sb['n_q_up']}/{sb['n_q']})", flush=True)
    res = {
        "b_favor": other["b"],
        "b_by_group": {"favor": other["b"], "maker_car": mc["b"], "series_buy": sb["b"]},
        "pairs": SB.PAIRS_V2,
        "blend_prefix": prefix,
        "level": "L1",
        "cv_other_wave": other,
        "cv_maker_car": mc,
        "cv_series_buy": sb,
    }
    out_p = ART / f"same_brand_ps_{prefix}.json"
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"  saved -> {out_p}", flush=True)
    return res


def fit_picat_stage2(d2: pd.DataFrame, prefix: str) -> dict:
    import picat_stage2 as PS2
    meta = question_meta().set_index("qid")
    D = d2.copy().reset_index(drop=True)
    P = PS2._train_picat()
    rel = np.full(len(D), np.nan)
    x_all = P.stack(future_stack=True).reindex(pd.MultiIndex.from_frame(D[["SampleID", "qid"]])).values
    for sp in splits("L2"):
        m = (D["fold"] == sp.fold).values
        ref = P[sp.train_qids].mean(axis=1)
        rel[m] = x_all[m] - D.loc[m, "SampleID"].map(ref).values
    D["rel"] = rel
    D["qt"] = D["qid"].map(meta["qtype"])
    D["l0"] = logit(np.clip(D["p"].values, 1e-5, 1.0 - 1e-5))
    D["key"] = D["fold"].astype(str) + "_" + D["qid"].astype(str)
    D["qm"] = D.groupby("key")["p"].transform("mean")

    g = D[(D["qt"] == "buy") & D["rel"].notna()].copy()
    b_buy = float(PS2._fit_offset(g["rel"].values, g["y"].values.astype(float), g["l0"].values))
    # fold-out CV
    p2 = D["p"].values.copy()
    for f in sorted(D["fold"].unique()):
        tr = g[g["fold"] != f]
        va = (D["fold"] == f) & (D["qt"] == "buy") & D["rel"].notna()
        if va.any() and len(tr) > 0:
            bf = float(PS2._fit_offset(tr["rel"].values, tr["y"].values.astype(float), tr["l0"].values))
            if bf > 0:
                idx = np.where(va.values)[0]
                p2[idx] = PS2.keep_level(D["l0"].values[idx] + bf * D["rel"].values[idx], D["key"].values[idx], D["qm"].values[idx])
    s0 = eval_perfold(D.rename(columns={"p": "pred"}))[0]
    s1 = eval_perfold(D[["SampleID", "qid", "y", "fold"]].assign(pred=p2))[0]
    print(f"\n[3/4 picat_stage2] buy b={b_buy:+.4f} | L2 perfold CV: {s0:.5f} -> {s1:.5f} ({s1 - s0:+.5f})", flush=True)
    res = {
        "coef": {"buy": round(b_buy, 5)} if (b_buy > 0 and s1 > s0) else {},
        "qtypes": ["buy"] if (b_buy > 0 and s1 > s0) else [],
        "blend_prefix": prefix,
        "oof_l2_cv": {"before": round(s0, 5), "after": round(s1, 5), "b_buy_raw": round(b_buy, 5)},
    }
    out_p = ART / f"picat_stage2_{prefix}.json"
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"  saved -> {out_p} (active={bool(res['coef'])})", flush=True)
    return res, D[["SampleID", "qid", "y", "fold"]].assign(pred=p2 if (b_buy > 0 and s1 > s0) else D["p"].values)


def fit_resp_level(d1: pd.DataFrame, d2: pd.DataFrame, prefix: str) -> dict:
    import resp_level as RL
    print("\n[4/4 resp_level] Computing profile-predicted user levels hu - u for L1 and L2...", flush=True)
    D1 = d1.copy().reset_index(drop=True)
    D2 = d2.copy().reset_index(drop=True)
    k1 = (D1["fold"].astype(str) + "_" + D1["qid"]).values
    k2 = (D2["fold"].astype(str) + "_" + D2["qid"]).values
    sh1 = np.zeros(len(D1))
    for _, g in D1.groupby("fold"):
        idx = g.index.values
        sh1[idx] = RL.shift(D1["p"].values[idx], D1["SampleID"].values[idx], k1[idx])
    sh2 = np.zeros(len(D2))
    for _, g in D2.groupby("fold"):
        idx = g.index.values
        sh2[idx] = RL.shift(D2["p"].values[idx], D2["SampleID"].values[idx], k2[idx])

    best_g, best_m70 = 0.0, -1.0
    grid_rows = []
    for gam in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35):
        p1 = RL.apply(D1["p"].values, D1["SampleID"].values, k1, gam, sh1)
        p2 = RL.apply(D2["p"].values, D2["SampleID"].values, k2, gam, sh2)
        o1 = D1[["SampleID", "qid", "y", "fold"]].assign(pred=p1)
        o2 = D2[["SampleID", "qid", "y", "fold"]].assign(pred=p2)
        s1 = eval_perfold(o1)[0]
        s2 = eval_perfold(o2)[0]
        m70 = eval_mix(o1, o2, 0.70)
        grid_rows.append({"gamma": gam, "L1": round(s1, 5), "L2": round(s2, 5), "Mix70": round(m70[0], 5), "u": round(m70[1], 5), "q": round(m70[2], 5)})
        print(f"  gamma={gam:.2f} | L1={s1:.5f} L2={s2:.5f} | Mix-70={m70[0]:.5f} (u={m70[1]:.5f}, q={m70[2]:.5f})", flush=True)
        if m70[0] > best_m70:
            best_m70, best_g = m70[0], gam

    res = {
        "gamma": float(best_g),
        "blend_prefix": prefix,
        "grid": grid_rows,
        "procedure": "Grid search gamma in [0, 0.35] maximizing Mix-70 (L1 30% + L2 70%) on conditional blend OOF",
    }
    out_p = ART / f"resp_level_{prefix}.json"
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"  saved -> {out_p} (best gamma={best_g:.2f}, Mix-70={best_m70:.5f})", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    args = ap.parse_args()
    d1 = _load_oof(args.prefix, "L1")
    d2 = _load_oof(args.prefix, "L2")
    base_m70 = eval_mix(d1.rename(columns={"p": "pred"}), d2.rename(columns={"p": "pred"}), 0.70)
    print(f"=== Post-processing CV fit for {args.prefix} | Base Mix-70={base_m70[0]:.5f} (u={base_m70[1]:.5f}, q={base_m70[2]:.5f}) ===", flush=True)
    _, d1_sess = fit_session_fix(d1, args.prefix)
    fit_same_brand_ps(d1, args.prefix)
    _, d2_s2 = fit_picat_stage2(d2, args.prefix)
    fit_resp_level(d1_sess.rename(columns={"pred": "p"}), d2_s2.rename(columns={"pred": "p"}), args.prefix)


if __name__ == "__main__":
    main()
