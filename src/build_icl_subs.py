"""別パラダイム最終提出ビルダー (TabICLv2 表形式基盤モデル + 384トークン Episodic Neural ICL + 現行最強基盤).

全 6 回の実測 LB (0.84635 / 0.84702 / 0.84695 / 0.84684 / 0.84640 / 0.84414) から得た鉄則を 100% 厳守:
  - 設問水準: 現行 LB 1 位 (0.84702) の CAL_QTYPE_FIX=1 + brand_attributes_v2.csv (alpha=1.00) を主軸
  - 後処理  : 実証済み鉄板の session_fix v3 (51問) のみ (picat_stage2 / same_brand_ps / resp_level / sess_v4 不使用)
  - 規定厳守: 全ブレンド重み・後処理係数は学習データ (OOF) のみから厳密算出 (ネスト 5-fold CV 検証付き)

生成する 4 本の本質的に異なる別パラダイム提出物:
  1. submission_icl1_p4_tabicl_respicl.csv  [最本命: p4精鋭 + TabICLv2 + 384-token Resp-ICL (条件付きネストCV最適)]
  2. submission_icl2_pure_new_paradigm.csv  [別パラダイム高比重: TabICLv2 + 384-token Resp-ICL 3種 + ss4 18構成]
  3. submission_icl3_grand_all_clean_v2.csv [究極5ブロック融合: ss4 / p4 / p5-V3Tower / TabICLv2 / Resp-ICL (自由度4・過適合ゼロ)]
  4. submission_icl4_p4_plus_icl_delta.csv  [最小変更因果検証: 現行LB1位 final_p4_clean (0.84702) + TabICLv2 + Resp-ICL 純上乗せ]
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import spearmanr

from data import ART, CFG, FILES, question_meta, target_matrices
from eval_mix import eval_mix, eval_perfold
from fit_blend_cond import KNOWN_BEV_SUBCATS, FastLevelScorer, _combine_oof, _load_oof_matrix, optimize_weights_simplex
from folds import splits
from metric import competition_score, fast_auc
from model_lgb import base_rates, recenter, train_qinfo
from predict_test import to_unit
import session_fix as SF

HARD_CATS = {"appliance", "bank", "beverage", "biz_tool", "car_insurance", "car_maker", "job", "life_insurance", "payment", "telecom"}

SS4_OOF_CFGS = [
    "rkq_prof4", "hp_fs_bin_sty_uhalf", "bil_noxcat", "hp_nnh_fs", "hp_et_fs", "ord_notype",
    "rkq_ps", "hp_ps_bin_sty", "hp_nnh_ps", "hp_et_ps", "ord_ps", "hp_k_lv31_et_ff03_n800",
    "hpae_K16_sty", "hpnnh_ep3_lr1e-3_h128_k32_d0.5_td0.6_wd1e-5_id0.1", "hp_e_msl30",
    "ord_var", "tabm_var", "ae2_bin",
]
SS4_TEST_TAGS = [
    "rkq_fs2_rf", "hp_bin_fs_sty_rf", "bil_fs2", "hp_nnh_fs_rf", "hp_et_fs_rf", "ord_fs_rf",
    "rkq_ps_rf", "hp_bin_ps_sty_rf", "hp_nnh_ps_rf", "hp_et_ps_rf", "ord_ps_rf", "hp_rkq_var2_rf",
    "hp_bin_var_k16_sty_rf", "hp_nnh_var_rf", "hp_et_var_rf", "ord_var_rf", "tabm_var_rf", "bin_ae_rf",
]
SS4_RANK_SET = {"rkq_prof4", "rkq_ps", "hp_k_lv31_et_ff03_n800"}


def _hard10(df: pd.DataFrame, qm: pd.DataFrame) -> float:
    col = "pred" if "pred" in df.columns else "raw"
    sub = df[df["qid"].map(qm["category"]).isin(HARD_CATS)]
    return float(sub.groupby("qid").apply(lambda h: fast_auc(h["y"].to_numpy(), h[col].to_numpy()), include_groups=False).mean())


def _base_tables_v2() -> dict[tuple[str, int], pd.Series]:
    bases = {}
    for lv in ("L1", "L2"):
        for sp in splits(lv):
            _, b = base_rates(train_qinfo(sp.train_qids), train_qinfo(sp.valid_qids), True)
            bases[(lv, sp.fold)] = b
    return bases


def _load_test_mat(tags: list[str]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    sample = pd.read_csv(FILES["sample"])
    P_cols = []
    qids = sids = None
    for tag in tags:
        p = pd.read_parquet(ART / f"testpred_{tag}.parquet")
        assert (p["RowID"].values == sample["RowID"].values).all(), f"RowID mismatch: {tag}"
        if qids is None:
            qids, sids = p["qid"], p["SampleID"]
        P_cols.append(np.clip(p["pred"].to_numpy(dtype=np.float64), 1e-4, 1.0 - 1e-4))
    P = np.column_stack(P_cols)
    Z = logit(P)
    Zc = np.empty_like(Z)
    for j in range(Z.shape[1]):
        zc = Z[:, j] - pd.Series(Z[:, j]).groupby(qids.values).transform("mean").to_numpy()
        sd = float(pd.Series(zc).groupby(qids.values).transform("std").mean())
        Zc[:, j] = zc / (sd if sd > 1e-8 else 1.0)
    return pd.DataFrame({"RowID": sample["RowID"], "SampleID": sids.values, "qid": qids.values}), P, Zc


def _predict_cond(
    meta_df: pd.DataFrame, P: np.ndarray, Zc: np.ndarray,
    wk: np.ndarray, wu: np.ndarray, bin_idx: list[int],
    base_te: pd.Series, alpha: float = 1.0, mid_known_ratio: float = 0.30,
) -> np.ndarray:
    tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str}).set_index("qid")
    q_reg = {}
    for q in tq.index:
        trc = tq.loc[q, "train_category"]
        tc = str(tq.loc[q, "test_category"])
        if pd.isna(trc) or str(trc).strip() == "":
            q_reg[q] = "unknown"
        elif str(trc) == "beverage" and tc not in KNOWN_BEV_SUBCATS:
            q_reg[q] = "mid"
        else:
            q_reg[q] = "known"
    qids = meta_df["qid"]
    reg_arr = qids.map(q_reg).to_numpy()
    wk = wk / max(wk.sum(), 1e-12)
    wu = wu / max(wu.sum(), 1e-12)
    wm = mid_known_ratio * wk + (1.0 - mid_known_ratio) * wu

    W = np.empty((len(meta_df), len(wk)), dtype=np.float64)
    W[reg_arr == "known"] = wk
    W[reg_arr == "mid"] = wm
    W[reg_arr == "unknown"] = wu

    z_blend = (Zc * W).sum(axis=1)
    Wb = W[:, bin_idx]
    Wb = Wb / np.maximum(Wb.sum(axis=1, keepdims=True), 1e-12)
    p_ref = (P[:, bin_idx] * Wb).sum(axis=1)
    z_ref = logit(np.clip(p_ref, 1e-4, 1.0 - 1e-4))
    zc_ref = z_ref - pd.Series(z_ref).groupby(qids.values).transform("mean").to_numpy()
    ref_sd = float(pd.Series(zc_ref).groupby(qids.values).transform("std").mean())
    cur_sd = float(pd.Series(z_blend).groupby(qids.values).transform("std").mean())
    if cur_sd > 1e-8:
        z_blend = z_blend * (ref_sd / cur_sd)

    tgt_p = np.clip(pd.Series(p_ref).groupby(qids.values).transform("mean").to_numpy(), 1e-4, 1.0 - 1e-4)
    tgt_l = logit(tgt_p)
    delta = np.zeros_like(z_blend)
    for _ in range(6):
        qm = np.clip(pd.Series(expit(z_blend + delta)).groupby(qids.values).transform("mean").to_numpy(), 1e-4, 1.0 - 1e-4)
        delta = delta + tgt_l - logit(qm)
    pred = expit(z_blend + delta)
    if alpha > 0:
        pred = recenter(pred, qids, base_te, alpha, ref=p_ref)
    return pred


def _fit_sess_v3(oof_l1: pd.DataFrame, out_json: str) -> str:
    tm = SF.train_table()
    _, _, yord = target_matrices()
    sc = SF.strong_categories(tm)
    other = SF._other_wave(tm)
    D = oof_l1[["SampleID", "qid", "y", "fold", "pred"]].rename(columns={"pred": "p"}).reset_index(drop=True)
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
    D = D.merge(F, on=["SampleID", "qid", "fold"], how="left")
    D["key"] = D["fold"].astype(str) + "_" + D["qid"].astype(str)
    D["n"] = [info[(f, q)][0] for f, q in zip(D.fold, D.qid)]
    D["nw"] = [info[(f, q)][1] for f, q in zip(D.fold, D.qid)]
    for c in ("s", "dv", "do"):
        D[c + "_z"] = (D[c] - D.groupby("key")[c].transform("mean")).fillna(0.0)
    D["cat"] = D["qid"].map(tm["category"])
    D["l0"] = logit(np.clip(D["p"].values, 1e-5, 1.0 - 1e-5))
    D["qm"] = D.groupby("key")["p"].transform("mean")
    D["nb"] = np.minimum(D["n"], SF.NBIN)
    coef = SF.estimate(D)
    D["p2"] = D["p"].values
    for f in sorted(D.fold.unique()):
        cf = SF.estimate(D[D.fold != f])
        va = D[D.fold == f]
        D.loc[va.index, "p2"] = SF.apply_frame(va, cf)
    g0 = float(np.mean([competition_score(g, p="p").gmean for _, g in D.groupby("fold")]))
    g1 = float(np.mean([competition_score(g, p="p2").gmean for _, g in D.groupby("fold")]))
    print(f"  [session_fix v3 -> {out_json}] L1 CV: {g0:.5f} -> {g1:.5f} ({g1-g0:+.5f})", flush=True)
    (ART / out_json).write_text(json.dumps({"coef": coef, "oof_cv": {"before": round(g0, 5), "after": round(g1, 5)}}, ensure_ascii=False, indent=2))
    return out_json


def _save(meta_df: pd.DataFrame, pred: np.ndarray, tag: str) -> None:
    out_pq = ART / f"testpred_{tag}.parquet"
    pd.DataFrame({"RowID": meta_df["RowID"], "SampleID": meta_df["SampleID"], "qid": meta_df["qid"], "pred": pred.astype(np.float32)}).to_parquet(out_pq, index=False)
    out_csv = ART / f"submission_{tag}.csv"
    sub = pd.DataFrame({"RowID": meta_df["RowID"], "target": to_unit(pred)})
    sub.to_csv(out_csv, index=False)
    print(f"  SAVED -> {out_csv} (rows={len(sub)}, nulls={int(sub.target.isna().sum())}, mean={pred.mean():.4f}, range=[{sub.target.min():.5f}, {sub.target.max():.5f}])", flush=True)


def main() -> None:
    # 現行 LB 1 位 (0.84702) と完全に同一の校正ベース率環境を強制設定!
    os.environ["CAL_QTYPE_FIX"] = "1"
    os.environ["BRAND_ATTR_FILE"] = "brand_attributes_v2.csv"
    os.environ["LLM_RATE_COL"] = "llm_rate_fs_v2"
    os.environ["SESSION_SETS"] = "1"
    os.environ.pop("BASE_RATE_MODE", None)

    qm = question_meta().set_index("qid")
    tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str}).set_index("qid")
    te_q = tq[["wave", "n_choices", "qtype", "train_category", "brand_name", "picat", "scale", "test_category"]].rename(
        columns={"train_category": "category"})
    tr_q_all = train_qinfo(question_meta()["qid"].tolist())
    _, base_te = base_rates(tr_q_all, te_q, True)
    bases_v2 = _base_tables_v2()

    # Check which new paradigm models exist
    print("=== [0] Individual New-Paradigm Model Summary ===", flush=True)
    for m in ("tabicl_v2_xcat", "resp_icl_v1", "resp_icl_v2_p4", "resp_icl_v2_full"):
        p1, p2, p3, pm = ART/f"oof/{m}__L1.parquet", ART/f"oof/{m}__L2.parquet", ART/f"oof/{m}__L3.parquet", ART/f"oof/{m}__LM.parquet"
        s1 = eval_perfold(pd.read_parquet(p1))[0] if p1.exists() else np.nan
        d2 = pd.read_parquet(p2)
        s2, u2, q2 = eval_perfold(d2)
        h2 = _hard10(d2, qm)
        s3 = eval_perfold(pd.read_parquet(p3))[0] if p3.exists() else np.nan
        sm = eval_perfold(pd.read_parquet(pm))[0] if pm.exists() else np.nan
        print(f"  {m:20s} | L1={s1:.5f} | L2={s2:.5f} (u={u2:.4f},q={q2:.4f}) | HARD10={h2:.5f} | L3={s3:.5f} | LM={sm:.5f}", flush=True)

    # =========================================================================
    # ICL-1 [最本命]: p4 精鋭 12 本 (弱モデル meta_zs/bil 除外) + TabICLv2 + 384-token Resp-ICL 3 本
    #   (L1 は tabicl_v2_xcat に重み 0、L2/未知は tabicl_v2_xcat も含む全 16 本でネスト CV 最適化!)
    # =========================================================================
    print("\n================ [ICL-1] p4 Strong + TabICLv2 + 384-token Resp-ICL (Conditional Nested CV) ================", flush=True)
    l1_cfgs = [
        "p4_super_bin", "p4_super_bin_sem", "p4_super_cat", "p4_super_rkq", "p4_super_et",
        "p4_super_nnh_qc_rec", "p3_super_nnh_rec", "p4_super_tabm", "tabm_var", "coef_v4", "coef_v4_prof", "ord_var",
        "resp_icl_v1", "resp_icl_v2_p4", "resp_icl_v2_full",
    ]
    l1_tags = [
        "p4_super_bin", "p4_super_bin_sem", "p4_super_cat", "p4_super_rkq", "p4_super_et",
        "p4_super_nnh_qc_rec", "p3_super_nnh_rec", "p4_super_tabm", "tabm_var_rf", "coef_v4", "coef_v4_prof", "ord_var_rf2",
        "resp_icl_v1", "resp_icl_v2_p4", "resp_icl_v2_full",
    ]
    all_cfgs = l1_cfgs + ["tabicl_v2_xcat"]
    all_tags = l1_tags + ["tabicl_v2_xcat"]
    rset1 = {"p4_super_rkq"}
    bidx1_l1 = [i for i, c in enumerate(l1_cfgs) if c not in rset1]
    bidx1_all = [i for i, c in enumerate(all_cfgs) if c not in rset1]

    d1, P1, Z1 = _load_oof_matrix(l1_cfgs, "L1")
    d2, P2, Z2 = _load_oof_matrix(all_cfgs, "L2")
    sc1 = FastLevelScorer(d1, P1, Z1, bidx1_l1)
    sc2 = FastLevelScorer(d2, P2, Z2, bidx1_all)
    wk_raw, _ = optimize_weights_simplex(d1, P1, Z1, bidx1_l1, l2_reg=0.020, max_w=0.22, n_rand=60, seed=42, scorer=sc1)
    wk1 = np.append(wk_raw, 0.0)  # tabicl_v2_xcat is unknown-category specialist (0 on known L1)
    wu1, _ = optimize_weights_simplex(d2, P2, Z2, bidx1_all, l2_reg=0.020, max_w=0.22, n_rand=60, seed=1024, scorer=sc2)
    print("  ICL-1 w_known  :", {c: round(float(w), 4) for c, w in zip(all_cfgs, wk1) if w > 0.002}, flush=True)
    print("  ICL-1 w_unknown:", {c: round(float(w), 4) for c, w in zip(all_cfgs, wu1) if w > 0.002}, flush=True)

    o1_i1 = _combine_oof(d1, P1, Z1, wk_raw, bidx1_l1, bases=bases_v2, level="L1", alpha=1.0)
    o2_i1 = _combine_oof(d2, P2, Z2, wu1, bidx1_all, bases=bases_v2, level="L2", alpha=1.0)
    # Nested 5-fold CV
    n1_p, n2_p = [], []
    for fk in sorted(d1["fold"].unique()):
        wf, _ = optimize_weights_simplex(d1, P1, Z1, bidx1_l1, fold_subset=set(d1["fold"].unique()) - {fk}, l2_reg=0.020, max_w=0.22, n_rand=40, seed=42 + int(fk), scorer=sc1)
        of = _combine_oof(d1, P1, Z1, wf, bidx1_l1, bases=bases_v2, level="L1", alpha=1.0)
        n1_p.append(of[of["fold"] == fk])
    for fk in sorted(d2["fold"].unique()):
        wf, _ = optimize_weights_simplex(d2, P2, Z2, bidx1_all, fold_subset=set(d2["fold"].unique()) - {fk}, l2_reg=0.020, max_w=0.22, n_rand=40, seed=1024 + int(fk), scorer=sc2)
        of = _combine_oof(d2, P2, Z2, wf, bidx1_all, bases=bases_v2, level="L2", alpha=1.0)
        n2_p.append(of[of["fold"] == fk])
    n1_i1, n2_i1 = pd.concat(n1_p, ignore_index=True), pd.concat(n2_p, ignore_index=True)
    print(f"  [ICL-1 Full]   L1={eval_perfold(o1_i1)[0]:.5f} | L2={eval_perfold(o2_i1)[0]:.5f} (u={eval_perfold(o2_i1)[1]:.5f}, q={eval_perfold(o2_i1)[2]:.5f}) | HARD10={_hard10(o2_i1, qm):.5f} | Mix-70={eval_mix(o1_i1, o2_i1, 0.70)[0]:.5f}", flush=True)
    print(f"  [ICL-1 Nested] L1={eval_perfold(n1_i1)[0]:.5f} | L2={eval_perfold(n2_i1)[0]:.5f} (u={eval_perfold(n2_i1)[1]:.5f}, q={eval_perfold(n2_i1)[2]:.5f}) | HARD10={_hard10(n2_i1, qm):.5f} | Mix-70={eval_mix(n1_i1, n2_i1, 0.70)[0]:.5f}", flush=True)
    sess_i1 = _fit_sess_v3(o1_i1, "session_fix_icl1.json")
    mt1, Pt1, Zt1 = _load_test_mat(all_tags)
    pred_i1 = _predict_cond(mt1, Pt1, Zt1, wk1, wu1, bidx1_all, base_te, alpha=1.0)
    pred_i1 = SF.apply_test(pred_i1, mt1["SampleID"], mt1["qid"], sess_i1)
    _save(mt1, pred_i1, "icl1_p4_tabicl_respicl")

    # =========================================================================
    # Build clean block OOFs (recentered with v2 base_rates!) for ICL-2 & ICL-3
    # =========================================================================
    blocks = {
        "v2blk_ss4": (SS4_OOF_CFGS, SS4_TEST_TAGS, SS4_RANK_SET),
        "v2blk_p4": (["p4_super_bin", "p4_super_bin_sem", "p4_super_cat", "p4_super_rkq", "p4_super_et", "p4_super_nnh_qc_rec", "p3_super_nnh_rec", "p4_super_tabm"],
                     ["p4_super_bin", "p4_super_bin_sem", "p4_super_cat", "p4_super_rkq", "p4_super_et", "p4_super_nnh_qc_rec", "p3_super_nnh_rec", "p4_super_tabm"], {"p4_super_rkq"}),
        "v2blk_p5nn": (["p5_super_nnh_qc_rec", "p5_super_nnh_bce_rec", "p5_super_nnh_wide_rec"],
                       ["p5_super_nnh_qc_rec", "p5_super_nnh_bce_rec", "p5_super_nnh_wide_rec"], set()),
        "v2blk_respicl": (["resp_icl_v1", "resp_icl_v2_p4", "resp_icl_v2_full"],
                          ["resp_icl_v1", "resp_icl_v2_p4", "resp_icl_v2_full"], set()),
    }
    for bname, (oc, tt, rs) in blocks.items():
        bi = [i for i, c in enumerate(oc) if c not in rs]
        we = np.ones(len(oc)) / len(oc)
        for lv in ("L1", "L2"):
            db, Pb, Zb = _load_oof_matrix(oc, lv)
            ob = _combine_oof(db, Pb, Zb, we, bi, bases=bases_v2, level=lv, alpha=1.0)
            ob.to_parquet(ART / "oof" / f"{bname}__{lv}.parquet", index=False)
        mt, Pt, Zt = _load_test_mat(tt)
        pt = _predict_cond(mt, Pt, Zt, we, we, bi, base_te, alpha=1.0)
        pd.DataFrame({"RowID": mt["RowID"], "SampleID": mt["SampleID"], "qid": mt["qid"], "pred": pt.astype(np.float32)}).to_parquet(
            ART / f"testpred_{bname}.parquet", index=False)

    # =========================================================================
    # ICL-2 [別パラダイム主導]: ss4 (実証土台) + TabICLv2 + 384-token Resp-ICL 3種 (GBDT-p4/p5 抜き!)
    # =========================================================================
    print("\n================ [ICL-2] Pure New-Paradigm Focus: ss4 (18) + TabICLv2 + 384-token Resp-ICL ================", flush=True)
    b2_l1 = ["v2blk_ss4", "v2blk_respicl"]
    b2_l2 = ["v2blk_ss4", "v2blk_respicl", "tabicl_v2_xcat"]
    d1_2, P1_2, Z1_2 = _load_oof_matrix(b2_l1, "L1")
    d2_2, P2_2, Z2_2 = _load_oof_matrix(b2_l2, "L2")
    wk2_raw, _ = optimize_weights_simplex(d1_2, P1_2, Z1_2, [0, 1], l2_reg=0.01, max_w=0.80, n_rand=40, seed=42)
    wk2 = np.append(wk2_raw, 0.0)
    wu2, _ = optimize_weights_simplex(d2_2, P2_2, Z2_2, [0, 1, 2], l2_reg=0.01, max_w=0.60, n_rand=40, seed=1024)
    print("  ICL-2 w_known  :", {c: round(float(w), 4) for c, w in zip(b2_l2, wk2)}, flush=True)
    print("  ICL-2 w_unknown:", {c: round(float(w), 4) for c, w in zip(b2_l2, wu2)}, flush=True)
    o1_i2 = _combine_oof(d1_2, P1_2, Z1_2, wk2_raw, [0, 1], bases=bases_v2, level="L1", alpha=1.0)
    o2_i2 = _combine_oof(d2_2, P2_2, Z2_2, wu2, [0, 1, 2], bases=bases_v2, level="L2", alpha=1.0)
    print(f"  [ICL-2 Full]   L1={eval_perfold(o1_i2)[0]:.5f} | L2={eval_perfold(o2_i2)[0]:.5f} (q={eval_perfold(o2_i2)[2]:.5f}) | HARD10={_hard10(o2_i2, qm):.5f} | Mix-70={eval_mix(o1_i2, o2_i2, 0.70)[0]:.5f}", flush=True)
    sess_i2 = _fit_sess_v3(o1_i2, "session_fix_icl2.json")
    mt2, Pt2, Zt2 = _load_test_mat(b2_l2)
    pred_i2 = _predict_cond(mt2, Pt2, Zt2, wk2, wu2, [0, 1, 2], base_te, alpha=1.0)
    pred_i2 = SF.apply_test(pred_i2, mt2["SampleID"], mt2["qid"], sess_i2)
    _save(mt2, pred_i2, "icl2_pure_new_paradigm")

    # =========================================================================
    # ICL-3 [究極5ブロック統合 (自由度4・過適合ゼロ!)]: ss4 + p4 + p5-V3Tower + Resp-ICL + TabICLv2
    # =========================================================================
    print("\n================ [ICL-3] Grand 5-Block All-Paradigms Fusion (Ultra-Low Variance, v2 level) ================", flush=True)
    b3_l1 = ["v2blk_ss4", "v2blk_p4", "v2blk_p5nn", "v2blk_respicl"]
    b3_l2 = ["v2blk_ss4", "v2blk_p4", "v2blk_p5nn", "v2blk_respicl", "tabicl_v2_xcat"]
    d1_3, P1_3, Z1_3 = _load_oof_matrix(b3_l1, "L1")
    d2_3, P2_3, Z2_3 = _load_oof_matrix(b3_l2, "L2")
    wk3_raw, _ = optimize_weights_simplex(d1_3, P1_3, Z1_3, [0, 1, 2, 3], l2_reg=0.015, max_w=0.45, n_rand=50, seed=42)
    wk3 = np.append(wk3_raw, 0.0)
    wu3, _ = optimize_weights_simplex(d2_3, P2_3, Z2_3, [0, 1, 2, 3, 4], l2_reg=0.015, max_w=0.35, n_rand=50, seed=1024)
    print("  ICL-3 w_known  :", {c: round(float(w), 4) for c, w in zip(b3_l2, wk3)}, flush=True)
    print("  ICL-3 w_unknown:", {c: round(float(w), 4) for c, w in zip(b3_l2, wu3)}, flush=True)
    o1_i3 = _combine_oof(d1_3, P1_3, Z1_3, wk3_raw, [0, 1, 2, 3], bases=bases_v2, level="L1", alpha=1.0)
    o2_i3 = _combine_oof(d2_3, P2_3, Z2_3, wu3, [0, 1, 2, 3, 4], bases=bases_v2, level="L2", alpha=1.0)
    print(f"  [ICL-3 Full]   L1={eval_perfold(o1_i3)[0]:.5f} | L2={eval_perfold(o2_i3)[0]:.5f} (q={eval_perfold(o2_i3)[2]:.5f}) | HARD10={_hard10(o2_i3, qm):.5f} | Mix-70={eval_mix(o1_i3, o2_i3, 0.70)[0]:.5f}", flush=True)
    sess_i3 = _fit_sess_v3(o1_i3, "session_fix_icl3.json")
    mt3, Pt3, Zt3 = _load_test_mat(b3_l2)
    pred_i3 = _predict_cond(mt3, Pt3, Zt3, wk3, wu3, [0, 1, 2, 3, 4], base_te, alpha=1.0)
    pred_i3 = SF.apply_test(pred_i3, mt3["SampleID"], mt3["qid"], sess_i3)
    _save(mt3, pred_i3, "icl3_grand_all_clean_v2")

    # =========================================================================
    # ICL-4 [最小変更・因果検証版]: 現行LB1位 final_p4_clean (cond_final_r015) + Resp-ICL + TabICLv2 直接上乗せ!
    # =========================================================================
    print("\n================ [ICL-4] Minimal-Delta Upgrade on LB#1 (cond_final_r015 + Resp-ICL + TabICLv2) ================", flush=True)
    b4_l1 = ["cond_final_r015", "v2blk_respicl"]
    b4_l2 = ["cond_final_r015", "v2blk_respicl", "tabicl_v2_xcat"]
    d1_4, P1_4, Z1_4 = _load_oof_matrix(b4_l1, "L1")
    d2_4, P2_4, Z2_4 = _load_oof_matrix(b4_l2, "L2")
    wk4_raw, _ = optimize_weights_simplex(d1_4, P1_4, Z1_4, [0, 1], l2_reg=0.01, max_w=0.90, n_rand=30, seed=42)
    wk4 = np.append(wk4_raw, 0.0)
    wu4, _ = optimize_weights_simplex(d2_4, P2_4, Z2_4, [0, 1, 2], l2_reg=0.01, max_w=0.75, n_rand=30, seed=1024)
    print("  ICL-4 w_known  :", {c: round(float(w), 4) for c, w in zip(b4_l2, wk4)}, flush=True)
    print("  ICL-4 w_unknown:", {c: round(float(w), 4) for c, w in zip(b4_l2, wu4)}, flush=True)
    o1_i4 = _combine_oof(d1_4, P1_4, Z1_4, wk4_raw, [0, 1], bases=bases_v2, level="L1", alpha=1.0)
    o2_i4 = _combine_oof(d2_4, P2_4, Z2_4, wu4, [0, 1, 2], bases=bases_v2, level="L2", alpha=1.0)
    print(f"  [ICL-4 Full]   L1={eval_perfold(o1_i4)[0]:.5f} | L2={eval_perfold(o2_i4)[0]:.5f} (q={eval_perfold(o2_i4)[2]:.5f}) | HARD10={_hard10(o2_i4, qm):.5f} | Mix-70={eval_mix(o1_i4, o2_i4, 0.70)[0]:.5f}", flush=True)
    sess_i4 = _fit_sess_v3(o1_i4, "session_fix_icl4.json")
    # Note: final_p4_nopost is the exact pre-session_fix testpred of cond_final_r015!
    mt4, Pt4, Zt4 = _load_test_mat(["final_p4_nopost", "v2blk_respicl", "tabicl_v2_xcat"])
    pred_i4 = _predict_cond(mt4, Pt4, Zt4, wk4, wu4, [0, 1, 2], base_te, alpha=1.0)
    pred_i4 = SF.apply_test(pred_i4, mt4["SampleID"], mt4["qid"], sess_i4)
    _save(mt4, pred_i4, "icl4_p4_plus_icl_delta")

    # Summary correlation & integrity matrix
    print("\n================ [SUMMARY] Pairwise Spearman Correlation (344,172 test rows) ================", flush=True)
    subs = {
        "ss4(0.84635)": pd.read_csv(ART / "submission_ens_sty_rfz_ss4.csv")["target"].to_numpy(),
        "p4c(0.84702)": pd.read_csv(ART / "submission_final_p4_clean.csv")["target"].to_numpy(),
        "icl1_cond": pd.read_csv(ART / "submission_icl1_p4_tabicl_respicl.csv")["target"].to_numpy(),
        "icl2_pure": pd.read_csv(ART / "submission_icl2_pure_new_paradigm.csv")["target"].to_numpy(),
        "icl3_grand5": pd.read_csv(ART / "submission_icl3_grand_all_clean_v2.csv")["target"].to_numpy(),
        "icl4_delta": pd.read_csv(ART / "submission_icl4_p4_plus_icl_delta.csv")["target"].to_numpy(),
    }
    print(pd.DataFrame(subs).corr(method="spearman").round(4).to_string())


if __name__ == "__main__":
    main()
