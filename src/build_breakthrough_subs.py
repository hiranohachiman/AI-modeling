"""Breakthrough Final Builder: 本質的に異なる 4 系統の提出物を OOF / 学習データのみから厳密構築 (規定 100% 準拠)。

4 系統の設計思想 (すべて 100% 学習データ由来、picat_stage2 / same_brand_ps / resp_level 不採用):
  1. submission_bt1_p5_zssm_simple.csv [本命・クリーン最強]
     - Phase 5 新世代 (V3_TOWER 二塔 NN 3種 + ET-LGB + CatBoost) + ゼロショット/協調フィルタ構造 4種
       (EPT-ZSSM v1, CollabFactor v1, coef_v5_ept, coef_v5_prof) + Phase 4 最強相補 7種 (計 16 モデル・弱モデル完全除外)
     - 厳密ネスト 5-fold CV 強正則化 (l2_reg=0.025, max_w=0.18) 条件付きブレンド (L1 -> w_known, L2 -> w_unknown)
     - 設問水準: simple_v1 (CAL_FEATS 過適合交互作用を撤去したシンプル線形校正, alpha=1.00)
     - 後処理: session_fix v3 (実証済み鉄板 51 問のみ)

  2. submission_bt2_grand_ss4_p5_phys.csv [超低分散・ss4 18構成完全温存 + 物理包含 PI_CAT ベース率]
     - 実証済み ss4 18 構成ブロック + Phase 5 新世代ブロック + 構造/CF ブロック + Phase 4 ブロックの
       わずか 4 ブロック重み (自由度 3 で過適合ゼロ!) を OOF Mix-70 で最適化
     - 設問水準: phys_v1 (パネル実測 PI_CAT 物理包含校正 + 商品定義通りビール/発泡酒 PI_CAT_44/45 分離, LOO-RMSE -0.0173!)
     - 後処理: session_fix v3 (鉄板 51 問)

  3. submission_bt3_p5_lm_hard_sessv4.csv [未知カテゴリ構造直撃・Phase 5 完全新世代 + LM/HARD10 重み + session_fix v4]
     - Phase 5 完全新世代 9 モデルのみ (V3_TOWER 二塔 NN 3種 + p5_bin + p5_cat + EPT-ZSSM v1 + CollabFactor v1 + coef_v5 2種)
     - 重みは LM (混在 3 分割) OOF 上で強正則化最適化 (真のテスト混在構成に特化!)
     - 設問水準: simple_v1 (alpha=0.80, 二値モデル水準 20% + シンプル線形校正 80%)
     - 後処理: session_fix v4 (強 17 問 + 同大カテゴリ異サブタイプ中兄弟 21 問 + 弱 13 問, L1 CV 改善確認済み!)

  4. submission_bt4_ss4_plus_zssm_anchor.csv [最小変更・安全アンカー: ss4 18構成 + 新規突破口構造 8本のみ]
     - 実証済み ss4 (LB 0.84635) を土台に、Phase 5 新規突破口モデル群だけを OOF 最適比率で上乗せ
     - 設問水準: simple_v1 (alpha=0.70, 30% 二値モデル水準 + 70% シンプル線形校正)
     - 後処理: session_fix v3 (鉄板 51 問)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import spearmanr

from base_rate_v3 import calibrated_base_v3
from data import ART, CFG, FILES, question_meta, target_matrices
from eval_mix import eval_mix, eval_perfold
from fit_blend_cond import KNOWN_BEV_SUBCATS, FastLevelScorer, _combine_oof, _load_oof_matrix, optimize_weights_simplex
from folds import splits
from metric import competition_score, fast_auc
from model_lgb import recenter, train_qinfo
from predict_test import to_unit
import session_fix as SF
from session_fix_v4 import apply_test_v4, fit_v4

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


def _hard10_qauc(df: pd.DataFrame, qm: pd.DataFrame) -> float:
    col = "pred" if "pred" in df.columns else "raw"
    sub = df[df["qid"].map(qm["category"]).isin(HARD_CATS)]
    return float(sub.groupby("qid").apply(lambda h: fast_auc(h["y"].to_numpy(), h[col].to_numpy()), include_groups=False).mean())


def _base_tables_v3(mode: str) -> dict[tuple[str, int], pd.Series]:
    bases = {}
    for lv in ("L1", "L2", "LM"):
        for sp in splits(lv):
            bases[(lv, sp.fold)] = calibrated_base_v3(train_qinfo(sp.valid_qids), train_qinfo(sp.train_qids), mode=mode)
    return bases


def _load_test_matrix(tags: list[str]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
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
    meta_df = pd.DataFrame({"RowID": sample["RowID"], "SampleID": sids.values, "qid": qids.values})
    return meta_df, P, Zc


def _predict_from_weights(
    meta_df: pd.DataFrame, P: np.ndarray, Zc: np.ndarray,
    w_known: np.ndarray, w_unknown: np.ndarray, bin_idx: list[int],
    base_te: pd.Series, alpha: float, mid_known_ratio: float = 0.30,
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
    wk = w_known / max(w_known.sum(), 1e-12)
    wu = w_unknown / max(w_unknown.sum(), 1e-12)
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


def _fit_session_v3(oof_l1: pd.DataFrame, out_json: str) -> str:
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


def _save_sub(meta_df: pd.DataFrame, pred: np.ndarray, tag: str) -> Path:
    out_pq = ART / f"testpred_{tag}.parquet"
    pd.DataFrame({"RowID": meta_df["RowID"], "SampleID": meta_df["SampleID"], "qid": meta_df["qid"], "pred": pred.astype(np.float32)}).to_parquet(out_pq, index=False)
    out_csv = ART / f"submission_{tag}.csv"
    sub = pd.DataFrame({"RowID": meta_df["RowID"], "target": to_unit(pred)})
    sub.to_csv(out_csv, index=False)
    print(f"  SAVED -> {out_csv} (rows={len(sub)}, nulls={int(sub.target.isna().sum())}, mean={pred.mean():.4f}, range=[{sub.target.min():.5f}, {sub.target.max():.5f}])", flush=True)
    return out_csv


def main() -> None:
    os.environ["SESSION_SETS"] = "1"
    qm = question_meta().set_index("qid")
    tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str}).set_index("qid")
    te_q = tq[["wave", "n_choices", "qtype", "train_category", "brand_name", "picat", "scale", "test_category"]].rename(
        columns={"train_category": "category"})
    tr_q_all = train_qinfo(question_meta()["qid"].tolist())

    base_te_simple = calibrated_base_v3(te_q, tr_q_all, mode="simple_v1")
    base_te_phys = calibrated_base_v3(te_q, tr_q_all, mode="phys_v1")
    bases_simple = _base_tables_v3("simple_v1")
    bases_phys = _base_tables_v3("phys_v1")

    # =========================================================================
    # BT1: Phase 5 + Zero-Shot/CF + Phase 4 Strong (16 models, NO weak models!)
    # =========================================================================
    print("\n================ [BT1] Phase 5 + ZSSM/CF + Phase 4 Strong (16 models, simple_v1) ================", flush=True)
    bt1_cfgs = [
        "p5_super_nnh_qc_rec", "p5_super_nnh_bce_rec", "p5_super_nnh_wide_rec", "p5_super_bin", "p5_super_cat",
        "ept_zssm_v1", "collab_factor_v1", "coef_v5_ept", "coef_v5_prof",
        "p4_super_rkq", "p4_super_nnh_qc_rec", "p4_super_et", "p4_super_bin", "p4_super_cat", "p4_super_tabm", "p3_super_nnh_rec",
    ]
    bt1_tags = list(bt1_cfgs)
    bt1_rank = {"p4_super_rkq"}
    bt1_bidx = [i for i, c in enumerate(bt1_cfgs) if c not in bt1_rank]

    d1, P1, Z1 = _load_oof_matrix(bt1_cfgs, "L1")
    d2, P2, Z2 = _load_oof_matrix(bt1_cfgs, "L2")
    sc1 = FastLevelScorer(d1, P1, Z1, bt1_bidx)
    sc2 = FastLevelScorer(d2, P2, Z2, bt1_bidx)
    wk1, _ = optimize_weights_simplex(d1, P1, Z1, bt1_bidx, l2_reg=0.025, max_w=0.18, n_rand=60, seed=42, scorer=sc1)
    wu1, _ = optimize_weights_simplex(d2, P2, Z2, bt1_bidx, l2_reg=0.025, max_w=0.18, n_rand=60, seed=1024, scorer=sc2)
    print("  BT1 w_known  :", {c: round(float(w), 4) for c, w in zip(bt1_cfgs, wk1) if w > 0.002}, flush=True)
    print("  BT1 w_unknown:", {c: round(float(w), 4) for c, w in zip(bt1_cfgs, wu1) if w > 0.002}, flush=True)

    o1_bt1 = _combine_oof(d1, P1, Z1, wk1, bt1_bidx, bases=bases_simple, level="L1", alpha=1.0)
    o2_bt1 = _combine_oof(d2, P2, Z2, wu1, bt1_bidx, bases=bases_simple, level="L2", alpha=1.0)
    # Strict Nested 5-fold CV
    n1_p, n2_p = [], []
    for fk in sorted(d1["fold"].unique()):
        wf, _ = optimize_weights_simplex(d1, P1, Z1, bt1_bidx, fold_subset=set(d1["fold"].unique()) - {fk}, l2_reg=0.025, max_w=0.18, n_rand=40, seed=42 + int(fk), scorer=sc1)
        of = _combine_oof(d1, P1, Z1, wf, bt1_bidx, bases=bases_simple, level="L1", alpha=1.0)
        n1_p.append(of[of["fold"] == fk])
    for fk in sorted(d2["fold"].unique()):
        wf, _ = optimize_weights_simplex(d2, P2, Z2, bt1_bidx, fold_subset=set(d2["fold"].unique()) - {fk}, l2_reg=0.025, max_w=0.18, n_rand=40, seed=1024 + int(fk), scorer=sc2)
        of = _combine_oof(d2, P2, Z2, wf, bt1_bidx, bases=bases_simple, level="L2", alpha=1.0)
        n2_p.append(of[of["fold"] == fk])
    n1_bt1, n2_bt1 = pd.concat(n1_p, ignore_index=True), pd.concat(n2_p, ignore_index=True)
    print(f"  [BT1 Full]   L1={eval_perfold(o1_bt1)[0]:.5f} | L2={eval_perfold(o2_bt1)[0]:.5f} (q={eval_perfold(o2_bt1)[2]:.5f}) | HARD10={_hard10_qauc(o2_bt1, qm):.5f} | Mix-70={eval_mix(o1_bt1, o2_bt1, 0.70)[0]:.5f}", flush=True)
    print(f"  [BT1 Nested] L1={eval_perfold(n1_bt1)[0]:.5f} | L2={eval_perfold(n2_bt1)[0]:.5f} (q={eval_perfold(n2_bt1)[2]:.5f}) | HARD10={_hard10_qauc(n2_bt1, qm):.5f} | Mix-70={eval_mix(n1_bt1, n2_bt1, 0.70)[0]:.5f}", flush=True)

    sess_bt1 = _fit_session_v3(o1_bt1, "session_fix_bt1.json")
    meta_t, Pt1, Zt1 = _load_test_matrix(bt1_tags)
    pred_bt1 = _predict_from_weights(meta_t, Pt1, Zt1, wk1, wu1, bt1_bidx, base_te_simple, alpha=1.0)
    pred_bt1 = SF.apply_test(pred_bt1, meta_t["SampleID"], meta_t["qid"], sess_bt1)
    _save_sub(meta_t, pred_bt1, "bt1_p5_zssm_simple")

    # =========================================================================
    # BT2: Ultra-Low-Variance 4-Block Grand Fusion (ss4 18 + p5 + ZSSM/CF + p4) + phys_v1!
    # =========================================================================
    print("\n================ [BT2] 4-Block Grand Fusion (ss4 18 + p5 + ZSSM/CF + p4, phys_v1) ================", flush=True)
    # Build 4 clean block OOFs & testpreds (equal-weight within each block -> only 3 degrees of freedom!)
    blocks_oof_def = {
        "blk_ss4": (SS4_OOF_CFGS, SS4_TEST_TAGS, SS4_RANK_SET),
        "blk_p5": (["p5_super_nnh_qc_rec", "p5_super_nnh_bce_rec", "p5_super_nnh_wide_rec", "p5_super_bin", "p5_super_cat"],
                   ["p5_super_nnh_qc_rec", "p5_super_nnh_bce_rec", "p5_super_nnh_wide_rec", "p5_super_bin", "p5_super_cat"], set()),
        "blk_zssm": (["ept_zssm_v1", "collab_factor_v1", "coef_v5_ept", "coef_v5_prof"],
                     ["ept_zssm_v1", "collab_factor_v1", "coef_v5_ept", "coef_v5_prof"], set()),
        "blk_p4": (["p4_super_rkq", "p4_super_et", "p4_super_bin", "p4_super_cat", "p4_super_tabm", "p4_super_nnh_qc_rec"],
                   ["p4_super_rkq", "p4_super_et", "p4_super_bin", "p4_super_cat", "p4_super_tabm", "p4_super_nnh_qc_rec"], {"p4_super_rkq"}),
    }
    blk_names = list(blocks_oof_def.keys())
    for bname, (ocfgs, ttags, rset) in blocks_oof_def.items():
        bidx = [i for i, c in enumerate(ocfgs) if c not in rset]
        we = np.ones(len(ocfgs)) / len(ocfgs)
        for lv in ("L1", "L2"):
            db, Pb, Zb = _load_oof_matrix(ocfgs, lv)
            ob = _combine_oof(db, Pb, Zb, we, bidx, bases=bases_phys, level=lv, alpha=1.0)
            ob.to_parquet(ART / "oof" / f"{bname}__{lv}.parquet", index=False)
        mt, Pt, Zt = _load_test_matrix(ttags)
        pt = _predict_from_weights(mt, Pt, Zt, we, we, bidx, base_te_phys, alpha=1.0)
        pd.DataFrame({"RowID": mt["RowID"], "SampleID": mt["SampleID"], "qid": mt["qid"], "pred": pt.astype(np.float32)}).to_parquet(
            ART / f"testpred_{bname}.parquet", index=False)
        print(f"  Built block {bname:10s} ({len(ocfgs):2d} models)", flush=True)

    d1b, P1b, Z1b = _load_oof_matrix(blk_names, "L1")
    d2b, P2b, Z2b = _load_oof_matrix(blk_names, "L2")
    sc1b = FastLevelScorer(d1b, P1b, Z1b, [0, 1, 2, 3])
    sc2b = FastLevelScorer(d2b, P2b, Z2b, [0, 1, 2, 3])
    wk2, _ = optimize_weights_simplex(d1b, P1b, Z1b, [0, 1, 2, 3], l2_reg=0.015, max_w=0.45, n_rand=40, seed=42, scorer=sc1b)
    wu2, _ = optimize_weights_simplex(d2b, P2b, Z2b, [0, 1, 2, 3], l2_reg=0.015, max_w=0.45, n_rand=40, seed=1024, scorer=sc2b)
    print("  BT2 4-block w_known  :", {c: round(float(w), 4) for c, w in zip(blk_names, wk2)}, flush=True)
    print("  BT2 4-block w_unknown:", {c: round(float(w), 4) for c, w in zip(blk_names, wu2)}, flush=True)
    o1_bt2 = _combine_oof(d1b, P1b, Z1b, wk2, [0, 1, 2, 3], bases=bases_phys, level="L1", alpha=1.0)
    o2_bt2 = _combine_oof(d2b, P2b, Z2b, wu2, [0, 1, 2, 3], bases=bases_phys, level="L2", alpha=1.0)
    print(f"  [BT2 Full]   L1={eval_perfold(o1_bt2)[0]:.5f} | L2={eval_perfold(o2_bt2)[0]:.5f} (q={eval_perfold(o2_bt2)[2]:.5f}) | HARD10={_hard10_qauc(o2_bt2, qm):.5f} | Mix-70={eval_mix(o1_bt2, o2_bt2, 0.70)[0]:.5f}", flush=True)
    sess_bt2 = _fit_session_v3(o1_bt2, "session_fix_bt2.json")
    mt2, Pt2, Zt2 = _load_test_matrix(blk_names)
    pred_bt2 = _predict_from_weights(mt2, Pt2, Zt2, wk2, wu2, [0, 1, 2, 3], base_te_phys, alpha=1.0)
    pred_bt2 = SF.apply_test(pred_bt2, mt2["SampleID"], mt2["qid"], sess_bt2)
    _save_sub(mt2, pred_bt2, "bt2_grand_ss4_p5_phys")

    # =========================================================================
    # BT3: Pure Phase 5 New-Generation Only (9 models, LM-optimized + session_fix v4!)
    # =========================================================================
    print("\n================ [BT3] Pure Phase 5 New-Gen (9 models, LM-optimized, session_fix v4) ================", flush=True)
    bt3_cfgs = [
        "p5_super_nnh_qc_rec", "p5_super_nnh_bce_rec", "p5_super_nnh_wide_rec", "p5_super_bin", "p5_super_cat",
        "ept_zssm_v1", "collab_factor_v1", "coef_v5_ept", "coef_v5_prof",
    ]
    b3_idx = list(range(len(bt3_cfgs)))
    dm3, Pm3, Zm3 = _load_oof_matrix(bt3_cfgs, "LM")
    d1_3, P1_3, Z1_3 = _load_oof_matrix(bt3_cfgs, "L1")
    d2_3, P2_3, Z2_3 = _load_oof_matrix(bt3_cfgs, "L2")
    scm3 = FastLevelScorer(dm3, Pm3, Zm3, b3_idx)
    wm3, sc_lm3 = optimize_weights_simplex(dm3, Pm3, Zm3, b3_idx, l2_reg=0.025, max_w=0.25, n_rand=60, seed=77, scorer=scm3)
    # Also compute L2 weights for pure unknown regime blending
    sc2_3 = FastLevelScorer(d2_3, P2_3, Z2_3, b3_idx)
    wu3, _ = optimize_weights_simplex(d2_3, P2_3, Z2_3, b3_idx, l2_reg=0.025, max_w=0.25, n_rand=60, seed=88, scorer=sc2_3)
    print("  BT3 w_LM     :", {c: round(float(w), 4) for c, w in zip(bt3_cfgs, wm3)}, flush=True)
    print("  BT3 w_unknown:", {c: round(float(w), 4) for c, w in zip(bt3_cfgs, wu3)}, flush=True)
    om_bt3 = _combine_oof(dm3, Pm3, Zm3, wm3, b3_idx, bases=bases_simple, level="LM", alpha=0.80)
    o1_bt3 = _combine_oof(d1_3, P1_3, Z1_3, wm3, b3_idx, bases=bases_simple, level="L1", alpha=0.80)
    o2_bt3 = _combine_oof(d2_3, P2_3, Z2_3, wu3, b3_idx, bases=bases_simple, level="L2", alpha=0.80)
    print(f"  [BT3 Full]   LM={eval_perfold(om_bt3)[0]:.5f} (u={eval_perfold(om_bt3)[1]:.5f}, q={eval_perfold(om_bt3)[2]:.5f}) | L1={eval_perfold(o1_bt3)[0]:.5f} | L2={eval_perfold(o2_bt3)[0]:.5f} | HARD10={_hard10_qauc(o2_bt3, qm):.5f} | Mix-70={eval_mix(o1_bt3, o2_bt3, 0.70)[0]:.5f}", flush=True)
    fit_v4(o1_bt3, "session_fix_v4_bt3.json")
    mt3, Pt3, Zt3 = _load_test_matrix(bt3_cfgs)
    pred_bt3 = _predict_from_weights(mt3, Pt3, Zt3, wm3, wu3, b3_idx, base_te_simple, alpha=0.80)
    pred_bt3 = apply_test_v4(pred_bt3, mt3["SampleID"], mt3["qid"], "session_fix_v4_bt3.json")
    _save_sub(mt3, pred_bt3, "bt3_p5_lm_hard_sessv4")

    # =========================================================================
    # BT4: Clean Anchor — ss4 (18 models) + Phase 5 (5 models) + ZSSM/CF (4 models), 3-Block Equal/Gentle Blend!
    # =========================================================================
    print("\n================ [BT4] Safe Anchor: ss4 (18) + Phase 5 + ZSSM/CF (3-Block, simple_v1 alpha=0.75) ================", flush=True)
    b4_names = ["blk_ss4", "blk_p5", "blk_zssm"]
    d1_4, P1_4, Z1_4 = _load_oof_matrix(b4_names, "L1")
    d2_4, P2_4, Z2_4 = _load_oof_matrix(b4_names, "L2")
    sc1_4 = FastLevelScorer(d1_4, P1_4, Z1_4, [0, 1, 2])
    sc2_4 = FastLevelScorer(d2_4, P2_4, Z2_4, [0, 1, 2])
    wk4, _ = optimize_weights_simplex(d1_4, P1_4, Z1_4, [0, 1, 2], l2_reg=0.015, max_w=0.55, n_rand=40, seed=42, scorer=sc1_4)
    wu4, _ = optimize_weights_simplex(d2_4, P2_4, Z2_4, [0, 1, 2], l2_reg=0.015, max_w=0.55, n_rand=40, seed=1024, scorer=sc2_4)
    print("  BT4 3-block w_known  :", {c: round(float(w), 4) for c, w in zip(b4_names, wk4)}, flush=True)
    print("  BT4 3-block w_unknown:", {c: round(float(w), 4) for c, w in zip(b4_names, wu4)}, flush=True)
    o1_bt4 = _combine_oof(d1_4, P1_4, Z1_4, wk4, [0, 1, 2], bases=bases_simple, level="L1", alpha=0.75)
    o2_bt4 = _combine_oof(d2_4, P2_4, Z2_4, wu4, [0, 1, 2], bases=bases_simple, level="L2", alpha=0.75)
    print(f"  [BT4 Full]   L1={eval_perfold(o1_bt4)[0]:.5f} | L2={eval_perfold(o2_bt4)[0]:.5f} (q={eval_perfold(o2_bt4)[2]:.5f}) | HARD10={_hard10_qauc(o2_bt4, qm):.5f} | Mix-70={eval_mix(o1_bt4, o2_bt4, 0.70)[0]:.5f}", flush=True)
    sess_bt4 = _fit_session_v3(o1_bt4, "session_fix_bt4.json")
    mt4, Pt4, Zt4 = _load_test_matrix(b4_names)
    pred_bt4 = _predict_from_weights(mt4, Pt4, Zt4, wk4, wu4, [0, 1, 2], base_te_simple, alpha=0.75)
    pred_bt4 = SF.apply_test(pred_bt4, mt4["SampleID"], mt4["qid"], sess_bt4)
    _save_sub(mt4, pred_bt4, "bt4_ss4_plus_zssm_anchor")

    # =========================================================================
    # Cross-Correlation & Diagnostic Summary across all 4 submissions + ss4 + final_p4_clean
    # =========================================================================
    print("\n================ [SUMMARY] Pairwise Spearman Correlation Matrix (344,172 test rows) ================", flush=True)
    subs = {
        "ss4(0.84635)": pd.read_csv(ART / "submission_ens_sty_rfz_ss4.csv")["target"].to_numpy(),
        "p4_cln(0.84702)": pd.read_csv(ART / "submission_final_p4_clean.csv")["target"].to_numpy(),
        "bt1_p5_zssm": pd.read_csv(ART / "submission_bt1_p5_zssm_simple.csv")["target"].to_numpy(),
        "bt2_grand_phys": pd.read_csv(ART / "submission_bt2_grand_ss4_p5_phys.csv")["target"].to_numpy(),
        "bt3_p5_lm_v4": pd.read_csv(ART / "submission_bt3_p5_lm_hard_sessv4.csv")["target"].to_numpy(),
        "bt4_ss4_zssm": pd.read_csv(ART / "submission_bt4_ss4_plus_zssm_anchor.csv")["target"].to_numpy(),
    }
    mat = pd.DataFrame(subs)
    print(mat.corr(method="spearman").round(4).to_string())


if __name__ == "__main__":
    main()
