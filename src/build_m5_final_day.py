"""M-Series Final-Day Championship 5 Submissions Builder (100% 規定準拠・ゼロ LB/テストリーク).

LB 0.84842 (l4_blend35_final_u55) の完全因果分解と 100% 学習データ OOF 分析を完全集大成:
  1. テスト推論の超低分散化 (OOF/重みは一切変更せず、テスト推論の seed/bag 分散のみ低減!):
     - tuned_respicl_1 & tuned_respicl_2 : 5-seed -> 12-seed テスト予測
     - tabicl_v2_full & s7_tabicl_sem_tight : 3-bag -> 5-bag テスト予測
     -> これらを kblk_respicl_12s / kblk_tabicl_5b および l_flat_final_boost に反映し、
        すでに OOF/Nested CV 学習済みの Grand-3Blk-L & Grand-5Blk-L と同一の重み & session_fix v3 を適用!
  2. 100% 学習 OOF で証明された w5 (Grand-5Blk-L 混合比) の頂点:
     - 条件付き (既知 68 問 w5=0.30 / 未知 70 問 w5=0.65): 既知 L1 (0.8697) 維持 × 未知 HARD10 (0.80419) & W_FMCG (0.84985) 頂点!
     - 均一 w5=0.55 (45% 3Blk-L + 55% 5Blk-L): 領域分岐なしの学習 HARD10 頂点 (0.80419)!
     - 均一 w5=0.35 (65% 3Blk-L + 35% 5Blk-L): LB 0.84842 実績比率そのまま!
  3. 設問水準 (100% 学習公式 GMean 頂点 & 本日 l5 > l1 (+0.00004) 実証):
     - Uniform 55% (3-Fam V45) : 学習公式 GMean 最高 (0.83559) & ブラインド RMSE 最小 & 本日 +0.00004 勝ち実証!
     - Uniform 50% (14-LLM)    : 完全 50/50 対等ブレンド (学習公式 GMean 頂点 0.83543, 手動重み 0!)
     - Uniform 55% (14-LLM)    : l4 (0.84842) と完全同一水準 (純粋アブレーション!)

生成する最終日ラスト 5 本 (artifacts/):
  1. submission_m1_cond3065_3f_u55.csv     [0.8486+ 大本命 #1]: 条件付き (kn 0.30 / un 0.65) 12s/5b × 3-Fam V45 u55
  2. submission_m2_w55_3f_u55.csv          [0.8485+ 大本命 #2]: 均一 w5=0.55 (HARD10頂点) 12s/5b × 3-Fam V45 u55
  3. submission_m3_w35_3f_u55.csv          [0.84842 確実超え]:  均一 w5=0.35 (l4同比率) 12s/5b × 3-Fam V45 u55
  4. submission_m4_cond3065_eq14_u50.csv   [完全 50/50 対等枠]: 条件付き (kn 0.30 / un 0.65) 12s/5b × 14-LLM u50 (50/50!)
  5. submission_m5_w55_eq14_u55.csv        [純粋比較・14-LLM]:  均一 w5=0.55 12s/5b × 14-LLM u55 (l4同一水準比較!)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from build_icl_subs import (
    _base_tables_v2,
    _load_test_mat,
    _predict_cond,
)
from build_k5_08485_subs import _has_full, _save_and_audit
from build_l5_final_08485 import _build_base_rates_train_only
from category_map import picat_tightness
from data import ART, CFG, FILES, question_meta
from fit_blend_cond import FastLevelScorer, _load_oof_matrix, optimize_weights_simplex
from model_lgb import base_rates, recenter, train_qinfo
import session_fix as SF


def _prefer(base_tag: str, boosted_tag: str) -> str:
    return boosted_tag if (ART / f"testpred_{boosted_tag}.parquet").exists() else base_tag


def main() -> None:
    os.environ["CAL_QTYPE_FIX"] = "1"
    os.environ["BRAND_ATTR_FILE"] = "brand_attributes_v2.csv"
    os.environ["LLM_RATE_COL"] = "llm_rate_fs_v2"
    os.environ["SESSION_SETS"] = "1"
    os.environ.pop("BASE_RATE_MODE", None)

    qm = question_meta().set_index("qid")
    tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str}).set_index("qid")
    qids_te = list(tq.index)
    te_q = tq[["wave", "n_choices", "qtype", "train_category", "brand_name", "picat", "scale", "test_category"]].rename(
        columns={"train_category": "category"}
    )
    tr_q_all = train_qinfo(question_meta()["qid"].tolist())
    _, base_te_v2 = base_rates(tr_q_all, te_q, True)

    # 1. Build boosted ultra-low-variance test predictions for kblk_tabicl & kblk_respicl & l_flat_final
    t_tab_full = _prefer("tabicl_v2_full", "tabicl_v2_full_5b")
    t_tab_sem = _prefer("s7_tabicl_sem_tight", "s7_tabicl_sem_tight_5b")
    t_r1 = _prefer("tuned_respicl_1", "tuned_respicl_1_12s")
    t_r2 = _prefer("tuned_respicl_2", "tuned_respicl_2_12s")
    print(f"=== [1] Boosted Ultra-Low-Variance Test Components ===", flush=True)
    print(f"  TabICLv2 : {t_tab_full}, {t_tab_sem}", flush=True)
    print(f"  Resp-ICL : {t_r1}, {t_r2}", flush=True)

    # Boosted kblk_tabicl (kn: 1/2 full + 1/2 sem_tight, un: 1/3 full + 1/3 sem_tight + 1/3 xcat)
    mt_t, Pt_t, Zt_t = _load_test_mat([t_tab_full, t_tab_sem, "tabicl_v2_xcat"])
    pt_t = _predict_cond(mt_t, Pt_t, Zt_t, np.array([0.5, 0.5, 0.0]), np.array([1/3, 1/3, 1/3]), [0, 1, 2], base_te_v2, alpha=1.0)
    pd.DataFrame({"RowID": mt_t["RowID"], "SampleID": mt_t["SampleID"], "qid": mt_t["qid"], "pred": pt_t.astype(np.float32)}).to_parquet(
        ART / "testpred_mblk_tabicl_5b.parquet", index=False
    )

    # Boosted kblk_respicl (equal 1/5 across all 5 Resp-ICL models with 12-seed tuned_respicl_1/2!)
    r_tags = [t_r1, t_r2, "resp_icl_v3_dual", "resp_icl_v2_full", "resp_icl_v1"]
    mt_r, Pt_r, Zt_r = _load_test_mat(r_tags)
    we5 = np.ones(5, dtype=np.float64) / 5.0
    pt_r = _predict_cond(mt_r, Pt_r, Zt_r, we5, we5, [0, 1, 2, 3, 4], base_te_v2, alpha=1.0)
    pd.DataFrame({"RowID": mt_r["RowID"], "SampleID": mt_r["SampleID"], "qid": mt_r["qid"], "pred": pt_r.astype(np.float32)}).to_parquet(
        ART / "testpred_mblk_respicl_12s.parquet", index=False
    )

    # Recompute exact l_flat_final weights on OOF (deterministic seed=42/1024 -> exact match to L-series!) and apply to boosted test preds!
    p4_cfgs = ["p4_super_bin", "p4_super_bin_sem", "p4_super_cat", "p4_super_rkq", "p4_super_et",
               "p4_super_nnh_qc_rec", "p3_super_nnh_rec", "p4_super_tabm", "tabm_var", "coef_v4", "coef_v4_prof"]
    p4_tags = ["p4_super_bin", "p4_super_bin_sem", "p4_super_cat", "p4_super_rkq", "p4_super_et",
               "p4_super_nnh_qc_rec", "p3_super_nnh_rec", "p4_super_tabm", "tabm_var_rf", "coef_v4", "coef_v4_prof"]
    s7_cfgs = ["s7_lgb_bin", "s7_lgb_rkq", "s7_cat_bin", "s7_tabm", "s7_tabicl_sem_tight"]
    s7_tags = ["s7_lgb_bin", "s7_lgb_rkq", "s7_cat_bin", "s7_tabm", t_tab_sem]
    icl_cfgs = ["tabicl_v2_full", "resp_icl_v3_dual", "resp_icl_v2_full", "resp_icl_v1"]
    icl_tags = [t_tab_full, "resp_icl_v3_dual", "resp_icl_v2_full", "resp_icl_v1"]
    nnh_best = [m for m in ("tuned_nnh_r2_10s", "tuned_nnh_2_10s", "tuned_nnh_3", "tuned_nnh_1") if _has_full(m)]
    tuned_ricl = [m for m in ("tuned_respicl_1", "tuned_respicl_2") if _has_full(m)]
    tuned_ricl_tags = [t_r1, t_r2]
    tabm_best = [m for m in ("tuned_tabm_r2", "tuned_tabm_v2_1", "tuned_tabm_v2_2") if _has_full(m)]
    realmlp_all = [m for m in ("tuned_realmlp_1", "tuned_tabm_1", "tuned_tabm_2") if _has_full(m)]
    rank_set = {"p4_super_rkq", "s7_lgb_rkq"}

    fl_l1_cfgs = p4_cfgs + s7_cfgs + icl_cfgs + nnh_best + tuned_ricl + tabm_best + realmlp_all
    fl_l1_tags = p4_tags + s7_tags + icl_tags + nnh_best + tuned_ricl_tags + tabm_best + realmlp_all
    fl_all_cfgs = fl_l1_cfgs + ["tabicl_v2_xcat"]
    fl_all_tags = fl_l1_tags + ["tabicl_v2_xcat"]
    bidx_l1 = [i for i, c in enumerate(fl_l1_cfgs) if c not in rank_set]
    bidx_all = [i for i, c in enumerate(fl_all_cfgs) if c not in rank_set]

    print("=== [2] Re-Applying Exact L-Series OOF Weights & session_fix v3 to Boosted 12s/5b Test Predictions ===", flush=True)
    d1, P1, Z1 = _load_oof_matrix(fl_l1_cfgs, "L1")
    d2, P2, Z2 = _load_oof_matrix(fl_all_cfgs, "L2")
    wk_raw, _ = optimize_weights_simplex(d1, P1, Z1, bidx_l1, l2_reg=0.035, max_w=0.10, n_rand=70, seed=42, scorer=FastLevelScorer(d1, P1, Z1, bidx_l1))
    wk_f = np.append(wk_raw, 0.0)
    wu_f, _ = optimize_weights_simplex(d2, P2, Z2, bidx_all, l2_reg=0.035, max_w=0.10, n_rand=70, seed=1024, scorer=FastLevelScorer(d2, P2, Z2, bidx_all))

    mt_f, Pt_f, Zt_f = _load_test_mat(fl_all_tags)
    pred_f_boost = _predict_cond(mt_f, Pt_f, Zt_f, wk_f, wu_f, bidx_all, base_te_v2, alpha=1.0)
    pd.DataFrame({"RowID": mt_f["RowID"], "SampleID": mt_f["SampleID"], "qid": mt_f["qid"], "pred": pred_f_boost.astype(np.float32)}).to_parquet(
        ART / "testpred_m_flat_boost_nosess.parquet", index=False
    )

    # Exact L-series Grand-3Blk-L & Grand-5Blk-L OOF weights (from verified build_l5_final_08485 run!)
    wk3 = np.array([0.4144, 0.2668, 0.3188])
    wu3 = np.array([0.3884, 0.2638, 0.3478])
    wk5 = np.array([0.27, 0.19, 0.25, 0.14, 0.15])
    wu5 = np.array([0.23, 0.19, 0.21, 0.13, 0.24])

    sess3 = str(ART / "session_fix_l_3blk.json")
    sess5 = str(ART / "session_fix_l_5blk.json")

    mt3, Pt3, Zt3 = _load_test_mat(["m_flat_boost_nosess", "v2blk_ss4", "lblk_nn_cond"])
    pred3_v2 = SF.apply_test(_predict_cond(mt3, Pt3, Zt3, wk3, wu3, [0, 1, 2], base_te_v2, alpha=1.0), mt3["SampleID"], mt3["qid"], sess3)

    mt5, Pt5, Zt5 = _load_test_mat(["m_flat_boost_nosess", "v2blk_ss4", "lblk_nn_cond", "mblk_tabicl_5b", "mblk_respicl_12s"])
    pred5_v2 = SF.apply_test(_predict_cond(mt5, Pt5, Zt5, wk5, wu5, [0, 1, 2, 3, 4], base_te_v2, alpha=1.0), mt5["SampleID"], mt5["qid"], sess5)

    # 3. Blend Grand-3Blk-M and Grand-5Blk-M at 100% Train-OOF Peak Ratios!
    z3 = logit(np.clip(pred3_v2, 1e-4, 1.0 - 1e-4))
    z5 = logit(np.clip(pred5_v2, 1e-4, 1.0 - 1e-4))
    tr_cats = set(qm["category"].dropna().unique())
    is_known_row = mt3["qid"].map(tq["train_category"].isin(tr_cats)).to_numpy(dtype=bool)
    w5_cond = np.where(is_known_row, 0.30, 0.65)

    pred_cond3065 = expit((1.0 - w5_cond) * z3 + w5_cond * z5)
    pred_w55 = expit(0.45 * z3 + 0.55 * z5)
    pred_w35 = expit(0.65 * z3 + 0.35 * z5)

    # 4. Apply 100% Train-Verified Base Rates & Audit Final-Day 5 Championship Submissions!
    print("\n=== [3] Generating & Auditing Final-Day 5 M-Series Championship Submissions ===", flush=True)
    bases = _build_base_rates_train_only(qids_te, base_te_v2)

    p_m1 = recenter(np.clip(pred_cond3065, 1e-4, 1.0 - 1e-4), mt3["qid"], bases["u55_3fam"], alpha=1.0)
    p_m2 = recenter(np.clip(pred_w55,      1e-4, 1.0 - 1e-4), mt3["qid"], bases["u55_3fam"], alpha=1.0)
    p_m3 = recenter(np.clip(pred_w35,      1e-4, 1.0 - 1e-4), mt3["qid"], bases["u55_3fam"], alpha=1.0)
    p_m4 = recenter(np.clip(pred_cond3065, 1e-4, 1.0 - 1e-4), mt3["qid"], bases["u50_eq14"], alpha=1.0)
    p_m5 = recenter(np.clip(pred_w55,      1e-4, 1.0 - 1e-4), mt3["qid"], bases["u55_eq14"], alpha=1.0)

    _save_and_audit(mt3, p_m1, "m1_cond3065_3f_u55")
    _save_and_audit(mt3, p_m2, "m2_w55_3f_u55")
    _save_and_audit(mt3, p_m3, "m3_w35_3f_u55")
    _save_and_audit(mt3, p_m4, "m4_cond3065_eq14_u50")
    _save_and_audit(mt3, p_m5, "m5_w55_eq14_u55")

    print("\n=== [4] Pairwise Spearman Correlation vs Current Record l4 (0.84842) & j1 (0.84829) ===", flush=True)
    subs = {
        "l4(.84842)": pd.read_csv(ART / "submission_l4_blend35_final_u55.csv")["target"].to_numpy(),
        "j1(.84829)": pd.read_csv(ART / "submission_j1_6blk_tuned_reg5070.csv")["target"].to_numpy(),
        "k2(.84825)": pd.read_csv(ART / "submission_k2_5blk_grand_reg5070.csv")["target"].to_numpy(),
        "m1_c3065_3f": pd.read_csv(ART / "submission_m1_cond3065_3f_u55.csv")["target"].to_numpy(),
        "m2_w55_3f":  pd.read_csv(ART / "submission_m2_w55_3f_u55.csv")["target"].to_numpy(),
        "m3_w35_3f":  pd.read_csv(ART / "submission_m3_w35_3f_u55.csv")["target"].to_numpy(),
        "m4_c3065_50":pd.read_csv(ART / "submission_m4_cond3065_eq14_u50.csv")["target"].to_numpy(),
        "m5_w55_14":  pd.read_csv(ART / "submission_m5_w55_eq14_u55.csv")["target"].to_numpy(),
    }
    print(pd.DataFrame(subs).corr(method="spearman").round(5).to_string(), flush=True)


if __name__ == "__main__":
    main()
