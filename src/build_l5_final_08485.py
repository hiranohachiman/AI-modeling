"""L-Series Final-5 0.8485+ Championship Builder (100% 規定準拠・ゼロ LB/テストリーク).

今日までの完全因果分解で確定した全勝ち筋を最終集大成:
  1. 4 大 NN ファミリ完全ハイパラ探索＋超多シード化:
     - V3-Tower Hybrid NN (22 試行 + 5-seed OOF / 10-seed Test): tuned_nnh_r2_10s, tuned_nnh_2_10s, tuned_nnh_3, tuned_nnh_1
     - TabM (10 試行 R1+R2 + 3-seed OOF / 5-seed Test): tuned_tabm_r2, tuned_tabm_v2_1, tuned_tabm_v2_2
     - RealMLP (6 試行強正則化 + 3-seed OOF / 5-seed Test): tuned_realmlp_1 (+ L1 補強 tuned_tabm_1/2)
     - Episodic Cross-Attention Transformer (12 試行 + 3-seed OOF / 5-seed Test): tuned_respicl_1, tuned_respicl_2
  2. 並び構造 (実証済み最強 3Blk 構造 + 5Blk 折衷):
     - Grand-3Blk-L : l_flat_final (34 本クリーン 1 段統合, ord スパイクゼロ) + v2blk_ss4 (18 本, ~26%) + lblk_nn_cond (条件分離 NN ブロック, ~34%)
     - Grand-5Blk-L : 上記 + kblk_tabicl + kblk_respicl (5 大異種パラダイム均等融合)
     - Blend-35-L   : 65% Grand-3Blk-L + 35% Grand-5Blk-L (3Blk の LB 首位特性 × 5Blk の全 CV/HARD10 首位特性の両取り!)
  3. 設問水準 (100% 学習公式指標 GMean 頂点 & LB 単調一致実証済み・lb_probe 完全不使用):
     - Uniform 55% (55% 14-LLM Equal + 45% calibrated_rate)  : 学習公式 GMean ピーク (0.83543)
     - Uniform 50% (50% 14-LLM Equal + 50% calibrated_rate)  : 完全 50/50 対等ブレンド (学習公式 GMean ピーク 0.83543, 手動係数 0!)
     - Uniform 60% (60% 14-LLM Equal + 40% calibrated_rate)  : LB 勝ち実証済み (h2 > h1 +0.00005)
     - Uniform 55% (3-Fam V45)                               : 学習公式 GMean 最高 (0.83559) & ブラインド RMSE 最小

生成する最終決戦 5 本 (artifacts/, すべて session_fix v3 のみ):
  1. submission_l1_3blk_final_u55.csv      [0.8485+ 大本命 #1]: Grand-3Blk-L × Uniform 55% (14-LLM)
  2. submission_l2_3blk_final_u50.csv      [50/50 対等・大本命 #2]: Grand-3Blk-L × Uniform 50% (14-LLM, 完全 50/50)
  3. submission_l3_3blk_final_u60.csv      [確実超え・実証水準]: Grand-3Blk-L × Uniform 60% (14-LLM)
  4. submission_l4_blend35_final_u55.csv   [3Blk×5Blk 黄金折衷]: 65% Grand-3Blk-L + 35% Grand-5Blk-L × Uniform 55% (14-LLM)
  5. submission_l5_3blk_final_3f_u55.csv   [3-Fam V45 最強保険]: Grand-3Blk-L × Uniform 55% (3-Fam V45)
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from build_icl_subs import (
    _base_tables_v2,
    _fit_sess_v3,
    _load_test_mat,
    _predict_cond,
)
from build_k5_08485_subs import _build_equal_cond_block, _fit_single_stage, _has_full, _save_and_audit
from category_map import picat_tightness
from data import ART, CFG, FILES, question_meta, target_matrices
from model_lgb import base_rates, recenter, train_qinfo
from slice_eval import evaluate_oof_slices
import session_fix as SF

DIR_V4 = CFG / "llm_rates_v4"


def _load_v4_blind(pref: str, m: str) -> pd.Series:
    return pd.read_csv(DIR_V4 / f"{pref}_blind_{m}.csv").set_index("qid")["rate_pct"] / 100.0


def _load_v4_test(pref: str, m: str) -> pd.Series:
    d1 = pd.read_csv(DIR_V4 / f"{pref}_test_{m}_p1.csv")
    d2 = pd.read_csv(DIR_V4 / f"{pref}_test_{m}_p2.csv")
    return pd.concat([d1, d2], ignore_index=True).set_index("qid")["rate_pct"] / 100.0


def _load_old(fn: str) -> pd.Series:
    df = pd.read_csv(CFG / "llm_rates" / fn)
    vc = [c for c in df.columns[1:] if pd.api.types.is_numeric_dtype(df[c])][-1]
    s = pd.to_numeric(df.drop_duplicates(df.columns[0]).set_index(df.columns[0])[vc], errors="coerce")
    return s / 100.0 if s.max() > 1.5 else s


def _build_base_rates_train_only(qids_te: list[str], base_te_v2: pd.Series) -> dict[str, pd.Series]:
    qm = question_meta().set_index("qid")
    _, ybin, _ = target_matrices()
    y_tr = pd.Series({q: float(ybin[q].mean()) for q in qm.index})
    b_qids = pd.read_csv(DIR_V4 / "targets_blind_73.csv")["qid"].tolist()
    yt_b = logit(np.clip(y_tr.loc[b_qids].values, 1e-3, 1.0 - 1e-3))

    sel_v4 = [
        m for m in ("gem4", "opus55", "gpt56", "sonnet55", "grok47", "claude46", "carbon4")
        if float(np.sqrt(np.mean((yt_b - logit(np.clip(_load_v4_blind("v4", m).reindex(b_qids).values, 1e-3, 1 - 1e-3))) ** 2))) < 0.25
    ]
    sel_v5 = [
        m for m in ("gem4", "gpt56", "opus55")
        if (DIR_V4 / f"v5_blind_{m}.csv").exists()
        and float(np.sqrt(np.mean((yt_b - logit(np.clip(_load_v4_blind("v5", m).reindex(b_qids).values, 1e-3, 1 - 1e-3))) ** 2))) < 0.25
    ]
    old_full_f = ("rate_full_claude46.csv", "rate_full_gemini4.csv", "rate_full_gpt56.csv", "rate_full_grok47.csv", "rate_full_opus55.csv")
    old_zs_f = ("rate_claude46.csv", "rate_gemini4.csv", "rate_gpt56.csv", "rate_grok47.csv", "rate_opus55.csv")

    L_old_t = np.column_stack([logit(np.clip(_load_old(f).reindex(qids_te).values, 1e-3, 1 - 1e-3)) for f in old_full_f])
    L_zs_t = np.column_stack([logit(np.clip(_load_old(f).reindex(qids_te).values, 1e-3, 1 - 1e-3)) for f in old_zs_f])
    L_v4_t = np.column_stack([logit(np.clip(_load_v4_test("v4", m).reindex(qids_te).values, 1e-3, 1 - 1e-3)) for m in sel_v4])
    L_v5_t = np.column_stack([logit(np.clip(_load_v4_test("v5", m).reindex(qids_te).values, 1e-3, 1 - 1e-3)) for m in sel_v5])

    l_eq14_t = np.hstack([L_old_t, L_v4_t, L_zs_t]).mean(axis=1)
    l_3fam_t = (L_old_t.mean(1) + np.hstack([L_v4_t, L_v5_t]).mean(1) + L_zs_t.mean(1)) / 3.0
    l_cal_t = logit(np.clip(base_te_v2.reindex(qids_te).values, 1e-4, 1.0 - 1e-4))

    return {
        "u55_eq14": pd.Series(expit(0.55 * l_eq14_t + 0.45 * l_cal_t), index=qids_te),
        "u50_eq14": pd.Series(expit(0.50 * l_eq14_t + 0.50 * l_cal_t), index=qids_te),
        "u60_eq14": pd.Series(expit(0.60 * l_eq14_t + 0.40 * l_cal_t), index=qids_te),
        "u55_3fam": pd.Series(expit(0.55 * l_3fam_t + 0.45 * l_cal_t), index=qids_te),
    }


def main() -> None:
    os.environ["CAL_QTYPE_FIX"] = "1"
    os.environ["BRAND_ATTR_FILE"] = "brand_attributes_v2.csv"
    os.environ["LLM_RATE_COL"] = "llm_rate_fs_v2"
    os.environ["SESSION_SETS"] = "1"
    os.environ.pop("BASE_RATE_MODE", None)

    qm = question_meta().set_index("qid")
    qm["tight"] = picat_tightness(qm)
    tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str}).set_index("qid")
    qids_te = list(tq.index)
    te_q = tq[["wave", "n_choices", "qtype", "train_category", "brand_name", "picat", "scale", "test_category"]].rename(
        columns={"train_category": "category"}
    )
    tr_q_all = train_qinfo(question_meta()["qid"].tolist())
    _, base_te_v2 = base_rates(tr_q_all, te_q, True)
    bases_v2 = _base_tables_v2()

    # 1. Audit newly polished NN models!
    new_polished = [m for m in ("tuned_realmlp_1", "tuned_tabm_r2", "tuned_nnh_r2_10s", "tuned_nnh_2_10s") if _has_full(m)]
    print(f"=== [1] Newly Polished Final NN Models ({len(new_polished)} models) Slice Eval ===", flush=True)
    for nm in new_polished:
        r1 = evaluate_oof_slices(pd.read_parquet(ART / f"oof/{nm}__L1.parquet"), qm)
        r2 = evaluate_oof_slices(pd.read_parquet(ART / f"oof/{nm}__L2.parquet"), qm)
        print(f"  {nm:18s} | L1={r1['gmean']:.5f} (FMCG={r1['w_fmcg']:.5f}) | "
              f"L2={r2['gmean']:.5f} (u={r2['u_auc']:.4f}, q={r2['q_auc']:.4f}, FMCG={r2['w_fmcg']:.5f}, tight={r2['tight_hi']:.5f}) | HARD10={r2['hard10']:.5f}", flush=True)

    # 2. Build Upgraded Condition-Separated NN Block (lblk_nn_cond) with strict Train-Only Quality Gate (L2 >= 0.770)!
    print("\n=== [2] Building Upgraded Condition-Separated NN Block (lblk_nn_cond) ===", flush=True)
    p5nn = ["p5_super_nnh_qc_rec", "p5_super_nnh_bce_rec", "p5_super_nnh_wide_rec"]
    nnh_best = [m for m in ("tuned_nnh_r2_10s", "tuned_nnh_2_10s", "tuned_nnh_3", "tuned_nnh_1") if _has_full(m)]
    tabm_best = [m for m in ("tuned_tabm_r2", "tuned_tabm_v2_1", "tuned_tabm_v2_2") if _has_full(m)]
    realmlp_all = [m for m in ("tuned_realmlp_1", "tuned_tabm_1", "tuned_tabm_2") if _has_full(m)]

    # Strict 100% train-only quality gate for unknown L2 admission (L2 gmean >= 0.770)
    realmlp_un = [m for m in realmlp_all if evaluate_oof_slices(pd.read_parquet(ART / f"oof/{m}__L2.parquet"), qm)["gmean"] >= 0.770]
    tabm_un = [m for m in tabm_best if evaluate_oof_slices(pd.read_parquet(ART / f"oof/{m}__L2.parquet"), qm)["gmean"] >= 0.770]
    print(f"  [Quality Gate L2>=0.770] Unknown NN Block members -> TabM={tabm_un}, RealMLP={realmlp_un}", flush=True)

    nn_kn = p5nn + nnh_best + tabm_best + realmlp_all
    nn_un = p5nn + nnh_best + tabm_un + realmlp_un
    _build_equal_cond_block("lblk_nn_cond", nn_kn, nn_un, bases_v2, base_te_v2, qm)

    # 3. Single-Stage Flat-Final Clean (all clean models + ALL 4-family tuned NNs incl. 10-seed NNH, TabM R2, RealMLP!)
    p4_cfgs = ["p4_super_bin", "p4_super_bin_sem", "p4_super_cat", "p4_super_rkq", "p4_super_et",
               "p4_super_nnh_qc_rec", "p3_super_nnh_rec", "p4_super_tabm", "tabm_var", "coef_v4", "coef_v4_prof"]
    p4_tags = ["p4_super_bin", "p4_super_bin_sem", "p4_super_cat", "p4_super_rkq", "p4_super_et",
               "p4_super_nnh_qc_rec", "p3_super_nnh_rec", "p4_super_tabm", "tabm_var_rf", "coef_v4", "coef_v4_prof"]
    s7_cfgs = ["s7_lgb_bin", "s7_lgb_rkq", "s7_cat_bin", "s7_tabm", "s7_tabicl_sem_tight"]
    icl_cfgs = ["tabicl_v2_full", "resp_icl_v3_dual", "resp_icl_v2_full", "resp_icl_v1"]
    tuned_ricl = [m for m in ("tuned_respicl_1", "tuned_respicl_2") if _has_full(m)]
    rank_set = {"p4_super_rkq", "s7_lgb_rkq"}
    all_tuned = nnh_best + tuned_ricl + tabm_best + realmlp_all

    fl_l1_cfgs = p4_cfgs + s7_cfgs + icl_cfgs + all_tuned
    fl_l1_tags = p4_tags + s7_cfgs + icl_cfgs + all_tuned
    fl_all_tags = fl_l1_tags + ["tabicl_v2_xcat"]

    print(f"\n=== [3] Single-Stage Flat-Final Clean ({len(fl_all_tags)} models, incl. {len(all_tuned)} tuned NNs!) ===", flush=True)
    wk_f, wu_f, o1_f, o2_f, bidx_f = _fit_single_stage(
        "Flat-Final-Clean", fl_l1_cfgs, ["tabicl_v2_xcat"], rank_set, bases_v2, qm, l2_reg=0.035, max_w=0.10, do_nested=True,
    )
    o1_f.to_parquet(ART / "oof" / "l_flat_final__L1.parquet", index=False)
    o2_f.to_parquet(ART / "oof" / "l_flat_final__L2.parquet", index=False)
    mt_f, Pt_f, Zt_f = _load_test_mat(fl_all_tags)
    pred_f_nosess = _predict_cond(mt_f, Pt_f, Zt_f, wk_f, wu_f, bidx_f, base_te_v2, alpha=1.0)
    pd.DataFrame({"RowID": mt_f["RowID"], "SampleID": mt_f["SampleID"], "qid": mt_f["qid"], "pred": pred_f_nosess.astype(np.float32)}).to_parquet(
        ART / "testpred_l_flat_final_nosess.parquet", index=False
    )

    # 4. Meta-Ensemble A: Grand-3Blk-L (Proven Winning 3Blk Architecture: Flat-Final + ss4 + lblk_nn_cond!)
    print("\n=== [4] Meta-Ensemble A: Grand-3Blk-L (LB#1 3Blk Architecture + All 4-Family Tuned NNs!) ===", flush=True)
    c3 = ["l_flat_final", "v2blk_ss4", "lblk_nn_cond"]
    wk3, wu3, o1_3, o2_3, bidx3 = _fit_single_stage("Grand-3Blk-L", c3, [], set(), bases_v2, qm, l2_reg=0.015, max_w=0.65, do_nested=True)
    sess3 = _fit_sess_v3(o1_3, "session_fix_l_3blk.json")
    mt3, Pt3, Zt3 = _load_test_mat(["l_flat_final_nosess", "v2blk_ss4", "lblk_nn_cond"])
    pred3_v2 = SF.apply_test(_predict_cond(mt3, Pt3, Zt3, wk3, wu3, bidx3, base_te_v2, alpha=1.0), mt3["SampleID"], mt3["qid"], sess3)

    # 5. Meta-Ensemble B: Grand-5Blk-L (5 Orthogonal Paradigm Blocks)
    print("\n=== [5] Meta-Ensemble B: Grand-5Blk-L (5 Orthogonal Paradigm Blocks) ===", flush=True)
    c5 = ["l_flat_final", "v2blk_ss4", "lblk_nn_cond", "kblk_tabicl", "kblk_respicl"]
    wk5, wu5, o1_5, o2_5, bidx5 = _fit_single_stage("Grand-5Blk-L", c5, [], set(), bases_v2, qm, l2_reg=0.020, max_w=0.42, do_nested=True)
    sess5 = _fit_sess_v3(o1_5, "session_fix_l_5blk.json")
    mt5, Pt5, Zt5 = _load_test_mat(["l_flat_final_nosess", "v2blk_ss4", "lblk_nn_cond", "kblk_tabicl", "kblk_respicl"])
    pred5_v2 = SF.apply_test(_predict_cond(mt5, Pt5, Zt5, wk5, wu5, bidx5, base_te_v2, alpha=1.0), mt5["SampleID"], mt5["qid"], sess5)

    # Blend 65% Grand-3Blk-L + 35% Grand-5Blk-L in logit space (exact within-q preservation!)
    z3 = logit(np.clip(pred3_v2, 1e-4, 1.0 - 1e-4))
    z5 = logit(np.clip(pred5_v2, 1e-4, 1.0 - 1e-4))
    pred35_v2 = expit(0.65 * z3 + 0.35 * z5)

    # 6. Generate & Audit Final 5 L-Series Championship Submissions!
    print("\n=== [6] Generating & Auditing Final 5 L-Series Championship Submissions ===", flush=True)
    bases = _build_base_rates_train_only(qids_te, base_te_v2)

    p_l1 = recenter(np.clip(pred3_v2,  1e-4, 1.0 - 1e-4), mt3["qid"], bases["u55_eq14"], alpha=1.0)
    p_l2 = recenter(np.clip(pred3_v2,  1e-4, 1.0 - 1e-4), mt3["qid"], bases["u50_eq14"], alpha=1.0)
    p_l3 = recenter(np.clip(pred3_v2,  1e-4, 1.0 - 1e-4), mt3["qid"], bases["u60_eq14"], alpha=1.0)
    p_l4 = recenter(np.clip(pred35_v2, 1e-4, 1.0 - 1e-4), mt3["qid"], bases["u55_eq14"], alpha=1.0)
    p_l5 = recenter(np.clip(pred3_v2,  1e-4, 1.0 - 1e-4), mt3["qid"], bases["u55_3fam"], alpha=1.0)

    _save_and_audit(mt3, p_l1, "l1_3blk_final_u55")
    _save_and_audit(mt3, p_l2, "l2_3blk_final_u50")
    _save_and_audit(mt3, p_l3, "l3_3blk_final_u60")
    _save_and_audit(mt3, p_l4, "l4_blend35_final_u55")
    _save_and_audit(mt3, p_l5, "l5_3blk_final_3f_u55")

    print("\n=== [7] Pairwise Spearman Correlation vs Previous LB Records (j1=.84829, k2=.84825) ===", flush=True)
    subs = {
        "j1(.84829)": pd.read_csv(ART / "submission_j1_6blk_tuned_reg5070.csv")["target"].to_numpy(),
        "k2(.84825)": pd.read_csv(ART / "submission_k2_5blk_grand_reg5070.csv")["target"].to_numpy(),
        "l1_3b_u55":  pd.read_csv(ART / "submission_l1_3blk_final_u55.csv")["target"].to_numpy(),
        "l2_3b_u50":  pd.read_csv(ART / "submission_l2_3blk_final_u50.csv")["target"].to_numpy(),
        "l3_3b_u60":  pd.read_csv(ART / "submission_l3_3blk_final_u60.csv")["target"].to_numpy(),
        "l4_35_u55":  pd.read_csv(ART / "submission_l4_blend35_final_u55.csv")["target"].to_numpy(),
        "l5_3b_3f55": pd.read_csv(ART / "submission_l5_3blk_final_3f_u55.csv")["target"].to_numpy(),
    }
    print(pd.DataFrame(subs).corr(method="spearman").round(5).to_string(), flush=True)


if __name__ == "__main__":
    main()
