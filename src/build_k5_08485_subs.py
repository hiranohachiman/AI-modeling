"""K-Series 0.8485+ Breakthrough Builder (TabM 本格探索 + 条件分離 Tuned-NN + 5ブロック低分散統合, 100% 規定準拠).

LB 0.84829 (j1_6blk_tuned_reg5070) の完全分析から判明した 3 大伸び代をすべて実装:
  1. 本命 TabM の本格 10 試行ハイパラ探索完了版 (tuned_tabm_v2_1, tuned_tabm_v2_2) を統合!
  2. v2blk_tuned_nn の既知/未知条件分離 (kblk_nn_cond):
     j1 (0.84829) の 30% を占めた v2blk_tuned_nn に L2 弱め (0.752-0.758) の RealMLP 2 本が
     未知側へ 22% 混入していた弱点を完全解消!
     - 既知 L1 側: RealMLP 2 本 + 新 TabM v2 2 本 + Tuned NNH 4 本 + p5nn 3 本 (11 本)
     - 未知 L2 側: RealMLP 2 本を除外し、Tuned NNH 4 本 (HARD10=0.80001!) + p5nn 3 本 + 新 TabM v2 2 本 (9 本) のみ!
  3. 5 大完全異種パラダイム低分散融合 (Grand-5Blk-K):
     - k_flat_tuned : 全 31 モデル 1 段クリーン統合 (ord バグ完全除去 + 新 TabM v2 2 本込!)
     - v2blk_ss4    : ss4 18 本超低分散土台 (j1 で +0.00027 の立役者!)
     - kblk_nn_cond : 条件分離 Tuned-NN ブロック
     - kblk_tabicl  : 表形式基盤モデル TabICLv2 全 3 本ブロック
     - kblk_respicl : チューニング済み Episodic Neural ICL 全 5 本ブロック

生成する最強 5 本 (artifacts/, すべて 100% 規定準拠・lb_probe 不使用・session_fix v3 のみ):
  1. submission_k1_3blk_condnn_reg5070.csv    [j1=0.84829 直接進化]: 3Blk (Flat31 + ss4 + kblk_nn_cond) × Regime 50/70 (14-LLM)
  2. submission_k2_5blk_grand_reg5070.csv     [5大異種パラダイム]:   5Blk (上記 + TabICLv2 + Resp-ICL) × Regime 50/70 (14-LLM)
  3. submission_k3_5blk_grand_3f_reg5075.csv  [3-Fam最強・学習GMean1位]: 5Blk × Regime 50/75 (3-Fam V45)
  4. submission_k4_3blk_condnn_hyb60.csv      [単一スカラー安全枠]:  3Blk × Uniform 60% (14-LLM)
  5. submission_k5_5blk_grand_reg4570.csv     [既知強校正挑戦枠]:    5Blk × Regime 45/70 (14-LLM, 既知Brand-LOO 55%活用)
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
from category_map import picat_tightness
from data import ART, CFG, FILES, question_meta, target_matrices
from eval_mix import eval_mix
from fit_blend_cond import (
    FastLevelScorer,
    _combine_oof,
    _load_oof_matrix,
    optimize_weights_simplex,
)
from model_lgb import base_rates, recenter, train_qinfo
from predict_test import to_unit
from slice_eval import evaluate_oof_slices
import session_fix as SF

DIR_V4 = CFG / "llm_rates_v4"


def _has_full(name: str) -> bool:
    return (
        (ART / "oof" / f"{name}__L1.parquet").exists()
        and (ART / "oof" / f"{name}__L2.parquet").exists()
        and (ART / f"testpred_{name}.parquet").exists()
    )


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
    tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str}).set_index("qid")
    tr_cats = set(qm["category"].dropna().unique())
    is_known = tq.loc[qids_te, "train_category"].isin(tr_cats).to_numpy(dtype=bool)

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

    w5070 = np.where(is_known, 0.50, 0.70)
    w5075 = np.where(is_known, 0.50, 0.75)
    w4570 = np.where(is_known, 0.45, 0.70)
    return {
        "reg5070_eq14": pd.Series(expit(w5070 * l_eq14_t + (1.0 - w5070) * l_cal_t), index=qids_te),
        "reg5075_3fam": pd.Series(expit(w5075 * l_3fam_t + (1.0 - w5075) * l_cal_t), index=qids_te),
        "hyb60_eq14":   pd.Series(expit(0.60 * l_eq14_t + 0.40 * l_cal_t), index=qids_te),
        "reg4570_eq14": pd.Series(expit(w4570 * l_eq14_t + (1.0 - w4570) * l_cal_t), index=qids_te),
    }


def _build_equal_cond_block(
    bname: str, kn_cfgs: list[str], un_cfgs: list[str],
    bases_v2: dict, base_te_v2: pd.Series, qm: pd.DataFrame,
) -> None:
    """既知用リスト kn_cfgs / 未知用リスト un_cfgs の完全等重み（過適合ゼロ!）で条件分離ブロックを構築。"""
    all_cfgs = list(dict.fromkeys(kn_cfgs + un_cfgs))
    wk = np.array([1.0 / len(kn_cfgs) if c in kn_cfgs else 0.0 for c in all_cfgs], dtype=np.float64)
    wu = np.array([1.0 / len(un_cfgs) if c in un_cfgs else 0.0 for c in all_cfgs], dtype=np.float64)

    d1, P1, Z1 = _load_oof_matrix(kn_cfgs, "L1")
    o1 = _combine_oof(d1, P1, Z1, np.ones(len(kn_cfgs)) / len(kn_cfgs), list(range(len(kn_cfgs))), bases=bases_v2, level="L1", alpha=1.0)
    o1.to_parquet(ART / "oof" / f"{bname}__L1.parquet", index=False)

    d2, P2, Z2 = _load_oof_matrix(un_cfgs, "L2")
    o2 = _combine_oof(d2, P2, Z2, np.ones(len(un_cfgs)) / len(un_cfgs), list(range(len(un_cfgs))), bases=bases_v2, level="L2", alpha=1.0)
    o2.to_parquet(ART / "oof" / f"{bname}__L2.parquet", index=False)

    mt, Pt, Zt = _load_test_mat(all_cfgs)
    pt = _predict_cond(mt, Pt, Zt, wk, wu, list(range(len(all_cfgs))), base_te_v2, alpha=1.0)
    pd.DataFrame({"RowID": mt["RowID"], "SampleID": mt["SampleID"], "qid": mt["qid"], "pred": pt.astype(np.float32)}).to_parquet(
        ART / f"testpred_{bname}.parquet", index=False
    )
    r1, r2 = evaluate_oof_slices(o1, qm), evaluate_oof_slices(o2, qm)
    print(f"  [BLK {bname:14s}] kn={len(kn_cfgs):2d}/un={len(un_cfgs):2d} | L1={r1['gmean']:.5f} (FMCG={r1['w_fmcg']:.5f}) | "
          f"L2={r2['gmean']:.5f} (u={r2['u_auc']:.5f}, q={r2['q_auc']:.5f}, FMCG={r2['w_fmcg']:.5f}) | HARD10={r2['hard10']:.5f}", flush=True)


def _fit_single_stage(
    label: str, l1_cfgs: list[str], l2_only_cfgs: list[str], rank_set: set[str],
    bases_v2: dict, qm: pd.DataFrame, l2_reg: float, max_w: float, do_nested: bool = True,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame, list[int]]:
    all_cfgs = l1_cfgs + l2_only_cfgs
    bidx_l1 = [i for i, c in enumerate(l1_cfgs) if c not in rank_set]
    bidx_all = [i for i, c in enumerate(all_cfgs) if c not in rank_set]

    d1, P1, Z1 = _load_oof_matrix(l1_cfgs, "L1")
    d2, P2, Z2 = _load_oof_matrix(all_cfgs, "L2")
    sc1 = FastLevelScorer(d1, P1, Z1, bidx_l1)
    sc2 = FastLevelScorer(d2, P2, Z2, bidx_all)

    wk_raw, _ = optimize_weights_simplex(d1, P1, Z1, bidx_l1, l2_reg=l2_reg, max_w=max_w, n_rand=70, seed=42, scorer=sc1)
    wk = np.concatenate([wk_raw, np.zeros(len(l2_only_cfgs), dtype=np.float64)])
    wu, _ = optimize_weights_simplex(d2, P2, Z2, bidx_all, l2_reg=l2_reg, max_w=max_w, n_rand=70, seed=1024, scorer=sc2)

    print(f"  [{label}] w_known  :", {c: round(float(w), 4) for c, w in zip(all_cfgs, wk) if w > 0.002}, flush=True)
    print(f"  [{label}] w_unknown:", {c: round(float(w), 4) for c, w in zip(all_cfgs, wu) if w > 0.002}, flush=True)

    o1 = _combine_oof(d1, P1, Z1, wk_raw, bidx_l1, bases=bases_v2, level="L1", alpha=1.0)
    o2 = _combine_oof(d2, P2, Z2, wu, bidx_all, bases=bases_v2, level="L2", alpha=1.0)
    r1, r2 = evaluate_oof_slices(o1, qm), evaluate_oof_slices(o2, qm)
    m70 = eval_mix(o1, o2, 0.70)[0]
    print(
        f"  [{label} Full]   L1={r1['gmean']:.5f} (FMCG={r1['w_fmcg']:.5f}) | "
        f"L2={r2['gmean']:.5f} (u={r2['u_auc']:.5f}, q={r2['q_auc']:.5f}, FMCG={r2['w_fmcg']:.5f}, tight={r2['tight_hi']:.5f}) | "
        f"HARD10={r2['hard10']:.5f} | Mix-70={m70:.5f}",
        flush=True,
    )
    if do_nested:
        n1_p, n2_p = [], []
        for fk in sorted(d1["fold"].unique()):
            wf, _ = optimize_weights_simplex(d1, P1, Z1, bidx_l1, fold_subset=set(d1["fold"].unique()) - {fk}, l2_reg=l2_reg, max_w=max_w, n_rand=35, seed=42 + int(fk), scorer=sc1)
            of = _combine_oof(d1, P1, Z1, wf, bidx_l1, bases=bases_v2, level="L1", alpha=1.0)
            n1_p.append(of[of["fold"] == fk])
        for fk in sorted(d2["fold"].unique()):
            wf, _ = optimize_weights_simplex(d2, P2, Z2, bidx_all, fold_subset=set(d2["fold"].unique()) - {fk}, l2_reg=l2_reg, max_w=max_w, n_rand=35, seed=1024 + int(fk), scorer=sc2)
            of = _combine_oof(d2, P2, Z2, wf, bidx_all, bases=bases_v2, level="L2", alpha=1.0)
            n2_p.append(of[of["fold"] == fk])
        n1, n2 = pd.concat(n1_p, ignore_index=True), pd.concat(n2_p, ignore_index=True)
        nr1, nr2 = evaluate_oof_slices(n1, qm), evaluate_oof_slices(n2, qm)
        print(
            f"  [{label} Nested] L1={nr1['gmean']:.5f} (FMCG={nr1['w_fmcg']:.5f}) | "
            f"L2={nr2['gmean']:.5f} (u={nr2['u_auc']:.5f}, q={nr2['q_auc']:.5f}, FMCG={nr2['w_fmcg']:.5f}) | "
            f"HARD10={nr2['hard10']:.5f} | Mix-70={eval_mix(n1, n2, 0.70)[0]:.5f}",
            flush=True,
        )
    return wk, wu, o1, o2, bidx_all


def _save_and_audit(meta_df: pd.DataFrame, pred: np.ndarray, tag: str) -> None:
    sample = pd.read_csv(FILES["sample"])
    assert len(pred) == len(sample) == 344172
    assert (meta_df["RowID"].values == sample["RowID"].values).all()
    pd.DataFrame({"RowID": meta_df["RowID"], "SampleID": meta_df["SampleID"], "qid": meta_df["qid"], "pred": pred.astype(np.float32)}).to_parquet(
        ART / f"testpred_{tag}.parquet", index=False
    )
    t = to_unit(pred)
    assert np.isfinite(t).all() and t.min() >= 0.0 and t.max() <= 1.0
    out_csv = ART / f"submission_{tag}.csv"
    pd.DataFrame({"RowID": meta_df["RowID"], "target": t}).to_csv(out_csv, index=False)
    u_min = int(meta_df.assign(t=t).groupby("SampleID")["t"].nunique().min())
    q_min = int(meta_df.assign(t=t).groupby("qid")["t"].nunique().min())
    z = logit(np.clip(pred, 1e-4, 1.0 - 1e-4))
    z_qm = pd.Series(z).groupby(meta_df["qid"].values).transform("mean").to_numpy()
    sd_lvl = float(pd.Series(z_qm).groupby(meta_df["qid"].values).first().std())
    sd_in = float((z - z_qm).std())
    print(f"  PASS & SAVED -> {out_csv.name:40s} | mean={pred.mean():.4f} | sd(lvl/in)={sd_lvl:.3f}/{sd_in:.3f} (ratio={sd_lvl/sd_in:.2f}) | u={u_min}/138 q={q_min}/2494", flush=True)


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

    # 1. Audit new Tuned TabM v2 models!
    tabm_v2 = [m for m in ("tuned_tabm_v2_1", "tuned_tabm_v2_2") if _has_full(m)]
    print(f"=== [1] New Hyperparameter-Tuned TabM v2 Models ({len(tabm_v2)} models) Slice Eval ===", flush=True)
    for nm in ("p4_super_tabm", "s7_tabm") + tuple(tabm_v2):
        r1 = evaluate_oof_slices(pd.read_parquet(ART / f"oof/{nm}__L1.parquet"), qm)
        r2 = evaluate_oof_slices(pd.read_parquet(ART / f"oof/{nm}__L2.parquet"), qm)
        print(f"  {nm:18s} | L1={r1['gmean']:.5f} (FMCG={r1['w_fmcg']:.5f}) | "
              f"L2={r2['gmean']:.5f} (u={r2['u_auc']:.4f}, q={r2['q_auc']:.4f}, FMCG={r2['w_fmcg']:.5f}, tight={r2['tight_hi']:.5f}) | HARD10={r2['hard10']:.5f}", flush=True)

    # 2. Build Clean Regime-Separated Equal-Weight Paradigm Blocks (ZERO Overfitting!)
    print("\n=== [2] Building Clean Regime-Separated Equal-Weight Paradigm Blocks ===", flush=True)
    tuned_nnh = [m for m in ("tuned_nnh_1", "tuned_nnh_2", "tuned_nnh_3", "tuned_nnh_r2") if _has_full(m)]
    tuned_ricl = [m for m in ("tuned_respicl_1", "tuned_respicl_2") if _has_full(m)]
    realmlp = [m for m in ("tuned_tabm_1", "tuned_tabm_2") if _has_full(m)]
    p5nn = ["p5_super_nnh_qc_rec", "p5_super_nnh_bce_rec", "p5_super_nnh_wide_rec"]

    # Condition-separated NN block: include RealMLP ONLY on known L1, strictly exclude weak RealMLP on unknown L2!
    # Include newly tuned TabM v2 on unknown L2 ONLY if L2 gmean >= 0.768 (100% train-only quality gate!)
    tabm_v2_un = [m for m in tabm_v2 if evaluate_oof_slices(pd.read_parquet(ART / f"oof/{m}__L2.parquet"), qm)["gmean"] >= 0.768]
    print(f"  [Quality Gate L2>=0.768] TabM v2 admitted to unknown NN block: {tabm_v2_un}", flush=True)

    nn_kn = p5nn + tuned_nnh + realmlp + tabm_v2
    nn_un = p5nn + tuned_nnh + tabm_v2_un
    _build_equal_cond_block("kblk_nn_cond", nn_kn, nn_un, bases_v2, base_te_v2, qm)
    _build_equal_cond_block("kblk_tabicl", ["tabicl_v2_full", "s7_tabicl_sem_tight"], ["tabicl_v2_full", "s7_tabicl_sem_tight", "tabicl_v2_xcat"], bases_v2, base_te_v2, qm)
    _build_equal_cond_block("kblk_respicl", tuned_ricl + ["resp_icl_v3_dual", "resp_icl_v2_full", "resp_icl_v1"], tuned_ricl + ["resp_icl_v3_dual", "resp_icl_v2_full", "resp_icl_v1"], bases_v2, base_te_v2, qm)

    # 3. Single-Stage Flat-31 Clean (Flat-Tuned + new Tuned TabM v2!)
    p4_cfgs = ["p4_super_bin", "p4_super_bin_sem", "p4_super_cat", "p4_super_rkq", "p4_super_et",
               "p4_super_nnh_qc_rec", "p3_super_nnh_rec", "p4_super_tabm", "tabm_var", "coef_v4", "coef_v4_prof"]
    p4_tags = ["p4_super_bin", "p4_super_bin_sem", "p4_super_cat", "p4_super_rkq", "p4_super_et",
               "p4_super_nnh_qc_rec", "p3_super_nnh_rec", "p4_super_tabm", "tabm_var_rf", "coef_v4", "coef_v4_prof"]
    s7_cfgs = ["s7_lgb_bin", "s7_lgb_rkq", "s7_cat_bin", "s7_tabm", "s7_tabicl_sem_tight"]
    icl_cfgs = ["tabicl_v2_full", "resp_icl_v3_dual", "resp_icl_v2_full", "resp_icl_v1"]
    rank_set = {"p4_super_rkq", "s7_lgb_rkq"}
    all_tuned = tuned_nnh + tuned_ricl + realmlp + tabm_v2

    fl_l1_cfgs = p4_cfgs + s7_cfgs + icl_cfgs + all_tuned
    fl_l1_tags = p4_tags + s7_cfgs + icl_cfgs + all_tuned
    fl_all_tags = fl_l1_tags + ["tabicl_v2_xcat"]

    print(f"\n=== [3] Single-Stage Flat-31 Clean ({len(fl_all_tags)} models, incl. {len(all_tuned)} tuned NNs!) ===", flush=True)
    wk_f, wu_f, o1_f, o2_f, bidx_f = _fit_single_stage(
        "Flat-31-Clean", fl_l1_cfgs, ["tabicl_v2_xcat"], rank_set, bases_v2, qm, l2_reg=0.035, max_w=0.10, do_nested=True,
    )
    o1_f.to_parquet(ART / "oof" / "k_flat31__L1.parquet", index=False)
    o2_f.to_parquet(ART / "oof" / "k_flat31__L2.parquet", index=False)
    mt_f, Pt_f, Zt_f = _load_test_mat(fl_all_tags)
    pred_f_nosess = _predict_cond(mt_f, Pt_f, Zt_f, wk_f, wu_f, bidx_f, base_te_v2, alpha=1.0)
    pd.DataFrame({"RowID": mt_f["RowID"], "SampleID": mt_f["SampleID"], "qid": mt_f["qid"], "pred": pred_f_nosess.astype(np.float32)}).to_parquet(
        ART / "testpred_k_flat31_nosess.parquet", index=False
    )

    # 4. Meta-Ensemble A: Grand-3Blk-K (Direct Clean Upgrade of LB#1 j1=0.84829: Flat-31 + ss4 + kblk_nn_cond!)
    print("\n=== [4] Meta-Ensemble A: Grand-3Blk-K (j1=0.84829 Direct Upgrade with Clean Cond-NN & TabM v2) ===", flush=True)
    c3 = ["k_flat31", "v2blk_ss4", "kblk_nn_cond"]
    wk3, wu3, o1_3, o2_3, bidx3 = _fit_single_stage("Grand-3Blk-K", c3, [], set(), bases_v2, qm, l2_reg=0.015, max_w=0.65, do_nested=True)
    sess3 = _fit_sess_v3(o1_3, "session_fix_k_3blk.json")
    mt3, Pt3, Zt3 = _load_test_mat(["k_flat31_nosess", "v2blk_ss4", "kblk_nn_cond"])
    pred3_v2 = SF.apply_test(_predict_cond(mt3, Pt3, Zt3, wk3, wu3, bidx3, base_te_v2, alpha=1.0), mt3["SampleID"], mt3["qid"], sess3)

    # 5. Meta-Ensemble B: Grand-5Blk-K (5 Orthogonal Paradigm Blocks: Flat-31 + ss4 + Cond-NN + TabICLv2 + Resp-ICL!)
    print("\n=== [5] Meta-Ensemble B: Grand-5Blk-K (5 Orthogonal Paradigm Blocks, Low-Variance Nested CV) ===", flush=True)
    c5 = ["k_flat31", "v2blk_ss4", "kblk_nn_cond", "kblk_tabicl", "kblk_respicl"]
    wk5, wu5, o1_5, o2_5, bidx5 = _fit_single_stage("Grand-5Blk-K", c5, [], set(), bases_v2, qm, l2_reg=0.020, max_w=0.42, do_nested=True)
    sess5 = _fit_sess_v3(o1_5, "session_fix_k_5blk.json")
    mt5, Pt5, Zt5 = _load_test_mat(["k_flat31_nosess", "v2blk_ss4", "kblk_nn_cond", "kblk_tabicl", "kblk_respicl"])
    pred5_v2 = SF.apply_test(_predict_cond(mt5, Pt5, Zt5, wk5, wu5, bidx5, base_te_v2, alpha=1.0), mt5["SampleID"], mt5["qid"], sess5)

    # 6. Generate & Audit Final 5 K-Series Submissions!
    print("\n=== [6] Generating & Auditing Final 5 K-Series 0.8485+ Submissions (100% Regulation-Compliant) ===", flush=True)
    bases = _build_base_rates_train_only(qids_te, base_te_v2)

    p_k1 = recenter(np.clip(pred3_v2, 1e-4, 1.0 - 1e-4), mt3["qid"], bases["reg5070_eq14"], alpha=1.0)
    p_k2 = recenter(np.clip(pred5_v2, 1e-4, 1.0 - 1e-4), mt5["qid"], bases["reg5070_eq14"], alpha=1.0)
    p_k3 = recenter(np.clip(pred5_v2, 1e-4, 1.0 - 1e-4), mt5["qid"], bases["reg5075_3fam"], alpha=1.0)
    p_k4 = recenter(np.clip(pred3_v2, 1e-4, 1.0 - 1e-4), mt3["qid"], bases["hyb60_eq14"],   alpha=1.0)
    p_k5 = recenter(np.clip(pred5_v2, 1e-4, 1.0 - 1e-4), mt5["qid"], bases["reg4570_eq14"], alpha=1.0)

    _save_and_audit(mt3, p_k1, "k1_3blk_condnn_reg5070")
    _save_and_audit(mt5, p_k2, "k2_5blk_grand_reg5070")
    _save_and_audit(mt5, p_k3, "k3_5blk_grand_3f_reg5075")
    _save_and_audit(mt3, p_k4, "k4_3blk_condnn_hyb60")
    _save_and_audit(mt5, p_k5, "k5_5blk_grand_reg4570")

    print("\n=== [7] Pairwise Spearman Correlation vs Current Record j1 (0.84829) & j5 (0.84802) ===", flush=True)
    subs = {
        "j1(.84829)": pd.read_csv(ART / "submission_j1_6blk_tuned_reg5070.csv")["target"].to_numpy(),
        "j5(.84802)": pd.read_csv(ART / "submission_j5_flat_tuned_reg5070.csv")["target"].to_numpy(),
        "g5(.84798)": pd.read_csv(ART / "submission_g5_6blk_s7_3fam70.csv")["target"].to_numpy(),
        "k1_3b_5070": pd.read_csv(ART / "submission_k1_3blk_condnn_reg5070.csv")["target"].to_numpy(),
        "k2_5b_5070": pd.read_csv(ART / "submission_k2_5blk_grand_reg5070.csv")["target"].to_numpy(),
        "k3_5b_3f75": pd.read_csv(ART / "submission_k3_5blk_grand_3f_reg5075.csv")["target"].to_numpy(),
        "k4_3b_h60":  pd.read_csv(ART / "submission_k4_3blk_condnn_hyb60.csv")["target"].to_numpy(),
        "k5_5b_4570": pd.read_csv(ART / "submission_k5_5blk_grand_reg4570.csv")["target"].to_numpy(),
    }
    print(pd.DataFrame(subs).corr(method="spearman").round(5).to_string(), flush=True)


if __name__ == "__main__":
    main()
