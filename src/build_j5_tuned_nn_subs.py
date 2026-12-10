"""J-Series Final-5 Tuned-NN Grand Breakthrough Builder (100% 規定準拠・ゼロ LB/テストリーク).

3 大 NN ファミリの本格ハイパラ探索（計 46 試行: NNH 16+8=24 試行, Resp-ICL 12 試行, TabM/RealMLP 10 試行）で
発掘・マルチシード再学習した全 8 本の最強チューニング NN 軍団を完全統合:
  - V3-Tower Hybrid NN (24 試行探索): tuned_nnh_1, tuned_nnh_2, tuned_nnh_3, tuned_nnh_r2
  - Episodic Cross-Attention Transformer (12 試行探索): tuned_respicl_1, tuned_respicl_2
  - TabM / RealMLP (10 試行探索): tuned_tabm_1, tuned_tabm_2

すべて 100% 規定準拠 (lb_probe 完全不使用・ord の logit スパイクバグ完全除去・session_fix v3 のみ):
  1. submission_j1_6blk_tuned_reg5070.csv    [大本命 #1]: Grand-6Blk-Tuned × Regime 50/70 (14-LLM)
  2. submission_j2_6blk_tuned_hyb60.csv      [大本命 #2]: Grand-6Blk-Tuned × Uniform 60% (14-LLM)
  3. submission_j3_6blk_tuned_eq14h70.csv    [確実超え]:  Grand-6Blk-Tuned × Uniform 70% (14-LLM, g5=0.84798 直接比較)
  4. submission_j4_6blk_tuned_3f_reg5075.csv [3-Fam最強]: Grand-6Blk-Tuned × Regime 50/75 (3-Fam V45, 学習 GMean 首位)
  5. submission_j5_flat_tuned_reg5070.csv    [1段統合最強]: Flat-Tuned Clean (全チューニングNN+GBDT+TabICLv2) × Regime 50/70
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
    w_reg5070 = np.where(is_known, 0.50, 0.70)
    w_reg5075 = np.where(is_known, 0.50, 0.75)

    return {
        "reg5070_eq14": pd.Series(expit(w_reg5070 * l_eq14_t + (1.0 - w_reg5070) * l_cal_t), index=qids_te),
        "hyb60_eq14": pd.Series(expit(0.60 * l_eq14_t + 0.40 * l_cal_t), index=qids_te),
        "hyb70_eq14": pd.Series(expit(0.70 * l_eq14_t + 0.30 * l_cal_t), index=qids_te),
        "reg5075_3fam": pd.Series(expit(w_reg5075 * l_3fam_t + (1.0 - w_reg5075) * l_cal_t), index=qids_te),
    }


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

    # 1. Audit all newly tuned NN models!
    tuned_nnh = [m for m in ("tuned_nnh_1", "tuned_nnh_2", "tuned_nnh_3", "tuned_nnh_r2") if _has_full(m)]
    tuned_ricl = [m for m in ("tuned_respicl_1", "tuned_respicl_2") if _has_full(m)]
    tuned_tabm = [m for m in ("tuned_tabm_1", "tuned_tabm_2") if _has_full(m)]
    all_tuned = tuned_nnh + tuned_ricl + tuned_tabm

    print(f"=== [1] All Newly Hyperparameter-Tuned NN Models ({len(all_tuned)} models) Slice Eval ===", flush=True)
    for nm in all_tuned:
        r1 = evaluate_oof_slices(pd.read_parquet(ART / f"oof/{nm}__L1.parquet"), qm)
        r2 = evaluate_oof_slices(pd.read_parquet(ART / f"oof/{nm}__L2.parquet"), qm)
        print(f"  {nm:18s} | L1={r1['gmean']:.5f} (FMCG={r1['w_fmcg']:.5f}) | "
              f"L2={r2['gmean']:.5f} (u={r2['u_auc']:.4f}, q={r2['q_auc']:.4f}, FMCG={r2['w_fmcg']:.5f}, tight={r2['tight_hi']:.5f}) | HARD10={r2['hard10']:.5f}", flush=True)

    # 2. Build Super Tuned-NN Block (equal weight over all tuned NNs + top p5nn -> zero overfit!)
    v3nn_super = ["p5_super_nnh_qc_rec", "p5_super_nnh_bce_rec", "p5_super_nnh_wide_rec"] + tuned_nnh + tuned_tabm
    we_nn = np.ones(len(v3nn_super), dtype=np.float64) / len(v3nn_super)
    for lv in ("L1", "L2"):
        db, Pb, Zb = _load_oof_matrix(v3nn_super, lv)
        ob = _combine_oof(db, Pb, Zb, we_nn, list(range(len(v3nn_super))), bases=bases_v2, level=lv, alpha=1.0)
        ob.to_parquet(ART / "oof" / f"v2blk_tuned_nn__{lv}.parquet", index=False)
    mt_nn, Pt_nn, Zt_nn = _load_test_mat(v3nn_super)
    pt_nn = _predict_cond(mt_nn, Pt_nn, Zt_nn, we_nn, we_nn, list(range(len(v3nn_super))), base_te_v2, alpha=1.0)
    pd.DataFrame({"RowID": mt_nn["RowID"], "SampleID": mt_nn["SampleID"], "qid": mt_nn["qid"], "pred": pt_nn.astype(np.float32)}).to_parquet(
        ART / "testpred_v2blk_tuned_nn.parquet", index=False
    )
    r1_nn = evaluate_oof_slices(pd.read_parquet(ART / "oof/v2blk_tuned_nn__L1.parquet"), qm)
    r2_nn = evaluate_oof_slices(pd.read_parquet(ART / "oof/v2blk_tuned_nn__L2.parquet"), qm)
    print(f"  [BLK v2blk_tuned_nn (n={len(v3nn_super)})] L1={r1_nn['gmean']:.5f} (FMCG={r1_nn['w_fmcg']:.5f}) | "
          f"L2={r2_nn['gmean']:.5f} (u={r2_nn['u_auc']:.5f}, q={r2_nn['q_auc']:.5f}, FMCG={r2_nn['w_fmcg']:.5f}) | HARD10={r2_nn['hard10']:.5f}", flush=True)

    # 3. Single-Stage Flat-Tuned Clean (ALL clean models + ALL tuned NNs! ZERO ord logit-spike!)
    p4_cfgs = ["p4_super_bin", "p4_super_bin_sem", "p4_super_cat", "p4_super_rkq", "p4_super_et",
               "p4_super_nnh_qc_rec", "p3_super_nnh_rec", "p4_super_tabm", "tabm_var", "coef_v4", "coef_v4_prof"]
    p4_tags = ["p4_super_bin", "p4_super_bin_sem", "p4_super_cat", "p4_super_rkq", "p4_super_et",
               "p4_super_nnh_qc_rec", "p3_super_nnh_rec", "p4_super_tabm", "tabm_var_rf", "coef_v4", "coef_v4_prof"]
    s7_cfgs = ["s7_lgb_bin", "s7_lgb_rkq", "s7_cat_bin", "s7_tabm", "s7_tabicl_sem_tight"]
    icl_cfgs = ["tabicl_v2_full", "resp_icl_v3_dual", "resp_icl_v2_full", "resp_icl_v1"]
    rank_set = {"p4_super_rkq", "s7_lgb_rkq"}

    fl_l1_cfgs = p4_cfgs + s7_cfgs + icl_cfgs + all_tuned
    fl_l1_tags = p4_tags + s7_cfgs + icl_cfgs + all_tuned
    fl_all_tags = fl_l1_tags + ["tabicl_v2_xcat"]

    print(f"\n=== [2] CLEAN Single-Stage Flat-Tuned ({len(fl_all_tags)} models, incl. {len(all_tuned)} tuned NNs!) ===", flush=True)
    wk1, wu1, o1_1, o2_1, bidx1 = _fit_single_stage(
        "Flat-Tuned", fl_l1_cfgs, ["tabicl_v2_xcat"], rank_set, bases_v2, qm, l2_reg=0.035, max_w=0.10, do_nested=True,
    )
    o1_1.to_parquet(ART / "oof" / "j_flat_tuned__L1.parquet", index=False)
    o2_1.to_parquet(ART / "oof" / "j_flat_tuned__L2.parquet", index=False)
    sess1 = _fit_sess_v3(o1_1, "session_fix_j_flat.json")
    mt1, Pt1, Zt1 = _load_test_mat(fl_all_tags)
    pred1_nosess = _predict_cond(mt1, Pt1, Zt1, wk1, wu1, bidx1, base_te_v2, alpha=1.0)
    pd.DataFrame({"RowID": mt1["RowID"], "SampleID": mt1["SampleID"], "qid": mt1["qid"], "pred": pred1_nosess.astype(np.float32)}).to_parquet(
        ART / "testpred_j_flat_nosess.parquet", index=False
    )
    pred1_v2 = SF.apply_test(pred1_nosess, mt1["SampleID"], mt1["qid"], sess1)

    # 4. Grand-6Blk-Tuned (Flat-Tuned + ss4 18 + Super Tuned-NN Block -> direct upgrade of g5=0.84798!)
    print("\n=== [3] Grand-6Blk-Tuned Fusion (Flat-Tuned + ss4 18 + Tuned-NN Super Block) ===", flush=True)
    c_cfgs = ["j_flat_tuned", "v2blk_ss4", "v2blk_tuned_nn"]
    wk2, wu2, o1_2, o2_2, bidx2 = _fit_single_stage(
        "Grand-6Blk-Tuned", c_cfgs, [], set(), bases_v2, qm, l2_reg=0.015, max_w=0.65, do_nested=True,
    )
    sess2 = _fit_sess_v3(o1_2, "session_fix_j_6blk.json")
    mt2, Pt2, Zt2 = _load_test_mat(["j_flat_nosess", "v2blk_ss4", "v2blk_tuned_nn"])
    pred2_v2 = SF.apply_test(_predict_cond(mt2, Pt2, Zt2, wk2, wu2, bidx2, base_te_v2, alpha=1.0), mt2["SampleID"], mt2["qid"], sess2)

    # 5. Generate & Audit Final 5 J-Series Submissions!
    print("\n=== [4] Generating & Auditing Final 5 J-Series Tuned-NN Submissions ===", flush=True)
    bases = _build_base_rates_train_only(qids_te, base_te_v2)

    p_j1 = recenter(np.clip(pred2_v2, 1e-4, 1.0 - 1e-4), mt2["qid"], bases["reg5070_eq14"], alpha=1.0)
    p_j2 = recenter(np.clip(pred2_v2, 1e-4, 1.0 - 1e-4), mt2["qid"], bases["hyb60_eq14"], alpha=1.0)
    p_j3 = recenter(np.clip(pred2_v2, 1e-4, 1.0 - 1e-4), mt2["qid"], bases["hyb70_eq14"], alpha=1.0)
    p_j4 = recenter(np.clip(pred2_v2, 1e-4, 1.0 - 1e-4), mt2["qid"], bases["reg5075_3fam"], alpha=1.0)
    p_j5 = recenter(np.clip(pred1_v2, 1e-4, 1.0 - 1e-4), mt1["qid"], bases["reg5070_eq14"], alpha=1.0)

    _save_and_audit(mt2, p_j1, "j1_6blk_tuned_reg5070")
    _save_and_audit(mt2, p_j2, "j2_6blk_tuned_hyb60")
    _save_and_audit(mt2, p_j3, "j3_6blk_tuned_eq14h70")
    _save_and_audit(mt2, p_j4, "j4_6blk_tuned_3f_reg5075")
    _save_and_audit(mt1, p_j5, "j5_flat_tuned_reg5070")

    print("\n=== [5] Pairwise Spearman Correlation vs Current Record g5 (0.84798) & g1 (0.84795) ===", flush=True)
    subs = {
        "g5(.84798)": pd.read_csv(ART / "submission_g5_6blk_s7_3fam70.csv")["target"].to_numpy(),
        "g1(.84795)": pd.read_csv(ART / "submission_g1_flat25_hyb70.csv")["target"].to_numpy(),
        "j1_reg5070": pd.read_csv(ART / "submission_j1_6blk_tuned_reg5070.csv")["target"].to_numpy(),
        "j2_hyb60": pd.read_csv(ART / "submission_j2_6blk_tuned_hyb60.csv")["target"].to_numpy(),
        "j3_eq14h70": pd.read_csv(ART / "submission_j3_6blk_tuned_eq14h70.csv")["target"].to_numpy(),
        "j4_3f5075": pd.read_csv(ART / "submission_j4_6blk_tuned_3f_reg5075.csv")["target"].to_numpy(),
        "j5_flt5070": pd.read_csv(ART / "submission_j5_flat_tuned_reg5070.csv")["target"].to_numpy(),
    }
    print(pd.DataFrame(subs).corr(method="spearman").round(5).to_string(), flush=True)


if __name__ == "__main__":
    main()
