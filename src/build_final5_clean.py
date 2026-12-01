"""Final-5 100% Regulation-Compliant Grand Submission Builder (Zero LB/Test Leakage).

DIAGNOSIS_2026-12-01 の全指摘（規定厳守・slice_eval テスト構成比加重検証・CAT_SCALE=sem・--extra tight・
学習データ LOO による水準検証）と、これまで実証した 2 大勝ち筋（TabICLv2 + Resp-ICL × Grounded v4/v5）を
100% 規定準拠（lb_probe 一切不使用・session_fix v3 のみ）で完全統合し、明朝用の最終 5 本を生成する。

生成する最終 5 本 (artifacts/):
  1. submission_f1_s7v5_eq14.csv       [大本命 #1]: S7(sem+tight) + V5 最強全乗せ × 14-LLM Grand Equal (0 パラメータ)
  2. submission_f2_s7v5_hyb80.csv      [大本命 #2]: S7(sem+tight) + V5 最強全乗せ × Hybrid 80% (80% 14-LLM + 20% cal_v2)
  3. submission_f3_s7v5_calv2.csv      [診断書4章準拠]: S7(sem+tight) + V5 最強全乗せ × 現行 calibrated_rate (v2) 100%
  4. submission_f4_pure_s7_3fam.csv    [純 sem+tight]: 旧 pibin(p4) 抜き・純 S7 + TabICLv2 + Resp-ICL × 3-Fam V45 Hybrid 80%
  5. submission_f5_7blk_grand_eq14.csv [7ブロック保険]: S7 + V5 + ss4(18本) + p5 V3二塔NN 大多様性融合 × 14-LLM Equal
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
    _hard10,
    _load_test_mat,
    _predict_cond,
)
from brand_features import calibrated_rate
from category_map import picat_tightness
from data import ART, CFG, FILES, question_meta, target_matrices
from eval_mix import eval_mix, eval_perfold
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


def _has_l2(name: str) -> bool:
    return (
        (ART / "oof" / f"{name}__L2.parquet").exists()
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


def _build_train_verified_base_rates(qids_te: list[str], base_te_v2: pd.Series) -> dict[str, pd.Series]:
    """100% 学習データ・パネル実測・公開調査のみ（lb_probe 一切不使用）でベース率を構築・検証。"""
    qm = question_meta().set_index("qid")
    _, ybin, _ = target_matrices()
    y_tr = pd.Series({q: float(ybin[q].mean()) for q in qm.index})
    b_qids = pd.read_csv(DIR_V4 / "targets_blind_73.csv")["qid"].tolist()
    yt_b = logit(np.clip(y_tr.loc[b_qids].values, 1e-3, 1.0 - 1e-3))
    is_buy_b = (qm.loc[b_qids, "qtype"] == "buy").values

    tr_q_all = train_qinfo(qm.index.tolist())
    l_cal_cat_b = logit(np.clip(
        calibrated_rate(tr_q_all, tr_q_all, exclude_self=True, exclude_cat=True).reindex(b_qids).values,
        1e-3, 1.0 - 1e-3,
    ))

    print("\n=== [BASE-RATE] 100% Train-Only Blind-75 Selection & LOO Audit (Zero LB/Test Info!) ===", flush=True)
    sel_v4: list[str] = []
    for m in ("gem4", "opus55", "gpt56", "sonnet55", "grok47", "claude46", "carbon4"):
        lb = logit(np.clip(_load_v4_blind("v4", m).reindex(b_qids).values, 1e-3, 1.0 - 1e-3))
        rmse = float(np.sqrt(np.mean((yt_b - lb) ** 2)))
        keep = rmse < 0.25
        if keep:
            sel_v4.append(m)
        print(f"  v4_{m:10s}: blind75 RMSE={rmse:.4f} -> {'KEEP' if keep else 'DROP'}", flush=True)

    sel_v5: list[str] = []
    for m in ("gem4", "gpt56", "opus55"):
        if (DIR_V4 / f"v5_blind_{m}.csv").exists():
            lb = logit(np.clip(_load_v4_blind("v5", m).reindex(b_qids).values, 1e-3, 1.0 - 1e-3))
            rmse = float(np.sqrt(np.mean((yt_b - lb) ** 2)))
            keep = rmse < 0.25
            if keep:
                sel_v5.append(m)
            print(f"  v5_{m:10s}: blind75 RMSE={rmse:.4f} -> {'KEEP' if keep else 'DROP'}", flush=True)

    old_half_f = ("rate_half_claude46.csv", "rate_half_gpt56.csv", "rate_half_grok47.csv", "rate_half_opus55.csv")
    old_full_f = ("rate_full_claude46.csv", "rate_full_gemini4.csv", "rate_full_gpt56.csv", "rate_full_grok47.csv", "rate_full_opus55.csv")
    old_zs_f = ("rate_claude46.csv", "rate_gemini4.csv", "rate_gpt56.csv", "rate_grok47.csv", "rate_opus55.csv")

    L_old_b = np.column_stack([logit(np.clip(_load_old(f).reindex(b_qids).values, 1e-3, 1 - 1e-3)) for f in old_half_f])
    L_zs_b = np.column_stack([logit(np.clip(_load_old(f).reindex(b_qids).values, 1e-3, 1 - 1e-3)) for f in old_zs_f])
    L_v4_b = np.column_stack([logit(np.clip(_load_v4_blind("v4", m).reindex(b_qids).values, 1e-3, 1 - 1e-3)) for m in sel_v4])
    L_v5_b = np.column_stack([logit(np.clip(_load_v4_blind("v5", m).reindex(b_qids).values, 1e-3, 1 - 1e-3)) for m in sel_v5])

    l_eq14_b = np.hstack([L_old_b, L_v4_b, L_zs_b]).mean(axis=1)
    l_3fam_b = (L_old_b.mean(1) + np.hstack([L_v4_b, L_v5_b]).mean(1) + L_zs_b.mean(1)) / 3.0
    l_hyb80_b = 0.80 * l_eq14_b + 0.20 * l_cal_cat_b
    l_3fam_hyb_b = 0.80 * l_3fam_b + 0.20 * l_cal_cat_b

    for nm, lv in [
        ("calibrated_rate (Cat-LOO baseline)", l_cal_cat_b),
        ("14-LLM Grand Equal (0 params)     ", l_eq14_b),
        ("Hybrid 80% (14-LLM + 20% cal_v2)  ", l_hyb80_b),
        ("3-Fam V45 + 20% cal_v2            ", l_3fam_hyb_b),
    ]:
        r_all = float(np.sqrt(np.mean((yt_b - lv) ** 2)))
        r_cen = float(np.sqrt(np.mean(((yt_b - yt_b.mean()) - (lv - lv.mean())) ** 2)))
        r_buy = float(np.sqrt(np.mean((yt_b[is_buy_b] - lv[is_buy_b]) ** 2)))
        print(f"  {nm} | RMSE={r_all:.4f} | centered={r_cen:.4f} | buy_RMSE={r_buy:.4f}", flush=True)

    # Test 138q base rates (same exact formulas, zero test tuning!)
    L_old_t = np.column_stack([logit(np.clip(_load_old(f).reindex(qids_te).values, 1e-3, 1 - 1e-3)) for f in old_full_f])
    L_zs_t = np.column_stack([logit(np.clip(_load_old(f).reindex(qids_te).values, 1e-3, 1 - 1e-3)) for f in old_zs_f])
    L_v4_t = np.column_stack([logit(np.clip(_load_v4_test("v4", m).reindex(qids_te).values, 1e-3, 1 - 1e-3)) for m in sel_v4])
    L_v5_t = np.column_stack([logit(np.clip(_load_v4_test("v5", m).reindex(qids_te).values, 1e-3, 1 - 1e-3)) for m in sel_v5])

    l_eq14_t = np.hstack([L_old_t, L_v4_t, L_zs_t]).mean(axis=1)
    l_3fam_t = (L_old_t.mean(1) + np.hstack([L_v4_t, L_v5_t]).mean(1) + L_zs_t.mean(1)) / 3.0
    l_cal_t = logit(np.clip(base_te_v2.reindex(qids_te).values, 1e-4, 1.0 - 1e-4))

    return {
        "eq14": pd.Series(expit(l_eq14_t), index=qids_te),
        "hyb80": pd.Series(expit(0.80 * l_eq14_t + 0.20 * l_cal_t), index=qids_te),
        "calv2": base_te_v2.reindex(qids_te),
        "3fam_hyb80": pd.Series(expit(0.80 * l_3fam_t + 0.20 * l_cal_t), index=qids_te),
    }


def _save_and_audit(meta_df: pd.DataFrame, pred: np.ndarray, tag: str) -> None:
    sample = pd.read_csv(FILES["sample"])
    assert len(pred) == len(sample) == 344172, f"Row count mismatch: {len(pred)}"
    assert (meta_df["RowID"].values == sample["RowID"].values).all(), f"RowID mismatch: {tag}"
    out_pq = ART / f"testpred_{tag}.parquet"
    pd.DataFrame({
        "RowID": meta_df["RowID"],
        "SampleID": meta_df["SampleID"],
        "qid": meta_df["qid"],
        "pred": pred.astype(np.float32),
    }).to_parquet(out_pq, index=False)
    out_csv = ART / f"submission_{tag}.csv"
    t = to_unit(pred)
    assert np.isfinite(t).all() and t.min() >= 0.0 and t.max() <= 1.0, f"Invalid values in {tag}"
    pd.DataFrame({"RowID": meta_df["RowID"], "target": t}).to_csv(out_csv, index=False)
    u_min = int(meta_df.assign(t=t).groupby("SampleID")["t"].nunique().min())
    q_min = int(meta_df.assign(t=t).groupby("qid")["t"].nunique().min())
    z = logit(np.clip(pred, 1e-4, 1.0 - 1e-4))
    z_qm = pd.Series(z).groupby(meta_df["qid"].values).transform("mean").to_numpy()
    sd_lvl = float(pd.Series(z_qm).groupby(meta_df["qid"].values).first().std())
    sd_in = float((z - z_qm).std())
    print(
        f"  PASS & SAVED -> {out_csv.name:36s} | mean={pred.mean():.4f} | "
        f"sd(lvl/in)={sd_lvl:.3f}/{sd_in:.3f} (ratio={sd_lvl/sd_in:.2f}) | u={u_min}/138 q={q_min}/2494",
        flush=True,
    )


def _fit_and_nested_eval(
    label: str,
    l1_cfgs: list[str],
    l2_only_cfgs: list[str],
    rank_set: set[str],
    bases_v2: dict,
    qm: pd.DataFrame,
    l2_reg: float = 0.025,
    max_w: float = 0.18,
    do_nested: bool = True,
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
    r1 = evaluate_oof_slices(o1, qm)
    r2 = evaluate_oof_slices(o2, qm)
    m70 = eval_mix(o1, o2, 0.70)[0]
    print(
        f"  [{label} Full]   L1={r1['gmean']:.5f} (W_FMCG={r1['w_fmcg']:.5f}) | "
        f"L2={r2['gmean']:.5f} (u={r2['u_auc']:.5f}, q={r2['q_auc']:.5f}, W_FMCG={r2['w_fmcg']:.5f}, tight>=0.8={r2['tight_hi']:.5f}) | "
        f"HARD10={r2['hard10']:.5f} | Mix-70={m70:.5f}",
        flush=True,
    )

    if do_nested:
        n1_p, n2_p = [], []
        for fk in sorted(d1["fold"].unique()):
            wf, _ = optimize_weights_simplex(
                d1, P1, Z1, bidx_l1, fold_subset=set(d1["fold"].unique()) - {fk},
                l2_reg=l2_reg, max_w=max_w, n_rand=40, seed=42 + int(fk), scorer=sc1,
            )
            of = _combine_oof(d1, P1, Z1, wf, bidx_l1, bases=bases_v2, level="L1", alpha=1.0)
            n1_p.append(of[of["fold"] == fk])
        for fk in sorted(d2["fold"].unique()):
            wf, _ = optimize_weights_simplex(
                d2, P2, Z2, bidx_all, fold_subset=set(d2["fold"].unique()) - {fk},
                l2_reg=l2_reg, max_w=max_w, n_rand=40, seed=1024 + int(fk), scorer=sc2,
            )
            of = _combine_oof(d2, P2, Z2, wf, bidx_all, bases=bases_v2, level="L2", alpha=1.0)
            n2_p.append(of[of["fold"] == fk])
        n1, n2 = pd.concat(n1_p, ignore_index=True), pd.concat(n2_p, ignore_index=True)
        nr1, nr2 = evaluate_oof_slices(n1, qm), evaluate_oof_slices(n2, qm)
        print(
            f"  [{label} Nested] L1={nr1['gmean']:.5f} (W_FMCG={nr1['w_fmcg']:.5f}) | "
            f"L2={nr2['gmean']:.5f} (u={nr2['u_auc']:.5f}, q={nr2['q_auc']:.5f}, W_FMCG={nr2['w_fmcg']:.5f}) | "
            f"HARD10={nr2['hard10']:.5f} | Mix-70={eval_mix(n1, n2, 0.70)[0]:.5f}",
            flush=True,
        )

    return wk, wu, o1, o2, bidx_all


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

    # 1. Detect all S7 (CAT_SCALE=sem + tight + indiv2c) new models & print full slice_eval audit!
    s7_candidates = [
        ("s7_lgb_bin", False),
        ("s7_lgb_rkq", True),
        ("s7_lgb_ord", True),
        ("s7_cat_bin", False),
        ("s7_cat_yrkq", True),
        ("s7_nnh_qc", True),
        ("s7_tabm", False),
        ("s7_tabicl_sem_tight", False),
    ]
    s7_full: list[str] = []
    s7_l2only: list[str] = []
    rank_set: set[str] = {"p4_super_rkq"}

    print("=== [1] Individual S7 (CAT_SCALE=sem + tight + indiv2c) & Key Paradigm Models (Slice Eval) ===", flush=True)
    for nm, is_rank in s7_candidates:
        if _has_full(nm):
            s7_full.append(nm)
            if is_rank:
                rank_set.add(nm)
        elif _has_l2(nm):
            s7_l2only.append(nm)
            if is_rank:
                rank_set.add(nm)

    for nm in (
        "p4_super_bin", "s7_lgb_bin", "p4_super_rkq", "s7_lgb_rkq",
        "p4_super_cat", "s7_cat_bin", "s7_cat_yrkq",
        "p4_super_nnh_qc_rec", "s7_nnh_qc", "p4_super_tabm", "s7_tabm",
        "tabicl_v2_full", "s7_tabicl_sem_tight", "resp_icl_v3_dual",
        "cond_final_r015", "v5_core",
    ):
        p2 = ART / "oof" / f"{nm}__L2.parquet"
        if not p2.exists():
            continue
        p1 = ART / "oof" / f"{nm}__L1.parquet"
        r2 = evaluate_oof_slices(pd.read_parquet(p2), qm)
        s1_str = f"{evaluate_oof_slices(pd.read_parquet(p1), qm)['gmean']:.5f} (FMCG={evaluate_oof_slices(pd.read_parquet(p1), qm)['w_fmcg']:.5f})" if p1.exists() else "   N/A            "
        print(
            f"  {nm:20s} | L1={s1_str} | L2={r2['gmean']:.5f} (q={r2['q_auc']:.4f}, FMCG={r2['w_fmcg']:.5f}, tight={r2['tight_hi']:.5f}) | HARD10={r2['hard10']:.5f}",
            flush=True,
        )

    # 2. Build Ensemble A: S7+V5 Grand Full Ensemble (All S7 sem+tight + TabICLv2 Full/Xcat + Resp-ICL v1/v2/v3 + p4 Strong)
    v5_l1_cfgs = [
        "p4_super_bin", "p4_super_bin_sem", "p4_super_cat", "p4_super_rkq", "p4_super_et",
        "p4_super_nnh_qc_rec", "p3_super_nnh_rec", "p4_super_tabm", "tabm_var", "coef_v4", "coef_v4_prof", "ord_var",
        "resp_icl_v1", "resp_icl_v2_p4", "resp_icl_v2_full", "resp_icl_v3_dual", "tabicl_v2_full",
    ]
    v5_l1_tags = [
        "p4_super_bin", "p4_super_bin_sem", "p4_super_cat", "p4_super_rkq", "p4_super_et",
        "p4_super_nnh_qc_rec", "p3_super_nnh_rec", "p4_super_tabm", "tabm_var_rf", "coef_v4", "coef_v4_prof", "ord_var_rf2",
        "resp_icl_v1", "resp_icl_v2_p4", "resp_icl_v2_full", "resp_icl_v3_dual", "tabicl_v2_full",
    ]
    grand_l1_cfgs = v5_l1_cfgs + s7_full
    grand_l1_tags = v5_l1_tags + s7_full
    grand_l2_only = ["tabicl_v2_xcat"] + s7_l2only
    grand_all_tags = grand_l1_tags + grand_l2_only

    print(f"\n=== [2] Ensemble A: S7+V5 Grand Full ({len(grand_all_tags)} models: L1={len(grand_l1_cfgs)}, L2={len(grand_all_tags)}) ===", flush=True)
    wk_a, wu_a, o1_a, o2_a, bidx_a = _fit_and_nested_eval(
        "S7+V5 Grand", grand_l1_cfgs, grand_l2_only, rank_set, bases_v2, qm, l2_reg=0.030, max_w=0.14, do_nested=True,
    )
    o1_a.to_parquet(ART / "oof" / "f_s7v5_grand__L1.parquet", index=False)
    o2_a.to_parquet(ART / "oof" / "f_s7v5_grand__L2.parquet", index=False)
    sess_a = _fit_sess_v3(o1_a, "session_fix_f_s7v5.json")
    mt_a, Pt_a, Zt_a = _load_test_mat(grand_all_tags)
    pred_a_nosess = _predict_cond(mt_a, Pt_a, Zt_a, wk_a, wu_a, bidx_a, base_te_v2, alpha=1.0)
    pd.DataFrame({"RowID": mt_a["RowID"], "SampleID": mt_a["SampleID"], "qid": mt_a["qid"], "pred": pred_a_nosess.astype(np.float32)}).to_parquet(
        ART / "testpred_f_s7v5_nosess.parquet", index=False
    )
    pred_a_v2lvl = SF.apply_test(pred_a_nosess, mt_a["SampleID"], mt_a["qid"], sess_a)

    # 3. Build Ensemble B: Pure S7 (sem+tight) + New Paradigms (NO old pibin p4!)
    pure_l1_cfgs = s7_full + ["tabicl_v2_full", "resp_icl_v1", "resp_icl_v2_full", "resp_icl_v3_dual", "coef_v4_prof"]
    pure_l2_only = ["tabicl_v2_xcat"] + s7_l2only
    pure_all_tags = pure_l1_cfgs + pure_l2_only
    print(f"\n=== [3] Ensemble B: Pure S7(sem+tight) + TabICLv2 + Resp-ICL ({len(pure_all_tags)} models, NO old pibin p4!) ===", flush=True)
    wk_b, wu_b, o1_b, o2_b, bidx_b = _fit_and_nested_eval(
        "Pure S7+ICL", pure_l1_cfgs, pure_l2_only, rank_set, bases_v2, qm, l2_reg=0.020, max_w=0.22, do_nested=True,
    )
    o1_b.to_parquet(ART / "oof" / "f_pure_s7__L1.parquet", index=False)
    o2_b.to_parquet(ART / "oof" / "f_pure_s7__L2.parquet", index=False)
    sess_b = _fit_sess_v3(o1_b, "session_fix_f_pures7.json")
    mt_b, Pt_b, Zt_b = _load_test_mat(pure_all_tags)
    pred_b_nosess = _predict_cond(mt_b, Pt_b, Zt_b, wk_b, wu_b, bidx_b, base_te_v2, alpha=1.0)
    pd.DataFrame({"RowID": mt_b["RowID"], "SampleID": mt_b["SampleID"], "qid": mt_b["qid"], "pred": pred_b_nosess.astype(np.float32)}).to_parquet(
        ART / "testpred_f_pure_s7_nosess.parquet", index=False
    )
    pred_b_v2lvl = SF.apply_test(pred_b_nosess, mt_b["SampleID"], mt_b["qid"], sess_b)

    # 4. Build Ensemble C: 7-Block Ultra-Diversity Fusion (S7+V5 Grand + Pure S7 + ss4 18 + p5 V3Tower)
    print("\n=== [4] Ensemble C: 7-Block Ultra-Diversity Fusion (S7+V5 + Pure S7 + ss4 18 + p5 V3Tower) ===", flush=True)
    c_cfgs = ["f_s7v5_grand", "f_pure_s7", "v2blk_ss4", "v2blk_p5nn"]
    wk_c, wu_c, o1_c, o2_c, bidx_c = _fit_and_nested_eval(
        "7-Block Fusion", c_cfgs, [], set(), bases_v2, qm, l2_reg=0.020, max_w=0.45, do_nested=False,
    )
    sess_c = _fit_sess_v3(o1_c, "session_fix_f_7blk.json")
    mt_c, Pt_c, Zt_c = _load_test_mat(["f_s7v5_nosess", "f_pure_s7_nosess", "v2blk_ss4", "v2blk_p5nn"])
    pred_c_v2lvl = _predict_cond(mt_c, Pt_c, Zt_c, wk_c, wu_c, bidx_c, base_te_v2, alpha=1.0)
    pred_c_v2lvl = SF.apply_test(pred_c_v2lvl, mt_c["SampleID"], mt_c["qid"], sess_c)

    # 5. Build 100% Train-Only Verified Base Rates (Zero LB/Test Info!)
    bases = _build_train_verified_base_rates(qids_te, base_te_v2)

    # 6. Generate & Audit Final 5 Submissions!
    print("\n=== [5] Generating & Auditing Final 5 Regulation-Compliant Submissions ===", flush=True)
    p_f1 = recenter(np.clip(pred_a_v2lvl, 1e-4, 1.0 - 1e-4), mt_a["qid"], bases["eq14"], alpha=1.0)
    p_f2 = recenter(np.clip(pred_a_v2lvl, 1e-4, 1.0 - 1e-4), mt_a["qid"], bases["hyb80"], alpha=1.0)
    p_f3 = pred_a_v2lvl  # Exact current calibrated_rate (v2) 100% (Diagnosis Ch.4 pure!)
    p_f4 = recenter(np.clip(pred_b_v2lvl, 1e-4, 1.0 - 1e-4), mt_b["qid"], bases["3fam_hyb80"], alpha=1.0)
    p_f5 = recenter(np.clip(pred_c_v2lvl, 1e-4, 1.0 - 1e-4), mt_c["qid"], bases["eq14"], alpha=1.0)

    _save_and_audit(mt_a, p_f1, "f1_s7v5_eq14")
    _save_and_audit(mt_a, p_f2, "f2_s7v5_hyb80")
    _save_and_audit(mt_a, p_f3, "f3_s7v5_calv2")
    _save_and_audit(mt_b, p_f4, "f4_pure_s7_3fam")
    _save_and_audit(mt_c, p_f5, "f5_7blk_grand_eq14")

    print("\n=== [6] Pairwise Spearman Correlation Matrix (344,172 test rows) ===", flush=True)
    subs = {
        "ss4(0.84635)": pd.read_csv(ART / "submission_ens_sty_rfz_ss4.csv")["target"].to_numpy(),
        "icl1(0.84729)": pd.read_csv(ART / "submission_icl1_p4_tabicl_respicl.csv")["target"].to_numpy(),
        "lvl1(0.84769)": pd.read_csv(ART / "submission_lvl1_icl1_grand13_eq.csv")["target"].to_numpy(),
        "f1_s7v5_eq14": pd.read_csv(ART / "submission_f1_s7v5_eq14.csv")["target"].to_numpy(),
        "f2_s7v5_hyb80": pd.read_csv(ART / "submission_f2_s7v5_hyb80.csv")["target"].to_numpy(),
        "f3_s7v5_calv2": pd.read_csv(ART / "submission_f3_s7v5_calv2.csv")["target"].to_numpy(),
        "f4_pure_s7": pd.read_csv(ART / "submission_f4_pure_s7_3fam.csv")["target"].to_numpy(),
        "f5_7blk_eq14": pd.read_csv(ART / "submission_f5_7blk_grand_eq14.csv")["target"].to_numpy(),
    }
    print(pd.DataFrame(subs).corr(method="spearman").round(5).to_string(), flush=True)


if __name__ == "__main__":
    main()
