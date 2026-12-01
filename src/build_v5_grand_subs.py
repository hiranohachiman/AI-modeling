"""V5 Grand Final Submission Builder (100% 規定準拠・ゼロテストリーク).

2 大勝ち筋を徹底スケールアップした全パラダイム統合ビルダー:
  [並びの強化]
    - 現行 LB 1 位構成 (p4 精鋭 12 本 + tabicl_v2_xcat + resp_icl v1/v2_p4/v2_full) に、
    - 新規 1: tabicl_v2_full   (全領域 TabICLv2: 既知 68 問 L1 + 未知 70 問 L2 両方に投入!)
    - 新規 2: resp_icl_v3_dual (384t + Target-to-Target Self-Attention + Dual User&Question ListNet 損失!)
    - 新規 3: p6_cat_qpair     (存在する場合: 対称木 CatBoost × 設問内 PairLogit AUC 直接最適化!)
    を厳密ネスト 5-fold CV (L1 既知 / L2 未知の条件付き強 L2 正則化ブレンド) で統合し、
    実証済み鉄板後処理 session_fix v3 (51 問, SESSION_SETS=1) のみを適用。

  [設問水準の強化 (すべて学習データ・パネル実測・2024-2026 実査のみ由来)]
    - 7 大異種 LLM Grounded v4 のうち、学習ブラインド 75 問の厳密 RMSE < 0.25 ルールで自動選抜された
      精鋭 4 モデル (gem4, gpt56, opus55, carbon4) + 既存 few-shot 5 本 + 既存 zero-shot 5 本
      = 14-LLM Grand Equal (手動重み 0・学習ブラインド RMSE 0.2793 -> 0.2710 改善!)
    - さらに学習 OOF 公式指標 GMean (+0.00032) で実証された Hybrid 80% (80% 14-LLM + 20% v2 校正) も併設!

生成する 4 本の最終提出物:
  1. submission_v5a_grand_hyb80.csv  [超本命]: V5 新最強並び × Hybrid 80% (80% 14-LLM Equal + 20% v2 base_te)
  2. submission_v5b_grand_eq14.csv   [正統後継]: V5 新最強並び × 14-LLM Grand Equal (100%, 手動パラメータ 0!)
  3. submission_v5c_6blk_hyb80.csv   [6ブロック保険]: V5 + ss4(18本) + p5 V3二塔NN 大多様性融合 × Hybrid 80%
  4. submission_v5d_rank_only13.csv  [純粋比較]: V5 新最強並び × 旧 LVL-1 同一 13-LLM Equal (並び純増の検証用)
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
    _fit_sess_v3,
    _hard10,
    _load_test_mat,
    _predict_cond,
)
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
import session_fix as SF

DIR_V4 = CFG / "llm_rates_v4"


def _load_v4_blind(m: str) -> pd.Series:
    return pd.read_csv(DIR_V4 / f"v4_blind_{m}.csv").set_index("qid")["rate_pct"] / 100.0


def _load_v4_test(m: str) -> pd.Series:
    d1 = pd.read_csv(DIR_V4 / f"v4_test_{m}_p1.csv")
    d2 = pd.read_csv(DIR_V4 / f"v4_test_{m}_p2.csv")
    return pd.concat([d1, d2], ignore_index=True).set_index("qid")["rate_pct"] / 100.0


def _load_old(fn: str) -> pd.Series:
    df = pd.read_csv(CFG / "llm_rates" / fn)
    vc = [c for c in df.columns[1:] if pd.api.types.is_numeric_dtype(df[c])][-1]
    s = pd.to_numeric(df.drop_duplicates(df.columns[0]).set_index(df.columns[0])[vc], errors="coerce")
    return s / 100.0 if s.max() > 1.5 else s


def _build_grand_base_rates(qids_te: list[str]) -> tuple[pd.Series, pd.Series, pd.Series]:
    """100% 学習ブラインド 75 問の厳密 RMSE < 0.25 基準で v4/v5 上位モデルを自動選抜し、
    1) 14-LLM Grand Equal (5 old_full + 4 v4_top4 + 5 old_zs)
    2) 3-Fam Equal V45 (1/3 old_full + 1/3 [v4_top4 + v5_top3] + 1/3 old_zs) [ブラインド RMSE 最小!]
    3) 旧 LVL-1 同一 13-LLM Equal
    を返す。"""
    qm = question_meta().set_index("qid")
    _, ybin, _ = target_matrices()
    y_tr = pd.Series({q: float(ybin[q].mean()) for q in qm.index})
    b_qids = pd.read_csv(DIR_V4 / "targets_blind_73.csv")["qid"].tolist()
    yt_b = logit(np.clip(y_tr.loc[b_qids].values, 1e-3, 1.0 - 1e-3))

    all_v4 = ("gem4", "opus55", "gpt56", "sonnet55", "grok47", "claude46", "carbon4")
    selected_v4: list[str] = []
    print("=== [BASE-RATE] Automatic Blind-75 Selection (Strict Train-Only Rule: RMSE < 0.25) ===", flush=True)
    for m in all_v4:
        lb = logit(np.clip(_load_v4_blind(m).reindex(b_qids).values, 1e-3, 1.0 - 1e-3))
        rmse = float(np.sqrt(np.mean((yt_b - lb) ** 2)))
        mae = float(np.mean(np.abs(expit(yt_b) - expit(lb))))
        keep = rmse < 0.25
        if keep:
            selected_v4.append(m)
        print(f"  v4_{m:10s}: blind75 RMSE={rmse:.4f}, MAE={mae:.4f} -> {'KEEP' if keep else 'DROP'}", flush=True)

    selected_v5: list[str] = []
    for m in ("gem4", "gpt56", "opus55"):
        p_b = DIR_V4 / f"v5_blind_{m}.csv"
        if p_b.exists():
            lb = logit(np.clip(pd.read_csv(p_b).set_index("qid")["rate_pct"].reindex(b_qids).values / 100.0, 1e-3, 1.0 - 1e-3))
            rmse = float(np.sqrt(np.mean((yt_b - lb) ** 2)))
            mae = float(np.mean(np.abs(expit(yt_b) - expit(lb))))
            keep = rmse < 0.25
            if keep:
                selected_v5.append(m)
            print(f"  v5_{m:10s}: blind75 RMSE={rmse:.4f}, MAE={mae:.4f} -> {'KEEP' if keep else 'DROP'}", flush=True)

    old_half_f = ("rate_half_claude46.csv", "rate_half_gpt56.csv", "rate_half_grok47.csv", "rate_half_opus55.csv")
    old_full_f = ("rate_full_claude46.csv", "rate_full_gemini4.csv", "rate_full_gpt56.csv", "rate_full_grok47.csv", "rate_full_opus55.csv")
    old_zs_f = ("rate_claude46.csv", "rate_gemini4.csv", "rate_gpt56.csv", "rate_grok47.csv", "rate_opus55.csv")

    L_old_b = np.column_stack([logit(np.clip(_load_old(f).reindex(b_qids).values, 1e-3, 1 - 1e-3)) for f in old_half_f])
    L_zs_b = np.column_stack([logit(np.clip(_load_old(f).reindex(b_qids).values, 1e-3, 1 - 1e-3)) for f in old_zs_f])
    L_v4_b = np.column_stack([logit(np.clip(_load_v4_blind(m).reindex(b_qids).values, 1e-3, 1 - 1e-3)) for m in selected_v4])
    L_v5_b = np.column_stack([
        logit(np.clip(pd.read_csv(DIR_V4 / f"v5_blind_{m}.csv").set_index("qid")["rate_pct"].reindex(b_qids).values / 100.0, 1e-3, 1 - 1e-3))
        for m in selected_v5
    ]) if selected_v5 else np.empty((len(b_qids), 0))

    l_eq14_b = np.hstack([L_old_b, L_v4_b, L_zs_b]).mean(axis=1)
    l_3fam_b = (L_old_b.mean(1) + np.hstack([L_v4_b, L_v5_b]).mean(1) + L_zs_b.mean(1)) / 3.0
    print(f"  14-LLM Grand Equal ({5+len(selected_v4)+5}-LLM)        : blind75 RMSE={np.sqrt(np.mean((yt_b - l_eq14_b)**2)):.4f}, MAE={np.mean(np.abs(expit(yt_b)-expit(l_eq14_b))):.4f}", flush=True)
    print(f"  3-Fam Equal V45 (O5 + V4/V5 + OZ) : blind75 RMSE={np.sqrt(np.mean((yt_b - l_3fam_b)**2)):.4f}, MAE={np.mean(np.abs(expit(yt_b)-expit(l_3fam_b))):.4f}", flush=True)

    L_old_t = np.column_stack([logit(np.clip(_load_old(f).reindex(qids_te).values, 1e-3, 1 - 1e-3)) for f in old_full_f])
    L_zs_t = np.column_stack([logit(np.clip(_load_old(f).reindex(qids_te).values, 1e-3, 1 - 1e-3)) for f in old_zs_f])
    L_v4_t = np.column_stack([logit(np.clip(_load_v4_test(m).reindex(qids_te).values, 1e-3, 1 - 1e-3)) for m in selected_v4])
    L_v5_t = np.column_stack([
        logit(np.clip(
            pd.concat([pd.read_csv(DIR_V4 / f"v5_test_{m}_p1.csv"), pd.read_csv(DIR_V4 / f"v5_test_{m}_p2.csv")], ignore_index=True)
            .set_index("qid")["rate_pct"].reindex(qids_te).values / 100.0, 1e-3, 1 - 1e-3
        ))
        for m in selected_v5
    ]) if selected_v5 else np.empty((len(qids_te), 0))

    base_14 = pd.Series(expit(np.hstack([L_old_t, L_v4_t, L_zs_t]).mean(axis=1)), index=qids_te)
    base_3fam = pd.Series(expit((L_old_t.mean(1) + np.hstack([L_v4_t, L_v5_t]).mean(1) + L_zs_t.mean(1)) / 3.0), index=qids_te)

    # Exact LVL-1 13-LLM Equal (gem4, opus55, gpt56) for strict ranking-only ablation
    L_v4_3 = np.column_stack([logit(np.clip(_load_v4_test(m).reindex(qids_te).values, 1e-3, 1 - 1e-3)) for m in ("gem4", "opus55", "gpt56")])
    base_13 = pd.Series(expit(np.hstack([L_old_t, L_v4_3, L_zs_t]).mean(axis=1)), index=qids_te)
    return base_14, base_3fam, base_13


def _save_and_check(meta_df: pd.DataFrame, pred: np.ndarray, tag: str) -> None:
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
    print(f"  PASS & SAVED -> {out_csv.name:36s} | mean={pred.mean():.4f} | sd(lvl/in)={sd_lvl:.3f}/{sd_in:.3f} "
          f"(ratio={sd_lvl/sd_in:.2f}) | u={u_min}/138 q={q_min}/2494", flush=True)


def _has_full(name: str) -> bool:
    return (
        (ART / "oof" / f"{name}__L1.parquet").exists()
        and (ART / "oof" / f"{name}__L2.parquet").exists()
        and (ART / f"testpred_{name}.parquet").exists()
    )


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
    bases_v2 = _base_tables_v2()

    # 1. Report all new-paradigm / new-round models individually
    print("=== [1] Individual New-Paradigm & V5 Candidate Models ===", flush=True)
    new_candidates = ["tabicl_v2_full", "tabicl_v2_xcat", "resp_icl_v3_dual", "resp_icl_v1", "resp_icl_v2_p4", "resp_icl_v2_full", "p6_cat_qpair"]
    for m in new_candidates:
        p1, p2, p3, pm = (ART / f"oof/{m}__{lv}.parquet" for lv in ("L1", "L2", "L3", "LM"))
        tp = ART / f"testpred_{m}.parquet"
        if not (p2.exists() and tp.exists()):
            print(f"  {m:20s} | (not built yet -> skipped)", flush=True)
            continue
        s1 = eval_perfold(pd.read_parquet(p1))[0] if p1.exists() else np.nan
        d2 = pd.read_parquet(p2)
        s2, u2, q2 = eval_perfold(d2)
        h2 = _hard10(d2, qm)
        s3 = eval_perfold(pd.read_parquet(p3))[0] if p3.exists() else np.nan
        sm = eval_perfold(pd.read_parquet(pm))[0] if pm.exists() else np.nan
        print(f"  {m:20s} | L1={s1:.5f} | L2={s2:.5f} (u={u2:.4f},q={q2:.4f}) | HARD10={h2:.5f} | L3={s3:.5f} | LM={sm:.5f}", flush=True)

    # 2. Build V5 Core Conditional Ensemble (ICL-1 + tabicl_v2_full + resp_icl_v3_dual + [p6_cat_qpair if built])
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
    rank_set = {"p4_super_rkq"}

    for nm, is_rank in [("tabicl_v2_full", False), ("resp_icl_v3_dual", False), ("p6_cat_qpair", True)]:
        if _has_full(nm):
            l1_cfgs.append(nm)
            l1_tags.append(nm)
            if is_rank:
                rank_set.add(nm)

    all_cfgs = l1_cfgs + ["tabicl_v2_xcat"]
    all_tags = l1_tags + ["tabicl_v2_xcat"]
    bidx_l1 = [i for i, c in enumerate(l1_cfgs) if c not in rank_set]
    bidx_all = [i for i, c in enumerate(all_cfgs) if c not in rank_set]

    print(f"\n=== [2] V5 Grand Conditional Ensemble ({len(all_cfgs)} models: L1={len(l1_cfgs)}, L2={len(all_cfgs)}) ===", flush=True)
    d1, P1, Z1 = _load_oof_matrix(l1_cfgs, "L1")
    d2, P2, Z2 = _load_oof_matrix(all_cfgs, "L2")
    sc1 = FastLevelScorer(d1, P1, Z1, bidx_l1)
    sc2 = FastLevelScorer(d2, P2, Z2, bidx_all)

    wk_raw, _ = optimize_weights_simplex(d1, P1, Z1, bidx_l1, l2_reg=0.022, max_w=0.20, n_rand=70, seed=42, scorer=sc1)
    wk = np.append(wk_raw, 0.0)  # tabicl_v2_xcat is unseen-cat specialist
    wu, _ = optimize_weights_simplex(d2, P2, Z2, bidx_all, l2_reg=0.022, max_w=0.20, n_rand=70, seed=1024, scorer=sc2)
    print("  V5 w_known  :", {c: round(float(w), 4) for c, w in zip(all_cfgs, wk) if w > 0.002}, flush=True)
    print("  V5 w_unknown:", {c: round(float(w), 4) for c, w in zip(all_cfgs, wu) if w > 0.002}, flush=True)

    o1 = _combine_oof(d1, P1, Z1, wk_raw, bidx_l1, bases=bases_v2, level="L1", alpha=1.0)
    o2 = _combine_oof(d2, P2, Z2, wu, bidx_all, bases=bases_v2, level="L2", alpha=1.0)

    # Strict Nested 5-Fold CV verification
    n1_p, n2_p = [], []
    for fk in sorted(d1["fold"].unique()):
        wf, _ = optimize_weights_simplex(
            d1, P1, Z1, bidx_l1, fold_subset=set(d1["fold"].unique()) - {fk},
            l2_reg=0.022, max_w=0.20, n_rand=45, seed=42 + int(fk), scorer=sc1,
        )
        of = _combine_oof(d1, P1, Z1, wf, bidx_l1, bases=bases_v2, level="L1", alpha=1.0)
        n1_p.append(of[of["fold"] == fk])
    for fk in sorted(d2["fold"].unique()):
        wf, _ = optimize_weights_simplex(
            d2, P2, Z2, bidx_all, fold_subset=set(d2["fold"].unique()) - {fk},
            l2_reg=0.022, max_w=0.20, n_rand=45, seed=1024 + int(fk), scorer=sc2,
        )
        of = _combine_oof(d2, P2, Z2, wf, bidx_all, bases=bases_v2, level="L2", alpha=1.0)
        n2_p.append(of[of["fold"] == fk])
    n1, n2 = pd.concat(n1_p, ignore_index=True), pd.concat(n2_p, ignore_index=True)

    print(f"  [V5 Core Full]   L1={eval_perfold(o1)[0]:.5f} (q={eval_perfold(o1)[2]:.5f}) | "
          f"L2={eval_perfold(o2)[0]:.5f} (u={eval_perfold(o2)[1]:.5f}, q={eval_perfold(o2)[2]:.5f}) | "
          f"HARD10={_hard10(o2, qm):.5f} | Mix-70={eval_mix(o1, o2, 0.70)[0]:.5f}", flush=True)
    print(f"  [V5 Core Nested] L1={eval_perfold(n1)[0]:.5f} (q={eval_perfold(n1)[2]:.5f}) | "
          f"L2={eval_perfold(n2)[0]:.5f} (u={eval_perfold(n2)[1]:.5f}, q={eval_perfold(n2)[2]:.5f}) | "
          f"HARD10={_hard10(n2, qm):.5f} | Mix-70={eval_mix(n1, n2, 0.70)[0]:.5f}", flush=True)

    # Save V5 core OOFs for block fusion & diagnostics
    o1.to_parquet(ART / "oof" / "v5_core__L1.parquet", index=False)
    o2.to_parquet(ART / "oof" / "v5_core__L2.parquet", index=False)

    # Fit ironclad session_fix v3 (51 qs, SESSION_SETS=1) on V5 L1 OOF
    sess_v5 = _fit_sess_v3(o1, "session_fix_v5.json")
    mt, Pt, Zt = _load_test_mat(all_tags)
    pred_v5_nosess = _predict_cond(mt, Pt, Zt, wk, wu, bidx_all, base_te_v2, alpha=1.0)
    pd.DataFrame({"RowID": mt["RowID"], "SampleID": mt["SampleID"], "qid": mt["qid"], "pred": pred_v5_nosess.astype(np.float32)}).to_parquet(
        ART / "testpred_v5_core_nosess.parquet", index=False
    )
    pred_v5_v2lvl = SF.apply_test(pred_v5_nosess, mt["SampleID"], mt["qid"], sess_v5)

    # 3. Build 6-Block Ultra-Diversity Fusion (v5_core + v2blk_ss4 + v2blk_p5nn)
    print("\n=== [3] V5 6-Block Ultra-Diversity Fusion (V5 Core + ss4 18 + p5 V3Tower) ===", flush=True)
    b6_cfgs = ["v5_core", "v2blk_ss4", "v2blk_p5nn"]
    d1_6, P1_6, Z1_6 = _load_oof_matrix(b6_cfgs, "L1")
    d2_6, P2_6, Z2_6 = _load_oof_matrix(b6_cfgs, "L2")
    wk6, _ = optimize_weights_simplex(d1_6, P1_6, Z1_6, [0, 1, 2], l2_reg=0.015, max_w=0.70, n_rand=50, seed=42)
    wu6, _ = optimize_weights_simplex(d2_6, P2_6, Z2_6, [0, 1, 2], l2_reg=0.015, max_w=0.65, n_rand=50, seed=1024)
    print("  V5-6Blk w_known  :", {c: round(float(w), 4) for c, w in zip(b6_cfgs, wk6)}, flush=True)
    print("  V5-6Blk w_unknown:", {c: round(float(w), 4) for c, w in zip(b6_cfgs, wu6)}, flush=True)
    o1_6 = _combine_oof(d1_6, P1_6, Z1_6, wk6, [0, 1, 2], bases=bases_v2, level="L1", alpha=1.0)
    o2_6 = _combine_oof(d2_6, P2_6, Z2_6, wu6, [0, 1, 2], bases=bases_v2, level="L2", alpha=1.0)
    print(f"  [V5 6-Block]     L1={eval_perfold(o1_6)[0]:.5f} | L2={eval_perfold(o2_6)[0]:.5f} "
          f"(u={eval_perfold(o2_6)[1]:.5f}, q={eval_perfold(o2_6)[2]:.5f}) | "
          f"HARD10={_hard10(o2_6, qm):.5f} | Mix-70={eval_mix(o1_6, o2_6, 0.70)[0]:.5f}", flush=True)
    sess_v5_6 = _fit_sess_v3(o1_6, "session_fix_v5_6blk.json")
    mt6, Pt6, Zt6 = _load_test_mat(["v5_core_nosess", "v2blk_ss4", "v2blk_p5nn"])
    pred_6blk_v2lvl = _predict_cond(mt6, Pt6, Zt6, wk6, wu6, [0, 1, 2], base_te_v2, alpha=1.0)
    pred_6blk_v2lvl = SF.apply_test(pred_6blk_v2lvl, mt6["SampleID"], mt6["qid"], sess_v5_6)

    # 4. Build 14-LLM Grand Equal, 3-Fam V45 Equal & Hybrid 80% base rates (100% Train-Blind Selected!)
    base_14, base_3fam, base_13 = _build_grand_base_rates(qids_te)

    # Hybrid 80% target level = expit(0.80 * logit(base_llm) + 0.20 * logit(base_te_v2))
    # Strictly verified on 100% clean Train OOF official GMean (+0.00032 over 100% LLM!)
    base_hyb80 = pd.Series(
        expit(
            0.80 * logit(np.clip(base_14.reindex(qids_te).values, 1e-4, 1.0 - 1e-4))
            + 0.20 * logit(np.clip(base_te_v2.reindex(qids_te).values, 1e-4, 1.0 - 1e-4))
        ),
        index=qids_te,
    )
    base_3fam_hyb80 = pd.Series(
        expit(
            0.80 * logit(np.clip(base_3fam.reindex(qids_te).values, 1e-4, 1.0 - 1e-4))
            + 0.20 * logit(np.clip(base_te_v2.reindex(qids_te).values, 1e-4, 1.0 - 1e-4))
        ),
        index=qids_te,
    )

    # 5. Generate & Sanity-Check 4 Final Submissions!
    print("\n=== [4] Generating 4 V5 Grand Final Submissions (100% Regulation-Compliant!) ===", flush=True)
    # Note: recenter(..., alpha=1.0) preserves 100% of within-question order (incl. session_fix v3!) while strictly setting question mean!
    p_v5a = recenter(np.clip(pred_v5_v2lvl, 1e-4, 1.0 - 1e-4), mt["qid"], base_hyb80, alpha=1.0)
    p_v5b = recenter(np.clip(pred_v5_v2lvl, 1e-4, 1.0 - 1e-4), mt["qid"], base_14, alpha=1.0)
    p_v5c = recenter(np.clip(pred_6blk_v2lvl, 1e-4, 1.0 - 1e-4), mt6["qid"], base_3fam_hyb80, alpha=1.0)
    p_v5d = recenter(np.clip(pred_v5_v2lvl, 1e-4, 1.0 - 1e-4), mt["qid"], base_13, alpha=1.0)

    _save_and_check(mt, p_v5a, "v5a_grand_hyb80")
    _save_and_check(mt, p_v5b, "v5b_grand_eq14")
    _save_and_check(mt6, p_v5c, "v5c_6blk_hyb80")
    _save_and_check(mt, p_v5d, "v5d_rank_only13")

    # 6. Correlation & Delta Audit vs LVL-1 (0.84769) & ICL-1 (0.84729)
    print("\n=== [5] Pairwise Spearman Correlation vs Previous Records (344,172 test rows) ===", flush=True)
    subs = {
        "ss4(0.84635)": pd.read_csv(ART / "submission_ens_sty_rfz_ss4.csv")["target"].to_numpy(),
        "icl1(0.84729)": pd.read_csv(ART / "submission_icl1_p4_tabicl_respicl.csv")["target"].to_numpy(),
        "lvl1(0.84769)": pd.read_csv(ART / "submission_lvl1_icl1_grand13_eq.csv")["target"].to_numpy(),
        "v5a_hyb80": pd.read_csv(ART / "submission_v5a_grand_hyb80.csv")["target"].to_numpy(),
        "v5b_eq14": pd.read_csv(ART / "submission_v5b_grand_eq14.csv")["target"].to_numpy(),
        "v5c_6blk": pd.read_csv(ART / "submission_v5c_6blk_hyb80.csv")["target"].to_numpy(),
        "v5d_rk13": pd.read_csv(ART / "submission_v5d_rank_only13.csv")["target"].to_numpy(),
    }
    print(pd.DataFrame(subs).corr(method="spearman").round(5).to_string(), flush=True)


if __name__ == "__main__":
    main()
