"""V3-Tower Hybrid NN (nn_hybrid_v2) 本格ハイパラ探索 & Top-3 自動フル学習ランナー.

1. L2 (未知カテゴリ 5-fold) を最初に 1 回だけキャッシュし、18 構成の多様なハイパラ探索を実行 (~12-15分):
   - Baseline (現行設定再現), LayerNorm + Residual, Cosine/Rich/Dot 二塔,
   - Weight Decay (1e-4 〜 3e-2), Dropout (0.25 〜 0.55), Batch Size (1024/2048/4096),
   - Epochs (4/7/10), LR (5e-4 / 1e-3 / 2e-3), Loss (bce / qcenter / dual), sim_in, label_smooth, Cosine vs OneCycle
2. 全 18 試行を 100% 学習データ指標 (L2 GMean, Q-AUC, W_FMCG, HARD10, tight>=0.8) で厳密ランキングし、
   結果 JSON を artifacts/tune_nnh_v2_results.json へ保存。
3. 自動的に上位 3 つの異種ベスト構成 (1位全体ベスト + 損失/構造の異なる2位・3位) を選び、
   全 L1 (5-fold) + L2 (5-fold) + L3 (1-fold) [3-seed OOF] + 5-seed test を完走・保存する!
   -> 出力名: tuned_nnh_1, tuned_nnh_2, tuned_nnh_3
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

os.environ["V3_TOWER"] = "1"
os.environ["CAT_SCALE"] = "sem"
os.environ["SCALE_FIX"] = "1"
os.environ["CAL_QTYPE_FIX"] = "1"
os.environ["BRAND_ATTR_FILE"] = "brand_attributes_v2.csv"
os.environ["LLM_RATE_COL"] = "llm_rate_fs_v2"
os.environ["LLM_VAR"] = "1"
os.environ["STY_MODE"] = "half"
os.environ["AE_K"] = "16"

from category_map import picat_tightness
from data import ART, question_meta
from folds import splits as make_splits
from nn_hybrid_v2 import prepare_fold_cache, train_predict_from_cache
from slice_eval import evaluate_oof_slices

SEARCH_CONFIGS: list[tuple[str, dict]] = [
    # 0. Current baseline reproduction (no norm/res, wd=1e-5, ep=4, batch=4096)
    ("T00_base_bce",   dict(h=128, k=32, tower_h=128, drop=0.50, tower_drop=0.60, in_drop=0.10, norm=False, residual=False, act="gelu", tower_mode="dot",    sim_in=False, loss_mode="bce",     lr=1.0e-3, wd=1e-5, batch=4096, epochs=4, sched="onecycle")),
    # 1. LayerNorm + Residual + strong WD (5e-3) + cosine tower
    ("T01_ln_res_cos", dict(h=192, k=48, tower_h=128, drop=0.45, tower_drop=0.55, in_drop=0.10, norm=True,  residual=True,  act="silu", tower_mode="cosine", sim_in=False, loss_mode="bce",     lr=1.0e-3, wd=5e-3, batch=2048, epochs=6, sched="onecycle")),
    # 2. Stronger WD (2e-2) + higher drop + 8 epochs + cosine tower
    ("T02_wd2e2_ep8",  dict(h=192, k=48, tower_h=128, drop=0.50, tower_drop=0.60, in_drop=0.15, norm=True,  residual=True,  act="silu", tower_mode="cosine", sim_in=False, loss_mode="bce",     lr=1.2e-3, wd=2e-2, batch=2048, epochs=8, sched="onecycle")),
    # 3. Very strong WD (3e-2) + batch 1024 + cosine LR
    ("T03_wd3e2_b1k",  dict(h=192, k=48, tower_h=128, drop=0.45, tower_drop=0.55, in_drop=0.12, norm=True,  residual=True,  act="silu", tower_mode="cosine", sim_in=False, loss_mode="bce",     lr=8.0e-4, wd=3e-2, batch=1024, epochs=7, sched="cosine")),
    # 4. Wide capacity (h=320, k=64) + rich tower + sim_in + strong reg
    ("T04_wide_rich",  dict(h=320, k=64, tower_h=192, drop=0.50, tower_drop=0.60, in_drop=0.15, norm=True,  residual=True,  act="silu", tower_mode="rich",   sim_in=True,  loss_mode="bce",     lr=8.0e-4, wd=1e-2, batch=2048, epochs=7, sched="onecycle")),
    # 5. Compact low-overfit (h=128, k=32) + LN + dot + WD=1.5e-2
    ("T05_compact_ln", dict(h=128, k=32, tower_h=96,  drop=0.45, tower_drop=0.60, in_drop=0.15, norm=True,  residual=False, act="gelu", tower_mode="dot",    sim_in=False, loss_mode="bce",     lr=1.5e-3, wd=1.5e-2, batch=2048, epochs=7, sched="onecycle")),
    # 6. Dual loss (65% BCE + 35% Q-Center) + LN + Res + cosine tower
    ("T06_dual35_cos", dict(h=192, k=48, tower_h=128, drop=0.45, tower_drop=0.55, in_drop=0.10, norm=True,  residual=True,  act="silu", tower_mode="cosine", sim_in=False, loss_mode="dual",    w_qc=0.35, lr=1.0e-3, wd=1e-2, batch=2048, epochs=7, sched="onecycle")),
    # 7. Dual loss (50% BCE + 50% Q-Center) + sim_in + WD=2e-2
    ("T07_dual50_sim", dict(h=256, k=48, tower_h=160, drop=0.50, tower_drop=0.60, in_drop=0.12, norm=True,  residual=True,  act="silu", tower_mode="cosine", sim_in=True,  loss_mode="dual",    w_qc=0.50, lr=1.0e-3, wd=2e-2, batch=2048, epochs=8, sched="onecycle")),
    # 8. Pure Q-Center + LN + Res + cosine tower + WD=1e-2
    ("T08_qc_ln_cos",  dict(h=192, k=48, tower_h=128, drop=0.45, tower_drop=0.55, in_drop=0.10, norm=True,  residual=True,  act="silu", tower_mode="cosine", sim_in=False, loss_mode="qcenter", lr=1.0e-3, wd=1e-2, batch=2048, epochs=7, sched="onecycle")),
    # 9. Pure Q-Center + rich tower + sim_in + ep=9 + strong WD
    ("T09_qc_rich",    dict(h=256, k=64, tower_h=160, drop=0.50, tower_drop=0.60, in_drop=0.15, norm=True,  residual=True,  act="gelu", tower_mode="rich",   sim_in=True,  loss_mode="qcenter", lr=8.0e-4, wd=2e-2, batch=2048, epochs=9, sched="cosine")),
    # 10. Lower dropout (0.30) + very strong WD (4e-2) + label smooth 0.02
    ("T10_lowd_ls02",  dict(h=192, k=48, tower_h=128, drop=0.30, tower_drop=0.45, in_drop=0.08, norm=True,  residual=True,  act="silu", tower_mode="cosine", sim_in=False, loss_mode="bce",     label_smooth=0.02, lr=1.0e-3, wd=4e-2, batch=2048, epochs=7, sched="onecycle")),
    # 11. Higher LR (2e-3) + longer schedule (10 ep) + heavy reg
    ("T11_hiLR_ep10",  dict(h=192, k=48, tower_h=128, drop=0.55, tower_drop=0.65, in_drop=0.15, norm=True,  residual=True,  act="silu", tower_mode="cosine", sim_in=False, loss_mode="dual",    w_qc=0.30, lr=2.0e-3, wd=2e-2, batch=2048, epochs=10, sched="onecycle")),
    # 12. Dot tower + LN + No Res + dual35 + sim_in + label smooth 0.01
    ("T12_dot_dual",   dict(h=192, k=48, tower_h=128, drop=0.45, tower_drop=0.55, in_drop=0.10, norm=True,  residual=False, act="gelu", tower_mode="dot",    sim_in=True,  loss_mode="dual",    w_qc=0.35, label_smooth=0.01, lr=1.2e-3, wd=1e-2, batch=2048, epochs=7, sched="onecycle")),
    # 13. Extra-wide (h=384, k=64) + heavy in_drop=0.20 + WD=3e-2 + dual
    ("T13_xwide_dual", dict(h=384, k=64, tower_h=192, drop=0.55, tower_drop=0.65, in_drop=0.20, norm=True,  residual=True,  act="silu", tower_mode="cosine", sim_in=True,  loss_mode="dual",    w_qc=0.40, lr=7.0e-4, wd=3e-2, batch=2048, epochs=8, sched="cosine")),
    # 14. Small LR (5e-4) + batch 1024 + ep=10 + Q-Center + LN
    ("T14_slow_qc",    dict(h=160, k=48, tower_h=128, drop=0.45, tower_drop=0.55, in_drop=0.10, norm=True,  residual=True,  act="silu", tower_mode="cosine", sim_in=False, loss_mode="qcenter", lr=5.0e-4, wd=1.5e-2, batch=1024, epochs=9, sched="cosine")),
    # 15. Classic no-LN dot + strong WD=1e-2 + ep=7 + batch=2048 (pure regularization ablation on baseline!)
    ("T15_noln_wd1e2", dict(h=192, k=48, tower_h=128, drop=0.50, tower_drop=0.60, in_drop=0.12, norm=False, residual=False, act="gelu", tower_mode="dot",    sim_in=True,  loss_mode="dual",    w_qc=0.35, lr=1.0e-3, wd=1e-2, batch=2048, epochs=7, sched="onecycle")),
]


def eval_l2_caches(caches: list[tuple[int, dict]], cfg: dict, qm: pd.DataFrame, seeds: int = 1) -> tuple[dict, pd.DataFrame]:
    parts = []
    for fk, cache in caches:
        pr = train_predict_from_cache(cache, cfg, seeds=seeds)
        out = cache["va_meta"].copy()
        out["fold"] = fk
        out["pred"] = pr.astype(np.float32)
        parts.append(out)
    oof = pd.concat(parts, ignore_index=True)
    return evaluate_oof_slices(oof, qm), oof


def main() -> None:
    t0 = time.time()
    qm = question_meta().set_index("qid")
    qm["tight"] = picat_tightness(qm)

    print("=== [PHASE 1] Building Reusable L2 5-Fold Feature & V3-Tower Cache ===", flush=True)
    l2_caches = []
    for sp in make_splits("L2"):
        tf = time.time()
        l2_caches.append((sp.fold, prepare_fold_cache(sp.train_qids, sp.valid_qids, test_mode=False)))
        print(f"  cached L2 fold{sp.fold} ({time.time()-tf:.1f}s)", flush=True)

    print(f"\n=== [PHASE 2] Running {len(SEARCH_CONFIGS)} Structured NN Hyperparameter Trials on L2 5-Fold ===", flush=True)
    results = []
    for tid, cfg in SEARCH_CONFIGS:
        tt = time.time()
        r, _ = eval_l2_caches(l2_caches, cfg, qm, seeds=1)
        # Composite 100% Train-Only Selection Score: L2 GMean + 0.35 * W_FMCG + 0.35 * HARD10 + 0.30 * tight_hi
        comp = 0.50 * r["gmean"] + 0.20 * r["q_auc"] + 0.15 * r["w_fmcg"] + 0.15 * r["hard10"]
        rec = {"id": tid, "comp": comp, "sec": round(time.time() - tt, 1), **r, "cfg": cfg}
        results.append(rec)
        print(
            f"  {tid:15s} ({rec['sec']:4.1f}s) | L2={r['gmean']:.5f} (u={r['u_auc']:.4f}, q={r['q_auc']:.4f}) | "
            f"W_FMCG={r['w_fmcg']:.5f} | tight={r['tight_hi']:.5f} | HARD10={r['hard10']:.5f} | comp={comp:.5f}",
            flush=True,
        )

    results.sort(key=lambda x: x["comp"], reverse=True)
    (ART / "tune_nnh_v2_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("\n=== [PHASE 2 SUMMARY] Top 6 Tuned V3-Tower NN Configurations ===", flush=True)
    for rank, rec in enumerate(results[:6], 1):
        print(
            f"  #{rank} {rec['id']:15s} | L2={rec['gmean']:.5f} (q={rec['q_auc']:.4f}) | "
            f"W_FMCG={rec['w_fmcg']:.5f} | HARD10={rec['hard10']:.5f} | comp={rec['comp']:.5f}",
            flush=True,
        )

    # Select Top-3 DIVERSE winners: #1 overall, then best from different loss_mode/tower_mode!
    selected = [results[0]]
    used_modes = {(results[0]["cfg"]["loss_mode"], results[0]["cfg"]["tower_mode"])}
    for rec in results[1:]:
        mkey = (rec["cfg"]["loss_mode"], rec["cfg"]["tower_mode"])
        if mkey not in used_modes:
            selected.append(rec)
            used_modes.add(mkey)
        if len(selected) == 3:
            break
    while len(selected) < 3:
        for rec in results:
            if rec not in selected:
                selected.append(rec)
                break

    print("\n=== [PHASE 3] Full Multi-Seed Training (L1 + L2 + L3 [3-seed OOF] + 5-seed Test) for Top-3 Winners ===", flush=True)
    for idx_w, rec in enumerate(selected, 1):
        print(f"  Winner #{idx_w} -> tuned_nnh_{idx_w} (from {rec['id']}): {rec['cfg']}", flush=True)

    # 3a. L2 3-seed OOF (reuse already built l2_caches!)
    for idx_w, rec in enumerate(selected, 1):
        name = f"tuned_nnh_{idx_w}"
        r2, oof2 = eval_l2_caches(l2_caches, rec["cfg"], qm, seeds=3)
        oof2.to_parquet(ART / "oof" / f"{name}__L2.parquet", index=False)
        print(f"  [{name} L2 3-seed] gmean={r2['gmean']:.5f} (u={r2['u_auc']:.5f}, q={r2['q_auc']:.5f}) | "
              f"W_FMCG={r2['w_fmcg']:.5f} | tight={r2['tight_hi']:.5f} | HARD10={r2['hard10']:.5f}", flush=True)
    del l2_caches

    # 3b. L1 3-seed OOF
    l1_caches = [(sp.fold, prepare_fold_cache(sp.train_qids, sp.valid_qids, test_mode=False)) for sp in make_splits("L1")]
    for idx_w, rec in enumerate(selected, 1):
        name = f"tuned_nnh_{idx_w}"
        r1, oof1 = eval_l2_caches(l1_caches, rec["cfg"], qm, seeds=3)
        oof1.to_parquet(ART / "oof" / f"{name}__L1.parquet", index=False)
        print(f"  [{name} L1 3-seed] gmean={r1['gmean']:.5f} (u={r1['u_auc']:.5f}, q={r1['q_auc']:.5f}) | W_FMCG={r1['w_fmcg']:.5f}", flush=True)
    del l1_caches

    # 3c. L3 3-seed OOF
    l3_caches = [(sp.fold, prepare_fold_cache(sp.train_qids, sp.valid_qids, test_mode=False)) for sp in make_splits("L3")]
    for idx_w, rec in enumerate(selected, 1):
        name = f"tuned_nnh_{idx_w}"
        r3, oof3 = eval_l2_caches(l3_caches, rec["cfg"], qm, seeds=3)
        oof3.to_parquet(ART / "oof" / f"{name}__L3.parquet", index=False)
        print(f"  [{name} L3 3-seed] gmean={r3['gmean']:.5f} (u={r3['u_auc']:.5f}, q={r3['q_auc']:.5f})", flush=True)
    del l3_caches

    # 3d. Full 5-seed Test Prediction
    all_qids = question_meta()["qid"].tolist()
    te_cache = prepare_fold_cache(all_qids, None, test_mode=True)
    for idx_w, rec in enumerate(selected, 1):
        name = f"tuned_nnh_{idx_w}"
        pr_te = train_predict_from_cache(te_cache, rec["cfg"], seeds=5)
        out = te_cache["va_meta"].copy()
        out["pred"] = pr_te.astype(np.float32)
        out.to_parquet(ART / f"testpred_{name}.parquet", index=False)
        print(f"  [{name} TEST 5-seed] saved -> testpred_{name}.parquet (mean={pr_te.mean():.4f}, range=[{pr_te.min():.4f}, {pr_te.max():.4f}])", flush=True)

    print(f"\n=== ALL NNH TUNING & TOP-3 FULL TRAINING COMPLETE ({time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
