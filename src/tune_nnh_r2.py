"""V3-Tower Hybrid NN 2nd-Round Fine Search around Winner T12_dot_dual (Q-AUC=0.82144, HARD10=0.79941).

1st ラウンド 16 試行で判明した黄金領域 (residual=False, tower_mode=dot, Dual Loss / strong reg) の
周辺 8 点を精密探索し、最良構成 1 本を tuned_nnh_r2 (3-seed L1/L2/L3 OOF + 5-seed Test) としてフル学習する。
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

FINE_CONFIGS: list[tuple[str, dict]] = [
    ("F03_ep5_b2k_d50", dict(h=192, k=48, tower_h=128, drop=0.50, tower_drop=0.60, in_drop=0.12, norm=True,  residual=False, act="gelu", tower_mode="dot", sim_in=True,  loss_mode="dual", w_qc=0.50, label_smooth=0.01,  lr=1.2e-3, wd=1.0e-2, batch=2048, epochs=5, sched="onecycle")),
    ("F03b_ep6_d50_w15",dict(h=192, k=48, tower_h=128, drop=0.50, tower_drop=0.60, in_drop=0.12, norm=True,  residual=False, act="gelu", tower_mode="dot", sim_in=True,  loss_mode="dual", w_qc=0.50, label_smooth=0.01,  lr=1.2e-3, wd=1.5e-2, batch=2048, epochs=6, sched="onecycle")),
    ("F03c_ep5_d60_silu",dict(h=192, k=48, tower_h=128, drop=0.50, tower_drop=0.60, in_drop=0.12, norm=True, residual=False, act="silu", tower_mode="dot", sim_in=True,  loss_mode="dual", w_qc=0.60, label_smooth=0.01,  lr=1.2e-3, wd=1.5e-2, batch=2048, epochs=5, sched="onecycle")),
    ("F06_ln_wide256",  dict(h=256, k=64, tower_h=160, drop=0.50, tower_drop=0.60, in_drop=0.12, norm=True,  residual=False, act="gelu", tower_mode="dot", sim_in=True,  loss_mode="dual", w_qc=0.50, label_smooth=0.01,  lr=1.0e-3, wd=1.5e-2, batch=2048, epochs=5, sched="onecycle")),
    ("F07_ln_b2k_ep6c", dict(h=192, k=48, tower_h=128, drop=0.50, tower_drop=0.60, in_drop=0.10, norm=True,  residual=False, act="silu", tower_mode="dot", sim_in=True,  loss_mode="dual", w_qc=0.45, label_smooth=0.005, lr=1.0e-3, wd=1.5e-2, batch=2048, epochs=6, sched="cosine")),
    ("F08_b4k_ep5_d45", dict(h=192, k=48, tower_h=128, drop=0.45, tower_drop=0.55, in_drop=0.12, norm=True,  residual=False, act="gelu", tower_mode="dot", sim_in=True,  loss_mode="dual", w_qc=0.45, label_smooth=0.01,  lr=1.5e-3, wd=1.0e-2, batch=4096, epochs=5, sched="onecycle")),
]


def eval_caches(caches, cfg, qm, seeds=1):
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

    l2_caches = [(sp.fold, prepare_fold_cache(sp.train_qids, sp.valid_qids, test_mode=False)) for sp in make_splits("L2")]
    print("=== [R2 FINE SEARCH] 8 Fine Trials around T12_dot_dual on L2 5-Fold ===", flush=True)
    results = []
    for tid, cfg in FINE_CONFIGS:
        tt = time.time()
        r, _ = eval_caches(l2_caches, cfg, qm, seeds=1)
        comp = 0.50 * r["gmean"] + 0.20 * r["q_auc"] + 0.15 * r["w_fmcg"] + 0.15 * r["hard10"]
        rec = {"id": tid, "comp": comp, "sec": round(time.time() - tt, 1), **r, "cfg": cfg}
        results.append(rec)
        print(f"  {tid:17s} ({rec['sec']:4.1f}s) | L2={r['gmean']:.5f} (u={r['u_auc']:.4f}, q={r['q_auc']:.4f}) | "
              f"W_FMCG={r['w_fmcg']:.5f} | tight={r['tight_hi']:.5f} | HARD10={r['hard10']:.5f} | comp={comp:.5f}", flush=True)

    results.sort(key=lambda x: x["comp"], reverse=True)
    (ART / "tune_nnh_r2_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    best = results[0]
    print(f"\n=== [R2 WINNER] tuned_nnh_r2 <- {best['id']} (comp={best['comp']:.5f}): {best['cfg']} ===", flush=True)

    r2, oof2 = eval_caches(l2_caches, best["cfg"], qm, seeds=3)
    oof2.to_parquet(ART / "oof" / "tuned_nnh_r2__L2.parquet", index=False)
    print(f"  [tuned_nnh_r2 L2 3-seed] gmean={r2['gmean']:.5f} (u={r2['u_auc']:.5f}, q={r2['q_auc']:.5f}) | W_FMCG={r2['w_fmcg']:.5f} | HARD10={r2['hard10']:.5f}", flush=True)
    del l2_caches

    l1_caches = [(sp.fold, prepare_fold_cache(sp.train_qids, sp.valid_qids, test_mode=False)) for sp in make_splits("L1")]
    r1, oof1 = eval_caches(l1_caches, best["cfg"], qm, seeds=3)
    oof1.to_parquet(ART / "oof" / "tuned_nnh_r2__L1.parquet", index=False)
    print(f"  [tuned_nnh_r2 L1 3-seed] gmean={r1['gmean']:.5f} (u={r1['u_auc']:.5f}, q={r1['q_auc']:.5f}) | W_FMCG={r1['w_fmcg']:.5f}", flush=True)
    del l1_caches

    l3_caches = [(sp.fold, prepare_fold_cache(sp.train_qids, sp.valid_qids, test_mode=False)) for sp in make_splits("L3")]
    r3, oof3 = eval_caches(l3_caches, best["cfg"], qm, seeds=3)
    oof3.to_parquet(ART / "oof" / "tuned_nnh_r2__L3.parquet", index=False)
    print(f"  [tuned_nnh_r2 L3 3-seed] gmean={r3['gmean']:.5f}", flush=True)
    del l3_caches

    te_cache = prepare_fold_cache(question_meta()["qid"].tolist(), None, test_mode=True)
    pr_te = train_predict_from_cache(te_cache, best["cfg"], seeds=5)
    out = te_cache["va_meta"].copy()
    out["pred"] = pr_te.astype(np.float32)
    out.to_parquet(ART / "testpred_tuned_nnh_r2.parquet", index=False)
    print(f"  [tuned_nnh_r2 TEST 5-seed] saved -> testpred_tuned_nnh_r2.parquet ({time.time()-t0:.1f}s, mean={pr_te.mean():.4f})", flush=True)


if __name__ == "__main__":
    main()
