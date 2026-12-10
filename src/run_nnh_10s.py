"""Ultra-Low-Variance 5-Seed OOF / 10-Seed Test Runner for Top-2 Tuned V3-Tower NNs.

IMPORTANT: import torch BEFORE lightgbm to avoid macOS libomp dual-load segfault!
"""
from __future__ import annotations

import gc
import os
import time

import torch  # noqa: F401  MUST come before lightgbm / model_lgb!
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

NNH_10S_CFGS: dict[str, dict] = {
    "tuned_nnh_r2_10s": dict(
        h=192, k=48, tower_h=128, drop=0.50, tower_drop=0.60, in_drop=0.12,
        norm=True, residual=False, act="gelu", tower_mode="dot", sim_in=True,
        loss_mode="dual", w_qc=0.50, label_smooth=0.01, lr=1.2e-3, wd=1.5e-2,
        batch=2048, epochs=6, sched="onecycle",
    ),
    "tuned_nnh_2_10s": dict(
        h=192, k=48, tower_h=128, drop=0.45, tower_drop=0.55, in_drop=0.10,
        norm=True, residual=False, act="gelu", tower_mode="dot", sim_in=True,
        loss_mode="dual", w_qc=0.35, label_smooth=0.01, lr=1.2e-3, wd=1.0e-2,
        batch=2048, epochs=7, sched="onecycle",
    ),
}


def main() -> None:
    t0 = time.time()
    qm = question_meta().set_index("qid")
    qm["tight"] = picat_tightness(qm)

    for lv in ("L2", "L1", "L3"):
        print(f"=== [NNH 5-seed OOF] {lv} ===", flush=True)
        caches = [(sp.fold, prepare_fold_cache(sp.train_qids, sp.valid_qids, test_mode=False)) for sp in make_splits(lv)]
        for name, cfg in NNH_10S_CFGS.items():
            parts = []
            for fk, cache in caches:
                pr = train_predict_from_cache(cache, cfg, seeds=5)
                out = cache["va_meta"].copy()
                out["fold"] = fk
                out["pred"] = pr.astype(np.float32)
                parts.append(out)
            oof = pd.concat(parts, ignore_index=True)
            oof.to_parquet(ART / "oof" / f"{name}__{lv}.parquet", index=False)
            rlv = evaluate_oof_slices(oof, qm)
            print(f"  [{name:16s} {lv} 5-seed] gmean={rlv['gmean']:.5f} (u={rlv['u_auc']:.5f}, q={rlv['q_auc']:.5f}) | "
                  f"W_FMCG={rlv['w_fmcg']:.5f} | tight={rlv['tight_hi']:.5f} | HARD10={rlv['hard10']:.5f}", flush=True)
        del caches
        gc.collect()

    print("=== [NNH 10-seed TEST] ===", flush=True)
    te_cache = prepare_fold_cache(question_meta()["qid"].tolist(), None, test_mode=True)
    for name, cfg in NNH_10S_CFGS.items():
        pr_te = train_predict_from_cache(te_cache, cfg, seeds=10)
        out = te_cache["va_meta"].copy()
        out["pred"] = pr_te.astype(np.float32)
        out.to_parquet(ART / f"testpred_{name}.parquet", index=False)
        print(f"  [{name:16s} TEST 10-seed] saved -> testpred_{name}.parquet (mean={pr_te.mean():.4f}, range=[{pr_te.min():.4f}, {pr_te.max():.4f}])", flush=True)

    print(f"=== NNH 5s/10s COMPLETE ({time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
