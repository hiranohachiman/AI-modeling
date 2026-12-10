"""NN 最終仕上げオーケストレータ (src/tune_nn_final_polish.py — 完全プロセス分離 Zero-OOM).

3 大 NN 最終仕上げを一気通貫で実行 (合計 ~1.8-2.0 時間, 100% 学習データ OOF のみ):
  1. RealMLP 強正則化 6 試行探索 (p_drop / wd / use_plr_embeddings=False / hidden_sizes / n_epochs)
     -> 最良 1 本を tuned_realmlp_1 (3-seed L1/L2/L3 OOF + 5-seed Test) としてフル学習
  2. TabM Round-2 精密 4 試行探索 (TM03: L2=0.77454, U-AUC=0.73432 単独1位の黄金近傍, k=16 メモリ安全!)
     -> 最良 1 本を tuned_tabm_r2 (3-seed L1/L2/L3 OOF + 5-seed Test) としてフル学習
  3. V3-Tower NN 首位 2 構成 (tuned_nnh_r2 [HARD10=0.80001!] & tuned_nnh_2 [Q-AUC=0.82144!]) の
     超低分散 5-seed OOF + 10-seed Test 増強 (tuned_nnh_r2_10s, tuned_nnh_2_10s)
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["V3_TOWER"] = "1"
os.environ["CAT_SCALE"] = "sem"
os.environ["SCALE_FIX"] = "1"
os.environ["CAL_QTYPE_FIX"] = "1"
os.environ["BRAND_ATTR_FILE"] = "brand_attributes_v2.csv"
os.environ["LLM_RATE_COL"] = "llm_rate_fs_v2"
os.environ["LLM_VAR"] = "1"
os.environ["STY_MODE"] = "half"
os.environ["AE_K"] = "16"

import numpy as np
import pandas as pd

from category_map import picat_tightness
from data import ART, question_meta
from folds import splits as make_splits
from model_lgb import recenter
from slice_eval import evaluate_oof_slices
from tune_tabm_v2 import CACHE_DIR, _build_save_cache

REALMLP_CONFIGS: list[tuple[str, dict]] = [
    ("RM01_noplr_dr45", dict(hidden_sizes=[192, 192], p_drop=0.45, wd=0.04, lr=0.03, n_epochs=5, batch_size=2048, use_plr_embeddings=False, use_ls=True, ls_eps=0.02)),
    ("RM02_noplr_dr35", dict(hidden_sizes=[256, 128], p_drop=0.35, wd=0.02, lr=0.03, n_epochs=5, batch_size=2048, use_plr_embeddings=False, use_ls=True, ls_eps=0.01)),
    ("RM03_noplr_dr55", dict(hidden_sizes=[160, 160], p_drop=0.55, wd=0.08, lr=0.04, n_epochs=6, batch_size=2048, use_plr_embeddings=False, use_ls=True, ls_eps=0.02)),
    ("RM04_plr_dr45",   dict(hidden_sizes=[192, 192], p_drop=0.45, wd=0.04, lr=0.03, n_epochs=5, batch_size=2048, use_plr_embeddings=True,  use_ls=True, ls_eps=0.02)),
    ("RM05_noplr_ep4",  dict(hidden_sizes=[256, 192], p_drop=0.40, wd=0.03, lr=0.04, n_epochs=4, batch_size=2048, use_plr_embeddings=False, use_ls=True, ls_eps=0.01)),
    ("RM06_noplr_b4k",  dict(hidden_sizes=[256, 128], p_drop=0.45, wd=0.05, lr=0.05, n_epochs=6, batch_size=4096, use_plr_embeddings=False, use_ls=True, ls_eps=0.02)),
]

TABM_R2_CONFIGS: list[tuple[str, dict]] = [
    ("TR01_d256_dr30",  dict(arch_type="tabm-mini", tabm_k=16, d_block=256, n_blocks=2, dropout=0.30, weight_decay=1.0e-2, lr=1.5e-3, n_epochs=5, patience=2, batch_size=2048, num_emb_type="none")),
    ("TR02_d320_dr40",  dict(arch_type="tabm-mini", tabm_k=16, d_block=320, n_blocks=2, dropout=0.40, weight_decay=2.0e-2, lr=1.5e-3, n_epochs=5, patience=2, batch_size=2048, num_emb_type="none")),
    ("TR03_d256_ep4",   dict(arch_type="tabm-mini", tabm_k=16, d_block=256, n_blocks=2, dropout=0.35, weight_decay=5.0e-3, lr=1.8e-3, n_epochs=4, patience=2, batch_size=2048, num_emb_type="none")),
    ("TR04_d256_dr40e6",dict(arch_type="tabm-mini", tabm_k=16, d_block=256, n_blocks=2, dropout=0.40, weight_decay=1.5e-2, lr=2.0e-3, n_epochs=6, patience=2, batch_size=2048, num_emb_type="none")),
]

NNH_10S_CFGS: dict[str, dict] = {
    "tuned_nnh_r2_10s": dict(h=192, k=48, tower_h=128, drop=0.50, tower_drop=0.60, in_drop=0.12, norm=True, residual=False, act="gelu", tower_mode="dot", sim_in=True, loss_mode="dual", w_qc=0.50, label_smooth=0.01, lr=1.2e-3, wd=1.5e-2, batch=2048, epochs=6, sched="onecycle"),
    "tuned_nnh_2_10s":  dict(h=192, k=48, tower_h=128, drop=0.45, tower_drop=0.55, in_drop=0.10, norm=True, residual=False, act="gelu", tower_mode="dot", sim_in=True, loss_mode="dual", w_qc=0.35, label_smooth=0.01, lr=1.2e-3, wd=1.0e-2, batch=2048, epochs=7, sched="onecycle"),
}


def _run_worker(worker_script: str, tag: str, cfg: dict, seeds: int, seed_base: int = 400) -> tuple[np.ndarray, pd.DataFrame]:
    va_meta = pd.read_parquet(CACHE_DIR / f"{tag}_meta.parquet")
    base_va = pd.read_parquet(CACHE_DIR / f"{tag}_base.parquet")["base"]
    cfg_json = json.dumps(cfg)
    pr_ens = np.zeros(len(va_meta), dtype=np.float64)
    wpy = str(Path(__file__).parent / worker_script)
    tmp_npy = CACHE_DIR / f"_tmp_{worker_script}_{tag}.npy"
    for s in range(seeds):
        seed = seed_base + s * 67
        tmp_npy.unlink(missing_ok=True)
        subprocess.run(
            [sys.executable, wpy, "--tag", tag, "--cfg_json", cfg_json, "--seed", str(seed), "--out_npy", str(tmp_npy)],
            check=True,
        )
        pr_ens += np.load(tmp_npy).astype(np.float64) / seeds
        tmp_npy.unlink(missing_ok=True)
    return recenter(np.clip(pr_ens, 1e-4, 1.0 - 1e-4), va_meta["qid"], base_va, alpha=1.0), va_meta


def _eval_worker_level(worker_script: str, fold_tags: list[tuple[int, str]], cfg: dict, qm: pd.DataFrame, seeds: int, seed_base: int) -> tuple[dict, pd.DataFrame]:
    parts = []
    for fk, tag in fold_tags:
        pr, meta = _run_worker(worker_script, tag, cfg, seeds=seeds, seed_base=seed_base)
        out = meta.copy()
        out["fold"] = fk
        out["pred"] = pr.astype(np.float32)
        parts.append(out)
    oof = pd.concat(parts, ignore_index=True)
    return evaluate_oof_slices(oof, qm), oof


def main() -> None:
    t0 = time.time()
    qm = question_meta().set_index("qid")
    qm["tight"] = picat_tightness(qm)

    # Ensure disk cache for L2 (and L1/L3/TEST when needed)
    print("=== [0] Preparing Low-Memory Disk Cache (L2 5-Fold) ===", flush=True)
    l2_tags = []
    for sp in make_splits("L2"):
        tag = f"L2_f{sp.fold}"
        _build_save_cache(tag, sp.train_qids, sp.valid_qids, test_mode=False)
        l2_tags.append((sp.fold, tag))

    # =========================================================================
    # STAGE 1: RealMLP Strong-Regularization 6-Trial Search
    # =========================================================================
    print("\n=== [STAGE 1/3] RealMLP Strong-Regularization 6-Trial Search (L2 5-Fold) ===", flush=True)
    rm_res = []
    for tid, cfg in REALMLP_CONFIGS:
        tt = time.time()
        try:
            r, _ = _eval_worker_level("run_realmlp_worker.py", l2_tags, cfg, qm, seeds=1, seed_base=400)
            comp = 0.50 * r["gmean"] + 0.20 * r["q_auc"] + 0.15 * r["w_fmcg"] + 0.15 * r["hard10"]
            rec = {"id": tid, "comp": comp, "sec": round(time.time() - tt, 1), **r, "cfg": cfg}
            rm_res.append(rec)
            (ART / "tune_realmlp_results.json").write_text(json.dumps(rm_res, indent=2, ensure_ascii=False))
            print(f"  {tid:16s} ({rec['sec']:5.1f}s) | L2={r['gmean']:.5f} (u={r['u_auc']:.4f}, q={r['q_auc']:.4f}) | "
                  f"W_FMCG={r['w_fmcg']:.5f} | tight={r['tight_hi']:.5f} | HARD10={r['hard10']:.5f} | comp={comp:.5f}", flush=True)
        except Exception as e:
            print(f"  {tid:16s} FAILED: {e}", flush=True)
    rm_res.sort(key=lambda x: x["comp"], reverse=True)
    best_rm = rm_res[0]
    print(f"  >>> RealMLP Winner -> tuned_realmlp_1 ({best_rm['id']}, L2={best_rm['gmean']:.5f}, comp={best_rm['comp']:.5f})", flush=True)

    # =========================================================================
    # STAGE 2: TabM Round-2 Fine Search around TM03 (L2=0.77454, U-AUC=0.73432!)
    # =========================================================================
    print("\n=== [STAGE 2/3] TabM Round-2 Fine 4-Trial Search around TM03 (L2 5-Fold) ===", flush=True)
    tm_res = []
    for tid, cfg in TABM_R2_CONFIGS:
        tt = time.time()
        try:
            r, _ = _eval_worker_level("run_tabm_worker.py", l2_tags, cfg, qm, seeds=1, seed_base=500)
            comp = 0.50 * r["gmean"] + 0.20 * r["q_auc"] + 0.15 * r["w_fmcg"] + 0.15 * r["hard10"]
            rec = {"id": tid, "comp": comp, "sec": round(time.time() - tt, 1), **r, "cfg": cfg}
            tm_res.append(rec)
            (ART / "tune_tabm_r2_results.json").write_text(json.dumps(tm_res, indent=2, ensure_ascii=False))
            print(f"  {tid:16s} ({rec['sec']:5.1f}s) | L2={r['gmean']:.5f} (u={r['u_auc']:.4f}, q={r['q_auc']:.4f}) | "
                  f"W_FMCG={r['w_fmcg']:.5f} | tight={r['tight_hi']:.5f} | HARD10={r['hard10']:.5f} | comp={comp:.5f}", flush=True)
        except Exception as e:
            print(f"  {tid:16s} FAILED: {e}", flush=True)
    tm_res.sort(key=lambda x: x["comp"], reverse=True)
    best_tm = tm_res[0]
    print(f"  >>> TabM R2 Winner -> tuned_tabm_r2 ({best_tm['id']}, L2={best_tm['gmean']:.5f}, comp={best_tm['comp']:.5f})", flush=True)

    # Full training (3-seed L1/L2/L3 OOF + 5-seed Test) for best RealMLP & best TabM R2!
    print("\n=== [STAGE 2b] Full Multi-Seed Training (3-seed OOF + 5-seed Test) for tuned_realmlp_1 & tuned_tabm_r2 ===", flush=True)
    l1_tags = [(sp.fold, f"L1_f{sp.fold}") for sp in make_splits("L1")]
    for sp in make_splits("L1"):
        _build_save_cache(f"L1_f{sp.fold}", sp.train_qids, sp.valid_qids, test_mode=False)
    l3_tags = [(sp.fold, f"L3_f{sp.fold}") for sp in make_splits("L3")]
    for sp in make_splits("L3"):
        _build_save_cache(f"L3_f{sp.fold}", sp.train_qids, sp.valid_qids, test_mode=False)
    _build_save_cache("TEST", question_meta()["qid"].tolist(), None, test_mode=True)

    for wscript, name, cfg, sb in [
        ("run_realmlp_worker.py", "tuned_realmlp_1", best_rm["cfg"], 400),
        ("run_tabm_worker.py",    "tuned_tabm_r2",   best_tm["cfg"], 500),
    ]:
        for lv, tags in [("L2", l2_tags), ("L1", l1_tags), ("L3", l3_tags)]:
            rlv, oof = _eval_worker_level(wscript, tags, cfg, qm, seeds=3, seed_base=sb)
            oof.to_parquet(ART / "oof" / f"{name}__{lv}.parquet", index=False)
            print(f"  [{name:15s} {lv} 3-seed] gmean={rlv['gmean']:.5f} (u={rlv['u_auc']:.5f}, q={rlv['q_auc']:.5f}) | "
                  f"W_FMCG={rlv['w_fmcg']:.5f} | HARD10={rlv['hard10']:.5f}", flush=True)
        pr_te, meta = _run_worker(wscript, "TEST", cfg, seeds=5, seed_base=sb)
        out = meta.copy()
        out["pred"] = pr_te.astype(np.float32)
        out.to_parquet(ART / f"testpred_{name}.parquet", index=False)
        print(f"  [{name:15s} TEST 5-seed] saved -> testpred_{name}.parquet (mean={pr_te.mean():.4f})", flush=True)

    # Clean up large disk cache before Stage 3 (V3-Tower NN 10-seed uses its own compact tensor cache)
    for p in CACHE_DIR.glob("*"):
        p.unlink(missing_ok=True)
    gc.collect()

    # =========================================================================
    # STAGE 3: Ultra-Low-Variance 5-Seed OOF / 10-Seed Test for Top-2 V3-Tower NNs
    # =========================================================================
    print("\n=== [STAGE 3/3] 5-Seed OOF / 10-Seed Test Upgrade for tuned_nnh_r2 & tuned_nnh_2 ===", flush=True)
    from nn_hybrid_v2 import prepare_fold_cache, train_predict_from_cache

    for lv in ("L2", "L1", "L3"):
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
                  f"W_FMCG={rlv['w_fmcg']:.5f} | HARD10={rlv['hard10']:.5f}", flush=True)
        del caches
        gc.collect()

    te_cache = prepare_fold_cache(question_meta()["qid"].tolist(), None, test_mode=True)
    for name, cfg in NNH_10S_CFGS.items():
        pr_te = train_predict_from_cache(te_cache, cfg, seeds=10)
        out = te_cache["va_meta"].copy()
        out["pred"] = pr_te.astype(np.float32)
        out.to_parquet(ART / f"testpred_{name}.parquet", index=False)
        print(f"  [{name:16s} TEST 10-seed] saved -> testpred_{name}.parquet (mean={pr_te.mean():.4f})", flush=True)

    print(f"\n=== ALL NN FINAL POLISH COMPLETE ({time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
