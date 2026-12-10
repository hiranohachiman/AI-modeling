"""本命 TabM 本格ハイパラ探索 (6 試行・ディスクキャッシュ低メモリ版) & Top-2 自動フル学習ランナー.

TM01_d192_dr40 が 1 発目で L2 = 0.77397 (旧 s7_tabm 0.75673 比 +0.01724 爆上げ!! U-AUC=0.7337 単独史上1位,
HARD10=0.79844!!) を叩き出したことを受け、オンメモリ 5-fold 保持による共有メモリ枯渇を完全解消するため
fold キャッシュを artifacts/cache/tabm_fold_*.npz へ退避し、常駐メモリ < 3GB で安全に全 6 試行探索 →
Top-2 異種構成を L1/L2/L3 (2-seed OOF) + 3-seed Test までフル学習・保存する!
  -> 出力名: tuned_tabm_v2_1, tuned_tabm_v2_2
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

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
from data import ART, CFG, FILES, question_meta
from features import build_long
from folds import splits as make_splits
from model_lgb import assemble, base_rates, build_train, fix_rel_reference, recenter, train_qinfo
from slice_eval import evaluate_oof_slices

CAT_COLS = ("q_type", "q_category")
S8_EXTRAS = (
    "ae", "cmtarg", "fam", "indiv", "indiv2", "indiv2c", "inv", "lsim",
    "notype", "nousvd", "p2emb", "prof", "pscat", "relfix", "scitem", "sty", "tight", "uhalf",
)
CACHE_DIR = ART / "cache" / "tabm_v2"

# All memory-safe (batch_size=2048, tabm_k<=24) around proven blockbuster TM01 (L2=0.77397!)
SEARCH_CONFIGS: list[tuple[str, dict]] = [
    ("TM01_d192_dr40", dict(arch_type="tabm-mini", tabm_k=16, d_block=192, n_blocks=2, dropout=0.40, weight_decay=2e-2, lr=2.0e-3, n_epochs=6, patience=2, batch_size=2048, num_emb_type="none")),
    ("TM02_k24_d128",  dict(arch_type="tabm-mini", tabm_k=24, d_block=128, n_blocks=2, dropout=0.45, weight_decay=4e-2, lr=2.0e-3, n_epochs=6, patience=2, batch_size=2048, num_emb_type="none")),
    ("TM03_d256_dr35", dict(arch_type="tabm-mini", tabm_k=16, d_block=256, n_blocks=2, dropout=0.35, weight_decay=1e-2, lr=1.8e-3, n_epochs=5, patience=2, batch_size=2048, num_emb_type="none")),
    ("TM04_pwl_dr40",  dict(arch_type="tabm-mini", tabm_k=16, d_block=192, n_blocks=2, dropout=0.40, weight_decay=2e-2, lr=1.5e-3, n_epochs=6, patience=2, batch_size=2048, num_emb_type="pwl", num_emb_n_bins=20)),
    ("TM05_full_dr40", dict(arch_type="tabm",      tabm_k=16, d_block=192, n_blocks=2, dropout=0.40, weight_decay=3e-2, lr=1.5e-3, n_epochs=6, patience=2, batch_size=2048, num_emb_type="none")),
    ("TM06_d160_dr50", dict(arch_type="tabm-mini", tabm_k=24, d_block=160, n_blocks=2, dropout=0.50, weight_decay=4e-2, lr=1.8e-3, n_epochs=7, patience=2, batch_size=2048, num_emb_type="none")),
]


def _build_save_cache(tag: str, train_qids: list[str], valid_qids: list[str] | None, test_mode: bool = False) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p_npz = CACHE_DIR / f"{tag}.npz"
    p_meta = CACHE_DIR / f"{tag}_meta.parquet"
    p_base = CACHE_DIR / f"{tag}_base.parquet"
    if p_npz.exists() and p_meta.exists() and p_base.exists():
        return p_npz

    Xtr, tr, tr_q = build_train(train_qids, True, True, True, extras=S8_EXTRAS)
    if test_mode:
        tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str})
        va = pd.read_csv(FILES["test"]).rename(columns={"QuestionID": "qid"})
        va_q = tq.set_index("qid")[["wave", "n_choices", "qtype", "train_category", "brand_name", "picat", "scale", "test_category"]].rename(
            columns={"train_category": "category"}
        )
        _, base_va = base_rates(tr_q, va_q, True)
        Xva = assemble(va[["SampleID", "qid"]], va_q, train_qids, True, base_va, True, tr_q, extras=S8_EXTRAS)
    else:
        assert valid_qids is not None
        va_q = train_qinfo(valid_qids)
        _, base_va = base_rates(tr_q, va_q, True)
        va = build_long(valid_qids)
        Xva = assemble(va, va_q, train_qids, True, base_va, True, tr_q, extras=S8_EXTRAS)
    Xva = fix_rel_reference(Xva, Xtr, len(Xtr) // 2)

    num_cols = [c for c in Xtr.columns if c not in ("SampleID", "qid") + CAT_COLS]
    Xn_tr = Xtr[num_cols].astype("float32")
    na_cols = [c for c in num_cols if Xn_tr[c].isna().any()]
    med = Xn_tr.median()
    Ftr = Xn_tr.fillna(med)
    mu, sd = Ftr.mean(), Ftr.std().replace(0, 1)
    cats_v = {c: {v: i + 1 for i, v in enumerate(sorted(Xtr[c].dropna().astype(str).unique()))} for c in CAT_COLS if c in Xtr.columns}

    def _enc(Xdf: pd.DataFrame) -> np.ndarray:
        Xn = Xdf[num_cols].astype("float32")
        Fn = ((Xn.fillna(med) - mu) / sd).clip(-6, 6).values.astype(np.float32)
        parts = [Fn]
        if na_cols:
            parts.append(Xn[na_cols].isna().values.astype(np.float32))
        for c, mp in cats_v.items():
            parts.append(Xdf[c].astype(object).astype(str).map(mp).fillna(0).values.astype(np.float32)[:, None])
        return np.hstack(parts)

    Atr = _enc(Xtr)
    ytr = tr["y"].values.astype(np.int32)
    Ava = _enc(Xva)
    va_meta = va[["RowID", "SampleID", "qid"]].copy() if test_mode else va[["SampleID", "qid", "y"]].copy()
    np.savez(p_npz, Atr=Atr, ytr=ytr, Ava=Ava)
    va_meta.to_parquet(p_meta, index=False)
    base_va.to_frame("base").to_parquet(p_base)
    del Xtr, tr, Xva, Atr, Ava
    gc.collect()
    return p_npz


def _fit_pred_from_disk(tag: str, cfg: dict, seeds: int = 1) -> tuple[np.ndarray, pd.DataFrame]:
    """1 fold × 1 seed を独立サブプロセス (src/run_tabm_worker.py) で実行し、終了時に Metal/MPS メモリを 100% 回収する!"""
    va_meta = pd.read_parquet(CACHE_DIR / f"{tag}_meta.parquet")
    base_va = pd.read_parquet(CACHE_DIR / f"{tag}_base.parquet")["base"]
    cfg_json = json.dumps(cfg)
    pr_ens = np.zeros(len(va_meta), dtype=np.float64)
    worker_py = str(Path(__file__).parent / "run_tabm_worker.py")
    tmp_npy = CACHE_DIR / f"_tmp_{tag}.npy"
    for s in range(seeds):
        seed = 300 + s * 61
        if tmp_npy.exists():
            tmp_npy.unlink()
        subprocess.run(
            [sys.executable, worker_py, "--tag", tag, "--cfg_json", cfg_json, "--seed", str(seed), "--out_npy", str(tmp_npy)],
            check=True,
        )
        pr_ens += np.load(tmp_npy).astype(np.float64) / seeds
        tmp_npy.unlink(missing_ok=True)
    pr_rec = recenter(np.clip(pr_ens, 1e-4, 1.0 - 1e-4), va_meta["qid"], base_va, alpha=1.0)
    return pr_rec, va_meta


def _eval_level_disk(lv: str, fold_tags: list[tuple[int, str]], cfg: dict, qm: pd.DataFrame, seeds: int = 1) -> tuple[dict, pd.DataFrame]:
    parts = []
    for fk, tag in fold_tags:
        pr, meta = _fit_pred_from_disk(tag, cfg, seeds=seeds)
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

    print("=== [PHASE 1] Building Low-Memory Disk Cache for L2 5-Fold ===", flush=True)
    l2_tags = []
    for sp in make_splits("L2"):
        tf = time.time()
        tag = f"L2_f{sp.fold}"
        _build_save_cache(tag, sp.train_qids, sp.valid_qids, test_mode=False)
        l2_tags.append((sp.fold, tag))
        print(f"  disk-cached {tag} ({time.time()-tf:.1f}s)", flush=True)

    print(f"\n=== [PHASE 2] Running {len(SEARCH_CONFIGS)} Subprocess-Isolated TabM Trials on L2 5-Fold ===", flush=True)
    res_path = ART / "tune_tabm_v2_results.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else []
    done_ids = {r["id"] for r in results}
    for r in results:
        print(f"  [RESUME] {r['id']:15s} | L2={r['gmean']:.5f} (u={r['u_auc']:.4f}, q={r['q_auc']:.4f}) | W_FMCG={r['w_fmcg']:.5f} | HARD10={r['hard10']:.5f}", flush=True)
    for tid, cfg in SEARCH_CONFIGS:
        if tid in done_ids:
            continue
        tt = time.time()
        try:
            r, _ = _eval_level_disk("L2", l2_tags, cfg, qm, seeds=1)
            comp = 0.50 * r["gmean"] + 0.20 * r["q_auc"] + 0.15 * r["w_fmcg"] + 0.15 * r["hard10"]
            rec = {"id": tid, "comp": comp, "sec": round(time.time() - tt, 1), **r, "cfg": cfg}
            results.append(rec)
            (ART / "tune_tabm_v2_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
            print(
                f"  {tid:15s} ({rec['sec']:5.1f}s) | L2={r['gmean']:.5f} (u={r['u_auc']:.4f}, q={r['q_auc']:.4f}) | "
                f"W_FMCG={r['w_fmcg']:.5f} | tight={r['tight_hi']:.5f} | HARD10={r['hard10']:.5f} | comp={comp:.5f}",
                flush=True,
            )
        except Exception as e:
            print(f"  {tid:15s} FAILED: {e}", flush=True)
            gc.collect()

    results.sort(key=lambda x: x["comp"], reverse=True)
    (ART / "tune_tabm_v2_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("\n=== [PHASE 2 SUMMARY] Top Tuned TabM Configurations ===", flush=True)
    for rank, rec in enumerate(results[:5], 1):
        print(f"  #{rank} {rec['id']:15s} | L2={rec['gmean']:.5f} (u={rec['u_auc']:.4f}, q={rec['q_auc']:.4f}) | W_FMCG={rec['w_fmcg']:.5f} | HARD10={rec['hard10']:.5f}", flush=True)

    # Select Top-2 diverse winners
    selected = [results[0]]
    for rec in results[1:]:
        if rec["cfg"]["num_emb_type"] != results[0]["cfg"]["num_emb_type"] or rec["cfg"]["arch_type"] != results[0]["cfg"]["arch_type"] or rec["cfg"]["d_block"] != results[0]["cfg"]["d_block"]:
            selected.append(rec)
            break
    if len(selected) < 2 and len(results) > 1:
        selected.append(results[1])

    print("\n=== [PHASE 3] Full Multi-Seed Training (L1+L2+L3 [2-seed OOF] + 3-seed Test) for Top-2 TabM ===", flush=True)
    for idx_w, rec in enumerate(selected, 1):
        name = f"tuned_tabm_v2_{idx_w}"
        print(f"  Winner #{idx_w} -> {name} (from {rec['id']}): {rec['cfg']}", flush=True)
        r2, oof2 = _eval_level_disk("L2", l2_tags, rec["cfg"], qm, seeds=2)
        oof2.to_parquet(ART / "oof" / f"{name}__L2.parquet", index=False)
        print(f"    [{name} L2 2-seed] gmean={r2['gmean']:.5f} (u={r2['u_auc']:.5f}, q={r2['q_auc']:.5f}) | W_FMCG={r2['w_fmcg']:.5f} | HARD10={r2['hard10']:.5f}", flush=True)

    l1_tags = []
    for sp in make_splits("L1"):
        tag = f"L1_f{sp.fold}"
        _build_save_cache(tag, sp.train_qids, sp.valid_qids, test_mode=False)
        l1_tags.append((sp.fold, tag))
    for idx_w, rec in enumerate(selected, 1):
        name = f"tuned_tabm_v2_{idx_w}"
        r1, oof1 = _eval_level_disk("L1", l1_tags, rec["cfg"], qm, seeds=2)
        oof1.to_parquet(ART / "oof" / f"{name}__L1.parquet", index=False)
        print(f"    [{name} L1 2-seed] gmean={r1['gmean']:.5f} (u={r1['u_auc']:.5f}, q={r1['q_auc']:.5f}) | W_FMCG={r1['w_fmcg']:.5f}", flush=True)

    l3_tags = []
    for sp in make_splits("L3"):
        tag = f"L3_f{sp.fold}"
        _build_save_cache(tag, sp.train_qids, sp.valid_qids, test_mode=False)
        l3_tags.append((sp.fold, tag))
    for idx_w, rec in enumerate(selected, 1):
        name = f"tuned_tabm_v2_{idx_w}"
        r3, oof3 = _eval_level_disk("L3", l3_tags, rec["cfg"], qm, seeds=2)
        oof3.to_parquet(ART / "oof" / f"{name}__L3.parquet", index=False)
        print(f"    [{name} L3 2-seed] gmean={r3['gmean']:.5f}", flush=True)

    _build_save_cache("TEST", question_meta()["qid"].tolist(), None, test_mode=True)
    for idx_w, rec in enumerate(selected, 1):
        name = f"tuned_tabm_v2_{idx_w}"
        pr_te, meta = _fit_pred_from_disk("TEST", rec["cfg"], seeds=3)
        out = meta.copy()
        out["pred"] = pr_te.astype(np.float32)
        out.to_parquet(ART / f"testpred_{name}.parquet", index=False)
        print(f"    [{name} TEST 3-seed] saved -> testpred_{name}.parquet (mean={pr_te.mean():.4f}, range=[{pr_te.min():.4f}, {pr_te.max():.4f}])", flush=True)

    # Clean up temporary large disk cache files after completion
    for p in CACHE_DIR.glob("*"):
        p.unlink(missing_ok=True)
    print(f"\n=== ALL TABM V2 TUNING COMPLETE ({time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
