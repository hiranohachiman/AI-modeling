"""TabM / RealMLP 本格ハイパラ探索 & Top-2 自動フル学習ランナー (src/tune_tabm.py).

従来の s7_tabm は pytabkit デフォルト (d_block=512, n_blocks=3, dropout=0.1, wd=3e-4, n_epochs=15) で
既知 L1 は単独最高 (0.86745) だったが未知 L2 (0.75673) で過適合していた。
そこで L2 5-fold キャッシュ上で強正則化・適正容量領域 (dropout 0.25〜0.50, wd 5e-3〜5e-2, d_block 128〜256,
n_blocks 2〜3, n_epochs 5〜12, num_emb_type none/pwl, arch_type tabm-mini/tabm, RealMLP 含む) を 10 試行探索し、
上位 2 構成を全 L1/L2/L3 (2-seed OOF) + 3-seed Test までフル学習・保存する!
  -> 出力名: tuned_tabm_1, tuned_tabm_2
"""
from __future__ import annotations

import gc
import json
import os
import time
import warnings

warnings.filterwarnings("ignore")

os.environ["CAT_SCALE"] = "sem"
os.environ["SCALE_FIX"] = "1"
os.environ["CAL_QTYPE_FIX"] = "1"
os.environ["BRAND_ATTR_FILE"] = "brand_attributes_v2.csv"
os.environ["LLM_RATE_COL"] = "llm_rate_fs_v2"
os.environ["LLM_VAR"] = "1"
os.environ["STY_MODE"] = "half"
os.environ["AE_K"] = "16"

import torch  # noqa: F401
import numpy as np
import pandas as pd
from pytabkit import RealMLP_TD_Classifier, TabM_D_Classifier

from category_map import picat_tightness
from data import ART, CFG, FILES, question_meta
from features import build_long
from folds import splits as make_splits
from model_lgb import assemble, base_rates, build_train, fix_rel_reference, recenter, train_qinfo
from slice_eval import evaluate_oof_slices

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
CAT_COLS = ("q_type", "q_category")
S8_EXTRAS = (
    "ae", "cmtarg", "fam", "indiv", "indiv2", "indiv2c", "inv", "lsim",
    "notype", "nousvd", "p2emb", "prof", "pscat", "relfix", "scitem", "sty", "tight", "uhalf",
)

SEARCH_CONFIGS: list[tuple[str, dict]] = [
    # 0. Mildly regularized baseline (d_block=256, drop=0.25, wd=5e-3, ep=10)
    ("M00_d256_dr25", dict(kind="tabm", arch_type="tabm-mini", tabm_k=16, d_block=256, n_blocks=2, dropout=0.25, weight_decay=5e-3, lr=1.5e-3, n_epochs=10, batch_size=2048, num_emb_type="none")),
    # 1. Strong dropout (0.40) + strong WD (2e-2) + compact d_block=192, n_blocks=2
    ("M01_dr40_wd2e2",dict(kind="tabm", arch_type="tabm-mini", tabm_k=16, d_block=192, n_blocks=2, dropout=0.40, weight_decay=2e-2, lr=1.5e-3, n_epochs=8,  batch_size=2048, num_emb_type="none")),
    # 2. Very strong reg (drop=0.45, wd=4e-2) + d_block=128 + k=32 ensemble heads!
    ("M02_k32_dr45",  dict(kind="tabm", arch_type="tabm-mini", tabm_k=32, d_block=128, n_blocks=2, dropout=0.45, weight_decay=4e-2, lr=2.0e-3, n_epochs=8,  batch_size=2048, num_emb_type="none")),
    # 3. Short epochs (5 ep, early-stop equivalent!) + drop=0.35 + wd=1e-2 + d_block=256
    ("M03_ep5_dr35",  dict(kind="tabm", arch_type="tabm-mini", tabm_k=16, d_block=256, n_blocks=2, dropout=0.35, weight_decay=1e-2, lr=2.0e-3, n_epochs=5,  batch_size=2048, num_emb_type="none")),
    # 4. Piecewise Linear numerical embeddings (pwl) + strong reg (drop=0.40, wd=2e-2)
    ("M04_pwl_dr40",  dict(kind="tabm", arch_type="tabm-mini", tabm_k=16, d_block=192, n_blocks=2, dropout=0.40, weight_decay=2e-2, lr=1.2e-3, n_epochs=7,  batch_size=2048, num_emb_type="pwl", num_emb_n_bins=24)),
    # 5. Full TabM (not mini) + drop=0.40 + wd=3e-2 + d_block=192
    ("M05_full_dr40", dict(kind="tabm", arch_type="tabm",      tabm_k=16, d_block=192, n_blocks=2, dropout=0.40, weight_decay=3e-2, lr=1.2e-3, n_epochs=7,  batch_size=2048, num_emb_type="none")),
    # 6. 3 blocks deeper + heavy drop=0.50 + wd=3e-2 + lr=1e-3
    ("M06_3blk_dr50", dict(kind="tabm", arch_type="tabm-mini", tabm_k=24, d_block=192, n_blocks=3, dropout=0.50, weight_decay=3e-2, lr=1.0e-3, n_epochs=8,  batch_size=2048, num_emb_type="none")),
    # 7. RealMLP (orthogonal tabular NN architecture from pytabkit!) ep=8, batch=2048
    ("M07_realmlp8",  dict(kind="realmlp", n_epochs=8,  batch_size=2048, hidden_width=256, n_hidden_layers=3)),
    # 8. RealMLP compact (hidden_width=160, 2 layers, ep=6 -> strong generalization on L2!)
    ("M08_realmlp6c", dict(kind="realmlp", n_epochs=6,  batch_size=2048, hidden_width=160, n_hidden_layers=2)),
    # 9. Ultra-clean TabM: k=32, d_block=256, n_blocks=2, drop=0.45, wd=2e-2, ep=6, batch=4096
    ("M09_k32_ep6",   dict(kind="tabm", arch_type="tabm-mini", tabm_k=32, d_block=256, n_blocks=2, dropout=0.45, weight_decay=2e-2, lr=2.5e-3, n_epochs=6,  batch_size=4096, num_emb_type="none")),
]


def _prep_cache(train_qids: list[str], valid_qids: list[str] | None, test_mode: bool = False) -> dict:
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

    return {
        "Atr": _enc(Xtr), "ytr": tr["y"].values.astype(int),
        "Ava": _enc(Xva),
        "va_meta": va[["RowID", "SampleID", "qid"]].copy() if test_mode else va[["SampleID", "qid", "y"]].copy(),
        "base_va": base_va,
    }


def _fit_pred_one(cache: dict, cfg: dict, seeds: int = 1) -> np.ndarray:
    pr_ens = np.zeros(len(cache["Ava"]), dtype=np.float64)
    kind = cfg["kind"]
    for s in range(seeds):
        seed = 200 + s * 53
        if kind == "tabm":
            kw = {k: v for k, v in cfg.items() if k != "kind"}
            m = TabM_D_Classifier(
                device=DEVICE, random_state=seed, n_cv=1, n_refit=0, val_fraction=0.0,
                n_threads=4, verbosity=0, allow_amp=False, gradient_clipping_norm=2.0, **kw,
            )
        else:
            kw = {k: v for k, v in cfg.items() if k != "kind"}
            m = RealMLP_TD_Classifier(
                device=DEVICE, random_state=seed, n_cv=1, n_refit=0, val_fraction=0.0,
                n_threads=4, verbosity=0, **kw,
            )
        m.fit(cache["Atr"], cache["ytr"])
        # Chunked predict to keep MPS memory low
        outs = []
        for i in range(0, len(cache["Ava"]), 50000):
            outs.append(m.predict_proba(cache["Ava"][i:i + 50000])[:, 1])
        pr_ens += np.concatenate(outs) / seeds
        del m
        gc.collect()
        if DEVICE == "mps":
            torch.mps.empty_cache()
    return recenter(np.clip(pr_ens, 1e-4, 1.0 - 1e-4), cache["va_meta"]["qid"], cache["base_va"], alpha=1.0)


def _eval_caches(caches: list[tuple[int, dict]], cfg: dict, qm: pd.DataFrame, seeds: int = 1) -> tuple[dict, pd.DataFrame]:
    parts = []
    for fk, cache in caches:
        pr = _fit_pred_one(cache, cfg, seeds=seeds)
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

    print("=== [PHASE 1] Building Reusable L2 5-Fold Cache for TabM/RealMLP Tuning ===", flush=True)
    l2_caches = []
    for sp in make_splits("L2"):
        tf = time.time()
        l2_caches.append((sp.fold, _prep_cache(sp.train_qids, sp.valid_qids, test_mode=False)))
        print(f"  cached L2 fold{sp.fold} ({time.time()-tf:.1f}s)", flush=True)

    print(f"\n=== [PHASE 2] Running {len(SEARCH_CONFIGS)} TabM/RealMLP Hyperparameter Trials on L2 5-Fold ===", flush=True)
    results = []
    for tid, cfg in SEARCH_CONFIGS:
        tt = time.time()
        try:
            r, _ = _eval_caches(l2_caches, cfg, qm, seeds=1)
            comp = 0.50 * r["gmean"] + 0.20 * r["q_auc"] + 0.15 * r["w_fmcg"] + 0.15 * r["hard10"]
            rec = {"id": tid, "comp": comp, "sec": round(time.time() - tt, 1), **r, "cfg": cfg}
            results.append(rec)
            print(
                f"  {tid:15s} ({rec['sec']:5.1f}s) | L2={r['gmean']:.5f} (u={r['u_auc']:.4f}, q={r['q_auc']:.4f}) | "
                f"W_FMCG={r['w_fmcg']:.5f} | tight={r['tight_hi']:.5f} | HARD10={r['hard10']:.5f} | comp={comp:.5f}",
                flush=True,
            )
        except Exception as e:
            print(f"  {tid:15s} FAILED: {e}", flush=True)

    results.sort(key=lambda x: x["comp"], reverse=True)
    (ART / "tune_tabm_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("\n=== [PHASE 2 SUMMARY] Top 5 Tuned TabM/RealMLP Configurations ===", flush=True)
    for rank, rec in enumerate(results[:5], 1):
        print(f"  #{rank} {rec['id']:15s} | L2={rec['gmean']:.5f} (q={rec['q_auc']:.4f}) | W_FMCG={rec['w_fmcg']:.5f} | HARD10={rec['hard10']:.5f}", flush=True)

    # Select Top-2 diverse winners (prefer 1 best TabM + 1 best other kind/arch)
    selected = [results[0]]
    for rec in results[1:]:
        if rec["cfg"]["kind"] != results[0]["cfg"]["kind"] or rec["cfg"].get("num_emb_type") != results[0]["cfg"].get("num_emb_type"):
            selected.append(rec)
            break
    if len(selected) < 2:
        selected.append(results[1])

    print("\n=== [PHASE 3] Full Multi-Seed Training (L1+L2+L3 [2-seed OOF] + 3-seed Test) for Top-2 TabM/RealMLP ===", flush=True)
    for idx_w, rec in enumerate(selected, 1):
        name = f"tuned_tabm_{idx_w}"
        print(f"  Winner #{idx_w} -> {name} (from {rec['id']}): {rec['cfg']}", flush=True)
        r2, oof2 = _eval_caches(l2_caches, rec["cfg"], qm, seeds=2)
        oof2.to_parquet(ART / "oof" / f"{name}__L2.parquet", index=False)
        print(f"    [{name} L2 2-seed] gmean={r2['gmean']:.5f} (u={r2['u_auc']:.5f}, q={r2['q_auc']:.5f}) | W_FMCG={r2['w_fmcg']:.5f} | HARD10={r2['hard10']:.5f}", flush=True)
    del l2_caches

    l1_caches = [(sp.fold, _prep_cache(sp.train_qids, sp.valid_qids, test_mode=False)) for sp in make_splits("L1")]
    for idx_w, rec in enumerate(selected, 1):
        name = f"tuned_tabm_{idx_w}"
        r1, oof1 = _eval_caches(l1_caches, rec["cfg"], qm, seeds=2)
        oof1.to_parquet(ART / "oof" / f"{name}__L1.parquet", index=False)
        print(f"    [{name} L1 2-seed] gmean={r1['gmean']:.5f} (u={r1['u_auc']:.5f}, q={r1['q_auc']:.5f}) | W_FMCG={r1['w_fmcg']:.5f}", flush=True)
    del l1_caches

    l3_caches = [(sp.fold, _prep_cache(sp.train_qids, sp.valid_qids, test_mode=False)) for sp in make_splits("L3")]
    for idx_w, rec in enumerate(selected, 1):
        name = f"tuned_tabm_{idx_w}"
        r3, oof3 = _eval_caches(l3_caches, rec["cfg"], qm, seeds=2)
        oof3.to_parquet(ART / "oof" / f"{name}__L3.parquet", index=False)
        print(f"    [{name} L3 2-seed] gmean={r3['gmean']:.5f}", flush=True)
    del l3_caches

    all_qids = question_meta()["qid"].tolist()
    te_cache = _prep_cache(all_qids, None, test_mode=True)
    for idx_w, rec in enumerate(selected, 1):
        name = f"tuned_tabm_{idx_w}"
        pr_te = _fit_pred_one(te_cache, rec["cfg"], seeds=3)
        out = te_cache["va_meta"].copy()
        out["pred"] = pr_te.astype(np.float32)
        out.to_parquet(ART / f"testpred_{name}.parquet", index=False)
        print(f"    [{name} TEST 3-seed] saved -> testpred_{name}.parquet (mean={pr_te.mean():.4f}, range=[{pr_te.min():.4f}, {pr_te.max():.4f}])", flush=True)

    print(f"\n=== ALL TABM/REALMLP TUNING COMPLETE ({time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
