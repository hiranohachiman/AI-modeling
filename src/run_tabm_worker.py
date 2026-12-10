"""完全サブプロセス分離 TabM ワーカー (Metal/MPS メモリリーク 100% 解消用).

1 fold × 1 seed 実行が終わってプロセスが終了した瞬間に macOS が MPS/Metal バッファを 100% 回収するため、
16GB Mac でも何試行・何 fold 回しても絶対にメモリアウトしない。
"""
from __future__ import annotations

import argparse
import json
import os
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

import torch
import numpy as np
import pandas as pd
from pytabkit import TabM_D_Classifier

from data import ART
from model_lgb import recenter

CACHE_DIR = ART / "cache" / "tabm_v2"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cfg_json", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out_npy", required=True)
    args = ap.parse_args()

    cfg = json.loads(args.cfg_json)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    z = np.load(CACHE_DIR / f"{args.tag}.npz")
    Atr, ytr, Ava = z["Atr"], z["ytr"], z["Ava"]
    va_meta = pd.read_parquet(CACHE_DIR / f"{args.tag}_meta.parquet")
    base_va = pd.read_parquet(CACHE_DIR / f"{args.tag}_base.parquet")["base"]

    m = TabM_D_Classifier(
        device=dev, random_state=args.seed, n_cv=1, n_refit=0, val_fraction=0.10,
        n_threads=4, verbosity=0, allow_amp=False, gradient_clipping_norm=2.0, **cfg,
    )
    m.fit(Atr, ytr)
    outs = []
    for i in range(0, len(Ava), 40000):
        outs.append(m.predict_proba(Ava[i:i + 40000])[:, 1])
    pr = np.concatenate(outs).astype(np.float64)
    pr_rec = recenter(np.clip(pr, 1e-4, 1.0 - 1e-4), va_meta["qid"], base_va, alpha=1.0)
    np.save(args.out_npy, pr_rec.astype(np.float32))


if __name__ == "__main__":
    main()
