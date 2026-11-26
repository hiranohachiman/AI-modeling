"""Google TabFM v1.0.0(表形式基盤モデル、in-context 推論)を別環境で動かすためのランナー。

TabFM は Python>=3.11 を要求し、本体パイプライン(3.10)とは同居できないので、model_lgb.TabNNModel(kind="tabfm") が
行列を npy に書き出し、このスクリプトを ~/.venvs/tabfm/bin/python で subprocess 実行して予測を受け取る。

  python tabfm_runner.py --xtr X.npy --ytr y.npy --xte T.npy --out P.npy --ctx 1000 --n_est 4 --device mps

MPS は torch 2.9 系で動作(2.15 では MPSNDArray の例外で落ちる)。文脈 1000 行・2 推定器で 1000 行/約 30 秒。
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xtr", required=True); ap.add_argument("--ytr", required=True)
    ap.add_argument("--xte", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=1000, help="推定器ごとの文脈行数(max_num_rows)")
    ap.add_argument("--n_est", type=int, default=4)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--chunk", type=int, default=2000, help="一度に推論するテスト行数")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import torch
    from tabfm import TabFMClassifier, tabfm_v1_0_0_pytorch as T

    t0 = time.time()
    model = T.load(device=a.device)
    Xtr, ytr, Xte = np.load(a.xtr), np.load(a.ytr), np.load(a.xte)
    cols = [f"f{i}" for i in range(Xtr.shape[1])]
    clf = TabFMClassifier(model=model, n_estimators=a.n_est, max_num_rows=a.ctx, random_state=a.seed, batch_size=1)
    clf.fit(pd.DataFrame(Xtr, columns=cols), ytr.astype(int))
    print(f"tabfm: load+fit {time.time() - t0:.0f}s  context pool {len(Xtr)} rows, ctx={a.ctx}, n_est={a.n_est}", flush=True)
    out = np.empty(len(Xte), dtype=np.float32)
    t1 = time.time()
    for i in range(0, len(Xte), a.chunk):
        p = clf.predict_proba(pd.DataFrame(Xte[i:i + a.chunk], columns=cols))
        out[i:i + a.chunk] = p[:, 1]
        if (i // a.chunk) % 10 == 0:
            done = min(i + a.chunk, len(Xte))
            print(f"tabfm: {done}/{len(Xte)} rows  {time.time() - t1:.0f}s", flush=True)
    np.save(a.out, out)
    print(f"tabfm: predict {len(Xte)} rows {time.time() - t1:.0f}s", flush=True)


if __name__ == "__main__":
    main()
