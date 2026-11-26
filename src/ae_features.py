"""欠損補完 NN(マスク付きデノイジング・オートエンコーダ)による回答者特徴。

回答者 × (プロファイル 286 項目 + 学習側に見えるブランド回答)の行列を、観測セルをランダムにマスクして復元するよう学習する。
欠損(未回答・無回答)は入力 0 + マスクフラグで表し、復元値で埋める。得られるもの:

  u_ae_k      : 潜在ベクトル(K 次元)。**学習行では自分の回答列をマスクして計算**(leave-one-out)し、検証/テスト行(列が無い)と条件を揃える。
                u_svd は学習行に自分の回答が入ってしまい条件がずれていた(nousvd で外していた)問題への対処。
  x_picat_ae  : 復元した PI_CAT(カテゴリ購入意向、欠損 5%)を設問の picat 対応で引いたもの(欠損が埋まり、他項目から平滑化される)
  x_pscat_ae  : 同 PS_CAT
  x_ae_fill   : 学習行のみ: 自分の回答列をマスクした状態での「その列の復元値」(= 自分の回答の予測)。検証/テスト行では NaN になるので
                特徴としては使えない。診断用に返すが assemble では落とす。

学習は visible_qids の集合ごとに 1 回(キャッシュ)。2,494 行なので CPU で数十秒。
"""
from __future__ import annotations

import hashlib
import os
from functools import lru_cache

import numpy as np
import pandas as pd

from category_map import BRAND_TO_PICAT, CAT_TO_PICAT, _parse
from data import ART, target_matrices
from profile_items import item_matrix

K = int(os.environ.get("AE_K", "24"))
HIDDEN = int(os.environ.get("AE_HIDDEN", "256"))
EPOCHS = int(os.environ.get("AE_EPOCHS", "300"))
MASK_RATE = float(os.environ.get("AE_MASK", "0.3"))
SEEDS = int(os.environ.get("AE_SEEDS", "1"))
CACHE = ART / "ae_cache"


def _inputs(visible_qids: list[str]) -> tuple[pd.DataFrame, list[str]]:
    Z, _ = item_matrix()
    Z = Z.clip(-3, 3)
    _, _, yo = target_matrices()
    Y = yo[visible_qids].reindex(Z.index)
    Y = (Y - Y.mean()) / (Y.std() + 1e-6)
    X = pd.concat([Z, Y.add_prefix("q:")], axis=1)
    return X, list(Z.columns)


class _AE:
    def __init__(self, d_in: int, seed: int):
        import torch
        import torch.nn as nn
        torch.manual_seed(seed)
        self.torch, self.nn = torch, nn
        self.enc = nn.Sequential(nn.Linear(2 * d_in, HIDDEN), nn.GELU(), nn.Dropout(0.1), nn.Linear(HIDDEN, K))
        self.dec = nn.Sequential(nn.Linear(K, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, d_in))

    def forward(self, x, m):
        z = self.enc(self.torch.cat([x * m, m], 1))
        return z, self.dec(z)

    def fit(self, V: np.ndarray, M: np.ndarray, seed: int) -> None:
        torch = self.torch
        g = torch.Generator().manual_seed(seed)
        X = torch.tensor(V, dtype=torch.float32); Mo = torch.tensor(M, dtype=torch.float32)
        params = list(self.enc.parameters()) + list(self.dec.parameters())
        opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
        n = len(X); bs = 128
        for ep in range(EPOCHS):
            self.enc.train(); self.dec.train()
            perm = torch.randperm(n, generator=g)
            for i in range(0, n, bs):
                idx = perm[i:i + bs]; x = X[idx]; mo = Mo[idx]
                drop = (torch.rand(x.shape, generator=g) < MASK_RATE).float() * mo     # 観測セルの一部を隠す
                m_in = mo * (1 - drop)
                _, rec = self.forward(x, m_in)
                err = (rec - x) ** 2
                loss = (err * drop).sum() / drop.sum().clamp(min=1) + 0.1 * (err * m_in).sum() / m_in.sum().clamp(min=1)
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
        self.enc.eval(); self.dec.eval()

    def encode(self, V: np.ndarray, M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        torch = self.torch
        with torch.no_grad():
            z, rec = self.forward(torch.tensor(V, dtype=torch.float32), torch.tensor(M, dtype=torch.float32))
        return z.numpy(), rec.numpy()


@lru_cache(maxsize=None)
def ae_outputs(visible_key: tuple[str, ...]) -> dict:
    """visible_qids → {"index", "z_full" (n×K), "z_loo" {qid: n×K}, "rec_full" (n×D profile), "fill" {qid: n}}。ディスクにもキャッシュ"""
    visible = list(visible_key)
    h = hashlib.md5(("|".join(visible) + f"|K{K}|E{EPOCHS}|S{SEEDS}|v2" + ("" if (MASK_RATE, HIDDEN) == (0.3, 256) else f"|M{MASK_RATE}|H{HIDDEN}")).encode()).hexdigest()[:12]
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"ae_{h}.npz"
    X, prof_cols = _inputs(visible)
    cols = list(X.columns)
    if not f.exists():
        # lightgbm と同一プロセスで torch を動かすと libomp 二重ロードで segfault するため、学習は別プロセスで行う
        import subprocess, sys, tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as t:
            t.write("\n".join(visible)); tpath = t.name
        subprocess.run([sys.executable, os.path.abspath(__file__), "train", tpath, str(f)], check=True, cwd=os.path.dirname(os.path.abspath(__file__)))
        os.unlink(tpath)
    if f.exists():
        d = np.load(f, allow_pickle=True)
        ZL, FL, RL, ZC, RC = d["z_loo"], d["fill"], d["rec_loo"], d["z_cat"], d["rec_cat"]   # npz の要素アクセスは毎回デコンプレスするので 1 回だけ
        cats = [str(c) for c in d["cats"]]
        return {"index": X.index, "z_full": d["z_full"], "rec_prof": d["rec_prof"], "prof_cols": prof_cols,
                "pp_cols": [prof_cols[i] for i in d["pp"]],
                "z_loo": {q: ZL[i] for i, q in enumerate(visible)}, "fill": {q: FL[i] for i, q in enumerate(visible)},
                "rec_loo": {q: RL[i] for i, q in enumerate(visible)},
                "z_cat": {c: ZC[i] for i, c in enumerate(cats)}, "rec_cat": {c: RC[i] for i, c in enumerate(cats)}}
    raise RuntimeError("AE キャッシュの作成に失敗")


def _train_to(visible: list[str], f) -> None:
    from data import question_meta
    X, prof_cols = _inputs(visible)
    cols = list(X.columns)
    pp = [i for i, c in enumerate(prof_cols) if c.startswith("PI_") or c.startswith("PS_")]      # 復元を保存する項目(PI_CAT/PS_CAT)
    V = X.fillna(0.0).values.astype(np.float32); Mo = X.notna().values.astype(np.float32)
    meta = question_meta().set_index("qid")
    cats = sorted(set(meta.loc[visible, "category"].astype(str)))
    qpos = {q: cols.index("q:" + q) for q in visible}
    n = len(X)
    z_full = np.zeros((n, K * SEEDS), np.float32); rec_prof = np.zeros((n, len(prof_cols)), np.float32)
    z_loo = np.zeros((len(visible), n, K * SEEDS), np.float32); fill = np.zeros((len(visible), n), np.float32)
    rec_loo = np.zeros((len(visible), n, len(pp)), np.float32)
    z_cat = np.zeros((len(cats), n, K * SEEDS), np.float32); rec_cat = np.zeros((len(cats), n, len(pp)), np.float32)
    for s in range(SEEDS):
        ae = _AE(V.shape[1], seed=s); ae.fit(V, Mo, seed=s)
        z, rec = ae.encode(V, Mo)
        z_full[:, s * K:(s + 1) * K] = z; rec_prof += rec[:, :len(prof_cols)] / SEEDS
        for i, q in enumerate(visible):                       # 自分の回答列だけマスク(学習行・通常)
            m2 = Mo.copy(); m2[:, qpos[q]] = 0.0
            zq, recq = ae.encode(V, m2)
            z_loo[i, :, s * K:(s + 1) * K] = zq; fill[i] += recq[:, qpos[q]] / SEEDS; rec_loo[i] += recq[:, pp] / SEEDS
        for i, c in enumerate(cats):                          # 同カテゴリの全列をマスク(学習行・xcat = 未知カテゴリ条件の模擬)
            m2 = Mo.copy()
            for q in visible:
                if str(meta.loc[q, "category"]) == c:
                    m2[:, qpos[q]] = 0.0
            zc, recc = ae.encode(V, m2)
            z_cat[i, :, s * K:(s + 1) * K] = zc; rec_cat[i] += recc[:, pp] / SEEDS
    np.savez_compressed(f, z_full=z_full, z_loo=z_loo, rec_prof=rec_prof, fill=fill, rec_loo=rec_loo, z_cat=z_cat, rec_cat=rec_cat,
                        cats=np.array(cats), pp=np.array(pp))


def _picat_of(m, has_pc: bool) -> list[int]:
    pc = _parse(m.picat) if has_pc else None
    if pc is None:
        pc = BRAND_TO_PICAT.get(m.brand_name, CAT_TO_PICAT.get(m.category, []))
    return pc


def ae_features(pairs: pd.DataFrame, qinfo: pd.DataFrame, visible_qids: list[str], xcat: bool = False) -> pd.DataFrame:
    """pairs: (SampleID, qid)。qinfo: index=qid。返り値: pairs と同じ行順の (SampleID, qid, u_ae_*, x_picat_ae, x_pscat_ae, x_ae_fill)。
    学習行(qid が visible): 通常は自分の回答列をマスクした出力、xcat=True なら同カテゴリの全列をマスクした出力(未知カテゴリ条件と揃える)。
    検証/テスト行(qid が visible でない): 全可視列からの出力。"""
    from data import question_meta
    out = ae_outputs(tuple(visible_qids))
    idx = pd.Index(out["index"]); pos = idx.get_indexer(pairs["SampleID"].values)
    assert (pos >= 0).all()
    F = pairs[["SampleID", "qid"]].copy().reset_index(drop=True)
    qv = F["qid"].values
    meta = question_meta().set_index("qid")
    Zf = out["z_full"][pos].copy()
    pp_cols = out["pp_cols"]; ppi = {c: i for i, c in enumerate(pp_cols)}
    R = pd.DataFrame(out["rec_prof"], index=idx, columns=out["prof_cols"])[pp_cols].values[pos].copy()   # 行ごとの PI/PS 復元
    fill = np.full(len(F), np.nan, np.float32)
    for q in out["z_loo"]:
        sel = np.where(qv == q)[0]
        if not len(sel):
            continue
        if xcat:
            c = str(meta.loc[q, "category"])
            Zf[sel] = out["z_cat"][c][pos[sel]]; R[sel] = out["rec_cat"][c][pos[sel]]
        else:
            Zf[sel] = out["z_loo"][q][pos[sel]]; R[sel] = out["rec_loo"][q][pos[sel]]
        fill[sel] = out["fill"][q][pos[sel]]
    for k in range(Zf.shape[1]):
        F[f"u_ae{k}"] = Zf[:, k]
    F["x_ae_fill"] = fill
    has_pc = "picat" in qinfo.columns
    xp = np.full(len(F), np.nan, np.float32); xs = np.full(len(F), np.nan, np.float32)
    for q, m in qinfo.reset_index().rename(columns={"index": "qid"}).set_index("qid", drop=False).iterrows():
        sel = np.where(qv == q)[0]
        if not len(sel):
            continue
        pc = _picat_of(m, has_pc)
        if pc:
            xp[sel] = R[sel][:, [ppi[f"PI_{i:02d}"] for i in pc]].mean(1)
            xs[sel] = R[sel][:, [ppi[f"PS_{i:02d}"] for i in pc]].mean(1)
    F["x_picat_ae"] = xp; F["x_pscat_ae"] = xs
    return F


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        _train_to(open(sys.argv[2]).read().split("\n"), sys.argv[3]); sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "precompute":   # 全 fold + 全学習設問のキャッシュを前もって作る(model_lgb からの fork を避ける)
        from data import question_meta
        from folds import splits
        sets = [tuple(sp.train_qids) for lv in os.environ.get("AE_LEVELS", "L1,L2,L3").split(",") for sp in splits(lv)] + [tuple(question_meta()["qid"].tolist())]
        for i, vis in enumerate(sets):
            ae_outputs(vis); print(f"{i + 1}/{len(sets)} 完了", flush=True)
        sys.exit(0)
    # 診断: 補完精度(自分の回答列をマスクした復元値 vs 実際の回答)と、u_svd との比較
    import time
    from data import question_meta
    from sklearn.metrics import roc_auc_score
    meta = question_meta().set_index("qid"); _, ybin, yo = target_matrices()
    vis = list(yo.columns)
    t = time.time(); out = ae_outputs(tuple(vis)); print(f"学習+LOO 推論 {time.time() - t:.0f}s  K={K} seeds={SEEDS}")
    aucs = []
    for q in vis:
        y = ybin[q].reindex(out["index"]); m = y.notna()
        if y[m].nunique() > 1:
            aucs.append(roc_auc_score(y[m], out["fill"][q][m.values]))
    print(f"自分の回答列をマスクした補完値の設問内 AUC: 平均 {np.mean(aucs):.4f}  中央値 {np.median(aucs):.4f}  (n={len(aucs)})")
    Z, _ = item_matrix(); rec = pd.DataFrame(out["rec_prof"], index=out["index"], columns=out["prof_cols"])
    r = [np.corrcoef(Z[c].fillna(0), rec[c])[0, 1] for c in out["prof_cols"] if Z[c].std() > 0]
    print(f"プロファイル項目の復元相関: 平均 {np.nanmean(r):.3f}")
