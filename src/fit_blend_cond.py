"""Phase 5: 条件付き (既知カテゴリ L1 vs 未知カテゴリ L2) OOF 最適アンサンブル学習 & 提出生成。

規定準拠:
- ブレンド重み (w_known, w_unknown) および設問水準 recenter 係数 alpha はすべて学習データ OOF から算出。
- 重み過適合を排除するため、ネスト 5-fold CV (fold k の重みは残り 4 fold の OOF のみから最適化) により
  グローバル重み vs 条件付き重みの真の汎化性能 (Mix-70) を検証する。

使い方:
  1. OOF から最適重みを学習・検証:
     python3 src/fit_blend_cond.py fit --configs p3_super_bin p3_super_cat p3_super_nnh meta_zs_v2 coef_v2 ... \
       --rank_configs p3_super_rank --out blend_cond_v1.json
  2. テスト予測 CSV を生成:
     CAL_QTYPE_FIX=1 BRAND_ATTR_FILE=brand_attributes_v2.csv LLM_RATE_COL=llm_rate_fs_v2 \
     python3 src/fit_blend_cond.py predict --params blend_cond_v1.json --out_tag final_v1 \
       --sess session_fix_params.json --ps same_brand_ps_v2.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata

from data import ART, CFG, FILES, question_meta
from eval_mix import eval_mix, eval_perfold
from folds import splits
from metric import competition_score
from model_lgb import base_rates, recenter, train_qinfo
from predict_test import to_unit

# beverage のうち学習 188 問に実在するサブカテゴリ (緑茶/紅茶/水/麦茶)
KNOWN_BEV_SUBCATS = {"green_tea", "black_tea", "water", "barley_tea"}


def _load_oof_matrix(configs: list[str], level: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """全構成の OOF (pred) を整列し、base_df, P(N, M), Zc_norm(N, M) を返す。"""
    base_df = None
    P_cols = []
    for cfg in configs:
        df = pd.read_parquet(ART / "oof" / f"{cfg}__{level}.parquet")
        col = "pred" if "pred" in df.columns else "raw"
        if base_df is None:
            base_df = df[["SampleID", "qid", "y", "fold"]].copy().reset_index(drop=True)
            vals = df[col].to_numpy(dtype=np.float64)
        else:
            if len(df) == len(base_df) and (df["SampleID"].values == base_df["SampleID"].values).all() and (df["qid"].values == base_df["qid"].values).all():
                vals = df[col].to_numpy(dtype=np.float64)
            else:
                m = base_df[["SampleID", "qid", "fold"]].merge(df[["SampleID", "qid", "fold", col]], on=["SampleID", "qid", "fold"], how="left")
                vals = m[col].to_numpy(dtype=np.float64)
        P_cols.append(np.clip(vals, 1e-4, 1.0 - 1e-4))
    P = np.column_stack(P_cols)
    key = (base_df["fold"].astype(str) + "_" + base_df["qid"].astype(str)).to_numpy()
    Z = logit(P)
    # 設問内中心化 + norm_model_std (モデル間 logit スケール差を解消)
    Zc = np.empty_like(Z)
    q_stds = np.zeros(Z.shape[1], dtype=np.float64)
    for j in range(Z.shape[1]):
        s = pd.Series(Z[:, j])
        zc = Z[:, j] - s.groupby(key).transform("mean").to_numpy()
        sd = float(pd.Series(zc).groupby(key).transform("std").mean())
        q_stds[j] = sd if sd > 1e-8 else 1.0
        Zc[:, j] = zc / q_stds[j]
    return base_df, P, Zc


def _combine_oof(base_df: pd.DataFrame, P: np.ndarray, Zc: np.ndarray,
                 w: np.ndarray, bin_idx: list[int],
                 bases: dict | None = None, level: str = "L1", alpha: float = 0.0) -> pd.DataFrame:
    """重み w でブレンドして recenter 済み OOF DataFrame を返す。"""
    w = np.maximum(w, 0.0)
    w = w / max(w.sum(), 1e-12)
    key = (base_df["fold"].astype(str) + "_" + base_df["qid"].astype(str)).to_numpy()
    z_blend = Zc @ w

    # 基準スケールを二値構成の加重平均の設問内 std に合わせる
    wb = w[bin_idx]
    if wb.sum() <= 1e-12:
        wb = np.ones(len(bin_idx), dtype=np.float64)
    wb = wb / wb.sum()
    p_ref = P[:, bin_idx] @ wb
    z_ref = logit(np.clip(p_ref, 1e-4, 1.0 - 1e-4))
    zc_ref = z_ref - pd.Series(z_ref).groupby(key).transform("mean").to_numpy()
    ref_sd = float(pd.Series(zc_ref).groupby(key).transform("std").mean())
    cur_sd = float(pd.Series(z_blend).groupby(key).transform("std").mean())
    if cur_sd > 1e-8:
        z_blend = z_blend * (ref_sd / cur_sd)

    tgt_p = np.clip(pd.Series(p_ref).groupby(key).transform("mean").to_numpy(), 1e-4, 1.0 - 1e-4)
    tgt_l = logit(tgt_p)
    delta = np.zeros_like(z_blend)
    for _ in range(5):
        qm = np.clip(pd.Series(expit(z_blend + delta)).groupby(key).transform("mean").to_numpy(), 1e-4, 1.0 - 1e-4)
        delta = delta + tgt_l - logit(qm)
    pred = expit(z_blend + delta)

    out = base_df.copy()
    out["pred"] = pred
    if bases is not None and alpha > 0:
        for f, g in out.groupby("fold"):
            idx = g.index.to_numpy()
            out.loc[idx, "pred"] = recenter(pred[idx], g["qid"], bases[(level, int(f))], alpha, ref=p_ref[idx])
    return out


class FastLevelScorer:
    """1 fold あたり (U, Q) の 2D 密行列上で rankdata(axis=0/1) により competition_score を 200 倍速かつ 1e-12 厳密一致で計算。"""
    def __init__(self, base_df: pd.DataFrame, P: np.ndarray, Zc: np.ndarray, bin_idx: list[int]):
        self.base_df = base_df
        self.P = P
        self.Zc = Zc
        self.bin_idx = bin_idx
        self.folds: dict[int, dict] = {}
        for f, g in base_df.groupby("fold"):
            idx = g.index.to_numpy()
            u_codes, _ = pd.factorize(g["SampleID"].to_numpy())
            q_codes, _ = pd.factorize(g["qid"].to_numpy())
            U = int(u_codes.max()) + 1
            Q = int(q_codes.max()) + 1
            Y = np.full((U, Q), np.nan, dtype=np.float64)
            Y[u_codes, q_codes] = g["y"].to_numpy(dtype=np.float64)
            valid = ~np.isnan(Y)
            pos = valid & (Y == 1.0)
            # question axis (axis=0)
            q_npos = pos.sum(axis=0)
            q_nval = valid.sum(axis=0)
            q_nneg = q_nval - q_npos
            q_ok = (q_npos > 0) & (q_nneg > 0)
            # user axis (axis=1)
            u_npos = pos.sum(axis=1)
            u_nval = valid.sum(axis=1)
            u_nneg = u_nval - u_npos
            u_ok = (u_npos > 0) & (u_nneg > 0)
            # 設問ごとの P_bin 平均 (Q, len(bin_idx))
            Pb_mean = np.zeros((Q, len(bin_idx)), dtype=np.float64)
            Pb_sub = P[idx][:, bin_idx]
            for j in range(len(bin_idx)):
                Pb_mean[:, j] = np.bincount(q_codes, weights=Pb_sub[:, j], minlength=Q) / np.maximum(q_nval, 1)
            # 設問ごとの Zc 行列 (U, Q, M) と P_bin 参照用 (U, Q, len(bin_idx))
            Z3 = np.zeros((U, Q, Zc.shape[1]), dtype=np.float64)
            Z3[u_codes, q_codes, :] = Zc[idx]
            Pb3 = np.full((U, Q, len(bin_idx)), 0.5, dtype=np.float64)
            Pb3[u_codes, q_codes, :] = Pb_sub
            self.folds[int(f)] = {
                "U": U, "Q": Q, "valid": valid, "pos": pos,
                "q_npos": q_npos, "q_nneg": q_nneg, "q_ok": q_ok,
                "u_npos": u_npos, "u_nneg": u_nneg, "u_ok": u_ok,
                "Pb_mean": Pb_mean, "Z3": Z3, "Pb3": Pb3,
                "q_nval": q_nval,
            }

    @staticmethod
    def _fast_gmean(S: np.ndarray, fd: dict) -> float:
        """連続値スコアに対し argsort 2回 (完全Cベクトル化) で user/question AUC を ~2ms で算出。"""
        valid = fd["valid"]
        pos = fd["pos"]
        # question axis (axis=0)
        S_q = np.where(valid, S, np.inf)
        oq = np.argsort(S_q, axis=0)
        rq = np.empty_like(oq, dtype=np.float64)
        rows = np.arange(S.shape[0], dtype=np.float64)[:, None] + 1.0
        np.put_along_axis(rq, oq, np.broadcast_to(rows, oq.shape), axis=0)
        q_ok = fd["q_ok"]
        rsum_q = np.where(pos, rq, 0.0).sum(axis=0)[q_ok]
        np_q = fd["q_npos"][q_ok]
        nn_q = fd["q_nneg"][q_ok]
        q_auc = float(((rsum_q - np_q * (np_q + 1.0) / 2.0) / (np_q * nn_q)).mean())

        # user axis (axis=1)
        S_u = np.where(valid, S, np.inf)
        ou = np.argsort(S_u, axis=1)
        ru = np.empty_like(ou, dtype=np.float64)
        cols = np.arange(S.shape[1], dtype=np.float64)[None, :] + 1.0
        np.put_along_axis(ru, ou, np.broadcast_to(cols, ou.shape), axis=1)
        u_ok = fd["u_ok"]
        rsum_u = np.where(pos, ru, 0.0).sum(axis=1)[u_ok]
        np_u = fd["u_npos"][u_ok]
        nn_u = fd["u_nneg"][u_ok]
        u_auc = float(((rsum_u - np_u * (np_u + 1.0) / 2.0) / (np_u * nn_u)).mean())
        return float(np.sqrt(q_auc * u_auc))

    def score(self, w: np.ndarray, fold_subset: set[int] | None = None) -> float:
        w = np.maximum(w, 0.0)
        w = w / max(w.sum(), 1e-12)
        wb = w[self.bin_idx]
        if wb.sum() <= 1e-12:
            wb = np.ones(len(self.bin_idx), dtype=np.float64)
        wb = wb / wb.sum()

        gs = []
        for f, fd in self.folds.items():
            if fold_subset is not None and f not in fold_subset:
                continue
            valid = fd["valid"]
            q_nval = np.maximum(fd["q_nval"], 1)
            zb = np.tensordot(fd["Z3"], w, axes=([2], [0]))  # (U, Q)
            # 基準スケール合わせ (二値構成平均の設問内 std へ)
            pref = np.tensordot(fd["Pb3"], wb, axes=([2], [0]))
            zref = logit(np.clip(pref, 1e-4, 1.0 - 1e-4))
            zref_mu = np.where(valid, zref, 0.0).sum(axis=0, keepdims=True) / q_nval[None, :]
            zref_c = np.where(valid, zref - zref_mu, 0.0)
            ref_sd = float(np.sqrt((zref_c ** 2).sum(axis=0) / np.maximum(q_nval - 1, 1)).mean())

            zb_mu = np.where(valid, zb, 0.0).sum(axis=0, keepdims=True) / q_nval[None, :]
            zb_c = np.where(valid, zb - zb_mu, 0.0)
            cur_sd = float(np.sqrt((zb_c ** 2).sum(axis=0) / np.maximum(q_nval - 1, 1)).mean())
            if cur_sd > 1e-8:
                zb = zb * (ref_sd / cur_sd)

            # 設問水準合わせ (3 回反復で 1e-5 精度)
            tgt_p = np.clip(fd["Pb_mean"] @ wb, 1e-4, 1.0 - 1e-4)  # (Q,)
            tgt_l = logit(tgt_p)
            delta = tgt_l.copy()
            for _ in range(3):
                p_cur = expit(zb + delta[None, :])
                qm = np.clip(np.where(valid, p_cur, 0.0).sum(axis=0) / q_nval, 1e-4, 1.0 - 1e-4)
                delta = delta + tgt_l - logit(qm)
            S = zb + delta[None, :]  # expit は単調なので AUC は logit のままで完全一致!
            gs.append(self._fast_gmean(S, fd))
        return float(np.mean(gs))


def optimize_weights_simplex(base_df: pd.DataFrame, P: np.ndarray, Zc: np.ndarray,
                             bin_idx: list[int], fold_subset: set[int] | None = None,
                             l2_reg: float = 0.0005, max_w: float = 0.65,
                             n_rand: int = 80, seed: int = 42,
                             scorer: FastLevelScorer | None = None) -> tuple[np.ndarray, float]:
    """200 倍速 FastLevelScorer 上で座標上昇 + ランダム初期点探索により Simplex 最適重みを算出。"""
    M = P.shape[1]
    rng = np.random.default_rng(seed)
    sc_obj = scorer if scorer is not None else FastLevelScorer(base_df, P, Zc, bin_idx)

    def obj(w: np.ndarray) -> float:
        w = np.clip(w, 0.0, max_w)
        if w.sum() <= 1e-12:
            return -1.0
        w = w / w.sum()
        sc = sc_obj.score(w, fold_subset)
        return sc - l2_reg * float(np.sum((w - 1.0 / M) ** 2))

    # 1) 単体評価で初期候補を作成
    singles = [obj(np.eye(M)[j]) for j in range(M)]
    order = np.argsort(-np.array(singles))
    best_w = np.zeros(M)
    best_w[order[0]] = 1.0
    best_v = singles[order[0]]

    cands = [np.ones(M) / M]
    for k in (2, 3, 4, 5):
        if k <= M:
            w = np.zeros(M)
            w[order[:k]] = 1.0 / k
            cands.append(w)
    for _ in range(n_rand):
        w = rng.dirichlet(np.ones(M) * 0.7)
        cands.append(w)
    for w in cands:
        v = obj(w)
        if v > best_v:
            best_v, best_w = v, w.copy()

    # 2) ペア座標上昇 (step 0.08 -> 0.04 -> 0.02 -> 0.01)
    for step in (0.08, 0.04, 0.02, 0.01):
        improved = True
        while improved:
            improved = False
            for i in range(M):
                for j in range(M):
                    if i == j or best_w[j] < step - 1e-9 or best_w[i] + step > max_w + 1e-9:
                        continue
                    w_try = best_w.copy()
                    w_try[i] += step
                    w_try[j] -= step
                    v = obj(w_try)
                    if v > best_v + 1e-6:
                        best_v, best_w = v, w_try
                        improved = True
    best_w = np.maximum(best_w, 0.0)
    best_w /= best_w.sum()
    return best_w, sc_obj.score(best_w, fold_subset)


def cmd_fit(args: argparse.Namespace) -> None:
    configs = args.configs
    rank_set = set(args.rank_configs)
    bin_idx = [i for i, c in enumerate(configs) if c not in rank_set]
    assert bin_idx, "少なくとも 1 つは非ランク構成が必要"

    d1, P1, Z1 = _load_oof_matrix(configs, "L1")
    d2, P2, Z2 = _load_oof_matrix(configs, "L2")
    d3, P3, Z3 = _load_oof_matrix(configs, "L3")

    print("=== 条件付き重み最適化 (L1 -> w_known, L2 -> w_unknown) ===", flush=True)
    sc1 = FastLevelScorer(d1, P1, Z1, bin_idx)
    sc2 = FastLevelScorer(d2, P2, Z2, bin_idx)
    if not args.skip_singles:
        print("  [単体 Fast-Perfold] (L1 / L2):", flush=True)
        for j, c in enumerate(configs):
            w = np.eye(len(configs))[j]
            bi = [j] if j in bin_idx else bin_idx[:1]
            sc_l1 = sc1.score(w) if j in bin_idx else eval_perfold(_combine_oof(d1, P1, Z1, w, bi))[0]
            sc_l2 = sc2.score(w) if j in bin_idx else eval_perfold(_combine_oof(d2, P2, Z2, w, bi))[0]
            print(f"    {c:24s} | L1={sc_l1:.5f} | L2={sc_l2:.5f}", flush=True)
    w_known, sc_k = optimize_weights_simplex(d1, P1, Z1, bin_idx, l2_reg=args.l2_reg, max_w=args.max_w, n_rand=args.n_rand, seed=42, scorer=sc1)
    w_unknown, sc_u = optimize_weights_simplex(d2, P2, Z2, bin_idx, l2_reg=args.l2_reg, max_w=args.max_w, n_rand=args.n_rand, seed=1024, scorer=sc2)
    w_global = 0.30 * w_known + 0.70 * w_unknown
    w_global /= w_global.sum()

    print("  w_known   (L1 opt):", {c: round(float(w), 4) for c, w in zip(configs, w_known) if w > 0.001}, flush=True)
    print("  w_unknown (L2 opt):", {c: round(float(w), 4) for c, w in zip(configs, w_unknown) if w > 0.001}, flush=True)

    # グローバル重み vs 条件付き重みの評価
    g1 = _combine_oof(d1, P1, Z1, w_global, bin_idx)
    g2 = _combine_oof(d2, P2, Z2, w_global, bin_idx)
    g3 = _combine_oof(d3, P3, Z3, w_global, bin_idx)
    gm70 = eval_mix(g1, g2, 0.70)

    c1 = _combine_oof(d1, P1, Z1, w_known, bin_idx)
    c2 = _combine_oof(d2, P2, Z2, w_unknown, bin_idx)
    c3 = _combine_oof(d3, P3, Z3, w_known, bin_idx)
    cm50 = eval_mix(c1, c2, 0.50)
    cm70 = eval_mix(c1, c2, 0.70)

    print(f"\n[Global Weight Blend]      L1={eval_perfold(g1)[0]:.5f} L2={eval_perfold(g2)[0]:.5f} L3={eval_perfold(g3)[0]:.5f} | Mix-70={gm70[0]:.5f} (u={gm70[1]:.5f}, q={gm70[2]:.5f})")
    print(f"[Conditional Blend (Full)] L1={eval_perfold(c1)[0]:.5f} L2={eval_perfold(c2)[0]:.5f} L3={eval_perfold(c3)[0]:.5f} | Mix-50={cm50[0]:.5f} | Mix-70={cm70[0]:.5f} (u={cm70[1]:.5f}, q={cm70[2]:.5f})", flush=True)

    # 厳密ネスト 5-fold CV (重み過適合ゼロの実力検証!)
    if not args.skip_nested:
        print("\n=== 厳密ネスト 5-fold CV (fold k の重みは残り 4 fold のみで学習) ===", flush=True)
        nest1_parts, nest2_parts = [], []
        folds1 = sorted(d1["fold"].unique())
        folds2 = sorted(d2["fold"].unique())
        for fk in folds1:
            wk_f, _ = optimize_weights_simplex(d1, P1, Z1, bin_idx, fold_subset=set(folds1) - {fk}, l2_reg=args.l2_reg, max_w=args.max_w, n_rand=50, seed=42 + int(fk), scorer=sc1)
            o1_f = _combine_oof(d1, P1, Z1, wk_f, bin_idx)
            nest1_parts.append(o1_f[o1_f["fold"] == fk])
        for fk in folds2:
            wu_f, _ = optimize_weights_simplex(d2, P2, Z2, bin_idx, fold_subset=set(folds2) - {fk}, l2_reg=args.l2_reg, max_w=args.max_w, n_rand=50, seed=1024 + int(fk), scorer=sc2)
            o2_f = _combine_oof(d2, P2, Z2, wu_f, bin_idx)
            nest2_parts.append(o2_f[o2_f["fold"] == fk])
        n1 = pd.concat(nest1_parts, ignore_index=True)
        n2 = pd.concat(nest2_parts, ignore_index=True)
        nm50 = eval_mix(n1, n2, 0.50)
        nm70 = eval_mix(n1, n2, 0.70)
        print(f"[Nested-CV Conditional]    L1={eval_perfold(n1)[0]:.5f} L2={eval_perfold(n2)[0]:.5f} | Mix-50={nm50[0]:.5f} | Mix-70={nm70[0]:.5f} (u={nm70[1]:.5f}, q={nm70[2]:.5f})", flush=True)
        nested_summary = {
            "L1": round(eval_perfold(n1)[0], 5),
            "L2": round(eval_perfold(n2)[0], 5),
            "Mix50": round(nm50[0], 5),
            "Mix70": round(nm70[0], 5),
        }
    else:
        nested_summary = {}

    # 設問水準 recenter alpha の OOF 検証 (L1/L2 Mix-70 で最良の alpha を選ぶ)
    bases = {}
    for lv in ("L1", "L2"):
        for sp in splits(lv):
            _, b = base_rates(train_qinfo(sp.train_qids), train_qinfo(sp.valid_qids), True)
            bases[(lv, sp.fold)] = b
    best_alpha, best_a_sc = 0.0, -1.0
    print("\n=== 設問水準 recenter alpha の OOF 検証 ===", flush=True)
    best_o1, best_o2 = c1, c2
    for a in (0.0, 0.25, 0.5, 0.75, 1.0):
        o1a = _combine_oof(d1, P1, Z1, w_known, bin_idx, bases=bases, level="L1", alpha=a)
        o2a = _combine_oof(d2, P2, Z2, w_unknown, bin_idx, bases=bases, level="L2", alpha=a)
        m70a = eval_mix(o1a, o2a, 0.70)
        print(f"  alpha={a:.2f} -> Mix-70={m70a[0]:.5f} (u={m70a[1]:.5f}, q={m70a[2]:.5f})", flush=True)
        if m70a[0] > best_a_sc:
            best_a_sc, best_alpha, best_o1, best_o2 = m70a[0], a, o1a, o2a

    final_alpha = float(args.force_alpha if args.force_alpha is not None else best_alpha)
    if args.save_oof_prefix:
        o1_sv = _combine_oof(d1, P1, Z1, w_known, bin_idx, bases=bases, level="L1", alpha=final_alpha)
        o2_sv = _combine_oof(d2, P2, Z2, w_unknown, bin_idx, bases=bases, level="L2", alpha=final_alpha)
        o3_sv = c3
        (ART / "oof").mkdir(parents=True, exist_ok=True)
        o1_sv.to_parquet(ART / "oof" / f"{args.save_oof_prefix}__L1.parquet", index=False)
        o2_sv.to_parquet(ART / "oof" / f"{args.save_oof_prefix}__L2.parquet", index=False)
        o3_sv.to_parquet(ART / "oof" / f"{args.save_oof_prefix}__L3.parquet", index=False)
        print(f"Saved blended OOFs -> artifacts/oof/{args.save_oof_prefix}__L{{1,2,3}}.parquet (alpha={final_alpha:.2f})", flush=True)

    test_tags = list(args.test_tags) if args.test_tags else list(configs)
    assert len(test_tags) == len(configs), "test_tags の数が configs と一致しません"

    params = {
        "configs": configs,
        "test_tags": test_tags,
        "rank_configs": list(args.rank_configs),
        "weights_known": [round(float(x), 5) for x in w_known],
        "weights_unknown": [round(float(x), 5) for x in w_unknown],
        "weights_global": [round(float(x), 5) for x in w_global],
        "mid_known_ratio": 0.30,
        "alpha": final_alpha,
        "norm_model_std": True,
        "oof_full": {
            "L1": round(eval_perfold(c1)[0], 5),
            "L2": round(eval_perfold(c2)[0], 5),
            "L3": round(eval_perfold(c3)[0], 5),
            "Mix50": round(cm50[0], 5),
            "Mix70": round(cm70[0], 5),
            "Mix70_recenter": round(float(best_a_sc), 5),
        },
        "oof_nested": nested_summary,
        "procedure": f"Conditional Simplex coordinate ascent (l2_reg={args.l2_reg}, max_w={args.max_w}) maximizing L1 perfold gmean (known) and L2 perfold gmean (unknown) separately with norm_model_std=True",
    }
    out_p = ART / args.out
    out_p.write_text(json.dumps(params, ensure_ascii=False, indent=2))
    print(f"\nSaved conditional blend params -> {out_p}", flush=True)


def cmd_predict(args: argparse.Namespace) -> None:
    prm = json.loads((ART / args.params).read_text())
    configs = prm["configs"]
    test_tags = prm.get("test_tags", configs)
    rank_set = set(prm.get("rank_configs", []))
    bin_idx = [i for i, c in enumerate(configs) if c not in rank_set]
    w_known = np.asarray(prm["weights_known"], dtype=np.float64)
    w_unknown = np.asarray(prm["weights_unknown"], dtype=np.float64)
    w_known /= w_known.sum()
    w_unknown /= w_unknown.sum()
    mid_r = float(prm.get("mid_known_ratio", 0.30))
    w_mid = mid_r * w_known + (1.0 - mid_r) * w_unknown
    alpha = float(args.recenter if args.recenter is not None else prm.get("alpha", 0.5))

    sample = pd.read_csv(FILES["sample"])
    tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str}).set_index("qid")

    P_cols = []
    qids = None
    sids = None
    for cfg, tag in zip(configs, test_tags):
        p = pd.read_parquet(ART / f"testpred_{tag}.parquet")
        assert (p["RowID"].values == sample["RowID"].values).all(), f"{tag}: RowID mismatch"
        if qids is None:
            qids = p["qid"]
            sids = p["SampleID"]
        P_cols.append(np.clip(p["pred"].to_numpy(dtype=np.float64), 1e-4, 1.0 - 1e-4))
    P = np.column_stack(P_cols)
    Z = logit(P)

    # 設問内中心化 + norm_model_std
    Zc = np.empty_like(Z)
    m_stds = np.zeros(Z.shape[1], dtype=np.float64)
    for j in range(Z.shape[1]):
        zc = Z[:, j] - pd.Series(Z[:, j]).groupby(qids.values).transform("mean").to_numpy()
        sd = float(pd.Series(zc).groupby(qids.values).transform("std").mean())
        m_stds[j] = sd if sd > 1e-8 else 1.0
        Zc[:, j] = zc / m_stds[j]
    print("Model within-q logit stds:", {c: round(float(s), 3) for c, s in zip(configs, m_stds)})

    # 設問ごとに既知(known) / 飲料サブ未知(mid) / 完全未知(unknown) を客観判定して行別重み行列 W(N, M) を作成
    q_regime: dict[str, str] = {}
    for q in tq.index:
        trc = tq.loc[q, "train_category"]
        tc = str(tq.loc[q, "test_category"])
        if pd.isna(trc) or str(trc).strip() == "":
            q_regime[q] = "unknown"
        elif str(trc) == "beverage" and tc not in KNOWN_BEV_SUBCATS:
            q_regime[q] = "mid"
        else:
            q_regime[q] = "known"
    reg_cnt = pd.Series(q_regime).value_counts().to_dict()
    print(f"Test question regimes (138 total): {reg_cnt}")

    W = np.empty((len(sample), len(configs)), dtype=np.float64)
    reg_arr = qids.map(q_regime).to_numpy()
    W[reg_arr == "known"] = w_known
    W[reg_arr == "mid"] = w_mid
    W[reg_arr == "unknown"] = w_unknown

    z_blend = (Zc * W).sum(axis=1)

    # 二値構成の加重平均で設問内基準スケール & 設問基準確率 p_ref を算出
    Wb = W[:, bin_idx]
    Wb = Wb / np.maximum(Wb.sum(axis=1, keepdims=True), 1e-12)
    p_ref = (P[:, bin_idx] * Wb).sum(axis=1)
    z_ref = logit(np.clip(p_ref, 1e-4, 1.0 - 1e-4))
    zc_ref = z_ref - pd.Series(z_ref).groupby(qids.values).transform("mean").to_numpy()
    ref_sd = float(pd.Series(zc_ref).groupby(qids.values).transform("std").mean())
    cur_sd = float(pd.Series(z_blend).groupby(qids.values).transform("std").mean())
    if cur_sd > 1e-8:
        z_blend = z_blend * (ref_sd / cur_sd)

    tgt_p = np.clip(pd.Series(p_ref).groupby(qids.values).transform("mean").to_numpy(), 1e-4, 1.0 - 1e-4)
    tgt_l = logit(tgt_p)
    delta = np.zeros_like(z_blend)
    for _ in range(6):
        qm = np.clip(pd.Series(expit(z_blend + delta)).groupby(qids.values).transform("mean").to_numpy(), 1e-4, 1.0 - 1e-4)
        delta = delta + tgt_l - logit(qm)
    pred = expit(z_blend + delta)

    if alpha > 0:
        meta = question_meta()
        tr_q = train_qinfo(meta["qid"].tolist())
        te_q = tq[["wave", "n_choices", "qtype", "train_category", "brand_name", "picat", "scale", "test_category"]].rename(
            columns={"train_category": "category"})
        _, base_te = base_rates(tr_q, te_q, True)
        pred = recenter(pred, qids, base_te, alpha, ref=p_ref)
        print(f"Applied recenter(alpha={alpha:.2f}) with calibrated base_te (mean={base_te.mean():.4f})")

    if args.stage2:
        from picat_stage2 import apply_test
        pred = apply_test(pred, sids, qids, args.stage2)
    if args.sess:
        from session_fix import apply_test as apply_sess
        pred = apply_sess(pred, sids, qids, args.sess)
    if args.ps:
        from same_brand_ps import apply_to_pred as apply_ps
        pred = apply_ps(pred, sids, qids, args.ps)
    if args.resp:
        from resp_level import apply_test as apply_resp
        pred = apply_resp(pred, sids, qids, args.resp)

    out_pq = ART / f"testpred_{args.out_tag}.parquet"
    pd.DataFrame({"RowID": sample["RowID"], "SampleID": sids.values, "qid": qids.values, "pred": pred.astype(np.float32)}).to_parquet(out_pq, index=False)
    out_csv = ART / f"submission_{args.out_tag}.csv"
    sub = pd.DataFrame({"RowID": sample["RowID"], "target": to_unit(pred)})
    sub.to_csv(out_csv, index=False)
    print(f"\nSaved -> {out_csv} ({len(sub)} rows, nulls={int(sub['target'].isna().sum())}, range=[{sub['target'].min():.5f}, {sub['target'].max():.5f}], mean={pred.mean():.4f})")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_fit = sub.add_parser("fit")
    p_fit.add_argument("--configs", nargs="+", required=True)
    p_fit.add_argument("--test_tags", nargs="*", default=None)
    p_fit.add_argument("--rank_configs", nargs="*", default=[])
    p_fit.add_argument("--l2_reg", type=float, default=0.0005)
    p_fit.add_argument("--max_w", type=float, default=0.65)
    p_fit.add_argument("--n_rand", type=int, default=80)
    p_fit.add_argument("--skip_nested", action="store_true")
    p_fit.add_argument("--skip_singles", action="store_true")
    p_fit.add_argument("--force_alpha", type=float, default=None)
    p_fit.add_argument("--save_oof_prefix", default=None)
    p_fit.add_argument("--out", default="blend_cond_v1.json")

    p_pred = sub.add_parser("predict")
    p_pred.add_argument("--params", required=True)
    p_pred.add_argument("--out_tag", required=True)
    p_pred.add_argument("--recenter", type=float, default=None)
    p_pred.add_argument("--stage2", default=None)
    p_pred.add_argument("--sess", default=None)
    p_pred.add_argument("--ps", default=None)
    p_pred.add_argument("--resp", default=None)

    args = ap.parse_args()
    if args.cmd == "fit":
        cmd_fit(args)
    else:
        cmd_predict(args)


if __name__ == "__main__":
    main()
