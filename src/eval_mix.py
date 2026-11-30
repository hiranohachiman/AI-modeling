"""公式ローカルベンチマーク (Mix-CV / L1 / L2 / L3 同時評価)。

テスト 138 問の実質構成（完全未知 70 + 飲料サブカテゴリ未知 35 + 真の既知 33 ≒ 未知70% / 既知30%）に
合わせた混合評価指標を、固定シードのカテゴリ割り当てで高速かつ再現性高く計算する。

使い方:
  python src/eval_mix.py --oof hp_fs_bin_sty_uhalf
  python src/eval_mix.py --blend artifacts/blend_params_sty.json
  python src/eval_mix.py --blend artifacts/blend_params_sty.json --norm_model_std
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from data import ART, question_meta
from metric import competition_score


def load_oof(name: str, level: str) -> pd.DataFrame:
    p = ART / "oof" / f"{name}__{level}.parquet"
    if not p.exists():
        raise FileNotFoundError(f"OOF not found: {p}")
    return pd.read_parquet(p)


def blend_oof(prm: dict, level: str, norm_model_std: bool = False, norm_q_std: bool = False) -> pd.DataFrame:
    """blend_params_*.json の仕様通りに OOF をブレンドして (SampleID, qid, y, fold, pred) を返す。"""
    configs = prm["configs"]
    rank_set = set(prm.get("rank_configs", []))
    w = np.asarray(prm["weights"], float)
    w = w / w.sum()
    base_df = None
    Z_list, P_bin_list, w_bin = [], [], []
    for cfg, wi in zip(configs, w):
        df = load_oof(cfg, level)
        if base_df is None:
            base_df = df[["SampleID", "qid", "y", "fold"]].copy()
            key = base_df["fold"].astype(str) + "_" + base_df["qid"].astype(str)
        else:
            # 行順合わせ
            if not ((df["SampleID"].values == base_df["SampleID"].values).all() and (df["qid"].values == base_df["qid"].values).all()):
                df = base_df[["SampleID", "qid", "fold"]].merge(df, on=["SampleID", "qid", "fold"], how="left")
        # 本番 blend_sub.py は recenter 済み pred を使うため、OOF 評価も必ず pred を使う
        # (recenter は設問内 logit の定数シフトなので zc は raw と同一だが、p_ref の設問水準が正しくなる)
        col = "pred" if "pred" in df.columns else "raw"
        p = np.clip(df[col].values.astype(float), 1e-4, 1 - 1e-4)
        z = logit(p)
        zc = z - pd.Series(z).groupby(key.values).transform("mean").values
        if norm_q_std:
            sd = pd.Series(zc).groupby(key.values).transform("std").replace(0, 1.0).values
            zc = zc / sd
        elif norm_model_std:
            sd = pd.Series(zc).groupby(key.values).transform("std").mean()
            if sd > 0:
                zc = zc / sd
        Z_list.append(zc * wi)
        if cfg not in rank_set:
            P_bin_list.append(p)
            w_bin.append(wi)

    z_blend = np.sum(Z_list, axis=0)
    if norm_q_std or norm_model_std:
        # 二値構成の平均設問内 std にスケールを戻す（設問水準とのバランス維持）
        z_bin_ref = logit(np.clip(np.average(P_bin_list, axis=0, weights=w_bin), 1e-4, 1 - 1e-4))
        zc_ref = z_bin_ref - pd.Series(z_bin_ref).groupby(key.values).transform("mean").values
        ref_sd = pd.Series(zc_ref).groupby(key.values).transform("std").mean()
        cur_sd = pd.Series(z_blend).groupby(key.values).transform("std").mean()
        if cur_sd > 0:
            z_blend = z_blend * (ref_sd / cur_sd)

    # 設問水準は二値構成の加重平均確率から計算し、recenter 相当の正確な切片合わせ
    p_ref = np.average(P_bin_list, axis=0, weights=w_bin)
    tgt_p = np.clip(pd.Series(p_ref).groupby(key.values).transform("mean").values, 1e-4, 1 - 1e-4)
    tgt_l = logit(tgt_p)
    delta = np.zeros_like(z_blend)
    for _ in range(6):
        qm = np.clip(pd.Series(expit(z_blend + delta)).groupby(key.values).transform("mean").values, 1e-4, 1 - 1e-4)
        delta = delta + tgt_l - logit(qm)
    out = base_df.copy()
    out["pred"] = expit(z_blend + delta)
    return out


def eval_perfold(df: pd.DataFrame) -> tuple[float, float, float]:
    gs, us, qs = [], [], []
    for _, g in df.groupby("fold"):
        sc = competition_score(g)
        gs.append(sc.gmean); us.append(sc.auc_user); qs.append(sc.auc_question)
    return float(np.mean(gs)), float(np.mean(us)), float(np.mean(qs))


def eval_mix(df_l1: pd.DataFrame, df_l2: pd.DataFrame, unk_frac: float = 0.5, n_splits: int = 12, seed: int = 42) -> tuple[float, float, float]:
    """全16カテゴリからランダムに unk_frac 割合を未知役(L2)、残りを既知役(L1)にして混合スコアを平均する。"""
    meta = question_meta().set_index("qid")
    cats = sorted(meta["category"].unique())
    n_unk = max(1, min(len(cats) - 1, int(round(len(cats) * unk_frac))))
    rng = np.random.RandomState(seed)

    # 高速化のため SampleID x qid 行列へ一度だけ展開
    d1 = df_l1[["SampleID", "qid", "y", "pred"]].copy()
    d2 = df_l2[["SampleID", "qid", "y", "pred"]].copy()
    d1["cat"] = d1["qid"].map(meta["category"])
    d2["cat"] = d2["qid"].map(meta["category"])

    gs, us, qs = [], [], []
    for _ in range(n_splits):
        unk_cats = set(rng.choice(cats, size=n_unk, replace=False))
        mix = pd.concat([d1[~d1["cat"].isin(unk_cats)], d2[d2["cat"].isin(unk_cats)]], ignore_index=True)
        sc = competition_score(mix)
        gs.append(sc.gmean); us.append(sc.auc_user); qs.append(sc.auc_question)
    return float(np.mean(gs)), float(np.mean(us)), float(np.mean(qs))


def evaluate_all(df_l1: pd.DataFrame, df_l2: pd.DataFrame, df_l3: pd.DataFrame | None = None, label: str = "") -> dict:
    l1 = eval_perfold(df_l1)
    l2 = eval_perfold(df_l2)
    l3 = eval_perfold(df_l3) if df_l3 is not None else (np.nan, np.nan, np.nan)
    m50 = eval_mix(df_l1, df_l2, unk_frac=0.50, n_splits=12, seed=42)
    m70 = eval_mix(df_l1, df_l2, unk_frac=0.70, n_splits=16, seed=123)
    print(f"\n=== Benchmark: {label} ===")
    print(f"  L1 (known)   : gmean={l1[0]:.5f}  (u={l1[1]:.5f}, q={l1[2]:.5f})")
    print(f"  L2 (unknown) : gmean={l2[0]:.5f}  (u={l2[1]:.5f}, q={l2[2]:.5f})")
    if df_l3 is not None:
        print(f"  L3 (holdout) : gmean={l3[0]:.5f}  (u={l3[1]:.5f}, q={l3[2]:.5f})")
    print(f"  Mix-50 (50/50): gmean={m50[0]:.5f}  (u={m50[1]:.5f}, q={m50[2]:.5f})")
    print(f"  Mix-70 (30/70): gmean={m70[0]:.5f}  (u={m70[1]:.5f}, q={m70[2]:.5f})  <-- Test-sim primary")
    return {"L1": l1, "L2": l2, "L3": l3, "Mix50": m50, "Mix70": m70}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", default=None, help="単体モデル名 (artifacts/oof/{name}__{level}.parquet)")
    ap.add_argument("--blend", default=None, help="blend_params_*.json パス")
    ap.add_argument("--norm_model_std", action="store_true")
    ap.add_argument("--norm_q_std", action="store_true")
    a = ap.parse_args()
    if a.oof:
        d1 = load_oof(a.oof, "L1")
        d2 = load_oof(a.oof, "L2")
        p3 = ART / "oof" / f"{a.oof}__L3.parquet"
        d3 = pd.read_parquet(p3) if p3.exists() else None
        evaluate_all(d1, d2, d3, label=a.oof)
    elif a.blend:
        prm = json.loads(Path(a.blend).read_text())
        d1 = blend_oof(prm, "L1", a.norm_model_std, a.norm_q_std)
        d2 = blend_oof(prm, "L2", a.norm_model_std, a.norm_q_std)
        d3 = blend_oof(prm, "L3", a.norm_model_std, a.norm_q_std)
        tag = Path(a.blend).stem + ("+norm_mstd" if a.norm_model_std else "") + ("+norm_qstd" if a.norm_q_std else "")
        evaluate_all(d1, d2, d3, label=tag)
