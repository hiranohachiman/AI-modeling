"""テスト構成比加重 代理検証ツール (DIAGNOSIS_2026-12-01 推奨 2 準拠・100% 学習データのみ).

テスト 138 問は buy 型が 98 問（飲料 48・医薬品/日用品 38・美容 10 等）と FMCG・PI_CAT 密対応カテゴリに
強く偏っている。学習 188 問の L1 / L2 OOF から、
  - ALL_Q   : 全 188 問の平均設問 AUC
  - W_FMCG  : 飲料 (50%)・美容 (35%)・家電 (15%) のテスト buy 構成比加重 設問 AUC
  - TIGHT_HI: PI_CAT 対応密さ (q_tight >= 0.8) の設問 AUC（テスト 6 割以上の直結指標）
  - HARD10  : 難関 10 カテゴリの設問 AUC
を統一計算する。
"""
from __future__ import annotations

import sys
import numpy as np
import pandas as pd

from category_map import picat_tightness
from data import ART, question_meta
from eval_mix import eval_perfold
from metric import fast_auc

HARD_CATS = {
    "appliance", "bank", "beverage", "biz_tool", "car_insurance",
    "car_maker", "job", "life_insurance", "payment", "telecom",
}


def evaluate_oof_slices(df: pd.DataFrame, qm: pd.DataFrame | None = None) -> dict[str, float]:
    if qm is None:
        qm = question_meta().set_index("qid")
        qm["tight"] = picat_tightness(qm)
    elif "tight" not in qm.columns:
        qm = qm.copy()
        qm["tight"] = picat_tightness(qm)

    col = "pred" if "pred" in df.columns else "raw"
    g, u, q = eval_perfold(df)
    qa = df.groupby("qid").apply(lambda h: fast_auc(h["y"].to_numpy(), h[col].to_numpy()), include_groups=False)
    cats = qm.loc[qa.index, "category"]
    bev = float(qa[cats == "beverage"].mean())
    bty = float(qa[cats == "beauty"].mean())
    app = float(qa[cats == "appliance"].mean())
    w_fmcg = 0.50 * bev + 0.35 * bty + 0.15 * app
    t_hi = float(qa[qm.loc[qa.index, "tight"] >= 0.8].mean())
    t_lo = float(qa[qm.loc[qa.index, "tight"] < 0.8].mean())
    hard10 = float(qa[cats.isin(HARD_CATS)].mean())
    return {
        "gmean": float(g),
        "u_auc": float(u),
        "q_auc": float(q),
        "all_q": float(qa.mean()),
        "w_fmcg": w_fmcg,
        "bev": bev,
        "bty": bty,
        "app": app,
        "tight_hi": t_hi,
        "tight_lo": t_lo,
        "hard10": hard10,
    }


def main(names: list[str]) -> None:
    qm = question_meta().set_index("qid")
    qm["tight"] = picat_tightness(qm)
    for lv in ("L1", "L2"):
        print(f"\n=== SLICE EVAL [{lv}] (100% Train OOF) ===")
        for nm in names:
            p = ART / "oof" / f"{nm}__{lv}.parquet"
            if not p.exists():
                continue
            r = evaluate_oof_slices(pd.read_parquet(p), qm)
            print(
                f"  {nm:22s} | gmean={r['gmean']:.5f} (u={r['u_auc']:.4f}, q={r['q_auc']:.4f}) | "
                f"W_FMCG={r['w_fmcg']:.5f} (bev={r['bev']:.4f}, bty={r['bty']:.4f}, app={r['app']:.4f}) | "
                f"tight>=0.8:{r['tight_hi']:.5f} | HARD10={r['hard10']:.5f}"
            )


if __name__ == "__main__":
    targets = sys.argv[1:] or [
        "p4_super_bin", "s7_lgb_bin", "p4_super_rkq", "s7_lgb_rkq",
        "p4_super_cat", "s7_cat_bin", "s7_cat_yrkq",
        "p4_super_nnh_qc_rec", "s7_nnh_qc", "p4_super_tabm", "s7_tabm",
        "tabicl_v2_full", "s7_tabicl_sem_tight", "resp_icl_v3_dual",
        "cond_final_r015", "v5_core",
    ]
    main(targets)
