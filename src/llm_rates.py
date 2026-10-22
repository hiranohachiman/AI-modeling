"""複数 LLM による肯定率推定(config/llm_rates/rate_*.csv)の評価と合議。

  python llm_rates.py            # 学習側設問(アンカー除く)で各モデル・合議の精度を表示
  python llm_rates.py --write    # 合議値をブランド単位に集約して config/brand_attributes.csv の llm_rate_ens 列へ書き込む

合議は logit 空間の平均(各モデルを学習側で a+b*logit に線形校正してから平均)。
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import pearsonr, spearmanr

from data import CFG, question_meta
from model_lgb import train_qinfo

DIR = CFG / "llm_rates"


def load_all() -> tuple[pd.DataFrame, list[str]]:
    q = pd.read_csv(DIR / "questions.csv", dtype={"known_rate": str})
    models = []
    for f in sorted(glob.glob(str(DIR / "rate_*.csv"))):
        name = os.path.basename(f)[5:-4]
        r = pd.read_csv(f)
        r.columns = [c.strip().lower() for c in r.columns]
        r = r.dropna(subset=["qid"]).drop_duplicates("qid")
        r["rate"] = pd.to_numeric(r["rate"], errors="coerce").clip(0.01, 0.95)
        q = q.merge(r[["qid", "rate"]].rename(columns={"rate": name}), on="qid", how="left")
        models.append(name)
    meta = question_meta().set_index("qid")
    q["is_train"] = q["qid"].isin(meta.index)
    q["anchor"] = q["known_rate"].fillna("") != ""
    tr = train_qinfo(meta.index.tolist())
    q["actual"] = q["qid"].map(tr["rate"])
    q["qtype"] = q["qid"].map(meta["qtype"])
    q["brand_name"] = q["qid"].map(meta["brand_name"])
    ba = pd.read_csv(CFG / "brand_attributes.csv").set_index("brand_name")["llm_rate"]
    tq = pd.read_csv(CFG / "test_questions.csv").set_index("qid")["brand_name"]
    q.loc[~q["is_train"], "brand_name"] = q.loc[~q["is_train"], "qid"].map(tq)
    q["mine"] = q["brand_name"].map(ba)
    return q, models


def calibrate(q: pd.DataFrame, col: str) -> np.ndarray:
    """学習側(アンカー除く)で logit 線形校正。欠損はそのまま。"""
    m = q["is_train"] & ~q["anchor"] & q[col].notna()
    x = logit(q.loc[m, col].clip(0.01, 0.99)); y = logit(q.loc[m, "actual"].clip(0.01, 0.99))
    b, a = np.polyfit(x, y, 1)
    return expit(a + b * logit(q[col].clip(0.01, 0.99)))


def main(write: bool, use: list[str] | None = None, with_mine: bool = True) -> None:
    q, models = load_all()
    use = use or models
    ev = q[q["is_train"] & ~q["anchor"]].copy()
    print(f"評価対象: 学習側 {len(ev)} 設問(アンカー {int(q['anchor'].sum())} 設問を除く) / モデル: {models}\n")
    rows = []
    for c in models + ["mine"]:
        e = ev.dropna(subset=[c])
        rows.append({"model": c, "n": len(e), "spearman": spearmanr(e[c], e["actual"])[0],
                     "pearson_logit": pearsonr(logit(e[c].clip(0.01, 0.99)), logit(e["actual"].clip(0.01, 0.99)))[0],
                     "MAE": np.abs(e[c] - e["actual"]).mean(),
                     "MAE_calib": np.abs(calibrate(q, c)[e.index] - e["actual"]).mean()})
    # 合議: 校正後 logit 平均(欠損は無視)
    Zall = np.column_stack([logit(np.clip(calibrate(q, c), 0.01, 0.99)) for c in models])
    Z = np.column_stack([logit(np.clip(calibrate(q, c), 0.01, 0.99)) for c in use])
    q["ens"] = expit(np.nanmean(Z, axis=1))
    Zm = np.column_stack([Z, logit(np.clip(calibrate(q, "mine"), 0.01, 0.99))])
    q["ens_mine"] = expit(np.nanmean(Zm, axis=1))
    print(f"合議に使うモデル: {use}  (+mine={with_mine})")
    for c in ["ens", "ens_mine"]:
        e = q.loc[ev.index]
        rows.append({"model": c, "n": len(e), "spearman": spearmanr(e[c], e["actual"])[0],
                     "pearson_logit": pearsonr(logit(e[c].clip(0.01, 0.99)), logit(e["actual"].clip(0.01, 0.99)))[0],
                     "MAE": np.abs(e[c] - e["actual"]).mean(), "MAE_calib": np.abs(e[c] - e["actual"]).mean()})
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("\nモデル間の相関(学習側, logit):")
    print(pd.DataFrame(Zall, index=q.index).loc[ev.index].corr().round(2).set_axis(models, axis=1).set_axis(models, axis=0).to_string())
    print("\nqtype 別 spearman(ens / mine):")
    for t, g in q.loc[ev.index].groupby("qtype"):
        if len(g) >= 5:
            print(f"  {t:10s} n={len(g):3d}  ens={spearmanr(g['ens'], g['actual'])[0]:.3f}  mine={spearmanr(g['mine'], g['actual'])[0]:.3f}")
    print("\nテスト側: ens と mine の相関 =", round(spearmanr(q.loc[~q['is_train'], 'ens'], q.loc[~q['is_train'], 'mine'])[0], 3))
    d = q[~q["is_train"]].assign(diff=lambda x: x["ens"] - x["mine"]).sort_values("diff")
    print("ens が mine より低いテスト設問:\n", d[["brand_name", "mine", "ens", "diff"]].head(8).round(3).to_string(index=False))
    print("ens が mine より高いテスト設問:\n", d[["brand_name", "mine", "ens", "diff"]].tail(8).round(3).to_string(index=False))
    if write:
        bb = q.groupby("brand_name")["ens_mine" if with_mine else "ens"].mean()
        ba = pd.read_csv(CFG / "brand_attributes.csv")
        # 学習側の企業認知ブランドは "_企業認知" 付きで登録されているので名寄せ
        key = ba["brand_name"].str.replace("_企業認知", "", regex=False)
        ba["llm_rate_ens"] = ba["brand_name"].map(bb).fillna(key.map(bb))
        miss = ba[ba["llm_rate_ens"].isna()]
        if len(miss):
            print("合議値が無いブランド(既存 llm_rate を使用):", miss["brand_name"].tolist())
            ba["llm_rate_ens"] = ba["llm_rate_ens"].fillna(ba["llm_rate"])
        ba.to_csv(CFG / "brand_attributes.csv", index=False)
        print("書き込み:", CFG / "brand_attributes.csv", "llm_rate_ens 列")


def write_fewshot(use: list[str], w_fs: float = 0.75, write: bool = False, fs_models: list[str] | None = None) -> None:
    """few-shot 版(rate_full_*.csv: 学習側 177 設問の実測値をアンカーにしてテスト設問を推定)をテスト側だけに使う。
    学習側は従来のゼロショット合議(llm_rate_ens と同じ)のままにして、学習時の b_llm_rate のノイズ水準を変えない。
    テスト側 = w_fs * few-shot 合議 + (1-w_fs) * 既存 llm_rate(校正済み)、logit 空間。fs_models で使う few-shot モデルを限定。"""
    q, models = load_all()
    fs = [m for m in models if m.startswith("full_")]
    assert fs, "rate_full_*.csv が無い"
    Zm = np.column_stack([logit(np.clip(calibrate(q, c), 0.01, 0.99)) for c in use + ["mine"]])
    z_zero = np.nanmean(Zm, axis=1)
    fs = [m for m in fs if fs_models is None or m[5:] in fs_models]
    Zf = np.column_stack([logit(q[c].astype(float).clip(0.01, 0.99)) for c in fs])
    z_fs = np.nanmean(Zf, axis=1)
    z_mine = logit(np.clip(calibrate(q, "mine"), 0.01, 0.99))
    te = ~q["is_train"].values
    z = z_zero.copy()
    # 半分アンカー検証(アンカー外 82 設問): few-shot 合議+mine が、few-shot+ゼロショット合議より良い(spearman 0.915 vs 0.906)
    z[te] = np.where(np.isnan(z_fs[te]), z_zero[te], w_fs * z_fs[te] + (1 - w_fs) * z_mine[te])
    q["fs"] = expit(z)
    t = q[te].assign(zero=expit(z_zero[te]), fewshot=expit(z_fs[te]))
    print(f"few-shot モデル: {fs}  w_fs={w_fs}")
    print("テスト側: few-shot 合議 vs ゼロショット合議 spearman =", round(spearmanr(t["fewshot"], t["zero"])[0], 3),
          " few-shot モデル間 spearman =", round(spearmanr(t[fs[0]], t[fs[1]])[0], 3) if len(fs) > 1 else "")
    d = t.assign(diff=lambda x: x["fewshot"] - x["zero"]).sort_values("diff")
    pd.set_option("display.width", 200)
    print("few-shot が低いテスト設問:\n", d[["brand_name", "zero", "fewshot", "fs"]].head(10).round(3).to_string(index=False))
    print("few-shot が高いテスト設問:\n", d[["brand_name", "zero", "fewshot", "fs"]].tail(10).round(3).to_string(index=False))
    if write:
        bb = q.groupby("brand_name")["fs"].mean()
        ba = pd.read_csv(CFG / "brand_attributes.csv")
        key = ba["brand_name"].str.replace("_企業認知", "", regex=False)
        ba["llm_rate_fs"] = ba["brand_name"].map(bb).fillna(key.map(bb)).fillna(ba["llm_rate_ens"])
        ba.to_csv(CFG / "brand_attributes.csv", index=False)
        print("書き込み:", CFG / "brand_attributes.csv", "llm_rate_fs 列  (llm_rate_ens との相関:",
              round(ba[["llm_rate_fs", "llm_rate_ens"]].corr().iloc[0, 1], 4), ")")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--models", default="", help="合議に使うモデル(カンマ区切り、省略時は全部)")
    ap.add_argument("--no_mine", action="store_true", help="既存 llm_rate を合議に含めない")
    ap.add_argument("--fewshot", action="store_true", help="rate_full_*.csv をテスト側に使った llm_rate_fs 列を作る")
    ap.add_argument("--w_fs", type=float, default=0.75)
    ap.add_argument("--fs_models", default="", help="few-shot 合議に使うモデル(カンマ区切り、省略時は rate_full_* 全部)")
    a = ap.parse_args()
    use = [m for m in a.models.split(",") if m] or None
    if a.fewshot:
        write_fewshot(use or ["claude46", "opus55", "gemini4"], a.w_fs, a.write, [m for m in a.fs_models.split(",") if m] or None)
    else:
        main(a.write, use, not a.no_mine)
