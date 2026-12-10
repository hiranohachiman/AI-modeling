"""v6 の学習側の実行(K = 既知カテゴリ役、U = 未知カテゴリ役)を、同じ設問の校正ベース率・既存推定と比べる。"""
import sys, glob, os, warnings
sys.path.insert(0, "/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.special import logit
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
def L(p):
    v = logit(np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3))
    return pd.Series(v, index=p.index) if isinstance(p, pd.Series) else v
def rm(e): e = np.asarray(e, float); return float(np.sqrt(np.nanmean(e ** 2))) if np.isfinite(e).any() else np.nan
T = pd.read_parquet("/tmp/rootcause/train_levels.parquet")       # truth, cal_L1, cal_L2, zs_*, v4_* (ブラインドのみ) など (logit)
tr = pd.read_csv("/tmp/v6/train_table.csv").set_index("qid")
T["zs"] = T[[f"zs_{m}" for m in ("claude46", "gemini4", "gpt56", "grok47", "opus55")]].mean(1)
tags = sorted({os.path.basename(f)[4:-4] for f in glob.glob("/tmp/v6/runs/[KU]*/out_*.csv")})
rows = []
for role, calc in (("K", "cal_L1"), ("U", "cal_L2")):
    for tag in tags:
        parts = []
        for f in sorted(glob.glob(f"/tmp/v6/runs/{role}[0-9]/out_{tag}.csv")):
            run = f.split("/")[-2]
            o = pd.read_csv(f); tg = pd.read_csv(f"/tmp/v6/runs/{run}/targets.csv")
            if set(o.qid) != set(tg.qid) or o.rate_pct.isna().any():
                print(f"!! {run} {tag}: qid 不一致または欠損 ({len(o)} 行 / {len(tg)} 行)"); continue
            s = (o.drop_duplicates("qid").set_index("qid").rate_pct / 100).rename("p").to_frame(); s["run"] = run
            parts.append(s)
        if not parts: continue
        P = pd.concat(parts); P["x"] = L(P.p); P = P.join(T[["truth", calc, "zs", "cat", "qtype", "brand"]])
        T.loc[P.index, f"v6{role}_{tag}"] = P.x
        for run, g in list(P.groupby("run")) + [("全部", P)]:
            e = g.x - g.truth; ec = g[calc] - g.truth; bt = e.groupby(g["cat"]).transform("mean")
            best = min(((w, rm(w * g.x + (1 - w) * g[calc] - g.truth)) for w in np.linspace(0, 1, 21)), key=lambda t: t[1])
            rows.append({"役": role, "tag": tag, "実行": run, "n": len(g), "v6 rmse": rm(e), "bias": float(e.mean()), "カテゴリ間": rm(bt), "カテゴリ内": rm(e - bt), "傾き": float(np.polyfit(g.x, g.truth, 1)[0]),
                         f"校正({calc})": rm(ec), "zs": rm(g.zs - g.truth), "誤差相関(v6,校正)": float(np.corrcoef(e, ec)[0, 1]), "最良混合 w(v6)": best[0], "最良混合 rmse": best[1], "0.5/0.5": rm(0.5 * g.x + 0.5 * g[calc] - g.truth),
                         "exact(±0.05pt)": int((np.abs(g.p * 100 - tr.actual_pct.reindex(g.index)) < 0.051).sum())})
R = pd.DataFrame(rows)
print(R.round(4).to_string(index=False))
T.to_parquet("/tmp/v6/train_eval.parquet")
if "--detail" in sys.argv:
    for c in [c for c in T.columns if c.startswith("v6")]:
        d = T[T[c].notna()]
        print(f"\n=== {c}: カテゴリ別 (誤差 = 推定 - 実測, logit) ===")
        calc = "cal_L1" if c.startswith("v6K") else "cal_L2"
        g = pd.DataFrame({"n": d.groupby("cat").size(), "v6 平均誤差": (d[c] - d.truth).groupby(d["cat"]).mean(), "v6 rmse": (d[c] - d.truth).groupby(d["cat"]).apply(rm), "校正 平均誤差": (d[calc] - d.truth).groupby(d["cat"]).mean(), "校正 rmse": (d[calc] - d.truth).groupby(d["cat"]).apply(rm)})
        print(g.round(3).to_string())
