import sys, warnings, glob
sys.path.insert(0, "/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.special import logit, expit
pd.set_option("display.width", 260); pd.set_option("display.max_rows", 400); pd.set_option("display.max_colwidth", 34)
def L(p): return logit(np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3))
def rm(e): return float(np.sqrt(np.nanmean(np.asarray(e, float) ** 2)))
te = pd.read_csv("/tmp/v6/test_table.csv").set_index("qid")
TL = pd.read_parquet("/tmp/rootcause/test_levels.parquet")
v6 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("/tmp/v6/runs/T*/out_a.csv"))]).set_index("qid").rate_pct
assert len(v6) == 138 and set(v6.index) == set(te.index)
D = pd.DataFrame({"brand": te.brand, "cat": te.category, "grp": te.category_group.str.slice(0, 8), "w": te.wave, "v6": v6.reindex(te.index)})
for c in ("cal", "F_full", "F_zs", "F_webv2", "F_v4", "F_v5", "m2"):
    D[c] = (expit(TL[c]) * 100).reindex(te.index)
D["v6-m2"] = L(D.v6 / 100) - L(D.m2 / 100); D["v6-cal"] = L(D.v6 / 100) - L(D.cal / 100)
print(D.sort_values(["grp", "cat", "brand", "w"]).round(1).to_string())
print("\n=== カテゴリ平均 (logit 差) ===")
g = D.groupby("cat").agg(n=("v6", "size"), v6=("v6", "mean"), cal=("cal", "mean"), F_full=("F_full", "mean"), F_zs=("F_zs", "mean"), F_v4=("F_v4", "mean"), m2=("m2", "mean"), d_m2=("v6-m2", "mean"), d_cal=("v6-cal", "mean"))
print(g.round(2).to_string())
print("\nRMS 差 (logit): v6 と m2 %.3f / v6 と cal %.3f / v6 と F_full %.3f / v6 と F_zs %.3f / v6 と F_v4 %.3f / v6 と F_webv2 %.3f" % tuple(rm(L(D.v6 / 100) - L(D[c] / 100)) for c in ("m2", "cal", "F_full", "F_zs", "F_v4", "F_webv2")))
unk = te.category_group.str.startswith("(")
for nm, mk in (("既知 68", ~unk), ("未知 70", unk)):
    print(f"  {nm}: v6 - m2 平均 {D['v6-m2'][mk].mean():+.3f} RMS {rm(D['v6-m2'][mk]):.3f} / v6 - cal 平均 {D['v6-cal'][mk].mean():+.3f} RMS {rm(D['v6-cal'][mk]):.3f}")
# 1 回目と 2 回目
b = te.assign(v6=v6.reindex(te.index)).reset_index()
p = b.pivot_table(index="brand", columns="wave", values="v6")
if p.shape[1] == 2:
    p = p.dropna(); print("\n同じブランドの 1 回目と 2 回目の差 (v6, %pt): 平均 %.2f 最大 %.2f (n=%d)" % ((p[2] - p[1]).mean(), (p[2] - p[1]).abs().max(), len(p)))
