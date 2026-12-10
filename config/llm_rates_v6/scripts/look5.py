import sys, warnings
sys.path.insert(0, "/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.special import logit, expit
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
def rm(e): return float(np.sqrt(np.nanmean(np.asarray(e, float) ** 2)))
S = pd.read_parquet("/tmp/v6/train_stack.parquet"); TL = pd.read_parquet("/tmp/rootcause/train_levels.parquet")
print("train_levels の列:", TL.columns.tolist())
half = [c for c in TL.columns if c.startswith("half_") and c != "half_anchor"]; zs = [c for c in TL.columns if c.startswith("zs_")]
S["half"] = TL[half].mean(1).reindex(S.index); S["zs"] = TL[zs].mean(1).reindex(S.index); S["half_anchor"] = TL.half_anchor.reindex(S.index)
for c in [c for c in TL.columns if c.startswith(("v4_", "v5_"))] + ["blind"]: S[c] = TL[c].reindex(S.index)
S["brand"] = [q.split("_")[-1] for q in S.index]
h = S[S.half.notna() & (S.half_anchor != 1)] if "half_anchor" in S else S[S.half.notna()]
print("half の対象(アンカー外):", len(h), " そのうち同じブランドの別の回が half アンカーにある設問:", int(h.brand.isin(S[S.half_anchor == 1].brand).sum()))
print(h.groupby("cat").size().to_string())
def cvfit(d, cols, fold, intercept=True):
    p = pd.Series(np.nan, index=d.index); W = []
    for f in sorted(d[fold].unique()):
        a = d[d[fold] != f]; b = d[d[fold] == f]
        if len(b) == 0: continue
        Xa = np.column_stack(([np.ones(len(a))] if intercept else []) + [a[c].values for c in cols]); Xb = np.column_stack(([np.ones(len(b))] if intercept else []) + [b[c].values for c in cols])
        w = np.linalg.lstsq(Xa, a.truth.values, rcond=None)[0]; p[b.index] = Xb @ w; W.append(w)
    return p, np.mean(W, 0)
print("\n=== half のアンカー外 %d 問(既知役): ブランド抜き CV ===" % len(h))
for nm, c in (("v6K", "v6K"), ("cal_L1", "cal_L1"), ("half", "half"), ("zs", "zs"), ("stackK(188 問で学習)", "stackK")):
    print(f"  単体 {nm:22s} rmse {rm(h[c] - h.truth):.4f} bias {(h[c] - h.truth).mean():+.4f}")
for cols in (["v6K", "cal_L1"], ["v6K", "cal_L1", "half"], ["v6K", "half"], ["cal_L1", "half"], ["v6K", "cal_L1", "zs"], ["v6K", "cal_L1", "half", "zs"]):
    p, w = cvfit(h, cols, "fold_l1"); print(f"  {'+'.join(cols):28s} CV rmse {rm(p - h.truth):.4f}  平均係数(切片, ...) {np.round(w, 3)}")
print("  誤差相関: v6K と half %.3f / v6K と cal %.3f / half と cal %.3f / v6K と zs %.3f" % (np.corrcoef(h.v6K - h.truth, h.half - h.truth)[0, 1], np.corrcoef(h.v6K - h.truth, h.cal_L1 - h.truth)[0, 1], np.corrcoef(h.half - h.truth, h.cal_L1 - h.truth)[0, 1], np.corrcoef(h.v6K - h.truth, h.zs - h.truth)[0, 1]))
b = S[S.blind == 1] if S.blind.notna().any() and set(S.blind.dropna().unique()) <= {0, 1} else S[S[[c for c in S.columns if c.startswith('v4_')]].notna().all(1)]
print("\n=== v4/v5 のブラインド %d 問(既知役)での比較 ===" % len(b))
v4top = ["v4_gem4", "v4_opus55", "v4_gpt56", "v4_carbon4"]; v5 = [c for c in S.columns if c.startswith("v5_")]
b = b.assign(v45=b[v4top + v5].mean(1))
for nm, c in (("v6K", "v6K"), ("cal_L1", "cal_L1"), ("v4_gem4", "v4_gem4"), ("v4_opus55", "v4_opus55"), ("v4_gpt56", "v4_gpt56"), ("v45", "v45"), ("stackK(188 問で学習)", "stackK")):
    print(f"  単体 {nm:22s} rmse {rm(b[c] - b.truth):.4f} bias {(b[c] - b.truth).mean():+.4f}")
print("  誤差相関: v6K と v4_gem4 %.3f / v6K と v4_opus55 %.3f / v6K と v45 %.3f" % (np.corrcoef(b.v6K - b.truth, b.v4_gem4 - b.truth)[0, 1], np.corrcoef(b.v6K - b.truth, b.v4_opus55 - b.truth)[0, 1], np.corrcoef(b.v6K - b.truth, b.v45 - b.truth)[0, 1]))
for cols in (["v6K", "cal_L1"], ["v6K", "v4_gem4"], ["v6K", "v4_gem4", "cal_L1"], ["v6K", "v45", "cal_L1"], ["v6K", "v4_opus55", "cal_L1"]):
    p, w = cvfit(b, cols, "fold_l1"); print(f"  {'+'.join(cols):28s} CV rmse {rm(p - b.truth):.4f}  平均係数 {np.round(w, 3)}")
print("  0.5*v6K + 0.5*v4_gem4:", round(rm(0.5 * b.v6K + 0.5 * b.v4_gem4 - b.truth), 4))
