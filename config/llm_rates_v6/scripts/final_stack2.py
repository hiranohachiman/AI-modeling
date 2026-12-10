"""役の定義を見直した最終スタック。
  既知役(K) : 同じカテゴリ群・同じ設問形・同じ小分類のアンカーがある。係数は v6K + cal_L1 で当てはめ。
  それ以外   : U(カテゴリ群抜き)、V(カテゴリ 1 つ抜き)、S(小分類または設問形だけ違う)の観測を合わせて当てはめ。
モデル比較(外側 = fold_l2。抜いた fold のカテゴリは U・V・S の観測すべてを学習から外す):
  A: 全設問形で 1 組の係数   B: buy 型とそれ以外で別の係数   D: buy 型は校正のみ、それ以外は A の係数"""
import sys, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250)
def rm(e): return float(np.sqrt(np.nanmean(np.asarray(e, float) ** 2)))
T = pd.read_parquet("/tmp/v6/train_final.parquet"); S = pd.read_parquet("/tmp/v6/train_sub.parquet")
def fit_conv(v, c, y):
    best = None
    for w1 in np.linspace(0, 1, 1001):
        q = w1 * v + (1 - w1) * c; ic = (y - q).mean(); s = ((y - q - ic) ** 2).sum()
        if best is None or s < best[0]: best = (s, ic, w1)
    return float(best[1]), float(best[2])
O = pd.concat([
    pd.DataFrame({"qid": T.index, "role": "U", "v": T.v6U.values, "c": T.cal_L2.values, "y": T.truth.values, "cat": T.cat.values, "qtype": T.qtype.values, "fold": T.fold_l2.values}),
    pd.DataFrame({"qid": T.index, "role": "V", "v": T.v6V.values, "c": T.cal_V.values, "y": T.truth.values, "cat": T.cat.values, "qtype": T.qtype.values, "fold": T.fold_l2.values}),
    pd.DataFrame({"qid": S.index, "role": "S", "v": S.v6S.values, "c": S.cal_S.values, "y": S.truth.values, "cat": S.cat.values, "qtype": S.qtype.values, "fold": S.fold_l2.values}),
], ignore_index=True)
O["buy"] = O.qtype == "buy"
print("観測数:", O.groupby(["role", "buy"]).size().to_dict())
print("全体当てはめ: 全問", fit_conv(O.v.values, O.c.values, O.y.values), "| buy 型", fit_conv(O.v[O.buy].values, O.c[O.buy].values, O.y[O.buy].values), "| それ以外", fit_conv(O.v[~O.buy].values, O.c[~O.buy].values, O.y[~O.buy].values))
for r in ("U", "V", "S"):
    g = O[O.role == r]; print(f"  {r} だけ: 全問 {fit_conv(g.v.values, g.c.values, g.y.values)} | buy 型 {fit_conv(g.v[g.buy].values, g.c[g.buy].values, g.y[g.buy].values)} | それ以外 {fit_conv(g.v[~g.buy].values, g.c[~g.buy].values, g.y[~g.buy].values)}")
P = {k: pd.Series(np.nan, index=O.index) for k in "ABD"}; WA = []; WB = []
for f in sorted(O.fold.unique()):
    a = O[O.fold != f]; b = O[O.fold == f]
    ic, w = fit_conv(a.v.values, a.c.values, a.y.values); WA.append((ic, w)); P["A"][b.index] = ic + w * b.v + (1 - w) * b.c
    P["D"][b.index] = np.where(b.buy, b.c, ic + w * b.v + (1 - w) * b.c)
    for flag in (True, False):
        aa = a[a.buy == flag]; bb = b[b.buy == flag]
        if len(bb) == 0: continue
        ic2, w2 = fit_conv(aa.v.values, aa.c.values, aa.y.values); P["B"][bb.index] = ic2 + w2 * bb.v + (1 - w2) * bb.c
        if flag: WB.append((f, ic2, w2))
print("A の分割ごとの係数:", [(round(a, 3), round(b, 2)) for a, b in WA]); print("B の buy 型の分割ごとの係数:", [(f, round(a, 3), round(b, 2)) for f, a, b in WB])
print("\nCV RMSE(外側 = fold_l2)")
rows = []
for k, nm in (("A", "A: 1 組の係数"), ("B", "B: buy 型は別の係数"), ("D", "D: buy 型は校正のみ")):
    r = {"モデル": nm}
    for role in ("U", "V", "S"):
        m = O.role == role; e = P[k] - O.y
        r[f"{role} 全"] = rm(e[m]); r[f"{role} buy"] = rm(e[m & O.buy]); r[f"{role} 他"] = rm(e[m & ~O.buy])
    rows.append(r)
r = {"モデル": "校正のみ"}
for role in ("U", "V", "S"):
    m = O.role == role; e = O.c - O.y; r[f"{role} 全"] = rm(e[m]); r[f"{role} buy"] = rm(e[m & O.buy]); r[f"{role} 他"] = rm(e[m & ~O.buy])
rows.append(r)
r = {"モデル": "v6 のみ"}
for role in ("U", "V", "S"):
    m = O.role == role; e = O.v - O.y; r[f"{role} 全"] = rm(e[m]); r[f"{role} buy"] = rm(e[m & O.buy]); r[f"{role} 他"] = rm(e[m & ~O.buy])
rows.append(r)
print(pd.DataFrame(rows).round(4).to_string(index=False))
O["pA"] = P["A"]; O["pB"] = P["B"]; O["pD"] = P["D"]; O.to_parquet("/tmp/v6/nonK_obs.parquet")
PK = fit_conv(T.v6K.values, T.cal_L1.values, T.truth.values); PA = fit_conv(O.v.values, O.c.values, O.y.values)
json.dump({"aK": PK[0], "wK": PK[1], "aN": PA[0], "wN": PA[1]}, open("/tmp/v6/stack_params2.json", "w")); print(json.load(open("/tmp/v6/stack_params2.json")))
