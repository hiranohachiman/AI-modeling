"""既知役以外(U・V・S)の水準を「グループ平均(カテゴリ・小分類の水準)」と「グループ内の差(ブランド間の差)」に分け、別々の重みで v6 と校正を混ぜる。
  A : 1 組の係数(分けない)
  D : buy 型は校正のみ、それ以外は A
  H1: 平均の重み w_b と切片、グループ内の重み w_w(全設問形で共通)
  H2: 平均の重みと切片を buy 型 / それ以外で分ける。グループ内の重みは共通
  H3: buy 型の平均は校正のみ(切片なし)。それ以外の平均は当てはめ。グループ内の重みは共通
  H4: H3 と同じだが、グループ内の重みも buy 型 / それ以外で分ける
外側 = fold_l2(抜いた fold のカテゴリの観測は U・V・S すべて学習から外す)。"""
import sys, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250)
def rm(e): return float(np.sqrt(np.nanmean(np.asarray(e, float) ** 2)))
T = pd.read_parquet("/tmp/v6/train_final.parquet"); S = pd.read_parquet("/tmp/v6/train_sub.parquet")
fine = pd.Series(T.cat.values, index=T.index); fine.loc[S.index] = S.run.str.replace("(K 役の値)", "", regex=False).values
T["fine"] = fine
print("細かいグループ:", T.groupby("fine").size().to_dict())
O = pd.concat([
    pd.DataFrame({"qid": T.index, "role": "U", "v": T.v6U.values, "c": T.cal_L2.values, "y": T.truth.values, "cat": T.cat.values, "qtype": T.qtype.values, "fold": T.fold_l2.values, "g": T.fine.values}),
    pd.DataFrame({"qid": T.index, "role": "V", "v": T.v6V.values, "c": T.cal_V.values, "y": T.truth.values, "cat": T.cat.values, "qtype": T.qtype.values, "fold": T.fold_l2.values, "g": T.fine.values}),
    pd.DataFrame({"qid": S.index, "role": "S", "v": S.v6S.values, "c": S.cal_S.values, "y": S.truth.values, "cat": S.cat.values, "qtype": S.qtype.values, "fold": S.fold_l2.values, "g": T.fine.reindex(S.index).values}),
], ignore_index=True)
O["buy"] = O.qtype == "buy"; k = [O.role, O.g]
for c in ("v", "c", "y"): O[c + "m"] = O.groupby(k)[c].transform("mean"); O[c + "d"] = O[c] - O[c + "m"]
O["ng"] = O.groupby(k).y.transform("size")
# 成分別の誤差
print("\n成分別の RMSE(グループ平均 / グループ内):")
for r in ("U", "V", "S"):
    for nm, m in (("buy", O.buy), ("他", ~O.buy)):
        g = O[(O.role == r) & m]
        print(f"  {r} {nm:4s} n={len(g):3d} | v6: 平均 {rm(g.vm - g.ym):.3f} 内 {rm(g.vd - g.yd):.3f} | 校正: 平均 {rm(g.cm - g.ym):.3f} 内 {rm(g.cd - g.yd):.3f} | グループ内の誤差の相関 {np.corrcoef(g.vd - g.yd, g.cd - g.yd)[0, 1]:+.2f} 平均の誤差の相関 {np.corrcoef(g.vm - g.ym, g.cm - g.ym)[0, 1]:+.2f}")
def conv(v, c, y, icpt=True):
    best = None
    for w1 in np.linspace(0, 1, 501):
        q = w1 * v + (1 - w1) * c; ic = (y - q).mean() if icpt else 0.0; s = ((y - q - ic) ** 2).sum()
        if best is None or s < best[0]: best = (s, ic, w1)
    return float(best[1]), float(best[2])
def fit(a, model):
    P = {}
    if model in ("A", "D"):
        P["all"] = conv(a.v.values, a.c.values, a.y.values)
    else:
        if model == "H4":
            for flag in (True, False): aa = a[a.buy == flag]; P[("w", flag)] = conv(aa.vd.values, aa.cd.values, aa.yd.values, icpt=False)[1]
        else:
            w = conv(a.vd.values, a.cd.values, a.yd.values, icpt=False)[1]; P[("w", True)] = w; P[("w", False)] = w
        if model == "H1": b = conv(a.vm.values, a.cm.values, a.ym.values); P[("b", True)] = b; P[("b", False)] = b
        elif model == "H2":
            for flag in (True, False): aa = a[a.buy == flag]; P[("b", flag)] = conv(aa.vm.values, aa.cm.values, aa.ym.values)
        else:
            P[("b", True)] = (0.0, 0.0); aa = a[~a.buy]; P[("b", False)] = conv(aa.vm.values, aa.cm.values, aa.ym.values)
    return P
def pred(b, model, P):
    if model == "A": ic, w = P["all"]; return ic + w * b.v + (1 - w) * b.c
    if model == "D": ic, w = P["all"]; return pd.Series(np.where(b.buy, b.c, ic + w * b.v + (1 - w) * b.c), index=b.index)
    out = pd.Series(0.0, index=b.index)
    for flag in (True, False):
        m = b.buy == flag; ic, wb = P[("b", flag)]; ww = P[("w", flag)]
        out[m] = ic + wb * b.vm[m] + (1 - wb) * b.cm[m] + ww * b.vd[m] + (1 - ww) * b.cd[m]
    return out
MODELS = ["A", "D", "H1", "H2", "H3", "H4"]
for mdl in MODELS:
    O["p" + mdl] = np.nan
    for f in sorted(O.fold.unique()):
        a = O[O.fold != f]; b = O[O.fold == f]; O.loc[b.index, "p" + mdl] = pred(b, mdl, fit(a, mdl)).values
rows = []
for mdl in MODELS + ["c", "v"]:
    r = {"モデル": {"c": "校正のみ", "v": "v6 のみ"}.get(mdl, mdl)}; col = mdl if mdl in ("c", "v") else "p" + mdl
    for role in ("U", "V", "S"):
        m = O.role == role; e = O[col] - O.y
        r[f"{role} 全"] = rm(e[m]); r[f"{role} buy"] = rm(e[m & O.buy]); r[f"{role} 他"] = rm(e[m & ~O.buy])
    r["全観測"] = rm(O[col] - O.y); rows.append(r)
print("\nCV RMSE(外側 = fold_l2)"); print(pd.DataFrame(rows).round(4).to_string(index=False))
print("\n全体当てはめの係数:")
for mdl in MODELS: print(f"  {mdl}: ", {str(k_): (tuple(round(x, 3) for x in v_) if isinstance(v_, tuple) else round(v_, 3)) for k_, v_ in fit(O, mdl).items()})
print("  役ごとのグループ内の重み:", {r: round(conv(O.vd[O.role == r].values, O.cd[O.role == r].values, O.yd[O.role == r].values, icpt=False)[1], 3) for r in ("U", "V", "S")})
print("  分割ごとのグループ内の重み(H1):", [round(fit(O[O.fold != f], "H1")[("w", True)], 3) for f in sorted(O.fold.unique())])
print("  分割ごとの平均の係数(H3, buy 型以外):", [tuple(round(x, 3) for x in fit(O[O.fold != f], "H3")[("b", False)]) for f in sorted(O.fold.unique())])
O.to_parquet("/tmp/v6/nonK_obs2.parquet")
# 既知役でも成分を見る(参考)
T["gk"] = T.fine + "_" + T.fold_l1.astype(str)
for c, nm in (("v6K", "v6"), ("cal_L1", "校正"), ("finK", "スタック")):
    e = T[c] - T.truth; bt = e.groupby(T.gk).transform("mean"); print(f"  既知役 {nm}: 全 {rm(e):.4f} グループ(分割ごと)平均 {rm(bt):.4f} 内 {rm(e - bt):.4f}")
