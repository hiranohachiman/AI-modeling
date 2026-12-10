"""未知役のスタックを buy 型とそれ以外で分けるべきかを、学習データの CV で確かめる。"""
import sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250)
def rm(e): return float(np.sqrt(np.nanmean(np.asarray(e, float) ** 2)))
T = pd.read_parquet("/tmp/v6/train_final.parquet"); T["buy"] = T.qtype == "buy"
def fit_conv(v, c, y):
    best = None
    for w1 in np.linspace(0, 1, 1001):
        q = w1 * v + (1 - w1) * c; ic = (y - q).mean(); s = ((y - q - ic) ** 2).sum()
        if best is None or s < best[0]: best = (s, ic, w1)
    return float(best[1]), float(best[2])
def pooled(d): return np.concatenate([d.v6U.values, d.v6V.values]), np.concatenate([d.cal_L2.values, d.cal_V.values]), np.concatenate([d.truth.values, d.truth.values])
print("未知役・全体当てはめ:  全問", fit_conv(*pooled(T)), " buy 型", fit_conv(*pooled(T[T.buy])), " buy 型以外", fit_conv(*pooled(T[~T.buy])))
for c in ("appliance", "beauty", "beverage"):
    print(f"   buy 型で {c} を抜いた当てはめ:", fit_conv(*pooled(T[T.buy & (T.cat != c)])))
# CV: 外側 = fold_l2(buy 型の 3 カテゴリは fold 0/1/3 に分かれている)
res = {k: pd.Series(np.nan, index=T.index) for k in ("A_U", "A_V", "B_U", "B_V", "C_U", "C_V")}
for f in sorted(T.fold_l2.unique()):
    a = T[T.fold_l2 != f]; b = T[T.fold_l2 == f]
    ic, w = fit_conv(*pooled(a)); res["A_U"][b.index] = ic + w * b.v6U + (1 - w) * b.cal_L2; res["A_V"][b.index] = ic + w * b.v6V + (1 - w) * b.cal_V
    for flag in (True, False):
        aa = a[a.buy == flag]; bb = b[b.buy == flag]
        if len(bb) == 0: continue
        ic, w = fit_conv(*pooled(aa)); res["B_U"][bb.index] = ic + w * bb.v6U + (1 - w) * bb.cal_L2; res["B_V"][bb.index] = ic + w * bb.v6V + (1 - w) * bb.cal_V
        # C: buy 型は校正だけ(切片も入れない), それ以外は B と同じ
        if flag: res["C_U"][bb.index] = bb.cal_L2; res["C_V"][bb.index] = bb.cal_V
        else: res["C_U"][bb.index] = res["B_U"][bb.index]; res["C_V"][bb.index] = res["B_V"][bb.index]
print("\nCV RMSE(外側 = fold_l2)")
for k, nm in (("A", "A: 全問で 1 組の係数"), ("B", "B: buy 型とそれ以外で別の係数"), ("C", "C: buy 型は校正のみ、それ以外は別係数")):
    for r in ("U", "V"):
        e = res[f"{k}_{r}"] - T.truth
        print(f"  {nm:32s} {r} 役の推定: 全 {rm(e):.4f} / buy 型 {rm(e[T.buy]):.4f} (bias {e[T.buy].mean():+.3f}) / それ以外 {rm(e[~T.buy]):.4f} (bias {e[~T.buy].mean():+.3f})")
print("  校正のみ: U", f"{rm(T.cal_L2 - T.truth):.4f} buy {rm((T.cal_L2 - T.truth)[T.buy]):.4f} 他 {rm((T.cal_L2 - T.truth)[~T.buy]):.4f}", " V", f"{rm(T.cal_V - T.truth):.4f} buy {rm((T.cal_V - T.truth)[T.buy]):.4f} 他 {rm((T.cal_V - T.truth)[~T.buy]):.4f}")
# 既知役でも同じ確認
resK = {k: pd.Series(np.nan, index=T.index) for k in ("A", "B")}
for f in sorted(T.fold_l1.unique()):
    a = T[T.fold_l1 != f]; b = T[T.fold_l1 == f]
    ic, w = fit_conv(a.v6K.values, a.cal_L1.values, a.truth.values); resK["A"][b.index] = ic + w * b.v6K + (1 - w) * b.cal_L1
    for flag in (True, False):
        aa = a[a.buy == flag]; bb = b[b.buy == flag]; ic, w = fit_conv(aa.v6K.values, aa.cal_L1.values, aa.truth.values); resK["B"][bb.index] = ic + w * bb.v6K + (1 - w) * bb.cal_L1
print("\n既知役: 全体当てはめ 全問", fit_conv(T.v6K.values, T.cal_L1.values, T.truth.values), " buy 型", fit_conv(T[T.buy].v6K.values, T[T.buy].cal_L1.values, T[T.buy].truth.values), " 他", fit_conv(T[~T.buy].v6K.values, T[~T.buy].cal_L1.values, T[~T.buy].truth.values))
for k in ("A", "B"):
    e = resK[k] - T.truth; print(f"  既知役 {k}: 全 {rm(e):.4f} / buy 型 {rm(e[T.buy]):.4f} / それ以外 {rm(e[~T.buy]):.4f}")
