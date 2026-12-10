"""最終の役別スタック。
  既知役: v6K(a+b 平均) と cal_L1。外側 = fold_l1。
  未知役: U(カテゴリ群抜き, a+b 平均, cal_L2) と V(カテゴリ 1 つ抜き, a, cal_V) をプールして当てはめ。外側 = fold_l2(同じカテゴリ群の U・V を両方とも外す)。
出力: /tmp/v6/train_final.parquet(CV 予測), /tmp/v6/stack_params.json"""
import sys, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250)
def rm(e): return float(np.sqrt(np.nanmean(np.asarray(e, float) ** 2)))
T = pd.read_parquet("/tmp/v6/train_eval3.parquet")
def fit_conv(v, c, y):
    best = None
    for w1 in np.linspace(0, 1, 1001):
        q = w1 * v + (1 - w1) * c; ic = (y - q).mean(); s = ((y - q - ic) ** 2).sum()
        if best is None or s < best[0]: best = (s, ic, w1)
    return float(best[1]), float(best[2])
# ---- 既知役
pK = pd.Series(np.nan, index=T.index); WK = []
for f in sorted(T.fold_l1.unique()):
    a = T[T.fold_l1 != f]; b = T[T.fold_l1 == f]; ic, w = fit_conv(a.v6K.values, a.cal_L1.values, a.truth.values); pK[b.index] = ic + w * b.v6K + (1 - w) * b.cal_L1; WK.append((ic, w))
PK = fit_conv(T.v6K.values, T.cal_L1.values, T.truth.values)
e = pK - T.truth; bt = e.groupby(T.cat).transform("mean")
print(f"既知役: CV rmse {rm(e):.4f} (間 {rm(bt):.4f} / 内 {rm(e - bt):.4f}) 校正のみ {rm(T.cal_L1 - T.truth):.4f} | 全体当てはめ: 切片 {PK[0]:+.4f} v6 の重み {PK[1]:.3f} | 分割ごと 切片 {min(w[0] for w in WK):+.3f}〜{max(w[0] for w in WK):+.3f} 重み {min(w[1] for w in WK):.2f}〜{max(w[1] for w in WK):.2f}")
# ---- 未知役(プール)
def pooled(d):
    return np.concatenate([d.v6U.values, d.v6V.values]), np.concatenate([d.cal_L2.values, d.cal_V.values]), np.concatenate([d.truth.values, d.truth.values])
pU = pd.Series(np.nan, index=T.index); pV = pd.Series(np.nan, index=T.index); WU = []
for f in sorted(T.fold_l2.unique()):
    a = T[T.fold_l2 != f]; b = T[T.fold_l2 == f]; ic, w = fit_conv(*pooled(a)); WU.append((ic, w))
    pU[b.index] = ic + w * b.v6U + (1 - w) * b.cal_L2; pV[b.index] = ic + w * b.v6V + (1 - w) * b.cal_V
PU = fit_conv(*pooled(T))
for nm, p, cal in (("U(カテゴリ群抜き)", pU, "cal_L2"), ("V(カテゴリ 1 つ抜き)", pV, "cal_V")):
    e = p - T.truth; bt = e.groupby(T.cat).transform("mean")
    print(f"未知役 {nm}: プール係数での CV rmse {rm(e):.4f} (間 {rm(bt):.4f} / 内 {rm(e - bt):.4f}, bias {e.mean():+.4f}) 校正のみ {rm(T[cal] - T.truth):.4f}")
print(f"  未知役の係数(プール, 全体当てはめ): 切片 {PU[0]:+.4f} v6 の重み {PU[1]:.3f} | 分割ごと 切片 {min(w[0] for w in WU):+.3f}〜{max(w[0] for w in WU):+.3f} 重み {min(w[1] for w in WU):.2f}〜{max(w[1] for w in WU):.2f}")
# 参考: U と V の平均を 1 つの推定として使った場合
T["v6UV"] = (T.v6U + T.v6V) / 2; T["calUV"] = (T.cal_L2 + T.cal_V) / 2
p2 = pd.Series(np.nan, index=T.index)
for f in sorted(T.fold_l2.unique()):
    a = T[T.fold_l2 != f]; b = T[T.fold_l2 == f]; ic, w = fit_conv(a.v6UV.values, a.calUV.values, a.truth.values); p2[b.index] = ic + w * b.v6UV + (1 - w) * b.calUV
print(f"  参考: U と V の推定を平均してから当てはめた場合の CV rmse {rm(p2 - T.truth):.4f} (3 回分の平均に相当。テストは 2 回分)")
T["finK"] = pK; T["finU"] = pU; T["finV"] = pV
T.to_parquet("/tmp/v6/train_final.parquet")
json.dump({"aK": PK[0], "wK": PK[1], "aU": PU[0], "wU": PU[1]}, open("/tmp/v6/stack_params.json", "w"))
print(json.load(open("/tmp/v6/stack_params.json")))
