"""LOCO(カテゴリを 1 つだけ抜く = テストの未知カテゴリと同じ条件)での v6 と校正ベース率の評価、スタックの係数。"""
import os, sys, glob, warnings
os.environ["CAL_QTYPE_FIX"] = "1"; os.environ["BRAND_ATTR_FILE"] = "brand_attributes_v2.csv"; os.environ["LLM_RATE_COL"] = "llm_rate_ens"; os.environ.pop("BASE_RATE_MODE", None)
sys.path.insert(0, "/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.special import logit, expit
from data import question_meta
from model_lgb import base_rates, train_qinfo
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
def L(p): return logit(np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3))
def rm(e): return float(np.sqrt(np.nanmean(np.asarray(e, float) ** 2)))
T = pd.read_parquet("/tmp/v6/train_eval2.parquet")
qm = question_meta()
# 校正ベース率(LOCO)
out = {}
for c in sorted(qm.category.unique()):
    trq = train_qinfo(qm.qid[qm.category != c].tolist()); vaq = train_qinfo(qm.qid[qm.category == c].tolist()); _, b = base_rates(trq, vaq, True); out.update(b.to_dict())
T["cal_V"] = pd.Series(L(pd.Series(out).reindex(T.index).values), index=T.index)
for tag in ("a", "b"):
    fs = sorted(glob.glob(f"/tmp/v6/runs_v/V_*/out_{tag}.csv"))
    if len(fs) < 16: continue
    for f in fs:
        t = pd.read_csv(os.path.dirname(f) + "/targets.csv"); o = pd.read_csv(f); assert list(t.qid) == list(o.qid) and o.rate_pct.notna().all(), f
    d = pd.concat([pd.read_csv(f) for f in fs]).set_index("qid").rate_pct; assert len(d) == 188
    T[f"v6V_{tag}"] = pd.Series(L(d.values / 100), index=d.index).reindex(T.index)
    print(f"V {tag}: 実測と小数第 1 位まで一致 {int((d.reindex(T.index).round(1) == T.act.round(1)).sum())} / 188")
vc = [c for c in T.columns if c.startswith("v6V_")]; T["v6V"] = T[vc].mean(1)
print("\n=== 未知カテゴリ役の 2 つの作り方: U(カテゴリ群 5 分割) と V(カテゴリを 1 つだけ抜く) ===")
for nm, c in (("v6U_a", "v6U_a"), ("v6U(a+b)", "v6U"), ("校正 cal_L2", "cal_L2")) + tuple((c, c) for c in vc) + (("v6V(平均)", "v6V"), ("校正 cal_V", "cal_V")):
    e = T[c] - T.truth; bt = e.groupby(T.cat).transform("mean")
    print(f"  {nm:12s} rmse {rm(e):.4f} bias {e.mean():+.4f} カテゴリ間 {rm(bt):.4f} 内 {rm(e - bt):.4f}")
print("  誤差相関: v6V と cal_V %.3f / v6V と v6U_a %.3f" % (np.corrcoef(T.v6V - T.truth, T.cal_V - T.truth)[0, 1], np.corrcoef(T.v6V - T.truth, T.v6U_a - T.truth)[0, 1]))
g = T.groupby("cat").apply(lambda d: pd.Series({"n": len(d), "truth%": expit(d.truth).mean() * 100, "v6U_a": (d.v6U_a - d.truth).mean(), "v6V": (d.v6V - d.truth).mean(), "cal_L2": (d.cal_L2 - d.truth).mean(), "cal_V": (d.cal_V - d.truth).mean()}))
print("\nカテゴリ別の平均誤差 (logit):"); print(g.round(3).to_string())
print("カテゴリ平均誤差の平均(カテゴリを同じ重みで): v6V %+.4f / cal_V %+.4f ; SD: v6V %.4f / cal_V %.4f" % (g.v6V.mean(), g.cal_V.mean(), g.v6V.std(), g.cal_V.std()))
def fit_conv(d, v, cal):
    best = None
    for w1 in np.linspace(0, 1, 201):
        q = w1 * d[v].values + (1 - w1) * d[cal].values; ic = (d.truth.values - q).mean(); s = ((d.truth.values - q - ic) ** 2).sum()
        if best is None or s < best[0]: best = (s, ic, w1)
    return best[1], best[2]
def cv(v, cal, unit):
    p = pd.Series(np.nan, index=T.index); W = []
    for f in sorted(T[unit].unique()):
        a = T[T[unit] != f]; b = T[T[unit] == f]; ic, w = fit_conv(a, v, cal); p[b.index] = ic + w * b[v].values + (1 - w) * b[cal].values; W.append((ic, w))
    return p, np.array(W)
print("\n=== スタック(切片 + 凸結合)の外側 RMSE ===")
for v, cal, unit in (("v6U", "cal_L2", "fold_l2"), ("v6V", "cal_V", "cat"), ("v6V", "cal_V", "fold_l2")):
    p, W = cv(v, cal, unit); e = p - T.truth; bt = e.groupby(T.cat).transform("mean"); ic, w = fit_conv(T, v, cal)
    print(f"  {v}+{cal} (外側の単位 {unit}): CV rmse {rm(e):.4f} (間 {rm(bt):.4f} / 内 {rm(e - bt):.4f})  全体当てはめ: 切片 {ic:+.4f} v6 の重み {w:.3f}  分割ごとの切片 {W[:,0].min():+.3f}〜{W[:,0].max():+.3f} 重み {W[:,1].min():.2f}〜{W[:,1].max():.2f}")
    T[f"stack_{v}_{unit}"] = p
# カテゴリを同じ重みにした当てはめ(設問数の多いカテゴリに引っ張られないか)
wts = 1.0 / T.groupby("cat").truth.transform("size")
best = None
for w1 in np.linspace(0, 1, 201):
    q = w1 * T.v6V + (1 - w1) * T.cal_V; ic = np.average(T.truth - q, weights=wts); s = np.average((T.truth - q - ic) ** 2, weights=wts)
    if best is None or s < best[0]: best = (s, ic, w1)
print(f"  カテゴリ等重みでの当てはめ: 切片 {best[1]:+.4f} v6 の重み {best[2]:.3f}")
T.to_parquet("/tmp/v6/train_eval3.parquet")
