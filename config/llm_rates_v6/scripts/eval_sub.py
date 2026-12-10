"""S 役(同じカテゴリ群のアンカーはあるが、同じ小分類・同じ設問形のアンカーが無い)の評価。
既知役(K)の係数と未知役(U+V)の係数のどちらが合うか、S 役だけで当てはめた係数はどうか、を学習データで確かめる。"""
import os, sys, glob, json, warnings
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
T = pd.read_parquet("/tmp/v6/train_final.parquet"); P = json.load(open("/tmp/v6/stack_params.json"))
qm = question_meta(); allq = qm.qid.tolist()
A = pd.read_csv("/tmp/v6/runs_s/s_assign.csv")
# 水(おいしい水)は K 役の実行がそのまま S 条件(アンカーの飲料は茶 2 つだけ)
water = T.index[(T.cat == "beverage") & ~T.index.isin(A.qid)]
A = pd.concat([A, pd.DataFrame({"qid": water, "run": "bev_water(K 役の値)"})], ignore_index=True)
v6S = {}; calS = {}
for run, g in A.groupby("run"):
    tq_ = g.qid.tolist()
    if run.startswith("bev_water"):
        for q in tq_: v6S[q] = T.v6K_a[q]
    else:
        o = pd.read_csv(f"/tmp/v6/runs_s/S_{run}/out_a.csv"); t = pd.read_csv(f"/tmp/v6/runs_s/S_{run}/targets.csv")
        assert list(o.qid) == list(t.qid) and o.rate_pct.notna().all() and set(o.qid) == set(tq_), run
        v6S.update(dict(zip(o.qid, L(o.rate_pct.values / 100))))
    trq = train_qinfo([q for q in allq if q not in set(tq_)]); vaq = train_qinfo(tq_); _, b = base_rates(trq, vaq, True)
    calS.update(dict(zip(b.index, L(b.values))))
S = T.loc[A.qid].copy(); S["run"] = A.run.values; S["v6S"] = pd.Series(v6S).reindex(S.index); S["cal_S"] = pd.Series(calS).reindex(S.index)
S["diffq"] = S.run.str.startswith(("telecom", "video"))      # 設問形が違う組
S["kK"] = P["aK"] + P["wK"] * S.v6S + (1 - P["wK"]) * S.cal_S      # 既知役の係数を当てた水準
S["kU"] = P["aU"] + P["wU"] * S.v6S + (1 - P["wU"]) * S.cal_S      # 未知役の係数を当てた水準
print("実測と小数第 1 位まで一致:", int((expit(S.v6S).mul(100).round(1) == S.act.round(1)).sum()), "/", len(S))
rows = []
for run, g in S.groupby("run", sort=False):
    rows.append({"run": run, "n": len(g), "真値%": expit(g.truth).mean() * 100, "v6S%": expit(g.v6S).mean() * 100, "v6S bias": (g.v6S - g.truth).mean(), "v6S rmse": rm(g.v6S - g.truth), "v6K bias": (g.v6K_a - g.truth).mean(), "v6V bias": (g.v6V - g.truth).mean(),
                 "calS bias": (g.cal_S - g.truth).mean(), "calS rmse": rm(g.cal_S - g.truth), "K係数 rmse": rm(g.kK - g.truth), "U係数 rmse": rm(g.kU - g.truth), "K係数 bias": (g.kK - g.truth).mean(), "U係数 bias": (g.kU - g.truth).mean()})
print(pd.DataFrame(rows).round(3).to_string(index=False))
def fit_conv(v, c, y):
    best = None
    for w1 in np.linspace(0, 1, 1001):
        q = w1 * v + (1 - w1) * c; ic = (y - q).mean(); s = ((y - q - ic) ** 2).sum()
        if best is None or s < best[0]: best = (s, ic, w1)
    return float(best[1]), float(best[2])
for nm, m in (("同じ設問形・小分類だけ違う (appliance/beauty/biz_tool/beverage)", ~S.diffq), ("設問形が違う (telecom/video)", S.diffq), ("S 役すべて", S.diffq | ~S.diffq)):
    g = S[m]
    print(f"\n=== {nm}: {len(g)} 問 ===")
    for k, c in (("v6 単体 (S 役)", "v6S"), ("v6 単体 (既知役 K, 同じ設問)", "v6K_a"), ("v6 単体 (未知役 V, 同じ設問)", "v6V"), ("校正 (S 役)", "cal_S"), ("既知役の係数を当てる", "kK"), ("未知役の係数を当てる", "kU")):
        e = g[c] - g.truth; bt = e.groupby(g.run).transform("mean")
        print(f"  {k:28s} rmse {rm(e):.4f} bias {e.mean():+.4f} 組の間 {rm(bt):.4f} 内 {rm(e - bt):.4f}")
    ic, w = fit_conv(g.v6S.values, g.cal_S.values, g.truth.values); print(f"  S 役だけで当てはめた係数: 切片 {ic:+.4f} v6 の重み {w:.3f} (当てはめ内 rmse {rm(ic + w * g.v6S + (1 - w) * g.cal_S - g.truth):.4f})")
    # カテゴリ抜き CV
    p = pd.Series(np.nan, index=g.index)
    for c in g.cat.unique():
        a = g[g.cat != c]; b = g[g.cat == c]; ic, w = fit_conv(a.v6S.values, a.cal_S.values, a.truth.values); p[b.index] = ic + w * b.v6S + (1 - w) * b.cal_S
    print(f"  S 役の係数(カテゴリ抜き CV): rmse {rm(p - g.truth):.4f}")
    # 重みを連続的に動かしたとき(切片は 0.03 と 0.117 の 2 通り)
    for ic0 in (P["aK"], P["aU"]):
        print("   切片 %+.3f のとき v6 の重み別 rmse: " % ic0 + " ".join(f"{w:.1f}:{rm(ic0 + w * g.v6S + (1 - w) * g.cal_S - g.truth):.3f}" for w in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)))
S.to_parquet("/tmp/v6/train_sub.parquet")
