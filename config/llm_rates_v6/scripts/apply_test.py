"""v6(a+b)と校正ベース率の役別スタックを学習 188 問で当てはめ、テスト 138 問の水準を作る。"""
import sys, glob, warnings
sys.path.insert(0, "/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.special import logit, expit
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
def L(p): return logit(np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3))
def rm(e): return float(np.sqrt(np.nanmean(np.asarray(e, float) ** 2)))
T = pd.read_parquet("/tmp/v6/train_eval2.parquet")
def fit_conv(v, cal):
    best = None
    for w1 in np.linspace(0, 1, 1001):
        q = w1 * T[v].values + (1 - w1) * T[cal].values; ic = (T.truth.values - q).mean(); s = ((T.truth.values - q - ic) ** 2).sum()
        if best is None or s < best[0]: best = (s, ic, w1)
    return best[1], best[2], float(np.sqrt(best[0] / len(T)))
PK = fit_conv("v6K", "cal_L1"); PU = fit_conv("v6U", "cal_L2")
print(f"既知役の係数(学習 188 問): 切片 {PK[0]:+.4f}, v6 の重み {PK[1]:.3f}, 校正の重み {1 - PK[1]:.3f} (当てはめ RMSE {PK[2]:.4f})")
print(f"未知役の係数(学習 188 問): 切片 {PU[0]:+.4f}, v6 の重み {PU[1]:.3f}, 校正の重み {1 - PU[1]:.3f} (当てはめ RMSE {PU[2]:.4f})")
te = pd.read_csv("/tmp/v6/test_table.csv").set_index("qid")
va = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("/tmp/v6/runs/T*/out_a.csv"))]).set_index("qid").rate_pct.reindex(te.index)
vb = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("/tmp/v6/runs_b/T*/out_b.csv"))]).set_index("qid").rate_pct.reindex(te.index)
assert va.notna().all() and vb.notna().all() and len(va) == 138
D = pd.DataFrame({"brand": te.brand, "cat": te.category, "known": ~te.category_group.str.startswith("("), "v6a": L(va / 100), "v6b": L(vb / 100)}, index=te.index)
D["v6"] = (D.v6a + D.v6b) / 2
D["cal_zs"] = L(pd.read_parquet("/tmp/v6/test_cal_llm_rate_ens.parquet").cal.reindex(te.index).values)
TL = pd.read_parquet("/tmp/rootcause/test_levels.parquet"); D["cal_fs"] = TL.cal.reindex(te.index); D["m2"] = TL.m2.reindex(te.index); D["F_full"] = TL.F_full.reindex(te.index); D["F_zs"] = TL.F_zs.reindex(te.index)
print(f"\nテスト: a と b の差 RMS {rm(D.v6a - D.v6b):.4f} (平均 b-a {(D.v6b - D.v6a).mean():+.4f}; 既知 {rm((D.v6a - D.v6b)[D.known]):.4f} / 未知 {rm((D.v6a - D.v6b)[~D.known]):.4f})  ※学習側: 既知役 0.0775 / 未知役 0.1371")
print(f"テスト: v6 - 校正(ゼロショット基準) の平均: 既知 {(D.v6 - D.cal_zs)[D.known].mean():+.4f} / 未知 {(D.v6 - D.cal_zs)[~D.known].mean():+.4f}   ※学習側: 既知役 {(T.v6K - T.cal_L1).mean():+.4f} / 未知役 {(T.v6U - T.cal_L2).mean():+.4f}")
print(f"テスト: v6 - 校正 の SD: 既知 {(D.v6 - D.cal_zs)[D.known].std():.4f} / 未知 {(D.v6 - D.cal_zs)[~D.known].std():.4f}   ※学習側: 既知役 {(T.v6K - T.cal_L1).std():.4f} / 未知役 {(T.v6U - T.cal_L2).std():.4f}")
D["n1"] = np.where(D.known, PK[0] + PK[1] * D.v6 + (1 - PK[1]) * D.cal_zs, PU[0] + PU[1] * D.v6 + (1 - PU[1]) * D.cal_zs)
D["n1_allK"] = PK[0] + PK[1] * D.v6 + (1 - PK[1]) * D.cal_zs; D["n1_allU"] = PU[0] + PU[1] * D.v6 + (1 - PU[1]) * D.cal_zs
D["d"] = D.n1 - D.m2
print(f"\n新しい水準 n1 と m2 の水準の差 (logit): 全体 平均 {D.d.mean():+.4f} RMS {rm(D.d):.4f} / 既知 68 平均 {D.d[D.known].mean():+.4f} RMS {rm(D.d[D.known]):.4f} / 未知 70 平均 {D.d[~D.known].mean():+.4f} RMS {rm(D.d[~D.known]):.4f}")
g = D.groupby(["known", "cat"]).agg(n=("n1", "size"), v6=("v6", lambda s: expit(s).mean() * 100), cal_zs=("cal_zs", lambda s: expit(s).mean() * 100), n1=("n1", lambda s: expit(s).mean() * 100), m2=("m2", lambda s: expit(s).mean() * 100), d=("d", "mean"))
print(g.round(2).to_string())
D.to_parquet("/tmp/v6/test_level_n1.parquet")
pd.Series({"aK": PK[0], "wK": PK[1], "aU": PU[0], "wU": PU[1]}).to_json("/tmp/v6/stack_params.json")
