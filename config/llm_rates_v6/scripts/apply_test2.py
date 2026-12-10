"""テスト 138 問の水準(n1)を作る。役の決め方: アンカー(学習 188 問)に「同じカテゴリ群かつ同じ設問形(qtype)」の設問があれば既知役、無ければ未知役。"""
import sys, glob, json, warnings
sys.path.insert(0, "/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.special import logit, expit
from data import CFG, question_meta
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
def L(p): return logit(np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3))
def rm(e): return float(np.sqrt(np.nanmean(np.asarray(e, float) ** 2)))
P = json.load(open("/tmp/v6/stack_params.json"))
qm = question_meta(); tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str}).set_index("qid")
pairs = set(zip(qm.category, qm.qtype)); cats = set(qm.category)
te = pd.read_csv("/tmp/v6/test_table.csv").set_index("qid")
known_cat = tq.train_category.isin(cats).reindex(te.index)
known = pd.Series([(c, t) in pairs for c, t in zip(tq.train_category.reindex(te.index), tq.qtype.reindex(te.index))], index=te.index)
print("既知カテゴリ(従来の定義):", int(known_cat.sum()), " うち設問形も同じ(既知役として扱う):", int(known.sum()))
print("カテゴリは既知だが設問形が違う(未知役として扱う):"); print(pd.DataFrame({"brand": te.brand, "cat": te.category, "train_cat": tq.train_category.reindex(te.index), "qtype": tq.qtype.reindex(te.index)})[known_cat & ~known].to_string())
print("学習側の (カテゴリ, 設問形):", sorted(pairs))
va = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("/tmp/v6/runs/T*/out_a.csv"))]).set_index("qid").rate_pct.reindex(te.index)
vb = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("/tmp/v6/runs_b/T*/out_b.csv"))]).set_index("qid").rate_pct.reindex(te.index)
D = pd.DataFrame({"brand": te.brand, "cat": te.category, "known_cat": known_cat, "known": known, "v6a": L(va / 100), "v6b": L(vb / 100)}, index=te.index); D["v6"] = (D.v6a + D.v6b) / 2
D["cal_zs"] = L(pd.read_parquet("/tmp/v6/test_cal_llm_rate_ens.parquet").cal.reindex(te.index).values)
TL = pd.read_parquet("/tmp/rootcause/test_levels.parquet")
for c in ("cal", "m2", "F_full", "F_zs", "F_v4", "F_v5", "F_webv2", "F_3fam"): D[c] = TL[c].reindex(te.index)
K = P["aK"] + P["wK"] * D.v6 + (1 - P["wK"]) * D.cal_zs; U = P["aU"] + P["wU"] * D.v6 + (1 - P["wU"]) * D.cal_zs
D["n1"] = np.where(D.known, K, U); D["n1_catrule"] = np.where(D.known_cat, K, U); D["lvK"] = K; D["lvU"] = U
D["d"] = D.n1 - D.m2
print(f"\nn1 と m2 の水準の差 (logit): 全体 平均 {D.d.mean():+.4f} RMS {rm(D.d):.4f} | 既知役 {int(D.known.sum())} 問 平均 {D.d[D.known].mean():+.4f} RMS {rm(D.d[D.known]):.4f} | 未知役 {int((~D.known).sum())} 問 平均 {D.d[~D.known].mean():+.4f} RMS {rm(D.d[~D.known]):.4f}")
print(f"n1 と校正(cal_zs)の差: 既知役 平均 {(D.n1 - D.cal_zs)[D.known].mean():+.4f} / 未知役 平均 {(D.n1 - D.cal_zs)[~D.known].mean():+.4f} ; m2 と校正(cal_zs): 既知役 {(D.m2 - D.cal_zs)[D.known].mean():+.4f} / 未知役 {(D.m2 - D.cal_zs)[~D.known].mean():+.4f}")
g = D.groupby(["known", "cat"]).agg(n=("n1", "size"), v6=("v6", lambda s: expit(s).mean() * 100), cal_zs=("cal_zs", lambda s: expit(s).mean() * 100), n1=("n1", lambda s: expit(s).mean() * 100), m2=("m2", lambda s: expit(s).mean() * 100), d=("d", "mean"))
print(g.round(2).to_string())
D.to_parquet("/tmp/v6/test_level_n1.parquet")
