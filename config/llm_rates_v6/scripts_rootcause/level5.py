"""水準のやり直し 5: テスト側で、v4/v5 系統が他の系統(10 月作成の few-shot / zero-shot、校正ベース率)からカテゴリ単位でどちらへずれているか。
HANDOFF 9 章に記録された LB 探索のカテゴリ別推定(符号のみ使用)との一致を確認する。開示用の診断であり、パラメータ算出には使わない。"""
import sys, os, warnings
sys.path.insert(0, "/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/src")
warnings.filterwarnings("ignore")
os.environ["CAL_QTYPE_FIX"] = "1"; os.environ["BRAND_ATTR_FILE"] = "brand_attributes_v2.csv"; os.environ["LLM_RATE_COL"] = "llm_rate_fs_v2"; os.environ.pop("BASE_RATE_MODE", None)
import numpy as np, pandas as pd
from scipy.special import logit, expit
from data import ART, CFG, question_meta
from model_lgb import base_rates, train_qinfo
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
def L(p):
    v = logit(np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3))
    return pd.Series(v, index=p.index) if isinstance(p, pd.Series) else v
tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str}).set_index("qid")
te_q = tq[["wave", "n_choices", "qtype", "train_category", "brand_name", "picat", "scale", "test_category"]].rename(columns={"train_category": "category"})
_, base = base_rates(train_qinfo(question_meta()["qid"].tolist()), te_q, True)
V4 = CFG / "llm_rates_v4"; OLD = CFG / "llm_rates"
def old(fn):
    df = pd.read_csv(OLD / fn); df.columns = [c.strip().lower() for c in df.columns]
    s = pd.to_numeric(df.drop_duplicates("qid").set_index("qid")["rate"], errors="coerce")
    return s / 100 if s.max() > 1.5 else s
def v4t(pref, m):
    return pd.concat([pd.read_csv(V4 / f"{pref}_test_{m}_p{i}.csv") for i in (1, 2)]).set_index("qid")["rate_pct"] / 100
D = pd.DataFrame(index=tq.index)
D["cal"] = L(base.reindex(tq.index))
for m in ("claude46", "gemini4", "gpt56", "grok47", "opus55"):
    D[f"full_{m}"] = L(old(f"rate_full_{m}.csv").reindex(tq.index)); D[f"zs_{m}"] = L(old(f"rate_{m}.csv").reindex(tq.index))
for m in ("gpt56", "opus55", "sonnet55"): D[f"webv2_{m}"] = L(old(f"rate_full_webv2_{m}.csv").reindex(tq.index))
for m in ("gem4", "opus55", "gpt56", "sonnet55", "grok47", "claude46", "carbon4"): D[f"v4_{m}"] = L(v4t("v4", m).reindex(tq.index))
for m in ("gem4", "gpt56", "opus55"): D[f"v5_{m}"] = L(v4t("v5", m).reindex(tq.index))
D["F_full"] = D[[c for c in D if c.startswith("full_")]].mean(1); D["F_zs"] = D[[c for c in D if c.startswith("zs_")]].mean(1); D["F_webv2"] = D[[c for c in D if c.startswith("webv2_")]].mean(1)
D["F_v4"] = D[[f"v4_{m}" for m in ("gem4", "opus55", "gpt56", "carbon4")]].mean(1); D["F_v5"] = D[[c for c in D if c.startswith("v5_")]].mean(1)
D["F_v45"] = D[[f"v4_{m}" for m in ("gem4", "opus55", "gpt56", "carbon4")] + [c for c in D if c.startswith("v5_")]].mean(1)
D["F_3fam"] = (D.F_full + D.F_v45 + D.F_zs) / 3
D["m2"] = 0.55 * D.F_3fam + 0.45 * D.cal
D["clean_ref"] = (D.F_full + D.F_zs) / 2          # 10 月に作った 2 系統(LB 探索より前)
D["cat"] = tq.test_category; D["known"] = tq.train_category.notna(); D["qtype"] = tq.qtype; D["brand"] = tq.brand_name
D.to_parquet("/tmp/rootcause/test_levels.parquet")
print("テスト 138 問: 系統間の差の RMS (logit)")
fams = ["cal", "F_full", "F_zs", "F_webv2", "F_v4", "F_v5", "v4_gem4", "m2"]
M = pd.DataFrame({a: {b: float(np.sqrt(((D[a] - D[b]) ** 2).mean())) for b in fams} for a in fams}); print(M.round(3).to_string())
# HANDOFF 9 章の LB 探索カテゴリ別推定(符号)。test_category 名への対応
lb = {"beer": -0.32, "calpis": -0.32, "deodorizer": -0.31, "laundry": -0.28, "fabric_softener": -0.20, "loan": -0.17, "barley_tea": -0.16, "carbonated": -0.13, "sparkling_water": -0.12,
      "railway": +0.44, "fast_food": +0.26, "real_estate": +0.20, "restaurant": +0.20, "blood_donation": +0.19, "green_tea": +0.18, "housing": +0.16, "moving": +0.15, "topical_analgesic": +0.12, "coffee": +0.12}
G = D.groupby("cat").agg(n=("cal", "size"), known=("known", "first"))
for a, b, nm in (("F_v45", "clean_ref", "v45-10月系統"), ("F_v45", "cal", "v45-cal"), ("v4_gem4", "clean_ref", "gem4-10月系統"), ("F_webv2", "clean_ref", "webv2-10月系統"), ("cal", "clean_ref", "cal-10月系統"), ("F_full", "F_zs", "full-zs")):
    G[nm] = (D[a] - D[b]).groupby(D.cat).mean()
G["LB探索(記録)"] = pd.Series(lb)
print("\nカテゴリ平均の差 (logit)。全体平均を引いた値"); 
for c in G.columns[2:-1]: G[c] = G[c] - np.average(G[c], weights=G.n)
print(G.sort_values("LB探索(記録)").round(3).to_string())
H = G.dropna(subset=["LB探索(記録)"])
print("\nLB 探索に記録のある 19 カテゴリでの相関 (設問数で重み付けせず / 符号一致数)")
for c in G.columns[2:-1]:
    r = np.corrcoef(H[c], H["LB探索(記録)"])[0, 1]; sgn = int((np.sign(H[c]) == np.sign(H["LB探索(記録)"])).sum())
    print(f"  {c:16s} 相関 {r:+.3f}   符号一致 {sgn}/19")
