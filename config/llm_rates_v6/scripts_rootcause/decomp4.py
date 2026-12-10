"""根本見直し 4: カテゴリ別の再テスト上限(同じブランドの別の回の生回答で当てる設問 AUC)と現状の差。"""
import sys, warnings
sys.path.insert(0, "/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.special import logit
from data import ART, question_meta, target_matrices
from metric import fast_auc
qm = question_meta().set_index("qid")
_, ybin, yord = target_matrices()
print("yord の値域:", np.nanmin(yord.values), np.nanmax(yord.values), " ybin 肯定率:", round(float(np.nanmean(ybin.values)), 4))
other = {}
for q, r in qm.iterrows():
    o = qm.index[(qm.brand_code == r.brand_code) & (qm.wave != r.wave)]
    other[q] = o[0] if len(o) else None
d1 = pd.read_parquet(ART / "oof" / "l_flat_final__L1.parquet"); d2 = pd.read_parquet(ART / "oof" / "l_flat_final__L2.parquet")
a1 = {q: fast_auc(g.y.values[g.y.notna().values], g.pred.values[g.y.notna().values]) for q, g in d1.groupby("qid")}
a2 = {q: fast_auc(g.y.values[g.y.notna().values], g.pred.values[g.y.notna().values]) for q, g in d2.groupby("qid")}
rows = []
for q in qm.index:
    o = other[q]; y = ybin[q]; x = yord[o]
    m = y.notna() & x.notna()
    # 生回答(序数)そのまま。符号の向きは AUC>0.5 になる側を採る
    a = fast_auc(y[m].values, x[m].values); a = max(a, 1 - a)
    # 同じ日・同カテゴリの他ブランド(学習内)の平均回答
    sib = qm.index[(qm.survey_date == qm.loc[q, "survey_date"]) & (qm.wave == qm.loc[q, "wave"]) & (qm.category == qm.loc[q, "category"]) & (qm.brand_code != qm.loc[q, "brand_code"])]
    if len(sib):
        s = yord[sib].mean(1); ms = y.notna() & s.notna(); b = fast_auc(y[ms].values, s[ms].values); b = max(b, 1 - b)
    else:
        b = np.nan
    rows.append({"qid": q, "cat": qm.loc[q, "category"], "rate": float(y.mean()), "retest": a, "sameday_sib": b, "n_sib": len(sib), "L1": a1[q], "L2": a2[q]})
T = pd.DataFrame(rows)
G = T.groupby("cat").agg(n=("qid", "size"), rate=("rate", "mean"), retest=("retest", "mean"), sameday_sib=("sameday_sib", "mean"), n_sib=("n_sib", "mean"), L1=("L1", "mean"), L2=("L2", "mean"))
G["L1-retest"] = G.L1 - G.retest; G["L2-retest"] = G.L2 - G.retest
pd.set_option("display.width", 220)
print(G.round(4).sort_values("retest").to_string())
print("\n全設問平均:", T[["retest", "sameday_sib", "L1", "L2"]].mean().round(4).to_dict())
