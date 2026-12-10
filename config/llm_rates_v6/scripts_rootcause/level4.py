"""水準のやり直し 4: ブラインド 75 問で、系統の組み方を学習側だけで比べる。同ブランド別回がアンカーに入っている設問の確認、スタッキング(カテゴリ抜き CV)。"""
import sys, warnings
sys.path.insert(0, "/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.optimize import nnls
from data import CFG
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
T = pd.read_parquet("/tmp/rootcause/train_levels.parquet")
V4 = CFG / "llm_rates_v4"
aq = pd.read_csv(V4 / "anchors_half.csv"); bq = pd.read_csv(V4 / "targets_blind_73.csv")
T["code"] = [q.split("_")[-1] for q in T.index]
anc_codes = set(q.split("_")[-1] for q in aq.qid)
T["sib_anchor"] = T.blind & T.code.isin(anc_codes)
print("ブラインド 75 問のうち、同じブランドの別の回がアンカーに入っている設問:", int(T.sib_anchor.sum()))
print(T[T.sib_anchor][["brand", "cat"]].to_string())
B = T[T.blind].copy()
def rm(e): return float(np.sqrt(np.nanmean(np.asarray(e) ** 2)))
v4m = ["gem4", "opus55", "gpt56", "sonnet55", "grok47", "claude46", "carbon4"]; v5m = ["gem4", "gpt56", "opus55"]
hm = ["claude46", "gpt56", "grok47", "opus55"]; zm = ["claude46", "gemini4", "gpt56", "grok47", "opus55"]
print("\n同ブランド別回アンカーの有無で分けた RMSE")
rows = []
for c in [f"v4_{m}" for m in v4m] + [f"v5_{m}" for m in v5m] + [f"half_{m}" for m in hm] + ["cal_L1"]:
    e = B[c] - B.truth
    rows.append({"est": c, "all": rm(e), "sib_anchor(n=%d)" % B.sib_anchor.sum(): rm(e[B.sib_anchor]), "no_sib": rm(e[~B.sib_anchor])})
print(pd.DataFrame(rows).set_index("est").round(4).to_string())
# half 系統の「同ブランド別回」: half のアンカーブランド表
hb = set(pd.read_csv(CFG / "llm_rates" / "half_anchor_brands.csv").brand_code)
print("\nhalf アンカーブランド数", len(hb), " ブラインド 75 問のうち half 側でブランドがアンカーの設問:", int(B.code.isin(hb).sum()))

B["F_v45"] = B[[f"v4_{m}" for m in ["gem4", "opus55", "gpt56", "carbon4"]] + [f"v5_{m}" for m in v5m]].mean(1)
B["F_half"] = B[[f"half_{m}" for m in hm]].mean(1); B["F_zs"] = B[[f"zs_{m}" for m in zm]].mean(1)
B["F_3fam"] = (B.F_half + B.F_v45 + B.F_zs) / 3
B["F_gem"] = (B.v4_gem4 + B.v5_gem4) / 2
print("\n=== 現行レシピの学習側対応物と候補 (ブラインド 75 問, logit RMSE) ===")
cands = {"現行: 0.55*3fam + 0.45*cal_L1": 0.55 * B.F_3fam + 0.45 * B.cal_L1, "現行(未知役の校正): 0.55*3fam + 0.45*cal_L2": 0.55 * B.F_3fam + 0.45 * B.cal_L2,
         "3fam だけ": B.F_3fam, "v45 だけ": B.F_v45, "v4_gem4 だけ": B.v4_gem4, "gem4 v4+v5": B.F_gem, "0.8*v45+0.2*cal_L1": 0.8 * B.F_v45 + 0.2 * B.cal_L1, "0.8*gem+0.2*cal_L1": 0.8 * B.F_gem + 0.2 * B.cal_L1,
         "0.5*gem+0.5*v45": 0.5 * B.F_gem + 0.5 * B.F_v45}
for k, v in cands.items():
    e = v - B.truth; bt = e.groupby(B.cat).transform("mean")
    print(f"  {k:45s} rmse={rm(e):.4f} bias={e.mean():+.4f} between={rm(bt):.4f} within={rm(e-bt):.4f} | sibなし={rm(e[~B.sib_anchor]):.4f} | buy={rm(e[B.qtype=='buy']):.4f} nonbuy={rm(e[B.qtype!='buy']):.4f}")

# スタッキング: 非負重み(和の制約なし) + 切片。カテゴリ抜き CV で外側評価
def stack_cv(cols, d, intercept=True):
    pred = pd.Series(np.nan, index=d.index); W = []
    for c in d.cat.unique():
        tr = d[d.cat != c]; te = d[d.cat == c]
        X = tr[cols].values; y = tr.truth.values
        if intercept:
            mx = X.mean(0); my = y.mean(); w, _ = nnls(X - mx, y - my); b = my - mx @ w
        else:
            w, _ = nnls(X, y); b = 0.0
        pred[te.index] = te[cols].values @ w + b; W.append(w)
    return pred, np.mean(W, 0)
print("\n=== スタッキング(非負重み, カテゴリ抜き CV の外側 RMSE) ===")
for name, cols in {"系統 4 (half, v45, zs, cal_L1)": ["F_half", "F_v45", "F_zs", "cal_L1"], "系統 + gem (half, v45, gem, zs, cal_L1)": ["F_half", "F_v45", "F_gem", "F_zs", "cal_L1"],
                   "v4/v5 個別 10 本 + cal_L1": [f"v4_{m}" for m in v4m] + [f"v5_{m}" for m in v5m] + ["cal_L1"],
                   "全部個別(v4 7, v5 3, half 4, zs 5, cal)": [f"v4_{m}" for m in v4m] + [f"v5_{m}" for m in v5m] + [f"half_{m}" for m in hm] + [f"zs_{m}" for m in zm] + ["cal_L1"]}.items():
    for ic in (True, False):
        p, w = stack_cv(cols, B, ic)
        e = p - B.truth
        print(f"  {name:42s} 切片={ic!s:5s} CV rmse={rm(e):.4f}  sibなし={rm(e[~B.sib_anchor]):.4f}  重み={dict(zip(cols, np.round(w, 2)))}")
B.to_parquet("/tmp/rootcause/blind75.parquet")
