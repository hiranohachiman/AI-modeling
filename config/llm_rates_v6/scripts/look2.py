import sys, warnings
sys.path.insert(0, "/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.special import logit, expit
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
def L(p): return logit(np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3))
def rm(e): return float(np.sqrt(np.nanmean(np.asarray(e, float) ** 2)))
S = pd.read_parquet("/tmp/v6/train_stack.parquet"); tr = pd.read_csv("/tmp/v6/train_table.csv").set_index("qid")
S["pi"] = pd.to_numeric(tr.panel_cat_intent_pct, errors="coerce").reindex(S.index); S["ps"] = pd.to_numeric(tr.panel_cat_usage_pct, errors="coerce").reindex(S.index)
S["lpi"] = L(S.pi / 100); S["lps"] = L(S.ps / 100); S["has_pi"] = S.pi.notna()
S["n_choices"] = tr.n_choices.reindex(S.index); S["n_pos"] = tr.n_pos.reindex(S.index)
print("パネルのカテゴリ意向が付いている学習設問:", int(S.has_pi.sum()), "/", len(S))
for role, v, cal, st in (("K", "v6K", "cal_L1", "stackK"), ("U", "v6U", "cal_L2", "stackU")):
    d = S[S.has_pi]
    for nm, e in (("v6", d[v] - d.truth), ("校正", d[cal] - d.truth), ("スタック", d[st] - d.truth)):
        print(f"  {role} {nm:5s} 誤差との相関: logit(カテゴリ意向) {np.corrcoef(e, d.lpi)[0,1]:+.3f}  logit(カテゴリ利用) {np.corrcoef(e, d.lps)[0,1]:+.3f}  真値 {np.corrcoef(e, d.truth)[0,1]:+.3f}  v6-校正 {np.corrcoef(e, d[v]-d[cal])[0,1]:+.3f}")
    print(f"  {role} カテゴリ平均でみた相関 (16 カテゴリ): スタック誤差 vs logit(カテゴリ意向) {np.corrcoef(d.groupby('cat').apply(lambda g: (g[st]-g.truth).mean()), d.groupby('cat').lpi.mean())[0,1]:+.3f}")
# 未知役: 追加の説明変数を入れたカテゴリ群抜き CV
def cvfit(d, cols, fold, ridge=0.0):
    p = pd.Series(np.nan, index=d.index)
    for f in sorted(d[fold].unique()):
        a = d[d[fold] != f]; b = d[d[fold] == f]
        X = np.column_stack([np.ones(len(a))] + [a[c].values for c in cols]); P = np.eye(X.shape[1]) * ridge; P[0, 0] = 0
        w = np.linalg.solve(X.T @ X + P, X.T @ a.truth.values)
        p[b.index] = np.column_stack([np.ones(len(b))] + [b[c].values for c in cols]) @ w
    return p
d = S.copy(); d["lpi0"] = d.lpi.fillna(d.lpi.mean()); d["lps0"] = d.lps.fillna(d.lps.mean()); d["nopi"] = (~d.has_pi).astype(float)
d["dU"] = d.v6U - d.cal_L2; d["dK"] = d.v6K - d.cal_L1
print("\n=== 未知役: カテゴリ群抜き CV の RMSE ===")
for cols in (["v6U", "cal_L2"], ["v6U", "cal_L2", "lpi0", "nopi"], ["v6U", "cal_L2", "lps0", "nopi"], ["v6U", "cal_L2", "lpi0", "lps0", "nopi"], ["v6U", "lpi0", "nopi"], ["cal_L2", "lpi0", "nopi"], ["cal_L2"]):
    p = cvfit(d, cols, "fold_l2"); e = p - d.truth; bt = e.groupby(d.cat).transform("mean")
    print(f"  {'+'.join(cols):36s} rmse {rm(e):.4f} (間 {rm(bt):.4f} / 内 {rm(e - bt):.4f})")
print("\n=== 既知役: ブランド抜き CV の RMSE ===")
for cols in (["v6K", "cal_L1"], ["v6K", "cal_L1", "lpi0", "nopi"], ["v6K", "cal_L1", "lps0", "nopi"]):
    p = cvfit(d, cols, "fold_l1"); e = p - d.truth; bt = e.groupby(d.cat).transform("mean")
    print(f"  {'+'.join(cols):36s} rmse {rm(e):.4f} (間 {rm(bt):.4f} / 内 {rm(e - bt):.4f})")
# 誤差の大きい設問
d["eK"] = d.stackK - d.truth; d["eU"] = d.stackU - d.truth; d["brand"] = tr.brand.reindex(d.index); d["act"] = tr.actual_pct.reindex(d.index)
d["v6K%"] = expit(d.v6K) * 100; d["v6U%"] = expit(d.v6U) * 100; d["calL1%"] = expit(d.cal_L1) * 100; d["calL2%"] = expit(d.cal_L2) * 100
print("\n=== 既知役スタックの誤差が大きい 15 問 ===")
print(d.reindex(d.eK.abs().sort_values(ascending=False).index)[["brand", "cat", "act", "v6K%", "calL1%", "eK"]].head(15).round(2).to_string())
print("\n=== 未知役スタックの誤差が大きい 15 問 ===")
print(d.reindex(d.eU.abs().sort_values(ascending=False).index)[["brand", "cat", "act", "v6U%", "calL2%", "eU"]].head(15).round(2).to_string())
