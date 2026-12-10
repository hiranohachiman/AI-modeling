"""水準のやり直し 3: 学習側だけで、現行の水準推定の誤差構造を測る(ブラインド 75 問と旧 half のアンカー外)。"""
import sys, os, warnings
sys.path.insert(0, "/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.special import logit, expit
from data import ART, CFG, question_meta
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
def L(p):
    v = logit(np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3))
    return pd.Series(v, index=p.index) if isinstance(p, pd.Series) else v
qm = question_meta().set_index("qid")
V4 = CFG / "llm_rates_v4"; OLD = CFG / "llm_rates"
# 真値と校正ベース率(CV)
o1 = pd.read_parquet(ART / "oof" / "s7_lgb_bin__L1.parquet"); o1 = o1[o1.y.notna()]
o2 = pd.read_parquet(ART / "oof" / "s7_lgb_bin__L2.parquet"); o2 = o2[o2.y.notna()]
T = pd.DataFrame({"truth": L(o1.groupby("qid").y.mean()), "cal_L1": L(o1.groupby("qid").pred.mean()), "cal_L2": L(o2.groupby("qid").pred.mean())})
T["cat"] = qm.category.reindex(T.index); T["qtype"] = qm.qtype.reindex(T.index); T["brand"] = qm.brand_name.reindex(T.index)
def old(fn):
    df = pd.read_csv(OLD / fn); df.columns = [c.strip().lower() for c in df.columns]
    s = pd.to_numeric(df.drop_duplicates("qid").set_index("qid")["rate"], errors="coerce")
    return s / 100 if s.max() > 1.5 else s
for m in ("claude46", "gemini4", "gpt56", "grok47", "opus55", "muse10", "claude46web", "gpt56web"):
    T[f"zs_{m}"] = L(old(f"rate_{m}.csv").reindex(T.index))
for m in ("claude46", "gpt56", "grok47", "opus55"):
    T[f"half_{m}"] = L(old(f"rate_half_{m}.csv").reindex(T.index))
bq = pd.read_csv(V4 / "targets_blind_73.csv"); T["blind"] = T.index.isin(bq.qid)
aq = pd.read_csv(V4 / "anchors_half.csv")
for m in ("gem4", "opus55", "gpt56", "sonnet55", "grok47", "claude46", "carbon4"):
    T[f"v4_{m}"] = L((pd.read_csv(V4 / f"v4_blind_{m}.csv").set_index("qid")["rate_pct"] / 100).reindex(T.index)); T.loc[~T.blind, f"v4_{m}"] = np.nan
for m in ("gem4", "gpt56", "opus55"):
    T[f"v5_{m}"] = L((pd.read_csv(V4 / f"v5_blind_{m}.csv").set_index("qid")["rate_pct"] / 100).reindex(T.index)); T.loc[~T.blind, f"v5_{m}"] = np.nan
qh = pd.read_csv(OLD / "questions_half.csv", dtype={"known_rate": str}).set_index("qid")
T["half_anchor"] = (qh.known_rate.reindex(T.index).fillna("") != "")
T["in_old"] = T.index.isin(qh.index)
print("学習 188 問のうち: 旧ファイルに在る", int(T.in_old.sum()), " half アンカー", int(T.half_anchor.sum()), " half アンカー外", int((T.in_old & ~T.half_anchor).sum()), " v4 ブラインド", int(T.blind.sum()), " 両方でアンカー外", int((T.in_old & ~T.half_anchor & T.blind).sum()))
print("\nカテゴリ × (v4 アンカー / v4 ブラインド / half アンカー外)")
print(pd.DataFrame({"n": T.groupby("cat").size(), "v4_anchor": (~T.blind).groupby(T.cat).sum(), "v4_blind": T.blind.groupby(T.cat).sum(), "half_blind": (T.in_old & ~T.half_anchor).groupby(T.cat).sum(), "not_in_old": (~T.in_old).groupby(T.cat).sum()}).to_string())
T.to_parquet("/tmp/rootcause/train_levels.parquet")

def rm(e): return float(np.sqrt(np.nanmean(np.asarray(e) ** 2)))
def report(name, est, d, by="cat"):
    e = est - d.truth
    bt = e.groupby(d[by]).transform("mean"); wi = e - bt
    sl = np.polyfit(est, d.truth, 1)
    return {"est": name, "n": len(d), "rmse": rm(e), "bias": float(e.mean()), "between_cat": rm(bt), "within_cat": rm(wi), "slope": sl[0], "rmse_buy": rm(e[d.qtype == "buy"]), "rmse_nonbuy": rm(e[d.qtype != "buy"])}
B = T[T.blind].copy()
rows = []
v4m = ["gem4", "opus55", "gpt56", "sonnet55", "grok47", "claude46", "carbon4"]
for m in v4m: rows.append(report(f"v4_{m}", B[f"v4_{m}"], B))
for m in ("gem4", "gpt56", "opus55"): rows.append(report(f"v5_{m}", B[f"v5_{m}"], B))
sel4 = [m for m in v4m if rm(B[f"v4_{m}"] - B.truth) < 0.25]; sel5 = [m for m in ("gem4", "gpt56", "opus55") if rm(B[f"v5_{m}"] - B.truth) < 0.25]
print("\nv4 選抜:", sel4, " v5 選抜:", sel5)
B["v4all"] = B[[f"v4_{m}" for m in v4m]].mean(1); B["v4top"] = B[[f"v4_{m}" for m in sel4]].mean(1)
B["v45"] = B[[f"v4_{m}" for m in sel4] + [f"v5_{m}" for m in sel5]].mean(1)
zs5 = ["claude46", "gemini4", "gpt56", "grok47", "opus55"]
B["zs"] = B[[f"zs_{m}" for m in zs5]].mean(1)
for c in ("v4all", "v4top", "v45", "zs", "cal_L1", "cal_L2"): rows.append(report(c, B[c], B))
for X in (0.5, 0.55, 0.6, 0.8, 1.0):
    for cal in ("cal_L1", "cal_L2"):
        # テスト時の 3fam の学習側での対応物: (v45 + zs)/2 に few-shot 旧系統が無い版、および v45 を 2/3 とみなす版
        B[f"fam2_{X}_{cal}"] = X * (2 * B.v45 + B.zs) / 3 + (1 - X) * B[cal]
        rows.append(report(f"hyb{X}: (2*v45+zs)/3 & {cal}", B[f"fam2_{X}_{cal}"], B))
R = pd.DataFrame(rows).set_index("est"); print("\n=== v4 ブラインド 75 問 ==="); print(R.round(4).to_string())

H = T[T.in_old & ~T.half_anchor].copy()
rows = []
for m in ("claude46", "gpt56", "grok47", "opus55"): rows.append(report(f"half_{m}", H[f"half_{m}"], H))
H["half"] = H[[f"half_{m}" for m in ("claude46", "gpt56", "grok47", "opus55")]].mean(1); H["zs"] = H[[f"zs_{m}" for m in zs5]].mean(1)
for c in ("half", "zs", "cal_L1", "cal_L2"): rows.append(report(c, H[c], H))
for X in (0.5, 0.55, 0.6, 0.8):
    for cal in ("cal_L1", "cal_L2"):
        rows.append(report(f"hyb{X}: (2*half+zs)/3 & {cal}", X * (2 * H.half + H.zs) / 3 + (1 - X) * H[cal], H))
print("\n=== 旧 half のアンカー外 ==="); print(pd.DataFrame(rows).set_index("est").round(4).to_string())
A = T[T.in_old].copy(); A["zs"] = A[[f"zs_{m}" for m in zs5]].mean(1)
rows = [report(c, A[c], A) for c in ("zs", "cal_L1", "cal_L2")]
for w in (0.3, 0.5): rows.append(report(f"{w}*zs+{1-w}*cal_L1", w * A.zs + (1 - w) * A.cal_L1, A)); rows.append(report(f"{w}*zs+{1-w}*cal_L2", w * A.zs + (1 - w) * A.cal_L2, A))
print("\n=== 旧ファイルに在る学習設問すべて ==="); print(pd.DataFrame(rows).set_index("est").round(4).to_string())
