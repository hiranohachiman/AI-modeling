"""最終の役別スタック(finK / finU / finV)が相乗平均スコアをどれだけ動かすか。学習 OOF(l_flat_final)。"""
import sys, warnings
sys.path.insert(0, "/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.special import expit, logit
from data import ART, question_meta
from metric import fast_auc
pd.set_option("display.width", 250)
TAG = sys.argv[1] if len(sys.argv) > 1 else "l_flat_final"
qm = question_meta().set_index("qid")
S = pd.read_parquet("/tmp/v6/train_final.parquet"); B = pd.read_parquet("/tmp/rootcause/blind75.parquet")
def rm(e): return float(np.sqrt(np.nanmean(np.asarray(e, float) ** 2)))
def load(L):
    d = pd.read_parquet(ART / "oof" / f"{TAG}__{L}.parquet"); d = d[d.y.notna()].reset_index(drop=True)
    d["z"] = logit(np.clip(d.pred.values, 1e-5, 1 - 1e-5)); d["zc"] = d.z - d.groupby("qid").z.transform("mean"); d["cat"] = d.qid.map(qm.category)
    return d
d1, d2 = load("L1"), load("L2"); cats = sorted(qm.category.unique())
def shift_to(zc, key, tl):
    delta = tl.copy()
    for _ in range(12):
        m = np.clip(pd.Series(expit(zc + delta)).groupby(key).transform("mean").values, 1e-5, 1 - 1e-5); delta = delta + tl - logit(m)
    return zc + delta
def score(d, s):
    y = d.y.values
    u = np.nanmean([fast_auc(y[i], s[i]) for i in d.groupby("SampleID").indices.values()]); q = np.nanmean([fast_auc(y[i], s[i]) for i in d.groupby("qid").indices.values()])
    return u, q, np.sqrt(u * q)
LEV = {"校正のみ(基準)": ("cal_L1", "cal_L2"), "最終スタック(未知役=U の推定)": ("finK", "finU"), "最終スタック(未知役=V の推定)": ("finK", "finV"), "真値(上限)": ("truth", "truth")}
def run(mix, role):
    out = {}
    for name, (ck, cu) in LEV.items():
        tl = np.where(role == "kn", mix.qid.map(S[ck]).values, mix.qid.map(S[cu]).values); out[name] = score(mix, shift_to(mix.zc.values, mix.qid.values, tl))
    return out
rows = []
for nm, d, r in (("全部既知役(L1)", d1, "kn"), ("全部未知役(L2)", d2, "unk")):
    o = run(d, np.full(len(d), r)); b = o["校正のみ(基準)"]
    for k, v in o.items(): rows.append({"構成": nm, "水準": k, "u": v[0], "q": v[1], "g": v[2], "dg": v[2] - b[2]})
print(pd.DataFrame(rows).round(5).to_string(index=False))
rng = np.random.RandomState(11); reps = []
for rep in range(16):
    unk = set(rng.choice(cats, size=8, replace=False)); mix = pd.concat([d1[~d1.cat.isin(unk)], d2[d2.cat.isin(unk)]], ignore_index=True)
    o = run(mix, np.where(mix.cat.isin(unk), "unk", "kn")); b = o["校正のみ(基準)"]; reps.append({k: v[2] - b[2] for k, v in o.items()})
R = pd.DataFrame(reps)
print(f"\n=== 既知役 8 カテゴリ + 未知役 8 カテゴリの混合 16 通り: 校正のみに対する相乗平均の差 ===")
print(pd.DataFrame({"平均": R.mean(), "SD(割り当て間)": R.std(), "最小": R.min(), "最大": R.max(), "正の回数": (R > 0).sum()}).round(5).to_string())
S["m2like"] = (0.55 * B.F_3fam + 0.45 * B.cal_L1).reindex(S.index); S["mix50"] = 0.5 * S.finK + 0.5 * S.m2like
db = d1[d1.qid.isin(B.index)].reset_index(drop=True); base = None
print(f"\n=== v4/v5 のブラインド 75 問(既知役)での比較 ===")
for name, c in (("校正のみ", "cal_L1"), ("現行(m2)の水準の学習側対応物", "m2like"), ("最終スタック(v6 + 校正)", "finK"), ("最終スタックと現行対応物の半々", "mix50"), ("真値(上限)", "truth")):
    u, q, g = score(db, shift_to(db.zc.values, db.qid.values, db.qid.map(S[c]).values)); base = g if base is None else base
    print(f"  {name:28s} 水準 RMSE {rm(S.loc[B.index, c] - S.loc[B.index, 'truth']):.4f}  g={g:.5f}  校正のみとの差 {g - base:+.5f}")
print("  誤差相関(75 問): 最終スタック と 現行対応物 %.3f" % np.corrcoef(S.loc[B.index, 'finK'] - S.loc[B.index, 'truth'], S.loc[B.index, 'm2like'] - S.loc[B.index, 'truth'])[0, 1])
