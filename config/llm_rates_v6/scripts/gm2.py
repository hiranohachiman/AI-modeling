"""v6(a+b 平均)の役別スタック水準が、相乗平均スコアをどれだけ動かすか(学習 OOF)。
 1) 全部既知役 / 全部未知役 / 8+8 カテゴリの混合 16 通り
 2) ブラインド 75 問(既知役): 現行レシピ(m2)の学習側対応物との直接比較"""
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
S = pd.read_parquet("/tmp/v6/train_eval2.parquet"); B = pd.read_parquet("/tmp/rootcause/blind75.parquet")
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
S["h_K"] = 0.5 * S.v6K + 0.5 * S.cal_L1; S["h_U"] = 0.5 * S.v6U + 0.5 * S.cal_L2
LEV = {"校正のみ(基準)": ("cal_L1", "cal_L2"), "v6 だけ(係数なし)": ("v6K", "v6U"), "v6 と校正の 0.5:0.5(係数なし)": ("h_K", "h_U"), "役別スタック(1 回目だけ)": ("stackK_conv_2", "stackU_conv_2"), "役別スタック(a+b 平均)": ("stackK", "stackU"), "真値(上限)": ("truth", "truth")}
# stackK_conv_2 は最後に上書きされているので 1 回目だけのスタックを作り直す
def cv_conv(v, cal, fold):
    p = pd.Series(np.nan, index=S.index)
    for f in sorted(S[fold].unique()):
        a = S[S[fold] != f]; b = S[S[fold] == f]; best = None
        for w1 in np.linspace(0, 1, 101):
            q = w1 * a[v].values + (1 - w1) * a[cal].values; ic = (a.truth.values - q).mean(); s = ((a.truth.values - q - ic) ** 2).sum()
            if best is None or s < best[0]: best = (s, ic, w1)
        p[b.index] = best[1] + best[2] * b[v].values + (1 - best[2]) * b[cal].values
    return p
S["stackK_conv_2"] = cv_conv("v6K_a", "cal_L1", "fold_l1"); S["stackU_conv_2"] = cv_conv("v6U_a", "cal_L2", "fold_l2")
def run(mix, role, lev=LEV):
    out = {}
    for name, (ck, cu) in lev.items():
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
print(f"\n=== 8+8 カテゴリの混合 16 通り ({TAG}): 校正のみに対する相乗平均の差 ===")
print(pd.DataFrame({"平均": R.mean(), "SD(割り当て間)": R.std(), "最小": R.min(), "最大": R.max(), "正の回数": (R > 0).sum()}).round(5).to_string())
# 2) ブラインド 75 問(既知役)
S["m2like"] = (0.55 * B.F_3fam + 0.45 * B.cal_L1).reindex(S.index); S["v45"] = B.F_v45.reindex(S.index); S["gem"] = B.v4_gem4.reindex(S.index)
db = d1[d1.qid.isin(B.index)].reset_index(drop=True)
print(f"\n=== ブラインド 75 問(既知役, {db.qid.nunique()} 問): 水準ごとの相乗平均 ===")
rmse = lambda c: float(np.sqrt(((S.loc[B.index, c] - S.loc[B.index, 'truth']) ** 2).mean()))
base = None
for name, c in (("校正のみ", "cal_L1"), ("現行レシピ(m2)の学習側対応物", "m2like"), ("v4/v5 平均(v45)だけ", "v45"), ("v6 だけ(a+b)", "v6K"), ("役別スタック(a+b 平均)", "stackK"), ("真値(上限)", "truth")):
    u, q, g = score(db, shift_to(db.zc.values, db.qid.values, db.qid.map(S[c]).values)); base = g if base is None else base
    print(f"  {name:30s} 水準 RMSE {rmse(c):.4f}  u={u:.5f} q={q:.5f} g={g:.5f}  校正のみとの差 {g - base:+.5f}")
