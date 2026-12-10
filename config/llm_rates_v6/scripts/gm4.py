"""見直し後の設計(既知役 = v6 スタック / それ以外の buy 型 = 校正のみ / それ以外の buy 型以外 = v6 スタック)が相乗平均スコアをどれだけ動かすか。
学習 OOF(l_flat_final)。校正のみとの差。テストに近い構成(既知役 2 割弱、それ以外の buy 型 5 割強、それ以外の buy 型以外 3 割弱)でも測る。"""
import sys, warnings
sys.path.insert(0, "/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.special import expit, logit
from data import ART, question_meta
from metric import fast_auc
pd.set_option("display.width", 250)
TAG = "l_flat_final"
qm = question_meta().set_index("qid")
S = pd.read_parquet("/tmp/v6/train_final.parquet"); O = pd.read_parquet("/tmp/v6/nonK_obs.parquet")
for r in ("U", "V"):
    o = O[O.role == r].set_index("qid"); S[f"nA_{r}"] = o.pA.reindex(S.index); S[f"nD_{r}"] = o.pD.reindex(S.index)
S["buy"] = S.qtype == "buy"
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
    return np.sqrt(u * q)
LEV = {"校正のみ(基準)": ("cal_L1", "cal_L2"), "見直し前 A(未知役=U)": ("finK", "nA_U"), "見直し前 A(未知役=V)": ("finK", "nA_V"), "見直し後 D(未知役=U)": ("finK", "nD_U"), "見直し後 D(未知役=V)": ("finK", "nD_V"), "真値(上限)": ("truth", "truth")}
def run(mix, isK):
    out = {}
    for name, (ck, cu) in LEV.items():
        tl = np.where(isK, mix.qid.map(S[ck]).values, mix.qid.map(S[cu]).values); out[name] = score(mix, shift_to(mix.zc.values, mix.qid.values, tl))
    return out
rng = np.random.RandomState(11); reps = []
for rep in range(16):
    unk = set(rng.choice(cats, size=8, replace=False)); mix = pd.concat([d1[~d1.cat.isin(unk)], d2[d2.cat.isin(unk)]], ignore_index=True)
    o = run(mix, (~mix.cat.isin(unk)).values); b = o["校正のみ(基準)"]; reps.append({k: v - b for k, v in o.items()})
R = pd.DataFrame(reps)
print("=== 学習の構成のまま: 既知役 8 カテゴリ + それ以外 8 カテゴリ(16 通り)。校正のみとの差 ===")
print(pd.DataFrame({"平均": R.mean(), "SD": R.std(), "最小": R.min(), "正の回数": (R > 0).sum()}).round(5).to_string())
# テストに近い構成: buy 型 3 カテゴリのうち 1 つを既知役、残り 2 つをそれ以外。buy 型以外は既知役 1〜2 カテゴリ、それ以外に数カテゴリ
buyc = ["appliance", "beauty", "beverage"]; nb = [c for c in cats if c not in buyc]; reps = []; comp = []
nq = qm.groupby("category").size()
for rep in range(24):
    kb = buyc[rep % 3]; ub = [c for c in buyc if c != kb]; perm = list(rng.permutation(nb)); nbuy = int(nq[ub].sum())
    # それ以外の buy 型を 54% にする: 全体 = nbuy / 0.54、既知役 17%、それ以外の buy 型以外 28%
    tot = nbuy / 0.54; needK = max(0.0, 0.17 * tot - nq[kb]); needN = 0.28 * tot
    kn = []; un = []; acc = 0
    while perm and acc < needK - 3: c = perm.pop(); kn.append(c); acc += nq[c]
    acc = 0
    while perm and acc < needN - 3: c = perm.pop(); un.append(c); acc += nq[c]
    K = [kb] + kn; N = ub + un
    mix = pd.concat([d1[d1.cat.isin(K)], d2[d2.cat.isin(N)]], ignore_index=True)
    o = run(mix, mix.cat.isin(K).values); b = o["校正のみ(基準)"]; reps.append({k: v - b for k, v in o.items()})
    comp.append({"既知役": int(nq[K].sum()), "他 buy": nbuy, "他 buy 以外": int(nq[un].sum())})
R = pd.DataFrame(reps); C = pd.DataFrame(comp)
print("\n=== テストに近い構成(24 通り)。設問数の平均: 既知役 %.0f / それ以外の buy 型 %.0f / それ以外の buy 型以外 %.0f ===" % (C["既知役"].mean(), C["他 buy"].mean(), C["他 buy 以外"].mean()))
print(pd.DataFrame({"平均": R.mean(), "SD": R.std(), "最小": R.min(), "正の回数": (R > 0).sum()}).round(5).to_string())
