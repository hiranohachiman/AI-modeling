"""v6 の水準(学習側、交差検証で作ったもの)を最終ブレンドの OOF に当て、相乗平均スコアへの効果を測る。
既知役 = L1 OOF + 既知役の水準、未知役 = L2 OOF + 未知役の水準。テスト構成に近い 8+8 カテゴリの混合を多数作る。"""
import sys, warnings
sys.path.insert(0, "/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.special import expit, logit
from data import ART, question_meta
from metric import fast_auc
TAG = sys.argv[1] if len(sys.argv) > 1 else "l_flat_final"
qm = question_meta().set_index("qid")
S = pd.read_parquet("/tmp/v6/train_stack.parquet")
def load(L):
    d = pd.read_parquet(ART / "oof" / f"{TAG}__{L}.parquet"); d = d[d.y.notna()].reset_index(drop=True)
    d["z"] = logit(np.clip(d.pred.values, 1e-5, 1 - 1e-5)); d["zm"] = d.groupby("qid").z.transform("mean"); d["zc"] = d.z - d.zm
    d["cat"] = d.qid.map(qm.category); d["rt"] = d.groupby("qid").y.transform("mean")
    return d
d1, d2 = load("L1"), load("L2")
cats = sorted(qm.category.unique())
def shift_to(zc, key, tl):
    delta = tl.copy()
    for _ in range(12):
        m = np.clip(pd.Series(expit(zc + delta)).groupby(key).transform("mean").values, 1e-5, 1 - 1e-5)
        delta = delta + tl - logit(m)
    return zc + delta
def score(d, s):
    y = d.y.values
    u = np.nanmean([fast_auc(y[i], s[i]) for i in d.groupby("SampleID").indices.values()])
    q = np.nanmean([fast_auc(y[i], s[i]) for i in d.groupby("qid").indices.values()])
    return u, q, np.sqrt(u * q)
LEV = {"校正のみ(基準)": ("cal_L1", "cal_L2"), "v6 と校正の 0.5:0.5(係数なし)": None, "v6 だけ(切片なし)": ("v6K", "v6U"), "役別スタック(切片+凸結合)": ("stackK", "stackU"), "役別スタック(自由係数)": ("stackK_free", "stackU_free"), "真値(上限)": ("truth", "truth")}
S["h_K"] = 0.5 * S.v6K + 0.5 * S.cal_L1; S["h_U"] = 0.5 * S.v6U + 0.5 * S.cal_L2; LEV["v6 と校正の 0.5:0.5(係数なし)"] = ("h_K", "h_U")
def run(mix, role):
    out = {}
    for name, (ck, cu) in LEV.items():
        tl = np.where(role == "kn", mix.qid.map(S[ck]).values, mix.qid.map(S[cu]).values)
        z = shift_to(mix.zc.values, mix.qid.values, tl)
        out[name] = score(mix, z)
    return out
rows = []
# 全部既知役 / 全部未知役
for nm, d, r in (("全部既知役(L1)", d1, "kn"), ("全部未知役(L2)", d2, "unk")):
    o = run(d, np.full(len(d), r)); b = o["校正のみ(基準)"]
    for k, v in o.items(): rows.append({"構成": nm, "水準": k, "u": v[0], "q": v[1], "g": v[2], "dg": v[2] - b[2], "du": v[0] - b[0]})
rng = np.random.RandomState(11); reps = []
for rep in range(16):
    unk = set(rng.choice(cats, size=8, replace=False))
    mix = pd.concat([d1[~d1.cat.isin(unk)], d2[d2.cat.isin(unk)]], ignore_index=True)
    role = np.where(mix.cat.isin(unk), "unk", "kn")
    o = run(mix, role); b = o["校正のみ(基準)"]
    reps.append({k: v[2] - b[2] for k, v in o.items()} | {"g0": b[2]})
R = pd.DataFrame(reps)
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).round(5).to_string(index=False))
print(f"\n=== 8+8 カテゴリの混合 16 通り ({TAG}): 校正のみに対する相乗平均の差 ===")
print(pd.DataFrame({"平均": R.mean(), "SD(割り当て間)": R.std(), "最小": R.min(), "最大": R.max(), "正の回数": (R > 0).sum()}).round(5).to_string())
