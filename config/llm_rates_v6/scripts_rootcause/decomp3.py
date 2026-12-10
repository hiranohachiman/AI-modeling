"""根本見直し 3: テスト構成に近い混合(既知役 L1 + 未知役 L2)で、設問水準の誤差と得点の関係を測る。"""
import sys, warnings
sys.path.insert(0, "/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.special import expit, logit
from data import ART, question_meta
from metric import fast_auc

qm = question_meta().set_index("qid")
def load(tag, L):
    d = pd.read_parquet(ART / "oof" / f"{tag}__{L}.parquet")
    d = d[d.y.notna()].reset_index(drop=True)
    d["z"] = logit(np.clip(d.pred.values, 1e-5, 1 - 1e-5))
    d["zm"] = d.groupby("qid").z.transform("mean"); d["zc"] = d.z - d.zm
    d["cat"] = d.qid.map(qm.category)
    d["rt"] = d.groupby("qid").y.transform("mean")
    return d
d1, d2 = load("l_flat_final", "L1"), load("l_flat_final", "L2")
cats = sorted(qm.category.unique())

def shift_to(zc, key, target_logit_mean_prob):
    tl = target_logit_mean_prob; delta = tl.copy()
    k = pd.Series(key)
    for _ in range(12):
        m = np.clip(pd.Series(expit(zc + delta)).groupby(k.values).transform("mean").values, 1e-5, 1 - 1e-5)
        delta = delta + tl - logit(m)
    return zc + delta

def score(d, col):
    y = d.y.values; s = d[col].values
    u = np.nanmean([fast_auc(y[i], s[i]) for i in d.groupby("SampleID").indices.values()])
    q = np.nanmean([fast_auc(y[i], s[i]) for i in d.groupby("qid").indices.values()])
    return u, q, np.sqrt(u * q)

rng = np.random.RandomState(7)
res = []
for rep in range(8):
    unk = set(rng.choice(cats, size=8, replace=False))
    mix = pd.concat([d1[~d1.cat.isin(unk)], d2[d2.cat.isin(unk)]], ignore_index=True)
    mix["role"] = np.where(mix.cat.isin(unk), "unk", "kn")
    qq = mix.groupby("qid").agg(rt=("rt", "first"), pm=("pred", "mean"), role=("role", "first"))
    e = logit(np.clip(qq.pm, 1e-4, 1 - 1e-4)) - logit(np.clip(qq.rt, 1e-4, 1 - 1e-4))
    u0, q0, g0 = score(mix, "z")
    row = {"rep": rep, "g0": g0, "u0": u0, "q0": q0, "rmse_all": np.sqrt((e**2).mean()), "rmse_kn": np.sqrt((e[qq.role == "kn"]**2).mean()), "rmse_unk": np.sqrt((e[qq.role == "unk"]**2).mean())}
    tl_true = logit(np.clip(mix.rt.values, 1e-4, 1 - 1e-4))
    mix["zT"] = shift_to(mix.zc.values, mix.qid.values, tl_true)
    uT, qT, gT = score(mix, "zT"); row["perfect"] = gT - g0; row["perfect_u"] = uT - u0
    # 真値に sigma の正規誤差を足した水準
    for sg in [0.10, 0.15, 0.20, 0.30]:
        gs = []
        for k in range(3):
            noise = pd.Series(rng.normal(0, sg, len(qq)), index=qq.index)
            mix["zN"] = shift_to(mix.zc.values, mix.qid.values, tl_true + mix.qid.map(noise).values)
            gs.append(score(mix, "zN")[2] - g0)
        row[f"sd{sg}"] = float(np.mean(gs))
    # 片方の役だけ真値
    for role in ("kn", "unk"):
        tl = np.where(mix.role.values == role, tl_true, logit(np.clip(mix.groupby("qid").pred.transform("mean").values, 1e-4, 1 - 1e-4)))
        mix["zP"] = shift_to(mix.zc.values, mix.qid.values, tl)
        row[f"perfect_{role}"] = score(mix, "zP")[2] - g0
    res.append(row); print(row, flush=True)
R = pd.DataFrame(res)
print("\n=== 平均 (8 通りのカテゴリ割り当て、既知役 8 カテゴリ + 未知役 8 カテゴリ) ===")
print(R.drop(columns="rep").mean().round(5).to_string())

print("\n=== カテゴリ別の設問 AUC (l_flat_final): 既知役 L1 / 未知役 L2 ===")
def qauc(d):
    return pd.Series({q: fast_auc(d.y.values[i], d.z.values[i]) for q, i in d.groupby("qid").indices.items()})
a1, a2 = qauc(d1), qauc(d2)
T = pd.DataFrame({"cat": qm.category, "L1": a1, "L2": a2}).groupby("cat").agg(n=("L1", "size"), L1=("L1", "mean"), L2=("L2", "mean"))
T["gap"] = T.L1 - T.L2
print(T.round(4).sort_values("L2").to_string())
