"""根本見直し 1: 最良ブレンド OOF で、設問水準 / 設問内スケール / 回答者定数 の上限と現状の校正を測る。"""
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
    d["key"] = d.fold.astype(str) + "_" + d.qid
    d["zm"] = d.groupby("key").z.transform("mean")
    d["zc"] = d.z - d.zm
    d["cat"] = d.qid.map(qm.category)
    return d

def uq(d, col):
    """fold ごとの (回答者 AUC 平均, 設問 AUC 平均) の fold 平均。"""
    us, qs = [], []
    for _, g in d.groupby("fold"):
        y = g.y.values; s = g[col].values
        u = [fast_auc(y[idx], s[idx]) for idx in g.groupby("SampleID").indices.values()]
        q = [fast_auc(y[idx], s[idx]) for idx in g.groupby("qid").indices.values()]
        us.append(np.nanmean(u)); qs.append(np.nanmean(q))
    u, q = float(np.mean(us)), float(np.mean(qs))
    return u, q, float(np.sqrt(u * q))

def shift_to_rate(zc_scaled, key, target_rate):
    """設問ごとに定数を足して平均確率を target_rate に合わせる。"""
    k = pd.Series(key)
    tl = logit(np.clip(target_rate, 1e-4, 1 - 1e-4))
    delta = np.array(tl, dtype=float).copy()
    for _ in range(12):
        m = np.clip(pd.Series(expit(zc_scaled + delta)).groupby(k.values).transform("mean").values, 1e-5, 1 - 1e-5)
        delta = delta + tl - logit(m)
    return zc_scaled + delta

for tag in ["l_flat_final"]:
    for L in ["L1", "L2"]:
        d = load(tag, L)
        print(f"\n######## {tag} {L}  rows={len(d)}")
        u0, q0, g0 = uq(d, "z")
        print(f"現状                      u={u0:.5f} q={q0:.5f} g={g0:.5f}")
        d["rate_true"] = d.groupby("key").y.transform("mean")
        d["rate_pred"] = d.groupby("key").pred.transform("mean")
        # 設問水準の誤差
        qq = d.groupby("key").agg(rt=("rate_true", "first"), rp=("rate_pred", "first"))
        e = logit(np.clip(qq.rp, 1e-4, 1 - 1e-4)) - logit(np.clip(qq.rt, 1e-4, 1 - 1e-4))
        print(f"  設問水準の誤差 logit RMSE={np.sqrt((e**2).mean()):.3f}  MAE(確率)={np.abs(qq.rp-qq.rt).mean():.4f}  bias(logit)={e.mean():+.3f}")
        # (A) 水準オラクル
        d["zA"] = shift_to_rate(d.zc.values, d.key.values, d.rate_true.values)
        uA, qA, gA = uq(d, "zA"); print(f"(A) 水準=真値              u={uA:.5f} q={qA:.5f} g={gA:.5f}  ({gA-g0:+.5f})")
        # (B) 一律スケール λ(水準は現状の推定値のまま)
        for lam in [0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0]:
            d["zB"] = shift_to_rate(lam * d.zc.values, d.key.values, d.rate_pred.values)
            uB, qB, gB = uq(d, "zB"); print(f"(B) スケール λ={lam:<4}        u={uB:.5f} q={qB:.5f} g={gB:.5f}  ({gB-g0:+.5f})")
        # (C) 設問ごとの校正傾き(真値でロジスティック回帰): 分布とオラクル利得
        from sklearn.linear_model import LogisticRegression
        slopes = {}
        zC = np.zeros(len(d))
        for k, idx in d.groupby("key").indices.items():
            y = d.y.values[idx]; x = d.zc.values[idx]
            if y.min() == y.max():
                zC[idx] = d.z.values[idx]; continue
            lr = LogisticRegression(C=1e6, max_iter=200).fit(x.reshape(-1, 1), y)
            slopes[k] = float(lr.coef_[0, 0]); zC[idx] = lr.decision_function(x.reshape(-1, 1))
        d["zC"] = zC
        s = pd.Series(slopes)
        uC, qC, gC = uq(d, "zC"); print(f"(C) 水準+傾き=設問ごと真値  u={uC:.5f} q={qC:.5f} g={gC:.5f}  ({gC-g0:+.5f})")
        print(f"  設問ごとの校正傾き: mean={s.mean():.3f} median={s.median():.3f} sd={s.std():.3f} 10%={s.quantile(.1):.3f} 90%={s.quantile(.9):.3f}")
        sc = s.rename("slope").to_frame(); sc["qid"] = [k.split("_", 1)[1] for k in sc.index]; sc["cat"] = sc.qid.map(qm.category); sc["qtype"] = sc.qid.map(qm.qtype)
        sc["rt"] = qq.rt.reindex(sc.index).values
        print("  カテゴリ別の傾き平均:", sc.groupby("cat").slope.mean().round(2).to_dict())
        print("  設問タイプ別の傾き平均:", sc.groupby("qtype").slope.mean().round(2).to_dict())
        print(f"  傾きと真の肯定率の相関: {np.corrcoef(sc.slope, logit(np.clip(sc.rt,1e-3,1-1e-3)))[0,1]:+.3f}")
        # (D) 回答者定数オラクル(fold 内で 回答者ごとに切片だけ真値で当てはめ) -> 設問 AUC の上限(過大評価)
        zD = d.zA.values.copy()
        for f, g in d.groupby("fold"):
            for sid, idx in g.groupby("SampleID").indices.items():
                ii = g.index.values[idx]
                y = d.y.values[ii]; x = d.zA.values[ii]
                a = 0.0
                for _ in range(8):
                    p = expit(x + a); gr = (y - p).sum(); h = (p * (1 - p)).sum() + 1.0   # +1.0 = 弱い事前(リッジ)
                    a += (gr - a * 1.0) / h
                zD[ii] = x + a
        d["zD"] = zD
        uD, qD, gD = uq(d, "zD"); print(f"(D) (A)+回答者定数=真値(過大) u={uD:.5f} q={qD:.5f} g={gD:.5f}  ({gD-g0:+.5f})")
