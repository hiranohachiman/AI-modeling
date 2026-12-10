"""根本見直し 2: (a) 回答者ごとの校正係数に再現性があるか (b) 同日ブロック内の平滑化 (c) ほぼ同一の予測どうしの差の標準誤差。"""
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
    d["zm"] = d.groupby("key").z.transform("mean"); d["zc"] = d.z - d.zm
    d["cat"] = d.qid.map(qm.category); d["blk"] = d.qid.map(qm.wave).astype(str) + "_" + d.qid.map(qm.survey_date) + "_" + d.cat
    return d

def uq(d, col):
    us, qs = [], []
    for _, g in d.groupby("fold"):
        y = g.y.values; s = g[col].values
        us.append(np.nanmean([fast_auc(y[i], s[i]) for i in g.groupby("SampleID").indices.values()]))
        qs.append(np.nanmean([fast_auc(y[i], s[i]) for i in g.groupby("qid").indices.values()]))
    u, q = float(np.mean(us)), float(np.mean(qs)); return u, q, float(np.sqrt(u * q))

def fit_resp(y, X, prior, lam, iters=12):
    """logit p = X·w、w を prior へ縮める(ridge lam)。"""
    w = prior.copy()
    for _ in range(iters):
        p = expit(X @ w); g = X.T @ (y - p) - lam * (w - prior)
        H = (X * (p * (1 - p))[:, None]).T @ X + lam * np.eye(len(w))
        w = w + np.linalg.solve(H, g)
    return w

for L in ["L1", "L2"]:
    d = load("l_flat_final", L)
    u0, q0, g0 = uq(d, "z")
    print(f"\n######## l_flat_final {L}: u={u0:.5f} q={q0:.5f} g={g0:.5f}")
    # ---------- (a) 回答者ごとの係数 (alpha_r, beta_r[水準], gamma_r[設問内偏差]) を他 fold から推定して当てる
    sid_idx = d.groupby("SampleID").indices
    prior = np.array([0.0, 1.0, 1.0])
    for lam in [3.0, 10.0, 30.0]:
        out = d.z.values.copy(); G = {}
        for sid, idx in sid_idx.items():
            f = d.fold.values[idx]; y = d.y.values[idx]
            X = np.column_stack([np.ones(len(idx)), d.zm.values[idx], d.zc.values[idx]])
            for ff in np.unique(f):
                tr = f != ff; te = ~tr
                if tr.sum() < 20 or y[tr].min() == y[tr].max():
                    continue
                w = fit_resp(y[tr], X[tr], prior, lam)
                out[idx[te]] = X[te] @ w
                G.setdefault(sid, []).append(w)
        d["zR"] = out
        uR, qR, gR = uq(d, "zR")
        W = np.array([np.mean(v, axis=0) for v in G.values()])
        print(f"(a) 回答者別係数 lam={lam:<5} u={uR:.5f} q={qR:.5f} g={gR:.5f} ({gR-g0:+.5f})   beta sd={W[:,1].std():.3f} gamma sd={W[:,2].std():.3f}")
    # 回答者内の並びだけを変える版: s' = zm + rho_r * zc を回答者ごとに(設問 AUC への影響も含めて評価)
    # ---------- (b) 同日ブロック平滑化: zc = m(r,blk) + dev。 s = zm + k1*m + k2*dev
    d["m_blk"] = d.groupby(["SampleID", "fold", "blk"]).zc.transform("mean"); d["n_blk"] = d.groupby(["SampleID", "fold", "blk"]).zc.transform("size")
    d["dev"] = d.zc - d.m_blk
    for k2 in [0.0, 0.5, 0.8, 1.0, 1.25, 1.5, 2.0]:
        d["zB"] = d.zm + d.m_blk + k2 * d.dev
        uB, qB, gB = uq(d, "zB"); print(f"(b) ブロック平均 + {k2:<4}×ブランド固有  u={uB:.5f} q={qB:.5f} g={gB:.5f} ({gB-g0:+.5f})")

# ---------- (c) 差の標準誤差: 回答者ブートストラップ(設問は固定)。3Blk と 5Blk、flat と ss4 など
print("\n######## (c) 回答者ブートストラップによる標準誤差 (L1 と L2 を連結した全 OOF、fold 無視の pooled)")
rng = np.random.RandomState(0)
tags = ["l_flat_final", "v2blk_ss4", "lblk_nn_cond", "kblk_tabicl", "kblk_respicl"]
for L in ["L1", "L2"]:
    D = {t: load(t, L) for t in tags}
    base = D[tags[0]]
    sids = base.SampleID.unique(); sid_pos = {s: i for i, s in enumerate(sids)}
    qids = base.qid.unique()
    def per_resp_auc(d, col="z"):
        y = d.y.values; s = d[col].values
        return pd.Series({sid: fast_auc(y[i], s[i]) for sid, i in d.groupby("SampleID").indices.items()}).reindex(sids).values
    def q_stats(d, col="z"):
        # 設問 AUC は回答者の再標本化で変わるので、設問ごとに (y, s, sid位置) を保持
        return [(d.y.values[i], d[col].values[i], np.array([sid_pos[s] for s in d.SampleID.values[i]])) for i in d.groupby("qid").indices.values()]
    # 2 つの近い予測: A = flat, B = 0.5*flat + 0.5*respicl ブロック (設問内偏差を平均)
    A = base.copy(); B = base.copy()
    zc_mix = 0.45 * D["l_flat_final"].zc.values + 0.20 * D["v2blk_ss4"].zc.values + 0.20 * D["lblk_nn_cond"].zc.values + 0.075 * D["kblk_tabicl"].zc.values + 0.075 * D["kblk_respicl"].zc.values
    B["z"] = base.zm.values + zc_mix * (base.zc.std() / zc_mix.std())
    C = base.copy(); zc3 = 0.40 * D["l_flat_final"].zc.values + 0.27 * D["v2blk_ss4"].zc.values + 0.33 * D["lblk_nn_cond"].zc.values
    C["z"] = base.zm.values + zc3 * (base.zc.std() / zc3.std())
    def full(d):
        ua = per_resp_auc(d); qs = q_stats(d); return ua, qs
    R = {n: full(x) for n, x in (("flat", A), ("5blk", B), ("3blk", C))}
    def score(ua, qs, w):
        u = np.nansum(ua * w) / np.nansum(w * ~np.isnan(ua))
        qa = []
        for y, s, pos in qs:
            ww = w[pos]
            if ww.sum() == 0: continue
            rep = np.repeat(np.arange(len(y)), ww.astype(int))
            a = fast_auc(y[rep], s[rep]); qa.append(a)
        return float(np.sqrt(u * np.nanmean(qa)))
    w1 = np.ones(len(sids))
    pt = {n: score(*R[n], w1) for n in R}
    boots = {n: [] for n in R}
    for b in range(200):
        w = np.bincount(rng.randint(0, len(sids), len(sids)), minlength=len(sids)).astype(float)
        for n in R: boots[n].append(score(*R[n], w))
    bs = {n: np.array(v) for n, v in boots.items()}
    print(f"[{L}] 点推定: " + "  ".join(f"{n}={pt[n]:.5f}" for n in pt))
    print(f"[{L}] 単体の標準誤差(全 2,494 人): " + "  ".join(f"{n}={bs[n].std():.5f}" for n in bs))
    for a, b_ in (("5blk", "3blk"), ("5blk", "flat"), ("3blk", "flat")):
        dd = bs[a] - bs[b_]
        print(f"[{L}] 差 {a}-{b_}: 点={pt[a]-pt[b_]:+.5f}  差の標準誤差={dd.std():.5f}  (予測の相関 {np.corrcoef(R[a][0][~np.isnan(R[a][0])], R[b_][0][~np.isnan(R[b_][0])])[0,1]:.4f})")
