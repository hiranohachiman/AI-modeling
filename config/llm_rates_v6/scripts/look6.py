import sys, warnings
sys.path.insert(0, "/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.special import logit
from data import ART
def rm(e): return float(np.sqrt(np.nanmean(np.asarray(e, float) ** 2)))
L = lambda p: logit(np.clip(p, 1e-4, 1 - 1e-4))
S = pd.read_parquet("/tmp/v6/train_stack.parquet")
models = ['coef_v4', 'coef_v4_prof', 'p3_super_nnh_rec', 'p4_super_bin', 'p4_super_bin_sem', 'p4_super_cat', 'p4_super_et', 'p4_super_tabm', 'p5_super_bin', 'p5_super_cat', 's7_cat_bin', 's7_lgb_bin', 's7_tabm']
for lv, v, cal, fold in (("L1", "v6K", "cal_L1", "fold_l1"), ("L2", "v6U", "cal_L2", "fold_l2")):
    R = {}
    for m in models:
        d = pd.read_parquet(ART / "oof" / f"{m}__{lv}.parquet"); d = d[d.y.notna()]
        R[m] = L(d.groupby("qid").raw.mean())
    R = pd.DataFrame(R).reindex(S.index); S[f"raw_{lv}"] = R.mean(1); S[f"raw_lgb_{lv}"] = R["s7_lgb_bin"]; S[f"raw_tree_{lv}"] = R[["p4_super_bin", "p4_super_cat", "s7_lgb_bin", "s7_cat_bin"]].mean(1)
    def cvfit(cols):
        p = pd.Series(np.nan, index=S.index); W = []
        for f in sorted(S[fold].unique()):
            a = S[S[fold] != f]; b = S[S[fold] == f]
            Xa = np.column_stack([np.ones(len(a))] + [a[c].values for c in cols]); Xb = np.column_stack([np.ones(len(b))] + [b[c].values for c in cols])
            w = np.linalg.lstsq(Xa, a.truth.values, rcond=None)[0]; p[b.index] = Xb @ w; W.append(w)
        return p, np.mean(W, 0)
    print(f"\n===== {lv} =====  モデル平均 raw 水準 単体 rmse {rm(S[f'raw_{lv}'] - S.truth):.4f}  誤差相関: v6 と {np.corrcoef(S[v] - S.truth, S[f'raw_{lv}'] - S.truth)[0,1]:.3f} / 校正と {np.corrcoef(S[cal] - S.truth, S[f'raw_{lv}'] - S.truth)[0,1]:.3f}")
    for cols in ([v, cal], [v, cal, f"raw_{lv}"], [v, cal, f"raw_lgb_{lv}"], [v, cal, f"raw_tree_{lv}"], [v, f"raw_{lv}"], [cal, f"raw_{lv}"]):
        p, w = cvfit(cols); e = p - S.truth; bt = e.groupby(S.cat).transform("mean")
        print(f"  {'+'.join(cols):30s} CV rmse {rm(e):.4f} (間 {rm(bt):.4f} / 内 {rm(e - bt):.4f})  平均係数 {np.round(w, 3)}")
