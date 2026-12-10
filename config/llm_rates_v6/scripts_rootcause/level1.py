"""水準のやり直し 1: モデル自身の水準(raw の設問平均)は、校正ベース率の誤差を補えるか。学習 OOF(L1=既知役, L2=未知役)。"""
import sys, warnings
sys.path.insert(0, "/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.special import logit
from data import ART, question_meta
qm = question_meta().set_index("qid")
L = lambda p: logit(np.clip(p, 1e-4, 1 - 1e-4))
models = ['coef_v4', 'coef_v4_prof', 'p3_super_nnh_rec', 'p4_super_bin', 'p4_super_bin_sem', 'p4_super_cat', 'p4_super_et', 'p4_super_tabm', 'p5_super_bin', 'p5_super_cat', 's7_cat_bin', 's7_lgb_bin', 's7_tabm']
for lv in ("L1", "L2"):
    rows = {}
    for m in models:
        d = pd.read_parquet(ART / "oof" / f"{m}__{lv}.parquet")
        d = d[d.y.notna()]
        g = d.groupby("qid").agg(rt=("y", "mean"), raw=("raw", "mean"), pred=("pred", "mean"))
        rows[m] = g
    truth = L(rows[models[0]].rt)
    base = L(rows["s7_lgb_bin"].pred)       # recenter 後 = 校正ベース率(CV)
    print(f"\n===== {lv}: 校正ベース率の logit RMSE = {np.sqrt(((base-truth)**2).mean()):.4f}")
    E = pd.DataFrame({m: L(rows[m].raw) - truth for m in models})
    eb = base - truth
    out = []
    for m in models:
        e = E[m]
        # 最適な混合比 w (モデル水準 w + 校正 1-w) を設問 LOO ではなく全体で(上限)
        ws = np.linspace(0, 1, 21); r = [np.sqrt((((1 - w) * eb + w * e) ** 2).mean()) for w in ws]
        out.append({"model": m, "rmse_raw": np.sqrt((e**2).mean()), "bias": e.mean(), "corr_with_cal_err": np.corrcoef(e, eb)[0, 1], "best_w": ws[int(np.argmin(r))], "rmse_best_mix": min(r), "rmse_50_50": r[10]})
    T = pd.DataFrame(out).set_index("model"); print(T.round(4).to_string())
    em = E.mean(axis=1)
    ws = np.linspace(0, 1, 21); r = [np.sqrt((((1 - w) * eb + w * em) ** 2).mean()) for w in ws]
    print(f"全モデル平均の水準: RMSE={np.sqrt((em**2).mean()):.4f} corr={np.corrcoef(em, eb)[0,1]:.3f} 最良混合 w={ws[int(np.argmin(r))]:.2f} -> {min(r):.4f}")
    # カテゴリ別の平均誤差(校正ベース率とモデル平均)
    cat = qm.category.reindex(truth.index)
    C = pd.DataFrame({"cal_err": eb, "model_err": em, "cat": cat}).groupby("cat").agg(n=("cal_err", "size"), cal_mean=("cal_err", "mean"), cal_sd_within=("cal_err", "std"), mdl_mean=("model_err", "mean"), mdl_sd_within=("model_err", "std"))
    print(C.round(3).to_string())
    bw = pd.DataFrame({"e": eb, "cat": cat})
    between = bw.groupby("cat").e.transform("mean"); within = bw.e - between
    print(f"校正ベース率の誤差分解: カテゴリ平均成分 RMS={np.sqrt((between**2).mean()):.4f}  カテゴリ内成分 RMS={np.sqrt((within**2).mean()):.4f}")
