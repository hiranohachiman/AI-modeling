"""水準のやり直し 2: テスト予測ファイルが再センタリング前(raw)の水準を持っているかの確認と、テスト側の水準候補の一覧。"""
import sys, os, warnings
sys.path.insert(0, "/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/src")
warnings.filterwarnings("ignore")
os.environ["CAL_QTYPE_FIX"] = "1"; os.environ["BRAND_ATTR_FILE"] = "brand_attributes_v2.csv"; os.environ["LLM_RATE_COL"] = "llm_rate_fs_v2"; os.environ.pop("BASE_RATE_MODE", None)
import numpy as np, pandas as pd
from scipy.special import logit
from data import ART, CFG, question_meta
from model_lgb import base_rates, train_qinfo
L = lambda p: logit(np.clip(p, 1e-4, 1 - 1e-4))
tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str}).set_index("qid")
te_q = tq[["wave", "n_choices", "qtype", "train_category", "brand_name", "picat", "scale", "test_category"]].rename(columns={"train_category": "category"})
tr_q_all = train_qinfo(question_meta()["qid"].tolist())
_, base = base_rates(tr_q_all, te_q, True)
lb = L(base.reindex(tq.index))
models = ['coef_v4', 'p3_super_nnh_rec', 'p4_super_bin', 'p4_super_bin_sem', 'p4_super_cat', 'p4_super_et', 'p4_super_tabm', 'p5_super_bin', 'p5_super_cat', 's7_cat_bin', 's7_lgb_bin', 's7_tabm', 'tabicl_v2_full', 'tuned_nnh_r2_10s', 'tuned_tabm_r2', 'tuned_respicl_1']
M = {}
for m in models:
    p = ART / f"testpred_{m}.parquet"
    if not p.exists():
        print(m, "なし"); continue
    d = pd.read_parquet(p)
    lm = L(d.groupby("qid").pred.mean().reindex(tq.index))
    M[m] = lm
    print(f"{m:20s} 校正ベース率との差: RMS={np.sqrt(((lm-lb)**2).mean()):.4f}  max|差|={np.abs(lm-lb).max():.4f}  相関={np.corrcoef(lm, lb)[0,1]:.4f}")
D = pd.DataFrame(M); D["base"] = lb; D["cat"] = tq.test_category; D["known"] = tq.train_category.notna()
raw_models = [m for m in M if np.sqrt(((M[m]-lb)**2).mean()) > 0.02]
print("\nraw とみなせるモデル:", raw_models)
D["mdl"] = D[raw_models].mean(axis=1)
print("\nテストのカテゴリ別: 校正ベース率(logit) と モデル自身の水準(raw モデル平均) の差 = mdl - base")
G = D.groupby(["known", "cat"]).agg(n=("base", "size"), base_rate=("base", lambda s: float((1/(1+np.exp(-s))).mean())), mdl_rate=("mdl", lambda s: float((1/(1+np.exp(-s))).mean())), diff=("mdl", "mean"))
G["diff"] = D.assign(d=D.mdl - D.base).groupby(["known", "cat"]).d.mean()
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 100)
print(G.round(3).to_string())
D.to_parquet("/tmp/rootcause/test_levels_models.parquet")
