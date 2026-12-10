"""テスト側の「校正ベース率」を、学習側 cal_L1/cal_L2 と同じ作り方(ゼロショット合議 + 校正回帰)で作る。
学習側で同じ関数を fold ごとに回して、OOF 由来の cal_L1/cal_L2 を再現できるか確かめる。"""
import os, sys, warnings
os.environ["CAL_QTYPE_FIX"] = "1"; os.environ["BRAND_ATTR_FILE"] = "brand_attributes_v2.csv"; os.environ["LLM_RATE_COL"] = sys.argv[1] if len(sys.argv) > 1 else "llm_rate_ens"
os.environ.pop("BASE_RATE_MODE", None)
sys.path.insert(0, "/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.special import logit
from data import CFG, question_meta
from model_lgb import base_rates, train_qinfo
def rm(e): return float(np.sqrt(np.nanmean(np.asarray(e, float) ** 2)))
L = lambda p: logit(np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3))
col = os.environ["LLM_RATE_COL"]
S = pd.read_parquet("/tmp/v6/train_eval2.parquet")
qm = question_meta(); fo = pd.read_csv(CFG / "folds.csv", dtype={"brand_code": str}); qm = qm.merge(fo, on="brand_code", how="left")
for fold, ref in (("fold_l1", "cal_L1"), ("fold_l2", "cal_L2")):
    out = {}
    for f in sorted(qm[fold].unique()):
        trq = train_qinfo(qm.qid[qm[fold] != f].tolist()); vaq = train_qinfo(qm.qid[qm[fold] == f].tolist())
        _, bva = base_rates(trq, vaq, True); out.update(bva.to_dict())
    c = pd.Series(L(pd.Series(out).reindex(S.index).values), index=S.index)
    print(f"[{col}] {fold}: 再計算した校正ベース率と OOF 由来 {ref} の差 RMS {rm(c - S[ref]):.5f} (最大 {np.abs(c - S[ref]).max():.5f}) / 真値に対する RMSE 再計算 {rm(c - S.truth):.4f} OOF 由来 {rm(S[ref] - S.truth):.4f}")
tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str}).set_index("qid")
te_q = tq[["wave", "n_choices", "qtype", "train_category", "brand_name", "picat", "scale", "test_category"]].rename(columns={"train_category": "category"})
tr_all = train_qinfo(question_meta()["qid"].tolist())
_, bte = base_rates(tr_all, te_q, True)
pd.DataFrame({"cal": bte}).to_parquet(f"/tmp/v6/test_cal_{col}.parquet")
TL = pd.read_parquet("/tmp/rootcause/test_levels.parquet")
d = pd.Series(L(bte.values), index=bte.index) - TL.cal.reindex(bte.index)
print(f"[{col}] テスト 138 問: この校正ベース率と base_te_v2 の差 (logit) 平均 {d.mean():+.4f} RMS {rm(d):.4f}")
