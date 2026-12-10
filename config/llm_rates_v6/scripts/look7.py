"""既知役の中で「同じ小分類(picat)のアンカーがあるか」で v6 の誤差が変わるかを学習データで確認する。"""
import sys, glob, warnings
sys.path.insert(0, "/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from data import CFG, question_meta
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
def rm(e): return float(np.sqrt(np.nanmean(np.asarray(e, float) ** 2)))
T = pd.read_parquet("/tmp/v6/train_final.parquet"); qm = question_meta().set_index("qid")
print("question_meta 列:", list(qm.columns))
tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str}).set_index("qid")
print("test_questions 列:", list(tq.columns))
for c in ("picat", "scale", "brand_name", "brand_code"):
    if c in qm.columns: T[c] = qm[c].reindex(T.index)
print(T[[c for c in ("cat", "qtype", "picat", "scale", "brand_name", "fold_l1") if c in T.columns]].drop_duplicates().sort_values(["cat"]).to_string())
