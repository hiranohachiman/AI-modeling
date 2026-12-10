import numpy as np, pandas as pd
A = "/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/artifacts/"
p = pd.read_parquet(A + "testpred_m2_w55_3f_u55.parquet"); s = pd.read_csv(A + "submission_m2_w55_3f_u55.csv")
print(p.dtypes.to_dict(), len(p), "RowID 一致:", (p.RowID.values == s.RowID.values).all())
print("pred min/max:", p.pred.min(), p.pred.max(), " target min/max:", s.target.min(), s.target.max())
p["t"] = s.target.values
print("設問内の一意な値の数 (最小): parquet pred", p.groupby("qid").pred.nunique().min(), " csv target", p.groupby("qid").t.nunique().min(), " | 合計: pred", p.groupby("qid").pred.nunique().sum(), " target", p.groupby("qid").t.nunique().sum())
lo, hi = float(p.pred.min()), float(p.pred.max()); rec = lo + s.target.values * (hi - lo)
print("target から復元した pred と parquet pred の最大差:", np.abs(rec - p.pred.values.astype(float)).max())
