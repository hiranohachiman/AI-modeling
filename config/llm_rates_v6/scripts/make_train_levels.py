"""学習 188 問の水準表(logit)を 1 つの CSV にまとめる。build_n_v6_levels.py が読む。
列: 真値、各役の v6 と校正(K = ブランド抜き、U = カテゴリ群抜き、V = カテゴリ 1 つ抜き、S = 小分類・設問形だけ抜き)。"""
import numpy as np, pandas as pd
T = pd.read_parquet("/tmp/v6/train_final.parquet"); S = pd.read_parquet("/tmp/v6/train_sub.parquet")
fine = pd.Series(T.cat.values, index=T.index); fine.loc[S.index] = S.run.str.replace("(K 役の値)", "", regex=False).values
out = pd.DataFrame({"cat": T.cat, "qtype": T.qtype, "fine": fine, "fold_l1": T.fold_l1, "fold_l2": T.fold_l2, "truth": T.truth,
                    "v6K": T.v6K, "cal_L1": T.cal_L1, "v6U": T.v6U, "cal_L2": T.cal_L2, "v6V": T.v6V, "cal_V": T.cal_V,
                    "v6S": S.v6S.reindex(T.index), "cal_S": S.cal_S.reindex(T.index)})
out.index.name = "qid"; out.to_csv("/tmp/v6/train_levels.csv")
print(out.shape, out.notna().sum().to_dict())
