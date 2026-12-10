import sys, warnings
sys.path.insert(0, "/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.special import logit, expit
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
def rm(e): return float(np.sqrt(np.nanmean(np.asarray(e, float) ** 2)))
S = pd.read_parquet("/tmp/v6/train_stack.parquet"); tr = pd.read_csv("/tmp/v6/train_table.csv").set_index("qid")
S["nc"] = tr.n_choices.reindex(S.index); S["np"] = tr.n_pos.reindex(S.index)
print("=== qtype 別(学習)===")
print(S.groupby("qtype").apply(lambda d: pd.Series({"n": len(d), "カテゴリ数": d.cat.nunique(), "cats": ",".join(sorted(d.cat.unique())), "truth%": expit(d.truth).mean() * 100, "v6K_bias": (d.v6K - d.truth).mean(), "v6U_bias": (d.v6U - d.truth).mean(), "calL1_bias": (d.cal_L1 - d.truth).mean(), "calL2_bias": (d.cal_L2 - d.truth).mean(),
                                                    "stackU_bias": (d.stackU - d.truth).mean(), "stackU": rm(d.stackU - d.truth)})).round(3).to_string())
te = pd.read_csv("/tmp/v6/test_table.csv")
import data
tq = pd.read_csv(data.CFG / "test_questions.csv")
print("\ntest_questions の列:", tq.columns.tolist())
if "qtype" in tq.columns:
    te["qtype"] = tq.set_index("qid").qtype.reindex(te.qid).values
    te["unk"] = te.category_group.str.startswith("(")
    print(te.groupby(["unk", "qtype"]).agg(n=("qid", "size"), cats=("category", lambda s: ",".join(sorted(set(s))))).to_string())
# qtype 別切片を入れた未知役スタックの CV
def cvfit(d, cols, fold, dummies=None):
    p = pd.Series(np.nan, index=d.index)
    for f in sorted(d[fold].unique()):
        a = d[d[fold] != f]; b = d[d[fold] == f]
        Xa = [np.ones(len(a))] + [a[c].values for c in cols]; Xb = [np.ones(len(b))] + [b[c].values for c in cols]
        if dummies is not None:
            for k in sorted(d[dummies].unique())[1:]:
                Xa.append((a[dummies] == k).values.astype(float)); Xb.append((b[dummies] == k).values.astype(float))
        Xa = np.column_stack(Xa); Xb = np.column_stack(Xb); P = np.eye(Xa.shape[1]) * 1e-6
        w = np.linalg.solve(Xa.T @ Xa + P, Xa.T @ a.truth.values); p[b.index] = Xb @ w
    return p
S["isbuy"] = (S.qtype == "buy").astype(int)
for cols, dm in ((["v6U", "cal_L2"], None), (["v6U", "cal_L2"], "isbuy"), (["v6U", "cal_L2"], "qtype"), (["v6U"], None), (["v6U"], "isbuy")):
    p = cvfit(S, cols, "fold_l2", dm); e = p - S.truth; bt = e.groupby(S.cat).transform("mean")
    print(f"  U: {'+'.join(cols):14s} 切片ダミー={dm}: rmse {rm(e):.4f} (間 {rm(bt):.4f} / 内 {rm(e - bt):.4f})")
