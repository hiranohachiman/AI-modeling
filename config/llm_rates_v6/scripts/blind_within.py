"""v4/v5 のブラインド 75 問(既知役)で、現行レシピの学習側対応物と新しいスタックを「グループ平均」と「グループ内の差」に分けて比べる。"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250)
def rm(e): return float(np.sqrt(np.nanmean(np.asarray(e, float) ** 2)))
S = pd.read_parquet("/tmp/v6/train_final.parquet"); B = pd.read_parquet("/tmp/rootcause/blind75.parquet"); TL = pd.read_csv("/tmp/v6/train_levels.csv").set_index("qid")
print("blind75 の列:", list(B.columns))
d = S.loc[B.index].copy(); d["fine"] = TL.fine.reindex(d.index); d["m2like"] = 0.55 * B.F_3fam + 0.45 * B.cal_L1
for c in [c for c in B.columns if c.startswith("F_")]: d[c] = B[c]
print("75 問の細かいグループ:", d.groupby("fine").size().to_dict())
rows = []
for nm, c in [("校正のみ", "cal_L1"), ("現行レシピの対応物 (0.55·3fam + 0.45·校正)", "m2like"), ("v6 のみ(既知役)", "v6K"), ("新しいスタック(既知役)", "finK")] + [(c, c) for c in d.columns if c.startswith("F_")]:
    e = d[c] - d.truth; bt = e.groupby(d.fine).transform("mean")
    rows.append({"水準": nm, "全体": rm(e), "bias": e.mean(), "グループ平均": rm(bt), "グループ内": rm(e - bt)})
print(pd.DataFrame(rows).round(4).to_string(index=False))
