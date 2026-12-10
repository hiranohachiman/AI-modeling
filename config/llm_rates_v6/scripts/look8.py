import sys, warnings
sys.path.insert(0, "/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.special import expit
from data import question_meta
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
def rm(e): return float(np.sqrt(np.nanmean(np.asarray(e, float) ** 2)))
T = pd.read_parquet("/tmp/v6/train_final.parquet"); qm = question_meta().set_index("qid"); T["brand"] = qm.brand_name.reindex(T.index); T["wave"] = qm.wave.reindex(T.index)
print("=== 学習の飲料 6 問(既知役 = 他の飲料 2 ブランドがアンカー)===")
b = T[T.cat == "beverage"]
print(pd.DataFrame({"brand": b.brand, "wave": b.wave, "真値%": expit(b.truth) * 100, "v6K_a%": expit(b.v6K_a) * 100, "v6K_b%": expit(b.v6K_b) * 100, "校正%": expit(b.cal_L1) * 100, "スタック%": expit(b.finK) * 100, "v6K誤差": b.v6K - b.truth, "校正誤差": b.cal_L1 - b.truth, "スタック誤差": b.finK - b.truth, "未知役v6U誤差": b.v6U - b.truth, "未知役v6V誤差": b.v6V - b.truth}).round(3).to_string())
print("\n=== カテゴリ別: 既知役の誤差(平均 / RMSE)===")
rows = []
for c, g in T.groupby("cat"):
    rows.append({"cat": c, "n": len(g), "v6K bias": (g.v6K - g.truth).mean(), "v6K rmse": rm(g.v6K - g.truth), "cal bias": (g.cal_L1 - g.truth).mean(), "cal rmse": rm(g.cal_L1 - g.truth), "stack bias": (g.finK - g.truth).mean(), "stack rmse": rm(g.finK - g.truth)})
print(pd.DataFrame(rows).round(3).to_string(index=False))
# buy 型だけ(テストの飲料・美容・未知の商品系はすべて buy 型)
for nm, m in (("buy 型", T.qtype == "buy"), ("buy 型以外", T.qtype != "buy")):
    g = T[m]
    print(f"{nm}: n={len(g)} 既知役 v6K bias {(g.v6K - g.truth).mean():+.3f} rmse {rm(g.v6K - g.truth):.3f} / 校正 bias {(g.cal_L1 - g.truth).mean():+.3f} rmse {rm(g.cal_L1 - g.truth):.3f} / スタック bias {(g.finK - g.truth).mean():+.3f} rmse {rm(g.finK - g.truth):.3f} || 未知役(V) v6V bias {(g.v6V - g.truth).mean():+.3f} rmse {rm(g.v6V - g.truth):.3f} / 校正 bias {(g.cal_V - g.truth).mean():+.3f} rmse {rm(g.cal_V - g.truth):.3f} / スタック bias {(g.finV - g.truth).mean():+.3f} rmse {rm(g.finV - g.truth):.3f} || 未知役(U) スタック bias {(g.finU - g.truth).mean():+.3f} rmse {rm(g.finU - g.truth):.3f}")
