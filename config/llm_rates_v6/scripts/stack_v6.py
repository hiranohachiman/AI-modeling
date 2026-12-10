"""v6 の学習側推定(既知役 K / 未知役 U)と校正ベース率の組み合わせ方を、学習データだけで決めて評価する。
  既知役: 外側 = fold_l1(ブランド抜き)、未知役: 外側 = fold_l2(カテゴリ群抜き)。"""
import sys, warnings
sys.path.insert(0, "/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
T = pd.read_parquet("/tmp/v6/train_eval.parquet")
tr = pd.read_csv("/tmp/v6/train_table.csv").set_index("qid")
T["fold_l1"] = tr.fold_l1.reindex(T.index); T["fold_l2"] = tr.fold_l2.reindex(T.index)
tags = sorted({c.split("_", 1)[1] for c in T.columns if c.startswith("v6K_")})
T["v6K"] = T[[f"v6K_{t}" for t in tags]].mean(1); T["v6U"] = T[[f"v6U_{t}" for t in tags]].mean(1)
print("使う v6 の実行:", tags)
def rm(e): return float(np.sqrt(np.nanmean(np.asarray(e, float) ** 2)))
def fit(X, y, kind):
    """kind: 'free' = 切片 + 自由係数, 'conv_i' = 切片 + 凸結合, 'conv' = 凸結合のみ, 'shift' = 切片のみ(係数は 1 本目に 1)"""
    n, k = X.shape
    if kind == "free":
        A = np.column_stack([np.ones(n), X]); w = np.linalg.lstsq(A, y, rcond=None)[0]; return w[0], w[1:]
    if kind in ("conv_i", "conv"):
        best = None
        for w1 in np.linspace(0, 1, 101):
            w = np.array([w1, 1 - w1]) if k == 2 else None
            p = X @ w; a = float((y - p).mean()) if kind == "conv_i" else 0.0
            s = float(((y - p - a) ** 2).sum())
            if best is None or s < best[0]: best = (s, a, w)
        return best[1], best[2]
    if kind == "shift":
        w = np.zeros(k); w[0] = 1.0; return float((y - X @ w).mean()), w
def cv(d, cols, fold, kind):
    p = pd.Series(np.nan, index=d.index); par = []
    for f in sorted(d[fold].unique()):
        a, w = fit(d.loc[d[fold] != f, cols].values, d.loc[d[fold] != f, "truth"].values, kind)
        p[d[fold] == f] = a + d.loc[d[fold] == f, cols].values @ w; par.append([a] + list(w))
    return p, np.array(par)
res = {}
for role, v, cal, fold in (("既知役(K)", "v6K", "cal_L1", "fold_l1"), ("未知役(U)", "v6U", "cal_L2", "fold_l2")):
    d = T.copy()
    print(f"\n===== {role}: n={len(d)}  外側の分割 = {fold} =====")
    print(f"  単体: v6 {rm(d[v]-d.truth):.4f} (bias {(d[v]-d.truth).mean():+.4f}) / 校正 {rm(d[cal]-d.truth):.4f} (bias {(d[cal]-d.truth).mean():+.4f}) / 0.5:0.5 {rm(0.5*d[v]+0.5*d[cal]-d.truth):.4f}")
    for kind, cols in (("shift", [v]), ("conv", [v, cal]), ("conv_i", [v, cal]), ("free", [v, cal]), ("free", [v])):
        p, par = cv(d, cols, fold, kind)
        e = p - d.truth; bt = e.groupby(d["cat"]).transform("mean")
        a, w = fit(d[cols].values, d.truth.values, kind)
        print(f"  {kind:7s} {'+'.join(cols):14s} CV rmse={rm(e):.4f} (カテゴリ間 {rm(bt):.4f} / 内 {rm(e-bt):.4f}, bias {e.mean():+.4f}) | 全体当てはめ: 切片 {a:+.4f} 係数 {np.round(w, 3)} | 分割ごとの切片 {np.round(par[:, 0], 3)} 係数1 {np.round(par[:, 1], 2)}")
        res[(role, kind, "+".join(cols))] = p
    # 分割ごとの RMSE (conv_i)
    p = res[(role, "conv_i", f"{v}+{cal}")]
    print("  分割ごと (conv_i 対 校正のみ):", {int(f): (round(rm((p - d.truth)[d[fold] == f]), 3), round(rm((d[cal] - d.truth)[d[fold] == f]), 3)) for f in sorted(d[fold].unique())})
    # 設問ブートストラップ(カテゴリ単位で再標本化)で、校正のみに対する改善の確からしさ
    rng = np.random.default_rng(0); cats = d["cat"].unique(); diffs = []
    e_new = (p - d.truth) ** 2; e_cal = (d[cal] - d.truth) ** 2
    for _ in range(2000):
        cs = rng.choice(cats, len(cats)); idx = np.concatenate([np.where(d["cat"].values == c)[0] for c in cs])
        diffs.append(np.sqrt(e_new.values[idx].mean()) - np.sqrt(e_cal.values[idx].mean()))
    diffs = np.array(diffs)
    print(f"  カテゴリ再標本化: RMSE 差 (新 - 校正) 平均 {diffs.mean():+.4f}, 95% 区間 [{np.percentile(diffs, 2.5):+.4f}, {np.percentile(diffs, 97.5):+.4f}], 改善する割合 {(diffs < 0).mean():.3f}")
out = pd.DataFrame({"truth": T.truth, "cal_L1": T.cal_L1, "cal_L2": T.cal_L2, "v6K": T.v6K, "v6U": T.v6U, "cat": T["cat"], "qtype": T["qtype"], "fold_l1": T.fold_l1, "fold_l2": T.fold_l2,
                    "stackK": res[("既知役(K)", "conv_i", "v6K+cal_L1")], "stackU": res[("未知役(U)", "conv_i", "v6U+cal_L2")],
                    "stackK_free": res[("既知役(K)", "free", "v6K+cal_L1")], "stackU_free": res[("未知役(U)", "free", "v6U+cal_L2")]})
out.to_parquet("/tmp/v6/train_stack.parquet")
