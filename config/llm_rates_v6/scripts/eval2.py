"""v6 の 1 回目(a)と 2 回目(b)の学習側評価。役ごとの単体・平均・誤差相関・スタック(CV)。結果を train_eval2.parquet に保存。"""
import sys, glob, os, warnings
sys.path.insert(0, "/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.special import logit, expit
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
def L(p): return logit(np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3))
def rm(e): return float(np.sqrt(np.nanmean(np.asarray(e, float) ** 2)))
T = pd.read_parquet("/tmp/rootcause/train_levels.parquet")[["truth", "cal_L1", "cal_L2", "cat", "qtype"]].copy()
tr = pd.read_csv("/tmp/v6/train_table.csv").set_index("qid"); T["fold_l1"] = tr.fold_l1.reindex(T.index); T["fold_l2"] = tr.fold_l2.reindex(T.index); T["act"] = tr.actual_pct.reindex(T.index)
DIRS = {"a": "/tmp/v6/runs", "b": "/tmp/v6/runs_b"}
for tag, base in DIRS.items():
    for role in "KU":
        fs = sorted(glob.glob(f"{base}/{role}[0-9]/out_{tag}.csv"))
        if len(fs) < 5: print("不足:", tag, role, len(fs)); continue
        d = pd.concat([pd.read_csv(f) for f in fs]); assert d.qid.is_unique and len(d) == 188 and d.rate_pct.notna().all(), (tag, role, len(d))
        for f in fs:   # 対象表と qid が一致するか
            t = pd.read_csv(os.path.dirname(f) + "/targets.csv"); o = pd.read_csv(f); assert list(t.qid) == list(o.qid), f
        s = d.set_index("qid").rate_pct; T[f"v6{role}_{tag}"] = pd.Series(L(s.values / 100), index=s.index).reindex(T.index)
        print(f"{tag} {role}: 実測と小数第 1 位まで一致した件数 {int((s.reindex(T.index).round(1) == T.act.round(1)).sum())} / 188")
for role, cal, fold in (("K", "cal_L1", "fold_l1"), ("U", "cal_L2", "fold_l2")):
    cols = [c for c in T.columns if c.startswith(f"v6{role}_")]
    T[f"v6{role}"] = T[cols].mean(1)
    print(f"\n===== 役 {role} =====")
    for c in cols + [f"v6{role}", cal]:
        e = T[c] - T.truth; bt = e.groupby(T.cat).transform("mean")
        print(f"  {c:10s} rmse {rm(e):.4f} bias {e.mean():+.4f} カテゴリ間 {rm(bt):.4f} 内 {rm(e - bt):.4f}")
    if len(cols) >= 2:
        ea, eb = T[cols[0]] - T.truth, T[cols[1]] - T.truth
        print(f"  a と b の誤差相関 {np.corrcoef(ea, eb)[0,1]:.3f} / a と b の差の RMS {rm(T[cols[0]] - T[cols[1]]):.4f} (平均差 {(T[cols[1]] - T[cols[0]]).mean():+.4f})")
        wa = ea - ea.groupby(T.cat).transform("mean"); wb = eb - eb.groupby(T.cat).transform("mean")
        print(f"  カテゴリ内成分の誤差相関 {np.corrcoef(wa, wb)[0,1]:.3f} / カテゴリ平均成分の相関 {np.corrcoef(ea.groupby(T.cat).mean(), eb.groupby(T.cat).mean())[0,1]:.3f}")
    def cv(cols_, kind="free"):
        p = pd.Series(np.nan, index=T.index); W = []
        for f in sorted(T[fold].unique()):
            a = T[T[fold] != f]; b = T[T[fold] == f]
            if kind == "free":
                Xa = np.column_stack([np.ones(len(a))] + [a[c].values for c in cols_]); w = np.linalg.lstsq(Xa, a.truth.values, rcond=None)[0]
            else:   # 凸結合 + 切片 (2 本)
                best = None
                for w1 in np.linspace(0, 1, 101):
                    q = w1 * a[cols_[0]].values + (1 - w1) * a[cols_[1]].values; ic = (a.truth.values - q).mean(); s = ((a.truth.values - q - ic) ** 2).sum()
                    if best is None or s < best[0]: best = (s, np.array([ic, w1, 1 - w1]))
                w = best[1]
            p[b.index] = np.column_stack([np.ones(len(b))] + [b[c].values for c in cols_]) @ w; W.append(w)
        return p, np.array(W)
    for cols_, kind in (([f"v6{role}_a", cal], "conv"), ([f"v6{role}_b", cal], "conv"), ([f"v6{role}", cal], "conv"), ([f"v6{role}", cal], "free"), ([f"v6{role}_a", f"v6{role}_b", cal], "free")):
        if not all(c in T.columns for c in cols_): continue
        p, W = cv(cols_, kind); e = p - T.truth; bt = e.groupby(T.cat).transform("mean")
        print(f"  スタック[{kind:4s}] {'+'.join(cols_):26s} CV rmse {rm(e):.4f} (間 {rm(bt):.4f} / 内 {rm(e - bt):.4f})  平均係数 {np.round(W.mean(0), 3)}  係数の幅 {np.round(W.min(0), 2)}〜{np.round(W.max(0), 2)}")
        T[f"stack{role}_{kind}_{len(cols_)}"] = p
    p, _ = cv([f"v6{role}", cal], "conv"); T[f"stack{role}"] = p
    print("  分割ごと (v6 平均+校正 の凸結合スタック 対 校正のみ):", {int(f): (round(rm((p - T.truth)[T[fold] == f]), 3), round(rm((T[cal] - T.truth)[T[fold] == f]), 3)) for f in sorted(T[fold].unique())})
T.to_parquet("/tmp/v6/train_eval2.parquet")
