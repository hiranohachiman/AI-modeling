"""LLM が選んだ「回答者層が重なる学習ブランド」(config/llm_sim/sim_*.csv)による回答転移特徴。

  llm_sim_features(pairs, qinfo, train_q, exclude_same_cat) → x_lsim, x_lsim_bin, q_lsim_n, q_lsim_w

複数モデルの出力は重みを合算(モデル間で一致した近傍ほど重くなる)。学習側設問には自ブランドを使わない。
近傍の綴りが train_brands.csv と一致しない行は無視する(python llm_sim.py で確認)。
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from data import CFG, target_matrices

DIR = CFG / "llm_sim"


def load_sim(models: tuple[str, ...] | None = None, grounded: bool = True) -> pd.DataFrame:
    """target, neighbor, weight(モデル合算、target ごとに合計1に正規化)"""
    valid = set(pd.read_csv(DIR / "train_brands.csv")["train_brand"])
    parts = []
    for f in sorted(glob.glob(str(DIR / "sim_*.csv"))):
        name = os.path.basename(f)[4:-4]
        if models and name not in models:
            continue
        s = pd.read_csv(f)
        s.columns = [c.strip().lower() for c in s.columns]
        s["target"] = s["target"].astype(str).str.strip(); s["neighbor"] = s["neighbor"].astype(str).str.strip()
        s["weight"] = pd.to_numeric(s["weight"], errors="coerce").clip(1, 5)
        s = s.dropna(subset=["weight"])
        s = s[s["neighbor"].isin(valid) & (s["target"] != s["neighbor"])]
        s["model"] = name
        parts.append(s)
    if not parts:
        return pd.DataFrame(columns=["target", "neighbor", "weight"])
    s = pd.concat(parts)
    agg = s.groupby(["target", "neighbor"], as_index=False)["weight"].sum()
    agg["weight"] = agg["weight"] / agg.groupby("target")["weight"].transform("sum")
    # 実測の「回答者重なり表」を見せて選ばせた版(config/llm_sim2/sim_full_*.csv、テスト 138 ブランドのみ)を同じ総重みで併用。
    # アンカー外の学習ブランドでの検証: 単独 0.863 → 併用 0.868(未知カテゴリ条件 0.732 → 0.749)
    if grounded:
        g_parts = []
        for f in sorted(glob.glob(str(CFG / "llm_sim2" / "sim_full_*.csv"))):
            g = pd.read_csv(f)
            g.columns = [c.strip().lower() for c in g.columns]
            g["target"] = g["target"].astype(str).str.strip(); g["neighbor"] = g["neighbor"].astype(str).str.strip()
            g["weight"] = pd.to_numeric(g["weight"], errors="coerce").clip(1, 5)
            g = g.dropna(subset=["weight"])
            g_parts.append(g[g["neighbor"].isin(valid) & (g["target"] != g["neighbor"])][["target", "neighbor", "weight"]])
        if g_parts:
            g = pd.concat(g_parts).groupby(["target", "neighbor"], as_index=False)["weight"].sum()
            g["weight"] = g["weight"] / g.groupby("target")["weight"].transform("sum")
            agg = pd.concat([agg, g]).groupby(["target", "neighbor"], as_index=False)["weight"].sum()
            agg["weight"] = agg["weight"] / agg.groupby("target")["weight"].transform("sum")
    return agg


def llm_sim_features(pairs: pd.DataFrame, qinfo: pd.DataFrame, train_q: pd.DataFrame, exclude_same_cat: bool = False
                     ) -> pd.DataFrame:
    _, ybin, yord = target_matrices()
    sim = load_sim()
    tq = train_q.copy()
    tq["brand_code"] = [q.split("_")[-1] for q in tq.index]
    tq["bname"] = tq["brand_name"].str.replace("_企業認知", "", regex=False)
    by_name = {n: list(g.index) for n, g in tq.groupby("bname")}
    X = pairs[["SampleID", "qid"]].copy()
    idx = pd.MultiIndex.from_frame(X[["SampleID", "qid"]])
    cols_o, cols_b, n_nb, w_tot = {}, {}, {}, {}
    sim_by_t = {t: g for t, g in sim.groupby("target")}
    for qid, row in qinfo.iterrows():
        own = qid.split("_")[-1]
        tname = str(row["brand_name"]).replace("_企業認知", "")
        g = sim_by_t.get(tname)
        n_nb[qid] = 0; w_tot[qid] = 0.0
        if g is None:
            continue
        acc_o, acc_b, wsum, nb = None, None, 0.0, 0
        for _, r in g.iterrows():
            qs = by_name.get(r["neighbor"], [])
            qs = [q for q in qs if q.split("_")[-1] != own]
            if exclude_same_cat and pd.notna(row.get("category")):
                qs = [q for q in qs if tq.loc[q, "category"] != row["category"]]
            if not qs:
                continue
            vo = yord[qs].mean(1); vb = ybin[qs].mean(1)
            acc_o = vo * r["weight"] if acc_o is None else acc_o + vo * r["weight"]
            acc_b = vb * r["weight"] if acc_b is None else acc_b + vb * r["weight"]
            wsum += r["weight"]; nb += 1
        if nb:
            cols_o[qid] = acc_o / wsum; cols_b[qid] = acc_b / wsum
        n_nb[qid] = nb; w_tot[qid] = wsum
    if cols_o:
        X["x_lsim"] = pd.DataFrame(cols_o).stack(future_stack=True).reindex(idx).values.astype("float32")
        X["x_lsim_bin"] = pd.DataFrame(cols_b).stack(future_stack=True).reindex(idx).values.astype("float32")
    else:
        X["x_lsim"] = np.nan; X["x_lsim_bin"] = np.nan
    X["q_lsim_n"] = X["qid"].map(n_nb).astype("float32")
    X["q_lsim_w"] = X["qid"].map(w_tot).astype("float32")
    return X


if __name__ == "__main__":
    valid = set(pd.read_csv(DIR / "train_brands.csv")["train_brand"])
    targets = set(pd.read_csv(DIR / "targets.csv")["brand"])
    for f in sorted(glob.glob(str(DIR / "sim_*.csv"))):
        s = pd.read_csv(f); s.columns = [c.strip().lower() for c in s.columns]
        bad_nb = sorted(set(s["neighbor"].astype(str).str.strip()) - valid)
        bad_t = sorted(set(s["target"].astype(str).str.strip()) - targets)
        miss_t = sorted(targets - set(s["target"].astype(str).str.strip()))
        selfp = int((s["target"] == s["neighbor"]).sum())
        print(f"{os.path.basename(f)}: {len(s)}行  対象{ s['target'].nunique() }  近傍綴り不一致{len(bad_nb)} {bad_nb[:6]}  "
              f"対象綴り不一致{len(bad_t)} {bad_t[:4]}  対象の抜け{len(miss_t)} {miss_t[:4]}  自己参照{selfp}")
    sim = load_sim()
    print("合算後:", len(sim), "行, 対象", sim["target"].nunique(), " 平均近傍数", round(sim.groupby("target").size().mean(), 1))
