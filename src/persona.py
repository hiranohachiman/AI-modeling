"""LLM ペルソナ法: 回答者をプロファイル(286 項目)で K 個のクラスタに分け、各クラスタの特徴シートを LLM に渡して
「このペルソナならどのブランドを買いたいと答えるか」を 1〜5 で付けさせる(config/llm_persona/)。
回答者 × ブランドの個別シグナル(データに無いもの)を、ペルソナ経由で補う試み。

  python persona.py build [K]   # クラスタリングと personas.csv(特徴シート)・assign.parquet(回答者→ペルソナ所属, ソフト重み)の作成
  python persona.py eval        # 学習側ブランドで LLM 評点と実回答の相関を確認

特徴: x_pers = Σ_k w_ik · rating_k(brand)(ソフト所属重み付き平均、モデル平均)、x_pers_hard = 最寄りペルソナの評点
"""
from __future__ import annotations

import glob
import os
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

from data import CFG, load_main
from profile_items import item_matrix

DIR = CFG / "llm_persona"
GROUPS = {"PI": "購入意向(カテゴリ)", "PS": "購入回数(カテゴリ)", "SEN": "消費価値観", "CH": "チャネル利用", "SYM": "気になる症状", "HOB": "趣味", "GOODS": "保有物"}


def build(K: int = 64, seed: int = 0) -> None:
    from sklearn.cluster import KMeans
    Z, cat = item_matrix()
    Z = Z.clip(-3, 3).fillna(0.0)
    # 人口統計を重くする(年齢・性別・家族・収入はペルソナの骨格)
    w = pd.Series(1.0, index=Z.columns)
    for c in ("FEMALE", "AGE", "MARRIED", "HAS_CHILD", "CHILD_U12", "CHILD_TEEN", "INCOME", "JOB_HOMEMAKER", "JOB_OFFICE", "SINGLE", "WITH_KIDS"):
        w[c] = 3.0
    Xw = Z * np.sqrt(w.values)
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(Xw.values)
    C = km.cluster_centers_
    # 小さすぎるクラスタ(<8 人)は捨て、所属者は残った重心の最寄りへ
    sizes = np.bincount(km.labels_, minlength=K)
    C = C[sizes >= 8]; K = len(C)
    D = ((Xw.values[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    lab = D.argmin(1)
    # ソフト所属: 重心距離の softmax。温度は「最寄りの重みの中央値が 0.5 になる」ように決める(近い数個のペルソナの混合)
    def soft(tau):
        S = np.exp(-(D - D.min(1, keepdims=True)) / tau); return S / S.sum(1, keepdims=True)
    lo, hi = 1e-3, 1e4
    for _ in range(60):
        tau = np.sqrt(lo * hi)
        if np.median(soft(tau).max(1)) > 0.5: lo = tau
        else: hi = tau
    S = soft(tau)
    DIR.mkdir(exist_ok=True)
    pd.DataFrame(S, index=Z.index, columns=[f"P{k:02d}" for k in range(K)]).assign(hard=[f"P{k:02d}" for k in lab]).to_parquet(DIR / "assign.parquet")
    # 特徴シート
    main = load_main().set_index("SampleID").reindex(Z.index)
    age = pd.to_numeric(main["AGE"], errors="coerce"); inc = pd.to_numeric(main["INCOM_SA"], errors="coerce")
    rows = []
    for k in range(K):
        idx = lab == k; z = Z[idx].mean()
        d = {"persona": f"P{k:02d}", "n": int(idx.sum()),
             "female_pct": int(round(100 * (Z.loc[idx, "FEMALE"] > 0).mean())), "age_mean": round(float(age[idx].mean()), 1),
             "age_range": f"{int(age[idx].quantile(.25))}-{int(age[idx].quantile(.75))}", "income_median_code": int(inc[idx].median()),
             "married_pct": int(round(100 * (Z.loc[idx, "MARRIED"] > 0).mean())), "kids_pct": int(round(100 * (Z.loc[idx, "HAS_CHILD"] > 0).mean())),
             "kids_u12_pct": int(round(100 * (Z.loc[idx, "CHILD_U12"] > 0).mean()))}
        job = {j: (Z.loc[idx, j] > 0).mean() for j in ("JOB_OFFICE", "JOB_HOMEMAKER", "JOB_PARTTIME", "JOB_STUDENT", "JOB_NONE")}
        d["job_main"] = max(job, key=job.get).replace("JOB_", "").lower() + f"({int(100 * max(job.values()))}%)"
        d["single_pct"] = int(round(100 * (Z.loc[idx, "SINGLE"] > 0).mean()))
        d["innovator_z"] = round(float(z["INNOVATOR"]), 2)
        for g, label in GROUPS.items():
            sub = z[z.index.str.startswith(g + "_")].sort_values()
            hi = [f"{cat.loc[i, 'description'].split(': ', 1)[-1]}({v:+.1f})" for i, v in sub[::-1].head(6).items() if v > 0.25]
            lo = [f"{cat.loc[i, 'description'].split(': ', 1)[-1]}({v:+.1f})" for i, v in sub.head(4).items() if v < -0.25]
            d[f"{g}_high"] = "; ".join(hi); d[f"{g}_low"] = "; ".join(lo)
        ch = {"DRUGSTORE_USER": "ドラッグストア", "CONVENIENCE_FREQ": "コンビニ", "DEPT_USER": "百貨店"}
        d["CH_high"] = "; ".join(filter(None, [d["CH_high"]] + [f"{v}({z[c]:+.1f})" for c, v in ch.items() if z[c] > 0.25]))
        rows.append(d)
    pd.DataFrame(rows).to_csv(DIR / "personas.csv", index=False)
    print(f"K={K}: サイズ {np.bincount(lab).min()}〜{np.bincount(lab).max()}  ソフト所属の最大重み中央値 {np.median(S.max(1)):.2f}")


@lru_cache(maxsize=None)
def load_ratings(models: tuple[str, ...] | None = None) -> pd.DataFrame:
    """brand × persona の評点(1〜5、モデル平均)。ファイル形式: brand, P00, P01, ..."""
    parts = []
    for f in sorted(glob.glob(str(DIR / "rating_*.csv"))):
        name = os.path.basename(f)[7:-4].split("_part")[0]
        if models and name not in models:
            continue
        d = pd.read_csv(f); d["brand"] = d["brand"].astype(str).str.strip()
        d = d.set_index("brand"); d.columns = [c.strip() for c in d.columns]
        d = d.apply(pd.to_numeric, errors="coerce").clip(1, 5)
        d["_model"] = name
        parts.append(d.reset_index())
    if not parts:
        return pd.DataFrame()
    allp = pd.concat(parts)
    # 同一モデルの分割ファイルは列方向に結合(ブランド単位で平均)、モデル間は平均
    per_model = allp.groupby(["_model", "brand"]).mean(numeric_only=True)
    R = per_model.groupby(level="brand").mean()
    return R[sorted(c for c in R.columns if c.startswith("P"))]


@lru_cache(maxsize=None)
def load_ranks(models: tuple[str, ...] | None = None) -> pd.DataFrame:
    """カテゴリ内順位(rank_<model>_partN.csv: category, brand, P00, ...)→ カテゴリ内の中心化スコア(+1 = 最上位 … -1 = 最下位)。
    モデル間は平均。順位は同カテゴリ内でのみ意味を持つので、ブランド水準の情報は含まない"""
    parts = []
    for f in sorted(glob.glob(str(DIR / "rank_*.csv"))):
        name = os.path.basename(f)[5:-4].split("_part")[0]
        if name == "targets" or (models and name not in models):
            continue
        d = pd.read_csv(f); d["brand"] = d["brand"].astype(str).str.strip()
        d.columns = [c.strip() for c in d.columns]
        pc = [c for c in d.columns if c.startswith("P")]
        n = d.groupby("category")["brand"].transform("size")
        for c in pc:                      # 順位 r(1..n) → (n+1-2r)/(n-1)
            d[c] = (n + 1 - 2 * pd.to_numeric(d[c], errors="coerce")) / (n - 1).clip(lower=1)
        d["_model"] = name
        parts.append(d[["brand", "_model"] + pc])
    if not parts:
        return pd.DataFrame()
    allp = pd.concat(parts)
    per_model = allp.groupby(["_model", "brand"]).mean(numeric_only=True)
    R = per_model.groupby(level="brand").mean()
    return R[sorted(c for c in R.columns if c.startswith("P"))]


def persona_features(pairs: pd.DataFrame, qinfo: pd.DataFrame, source: str = "rating") -> pd.DataFrame:
    """source="rating": 絶対評点 1〜5 → x_pers / x_pers_hard。 source="rank": カテゴリ内順位スコア → x_pcat / x_pcat_hard"""
    A = pd.read_parquet(DIR / "assign.parquet")
    R = load_ratings() if source == "rating" else load_ranks()
    pcols = [c for c in A.columns if c.startswith("P") and c in R.columns]
    S = A[pcols]
    X = pairs[["SampleID", "qid"]].copy()
    k = "x_pers" if source == "rating" else "x_pcat"
    out = {k: {}, k + "_hard": {}}
    cache: dict[str, tuple[pd.Series, pd.Series]] = {}
    for qid, row in qinfo.iterrows():
        b = str(row["brand_name"]).replace("_企業認知", "")
        if b not in R.index:
            continue
        if b not in cache:
            r = R.loc[b, pcols].fillna(R.loc[b, pcols].mean())
            soft = pd.Series(S.values @ r.values, index=S.index)          # 行和 1 の重み付き平均
            hard = A["hard"].map(r)
            cache[b] = (soft, hard)
        soft, hard = cache[b]
        sub = X[X["qid"] == qid]
        out[k].update(dict(zip(sub.index, soft.reindex(sub["SampleID"].values).values)))
        out[k + "_hard"].update(dict(zip(sub.index, hard.reindex(sub["SampleID"].values).values)))
    for c, d in out.items():
        X[c] = pd.Series(d).reindex(X.index).astype("float32")
    return X


def rank_member(pairs: pd.DataFrame, qinfo: pd.DataFrame, by: list[str] | None = None, source: str = "rating") -> pd.Series:
    """ブレンドのランク構成として使う: 設問内で z 化し expit で確率の形にする(水準は持たない)。by は設問内の単位(fold など)"""
    from scipy.special import expit
    P = persona_features(pairs, qinfo, source=source)
    col = "x_pers" if source == "rating" else "x_pcat"
    keys = [pairs[c].values for c in (by or [])] + [P["qid"].values]
    g = P[col].groupby(keys)
    z = (P[col] - g.transform("mean")) / (g.transform("std") + 1e-9)
    return pd.Series(expit(z.fillna(0).values), index=pairs.index)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    src = "rank" if "--rank" in sys.argv else "rating"
    tag = "pcat_raw" if src == "rank" else "pers_raw"
    if cmd == "build":
        build(int(sys.argv[2]) if len(sys.argv) > 2 else 64)
    elif cmd == "oof":       # ブレンド検証用 OOF(artifacts/oof/{tag}__L*.parquet): 行は var_ps_inv の OOF に合わせる
        from data import ART, question_meta
        meta = question_meta().set_index("qid")
        for lv in ("L1", "L2", "L3"):
            d = pd.read_parquet(ART / "oof" / f"var_ps_inv__{lv}.parquet").reset_index(drop=True)
            d["pred"] = rank_member(d, meta, by=["fold"], source=src).values
            d[["SampleID", "qid", "y", "y_ord", "pred", "fold"]].to_parquet(ART / "oof" / f"{tag}__{lv}.parquet")
        print(f"保存: artifacts/oof/{tag}__L*.parquet")
    elif cmd == "testpred":  # 提出ブレンド用テスト予測(artifacts/testpred_{tag}.parquet)
        from data import ART, FILES
        sample = pd.read_csv(FILES["sample"])
        tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str}).set_index("qid")
        ref = pd.read_parquet(ART / "testpred_bin_var.parquet")
        assert (ref["RowID"].values == sample["RowID"].values).all()
        pairs = ref[["RowID", "SampleID", "qid"]].reset_index(drop=True)
        pairs["pred"] = rank_member(pairs, tq, source=src).values
        nmiss = pairs.groupby("qid")["pred"].std().lt(1e-6).sum()
        print(f"保存: artifacts/testpred_{tag}.parquet", pairs.shape, " 設問内 SD の中央値:", round(pairs.groupby("qid")["pred"].std().median(), 3), " 定数の設問:", int(nmiss))
        pairs.to_parquet(ART / f"testpred_{tag}.parquet", index=False)
    elif cmd == "eval":
        from scipy.stats import pearsonr
        from data import question_meta, target_matrices, to_long
        meta = question_meta().set_index("qid")
        _, ybin, _ = target_matrices()
        pairs = to_long(ybin)
        col = "x_pers" if src == "rating" else "x_pcat"
        F = persona_features(pairs, meta, source=src).merge(pairs, on=["SampleID", "qid"])
        pat = "rating_*.csv" if src == "rating" else "rank_*.csv"
        print("被覆:", F[col].notna().mean().round(3), " モデル:", sorted({os.path.basename(f).split("_")[1] for f in glob.glob(str(DIR / pat)) if "targets" not in f}))
        for c in (col, col + "_hard"):
            rs = [pearsonr(g[c], g["y"])[0] for q, g in F.dropna(subset=[c]).groupby("qid") if g[c].std() > 0 and g["y"].nunique() > 1]
            print(f"{c:12s} 設問内相関 平均 {np.mean(rs):+.3f}  中央値 {np.median(rs):+.3f}  正の設問 {np.mean(np.array(rs) > 0):.0%}  (n={len(rs)})")
        # 回答者×カテゴリ内(ブランド間)の相関: 本当に欲しい信号。設問水準を除いた y と、設問内 z 化した特徴を回答者×カテゴリで中心化
        F["cat"] = F["qid"].map(meta["category"]); F["y_q"] = F["y"] - F.groupby("qid")["y"].transform("mean")
        F["fz"] = F.groupby("qid")[col].transform(lambda s: (s - s.mean()) / (s.std() + 1e-9))
        G = F[F.groupby(["SampleID", "cat"])["y"].transform("size") >= 2].dropna(subset=["fz"]).copy()
        for c in ("y_q", "fz"):
            G[c + "_uc"] = G[c] - G.groupby(["SampleID", "cat"])[c].transform("mean")
        print(f"{col:12s} 回答者×カテゴリ内(ブランド間)相関: {G[['y_q_uc', 'fz_uc']].corr().iloc[0, 1]:+.4f}   (x_pers 0.059 / x_prof 0.065 / モデルOOF L1 0.169)")
        if src == "rank":
            sys.exit(0)
        # 比較: プロファイル写像 x_prof
        from llm_prof import llm_prof_features
        P = llm_prof_features(pairs, meta).merge(pairs, on=["SampleID", "qid"])
        rs = [pearsonr(g["x_prof"], g["y"])[0] for q, g in P.dropna(subset=["x_prof"]).groupby("qid") if g["x_prof"].std() > 0 and g["y"].nunique() > 1]
        print(f"{'x_prof(参考)':12s} 設問内相関 平均 {np.mean(rs):+.3f}  中央値 {np.median(rs):+.3f}")
        # 設問水準(ブランド平均評点)と実測率の相関
        R = load_ratings(); meta2 = meta.copy(); meta2["rate"] = ybin.mean()
        meta2["b"] = meta2["brand_name"].str.replace("_企業認知", ""); meta2["pm"] = meta2["b"].map(R.mean(1))
        print("ブランド平均評点 vs 実測率 相関:", round(meta2[["rate", "pm"]].corr().iloc[0, 1], 3))
