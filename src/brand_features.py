"""ブランド属性表(config/brand_attributes.csv)から作る設問側特徴・交互作用特徴・類似ブランド転移特徴。

  brand_table()                       : brand_name → 属性
  calibrated_rate(qinfo, train_q)     : llm_rate を学習側ブランドで校正したベース率 (logit 線形回帰、自ブランド除外可)
  interaction_features(pairs, qinfo)  : 性別一致・年齢差・子供一致・関連列スコア(link)
  knn_transfer(pairs, qinfo, train_q, train_qids, k): 属性空間で近い学習ブランドへの回答者の回答平均
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from data import CFG, load_main, load_table, target_matrices

NUM = ["aware", "share", "price", "freq", "fem", "age", "kids", "health", "llm_rate"]
CAL_FEATS = ["aware", "share", "freq"]   # ベース率校正回帰に llm_rate と併用する属性
CAL_LAMBDA = 5.0


LLM_RATE_COL = os.environ.get("LLM_RATE_COL", "llm_rate")   # 例: LLM_RATE_COL=llm_rate_ens で複数LLM合議値に差し替え


# 外部情報(config/external/*.csv、external_crawl.py で収集)。EXT_FEATS=rk,yh,wp のように指定した源の列を b_* 属性に加える。
# EXT_CAL=1 でベース率の校正回帰にも使う。
EXT_FEATS = tuple(s for s in os.environ.get("EXT_FEATS", "").split(",") if s)
EXT_COLS: dict[str, dict[str, str]] = {      # 源 → {出力列: 元列}。件数・レビュー数は log1p
    "rk": {"ext_rk_hits": "rk_hits", "ext_rk_reviews": "rk_review_sum", "ext_rk_rating": "rk_rating_w"},
    "yh": {"ext_yh_hits": "yh_hits", "ext_yh_reviews": "yh_review_sum", "ext_yh_rating": "yh_rating_w"},
    "wp": {"ext_wp_views": "wp_views_12m", "ext_wp_length": "wp_length", "ext_wp_langlinks": "wp_langlinks"},
    # 小売価格(楽天検索上位 10 商品): 商品価格の中央値、1 個(本・枚)あたり単価の中央値、100ml/100g あたり(飲料・洗剤など容量表記があるもの)
    "pr": {"ext_pr_price": "pr_median", "ext_pr_unit": "pr_unit_median", "ext_pr_per100": "pr_per100_median"},
}
EXT_FILES = {"rk": "rakuten.csv", "yh": "yahoo.csv", "wp": "wikipedia.csv", "pr": "rakuten_prices.csv"}
EXT_LOG = ("hits", "reviews", "views", "length", "langlinks", "price", "unit", "per100")
EXT_RELATIVE = ("hits", "reviews", "views", "price", "unit", "per100")   # カテゴリ内中心化 *_rel を作る列


def _brand_group() -> pd.Series:
    """brand_name → カテゴリ(学習側は category、テスト側は test_category)。EC 件数の「同カテゴリ内での相対値」用。"""
    from data import question_meta
    tr = question_meta()[["brand_name", "category"]].drop_duplicates("brand_name").set_index("brand_name")["category"]
    te = pd.read_csv(CFG / "test_questions.csv")[["brand_name", "test_category"]].drop_duplicates("brand_name")
    te = te.set_index("brand_name")["test_category"]
    return pd.concat([tr, te[~te.index.isin(tr.index)]])


def external_table() -> pd.DataFrame:
    """brand_name → ext_* 列(EXT_FEATS で選んだ源のみ)。EXT_REL=1 なら件数系はカテゴリ内中心化した *_rel 列も加える
    (カテゴリ内では EC ヒット件数が校正後残差と 0.35〜0.8 の正相関を持つが、カテゴリ間の水準差で全体相関は消えるため)。"""
    parts = []
    grp = _brand_group() if os.environ.get("EXT_REL") == "1" else None
    for src in EXT_FEATS:
        e = pd.read_csv(CFG / "external" / EXT_FILES[src]).set_index("brand_name")
        for out, col in EXT_COLS[src].items():
            v = pd.to_numeric(e[col], errors="coerce") if col in e.columns else pd.Series(np.nan, index=e.index)
            v = np.log1p(v) if out.split("_")[-1] in EXT_LOG else v
            parts.append(v.fillna(v.median()).rename(out))     # 校正回帰で NaN を扱えないので中央値補完
            if grp is not None and out.endswith(EXT_RELATIVE):
                g = grp.reindex(v.index)
                parts.append((v - v.groupby(g).transform("mean")).fillna(0.0).rename(out + "_rel"))
    return pd.concat(parts, axis=1) if parts else pd.DataFrame()


for _src in EXT_FEATS:
    _cols = list(EXT_COLS[_src])
    if os.environ.get("EXT_REL") == "1":
        _cols += [c + "_rel" for c in _cols if c.endswith(EXT_RELATIVE)]
    if os.environ.get("EXT_ONLY_REL") == "1":          # 相対値だけ使う
        _cols = [c for c in _cols if c.endswith("_rel")]
    NUM += _cols
    if os.environ.get("EXT_CAL") == "1":
        CAL_FEATS += _cols


# LLM によるカテゴリの「ブランド間ばらつき(こだわり度)」ラベル(config/llm_var/var_*.csv、PROMPT.md 参照)。
# LLM_VAR=1 で複数モデルの平均を b_var_* 属性に加える。LLM_VAR_MODELS=opus55,gemini4 で使うモデルを限定。
# LLM_VAR_DIR=llm_var_na で学習側実測アンカー無しの版(OOF のリーク確認用)に切替。
LLM_VAR = os.environ.get("LLM_VAR") == "1"
VAR_COLS = ["brand_disc", "consensus", "cat_need"]


def llm_var_table() -> pd.DataFrame:
    import glob
    files = sorted(glob.glob(str(CFG / os.environ.get("LLM_VAR_DIR", "llm_var") / "var_*.csv")))
    only = os.environ.get("LLM_VAR_MODELS")
    if only:
        files = [f for f in files if os.path.basename(f)[4:-4] in only.split(",")]
    dfs = [pd.read_csv(f).set_index("brand")[VAR_COLS].apply(pd.to_numeric, errors="coerce").clip(1, 5) for f in files]
    m = pd.concat(dfs).groupby(level=0).mean()
    return m.add_prefix("var_")


if LLM_VAR:
    NUM += [f"var_{c}" for c in VAR_COLS]


@lru_cache(maxsize=None)
def brand_table() -> pd.DataFrame:
    fname = os.environ.get("BRAND_ATTR_FILE", "brand_attributes.csv")
    b = pd.read_csv(CFG / fname).set_index("brand_name")
    if LLM_RATE_COL != "llm_rate" and LLM_RATE_COL in b.columns:
        b["llm_rate"] = b[LLM_RATE_COL].fillna(b["llm_rate"])
    if EXT_FEATS:
        b = b.join(external_table())
    if LLM_VAR:
        v = llm_var_table()
        b = b.join(v)
        for c in v.columns:
            b[c] = b[c].fillna(v[c].median())
    return b


def attach(qinfo: pd.DataFrame) -> pd.DataFrame:
    """qinfo(index=qid, brand_name 列あり)に属性列 b_* を付ける。"""
    b = brand_table()[NUM + ["link"]].add_prefix("b_")
    return qinfo.join(b, on="brand_name")


# ---------------------------------------------------------------- ベース率の校正
def calibrated_rate(qinfo: pd.DataFrame, train_q: pd.DataFrame, exclude_self: bool = False,
                    exclude_cat: bool = False) -> pd.Series:
    """rate ~ a + b*logit(llm_rate) + c*[qtype dummies] を学習側で当てはめ、qinfo に適用。
    qtype は学習語彙に無ければ切片のみ。exclude_self は学習側設問用(自ブランド両波を除いて当てはめ)。
    exclude_cat=True はさらに同カテゴリのブランドも除く(「未知カテゴリ」条件のシミュレーション)。"""
    tq = attach(train_q.copy())
    if "brand_code" not in tq.columns:
        tq["brand_code"] = [q.split("_")[-1] for q in tq.index]
    qi = attach(qinfo.copy())
    if os.environ.get("CAL_QTYPE_FIX", "0") == "1":
        from features import QTYPE_FALLBACK
        qi["qtype"] = qi["qtype"].map(lambda t: QTYPE_FALLBACK.get(t, t))
    types = sorted(tq["qtype"].unique())

    def design(df: pd.DataFrame) -> np.ndarray:
        # llm_rate に加え、認知・シェア・購買頻度(と buy タイプとの交互作用)。ブランド LOO で rho 0.92→0.94, MAE 0.036→0.029
        X = [np.ones(len(df)), logit(np.clip(df["b_llm_rate"].values, 0.01, 0.99))]
        for t in types[1:]:
            X.append((df["qtype"].values == t).astype(float))
        is_buy = (df["qtype"].values == "buy").astype(float)
        for f in CAL_FEATS:
            v = df[f"b_{f}"].values.astype(float)
            X.append(v); X.append(v * is_buy)
        return np.column_stack(X)

    def fit(df: pd.DataFrame) -> np.ndarray:
        X = design(df)
        y = logit(np.clip(df["rate"].values, 0.01, 0.99))
        lam = CAL_LAMBDA * np.eye(X.shape[1]); lam[0, 0] = 0
        return np.linalg.solve(X.T @ X + lam, X.T @ y)

    if not exclude_self and not exclude_cat:
        w = fit(tq)
        return pd.Series(expit(design(qi) @ w), index=qi.index)
    out = []
    for qid, row in qi.iterrows():
        m = tq["brand_code"] != qid.split("_")[-1]
        if exclude_cat and pd.notna(row.get("category")):
            m &= tq["category"] != row["category"]
        w = fit(tq[m])
        out.append(float(expit(design(qi.loc[[qid]]) @ w)[0]))
    return pd.Series(out, index=qi.index)


# ---------------------------------------------------------------- 回答者側の「関連列」スコア
@lru_cache(maxsize=None)
def _link_matrix() -> pd.DataFrame:
    """link で参照される列を 0〜1 の「関連度」に正規化した回答者×列の行列。"""
    main = load_main().set_index("SampleID")
    web = load_table("web").set_index("SampleID")
    src = main.join(web, rsuffix="_web")
    from category_map import picat_values, pscat_values
    out = {}
    for c in src.columns:
        v = pd.to_numeric(src[c], errors="coerce")
        if c.startswith("PI_CAT_"):
            out[c] = picat_values(v.to_frame(c))[c]      # 既定は (4 − v)/3。CAT_SCALE=sem なら項目ごとの選択肢数に合わせる
        elif c.startswith("PS_CAT_"):
            out[c] = pscat_values(v.to_frame(c))[c]
        elif c.startswith("NET_Freq_"):
            out[c] = (7 - v) / 6          # 1=ほぼ毎日 … 7=利用していない
        elif c.startswith("CV_"):
            out[c] = (v - 1) / 4          # 1=利用していない … 5=週5回以上
        elif c.startswith(("SP_", "DS_", "DP_")):
            out[c] = v                    # 0/1 (利用有無)
        elif c.startswith("CHANNEL_"):
            out[c] = 1 - (v - 1) / 6      # 1=ほとんど毎日 … 7=利用しない
        elif c.endswith("_MA"):
            out[c] = v                    # 0/1
    df = pd.DataFrame(out, index=src.index)
    scale_fix = os.environ.get("SCALE_FIX", "0") == "1"
    for s in range(1, 17):                # PI_Scale_CC → SCALE_FIX=1 なら項目 1〜10 平均（項目 11 排他を除外）
        if scale_fix:
            cols = [f"PI_Scale_{s:02d}_{k:02d}_MX" for k in range(1, 11) if f"PI_Scale_{s:02d}_{k:02d}_MX" in main.columns]
        else:
            cols = [x for x in main.columns if x.startswith(f"PI_Scale_{s:02d}_")]
        df[f"PI_Scale_{s:02d}"] = main[cols].apply(pd.to_numeric, errors="coerce").mean(1)
    return df


def interaction_features(pairs: pd.DataFrame, qinfo: pd.DataFrame) -> pd.DataFrame:
    """pairs (SampleID, qid) に x_fem_match, x_age_gap, x_kids_match, x_link を付けて返す。"""
    main = load_main().set_index("SampleID")
    qi = attach(qinfo)
    sex = pd.to_numeric(main["SEX_CD"], errors="coerce")           # 1=男 2=女
    age = pd.to_numeric(main["AGE"], errors="coerce")
    kid_cols = [c for c in main.columns if c.startswith("CHILD_AGE_")]
    kids = main[kid_cols].apply(pd.to_numeric, errors="coerce")
    has_kid18 = (kids < 18).any(axis=1).astype(float)
    L = _link_matrix()
    link_score = {}
    for qid, row in qi.iterrows():
        cols = [c for c in str(row.b_link).split(",") if c and c in L.columns] if isinstance(row.b_link, str) else []
        link_score[qid] = L[cols].mean(1) if cols else pd.Series(np.nan, index=L.index)
    X = pairs[["SampleID", "qid"]].copy()
    sgn = X["SampleID"].map(sex).map({1: -1.0, 2: 1.0})
    X["x_fem_match"] = X["qid"].map(qi["b_fem"]).values * sgn.values
    X["x_age_gap"] = (X["SampleID"].map(age).values - X["qid"].map(qi["b_age"]).values)
    X["x_kids_match"] = X["qid"].map(qi["b_kids"]).values * X["SampleID"].map(has_kid18).values
    ls = pd.DataFrame(link_score)                                   # index=SampleID, columns=qid
    X["x_link"] = ls.stack(future_stack=True).reindex(pd.MultiIndex.from_frame(X[["SampleID", "qid"]])).values
    return X


# ---------------------------------------------------------------- 類似ブランド転移
def knn_transfer(pairs: pd.DataFrame, qinfo: pd.DataFrame, train_q: pd.DataFrame, k: int = 5,
                 cat_weight: float = 1.0, exclude_same_cat: bool = False, both_waves: bool = False,
                 nearest: bool = False, norm_q: pd.DataFrame | None = None) -> pd.DataFrame:
    """各設問について、属性空間で最も近い学習側ブランド k 個(自ブランド除外)を選び、
    回答者のそれらへの順序スコア平均 x_knn / 二値平均 x_knn_bin を返す。学習側の qinfo に対しても同じ手順。
    exclude_same_cat=True は同カテゴリの学習ブランドを候補から外す(「未知カテゴリ」条件のシミュレーション)。
    norm_q: 属性の標準化(平均・SD)に使う設問集合(brand_name 列を持つ表)。既定は train_q + qinfo。
            sessout で設問を調査日ごとに分けて呼ぶときに、分けない場合と同じ標準化にするために渡す。"""
    _, ybin, yord = target_matrices()
    tq = attach(train_q.copy()); qi = attach(qinfo.copy())
    tq["brand_code"] = [q.split("_")[-1] for q in tq.index]
    feats = ["aware", "share", "price", "freq", "fem", "age", "kids", "health", "llm_rate"]
    M = (pd.concat([tq, qi]) if norm_q is None else attach(norm_q.copy()))[["b_" + f for f in feats]].astype(float)
    mu, sd = M.mean(), M.std().replace(0, 1)
    Ztr = ((tq[["b_" + f for f in feats]] - mu) / sd).values
    Zq = ((qi[["b_" + f for f in feats]] - mu) / sd).values
    # 学習側は1ブランド=2波あるので、近傍探索ではブランド単位で重複を除く(先に出た波を採用)
    X = pairs[["SampleID", "qid"]].copy()
    cols_ord, cols_bin, cols_nb, qstat, picked_by = {}, {}, {}, {}, {}
    for j, (qid, row) in enumerate(qi.iterrows()):
        own = qid.split("_")[-1]
        d_raw = np.sqrt(((Ztr - Zq[j]) ** 2).sum(1))
        same_cat = (tq["category"].values == row.get("category")) & pd.notna(row.get("category"))
        d = d_raw - cat_weight * same_cat
        d[tq["brand_code"].values == own] = np.inf
        if exclude_same_cat:
            d[same_cat] = np.inf
        order = np.argsort(d)
        picked, seen, dist, sc = [], set(), [], []
        for i in order:
            b = tq["brand_code"].iloc[i]
            if b in seen or not np.isfinite(d[i]):
                continue
            seen.add(b); picked.append(tq.index[i]); dist.append(d_raw[i]); sc.append(float(same_cat[i]))
            if len(picked) >= k:
                break
        picked_by[qid] = picked
        cols_ord[qid] = yord[picked].mean(1)
        cols_bin[qid] = ybin[picked].mean(1)
        if nearest:
            nb = [q for q in tq.index[tq["brand_code"] == tq.loc[picked[0], "brand_code"]]]   # 最近傍ブランドの両波
            cols_nb[qid] = yord[nb].mean(1)
        # 近傍の質(検証/テストでは近傍が遠くなる → モデルが割り引けるように)
        qstat[qid] = (float(np.mean(dist)), float(np.mean(sc)), float(tq.loc[picked, "rate"].mean()), float(dist[0]))
    idx = pd.MultiIndex.from_frame(X[["SampleID", "qid"]])
    if both_waves:
        # 近傍ブランドの両波を使う(回答者の回答ノイズを平均で減らす)
        bq = {b: list(g.index) for b, g in tq.groupby("brand_code")}
        for qid in cols_ord:
            qs = sum((bq[q.split("_")[-1]] for q in picked_by[qid]), [])
            cols_ord[qid] = yord[qs].mean(1); cols_bin[qid] = ybin[qs].mean(1)
    X["x_knn"] = pd.DataFrame(cols_ord).stack(future_stack=True).reindex(idx).values
    X["x_knn_bin"] = pd.DataFrame(cols_bin).stack(future_stack=True).reindex(idx).values
    qs = pd.DataFrame(qstat, index=["q_knn_dist", "q_knn_samecat", "q_knn_rate", "q_knn_dist1"]).T
    if not nearest:
        qs = qs.drop(columns="q_knn_dist1")
    else:
        X["x_knn1"] = pd.DataFrame(cols_nb).stack(future_stack=True).reindex(idx).values
    for c in qs.columns:
        X[c] = X["qid"].map(qs[c]).astype("float32")
    return X


# ---------------------------------------------------------------- 回答者ごとの「属性→意向」リッジ回帰
def attr_regression(pairs: pd.DataFrame, qinfo: pd.DataFrame, train_q: pd.DataFrame, exclude_cat: bool = False,
                    lam: float = 3.0, poly: bool = True, inner_folds: int = 5) -> pd.DataFrame:
    """回答者ごとに「ブランド属性 → 順序スコア(両波平均)」のリッジ回帰を当て、設問ブランドの属性から予測した値 x_attr
    (二値版 x_attr_bin)を返す。設計行列は全回答者で共通なので、全回答者分を一度の行列演算で解ける。
    学習側設問(ブランドが train_q にある)は内側ブランド fold(inner_folds)で当てはめた係数で予測、
    exclude_cat=True は同カテゴリ全部を抜いて再当てはめ(「未知カテゴリ」条件のシミュレーション)。"""
    _, ybin, yord = target_matrices()
    tq = attach(train_q.copy()); qi = attach(qinfo.copy())
    tq["brand_code"] = [q.split("_")[-1] for q in tq.index]
    feats = ["b_" + f for f in NUM]
    # ブランド単位(両波平均)の目的行列: users × brands
    brands = tq.groupby("brand_code").agg(**{f: (f, "first") for f in feats}, category=("category", "first"))
    bq = {b: list(g.index) for b, g in tq.groupby("brand_code")}

    def _brand_matrix(Y: pd.DataFrame) -> np.ndarray:
        M = np.column_stack([Y[bq[b]].mean(1).values for b in brands.index])
        mu = np.nanmean(M, 1, keepdims=True)
        mu = np.where(np.isnan(mu), np.nanmean(M), mu)
        M = M - mu                                   # 回答者ごとに中心化(切片は回答者平均)
        return np.nan_to_num(M, nan=0.0), mu[:, 0]

    Yo, mu_o = _brand_matrix(yord)
    Yb, mu_b = _brand_matrix(ybin)
    allz = pd.concat([brands[feats], qi[feats]]).astype(float)
    mu, sd = allz.mean(), allz.std().replace(0, 1)

    def design(df: pd.DataFrame) -> np.ndarray:
        Z = ((df[feats].astype(float) - mu) / sd).values
        return np.column_stack([Z, Z ** 2]) if poly else Z

    Xb = design(brands)                              # brands × p
    P = Xb.shape[1]

    def solve(Xt: np.ndarray, Yt: np.ndarray):
        A = np.linalg.solve(Xt.T @ Xt + lam * np.eye(P), Xt.T)   # p × n_train_brands
        return A, A @ Yt                              # 係数 B: p × users

    A, Bo = solve(Xb, Yo.T); _, Bb = solve(Xb, Yb.T)
    # 学習側設問には「内側ブランド fold」で予測する(閉形式 LOO は自分の y が式に入るため、回答者内で
    # 目的変数と逆相関する人工特徴になってしまう。kNN と同様、自分の y を使わない形にする)
    rng = np.random.RandomState(7)
    inner = rng.permutation(len(brands)) % inner_folds
    Zq = design(qi)
    pred_o, pred_b = {}, {}
    cache = {}
    for j, (qid, row) in enumerate(qi.iterrows()):
        own = qid.split("_")[-1]
        if exclude_cat and pd.notna(row.get("category")) and (brands["category"] == row["category"]).any():
            c = row["category"]
            if c not in cache:
                m = (brands["category"] != c).values
                _, Bo_c = solve(Xb[m], Yo.T[m]); _, Bb_c = solve(Xb[m], Yb.T[m])
                cache[c] = (Bo_c, Bb_c)
            Bo_c, Bb_c = cache[c]
            po, pb = Zq[j] @ Bo_c, Zq[j] @ Bb_c
        elif own in brands.index:
            i = brands.index.get_loc(own)
            f = int(inner[i])
            if ("inner", f) not in cache:
                m = inner != f
                _, Bo_f = solve(Xb[m], Yo.T[m]); _, Bb_f = solve(Xb[m], Yb.T[m])
                cache[("inner", f)] = (Bo_f, Bb_f)
            Bo_f, Bb_f = cache[("inner", f)]
            po, pb = Xb[i] @ Bo_f, Xb[i] @ Bb_f
        else:
            po, pb = Zq[j] @ Bo, Zq[j] @ Bb
        pred_o[qid] = pd.Series(po + mu_o, index=ybin.index)
        pred_b[qid] = pd.Series(pb + mu_b, index=ybin.index)
    X = pairs[["SampleID", "qid"]].copy()
    idx = pd.MultiIndex.from_frame(X[["SampleID", "qid"]])
    X["x_attr"] = pd.DataFrame(pred_o).stack(future_stack=True).reindex(idx).values.astype("float32")
    X["x_attr_bin"] = pd.DataFrame(pred_b).stack(future_stack=True).reindex(idx).values.astype("float32")
    return X
