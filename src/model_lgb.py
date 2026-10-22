"""ロング形式 LightGBM モデル。

  python model_lgb.py v0           # 回答者特徴 + 設問特徴(カテゴリ親和性なし)
  python model_lgb.py v1           # + カテゴリ親和性(PI_CAT / PI_Scale 対応)
  python model_lgb.py v1 --levels L2 L3
  python model_lgb.py v1 --oracle_base   # 診断用(提出不可)

ターゲットは順序スコア y_ord(回帰)。評価は二値 y で AUC。
特徴量の組み立て(assemble)は CV と本番(predict_test.py)で共通。
"""
from __future__ import annotations

import argparse
import re

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import logit

from category_map import affinity_features
from data import load_main, question_meta, target_matrices
from features import QTYPE_FALLBACK, build_long, static_user_features, user_response_features
from folds import Split
from lb import run_experiment

# 静的特徴のプレフィックス(路線・駅・新聞は除外して軽くする)
STATIC_KEEP = re.compile(
    r"^s_(SEX_CD|AGE|MARRIAGE|CHILD_CD|CHILD_CD2|CHILD_AGE_\d|FAMILY_CD|PREF_CD|JOB_CD|HOME_CD|BS_CD|STK_CD|INCOM_SA|"
    r"SEN_|SENS2|GOODS_|CHANNEL_|HOB_|SYM_|RADIO|CV_|SP_|DS_|DP_|PS_CAT_|PI_CAT_|NC_Scale|REC_Scale|RF_Scale|PI_Scale_)"
)

PARAMS = dict(
    objective="regression", learning_rate=0.05, num_leaves=63, min_child_samples=200,
    feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
    n_estimators=500, verbose=-1, n_jobs=8, seed=0,
)

STATIC_MIN = re.compile(r"^s_(SEX_CD|AGE|MARRIAGE|CHILD_CD|CHILD_CD2|CHILD_AGE_\d|FAMILY_CD|PREF_CD|JOB_CD|HOME_CD|STK_CD|INCOM_SA|SENS2)")
STATIC_MODE = "none"   # full / min / none(既定: 静的特徴はほぼ効かず遅いだけ)
_STATIC: dict[str, pd.DataFrame] = {}


def static() -> pd.DataFrame:
    if STATIC_MODE not in _STATIC:
        s = static_user_features()
        pat = {"full": STATIC_KEEP, "min": STATIC_MIN}.get(STATIC_MODE)
        cols = [c for c in s.columns if pat.match(c)] if pat else []
        _STATIC[STATIC_MODE] = s[cols].astype("float32")
    return _STATIC[STATIC_MODE]


# ---------------------------------------------------------------- 設問情報
def train_qinfo(qids: list[str]) -> pd.DataFrame:
    """学習側設問の情報(index=qid): wave, n_choices, qtype, category, brand_name, rate(正解ベース率)。"""
    _, ybin, _ = target_matrices()
    meta = question_meta().set_index("qid")
    q = meta.loc[qids, ["wave", "n_choices", "qtype", "category", "brand_name"]].copy()
    q["rate"] = ybin[qids].mean().values
    return q


def estimate_base_rate(qinfo: pd.DataFrame, train_q: pd.DataFrame, exclude_self: bool = False) -> pd.Series:
    """qinfo の各設問のベース率を、学習側(train_q: rate 列あり)の category×qtype → qtype → 全体 でフォールバック推定。

    exclude_self=True は学習側設問に対して使う: 自ブランド(両波)を除いて推定し、本番(未知ブランド)と同じ
    ノイズ水準の特徴を学習させる。実測値をそのまま学習に使うとモデルがベース率を過信して本番で悪化する。"""
    if "brand_code" not in train_q.columns:
        train_q = train_q.assign(brand_code=[q.split("_")[-1] for q in train_q.index])
    out = []
    for qid, r in qinfo.iterrows():
        t = train_q[train_q["brand_code"] != qid.split("_")[-1]] if exclude_self else train_q
        ct = t[(t["category"] == r.category) & (t["qtype"] == r.qtype)]
        ty = t[t["qtype"] == r.qtype]
        if len(ct):
            out.append(ct["rate"].mean())
        elif len(ty):
            out.append(ty["rate"].mean())
        else:
            out.append(t["rate"].mean())
    return pd.Series(out, index=qinfo.index, dtype=float)


# ---------------------------------------------------------------- 特徴組み立て
EXTRAS_ALL = ("attr", "type", "knnw", "knn10", "pscat", "cm", "fam", "knn1", "fillu", "lsim", "prof", "seg", "tight", "nousvd", "loo", "notype", "rel", "pinc")


def assemble(pairs: pd.DataFrame, qinfo: pd.DataFrame, train_qids: list[str], use_affinity: bool,
             base_rate: pd.Series, use_brand: bool = False, train_q: pd.DataFrame | None = None,
             knn_k: int = 5, xcat: bool = False, extras: tuple[str, ...] = ()) -> pd.DataFrame:
    """pairs: (SampleID, qid)。qinfo: index=qid に wave, n_choices, qtype, category, brand_name [, picat, scale]。
    train_qids: 回答者特徴を計算するのに使ってよい設問。base_rate: qid→推定ベース率。
    use_brand: ブランド属性(b_*)・交互作用(x_fem_match 等)・類似ブランド転移(x_knn)を追加。train_q が必要。
    xcat: 「学習側に同カテゴリのブランドが無い」条件をシミュレーションする(学習データ拡張用)。
          q_category を欠損にし、kNN 近傍から同カテゴリを除外する。base_rate は呼び出し側で同条件のものを渡す。"""
    u = user_response_features(train_qids).astype("float32")
    X = pairs[["SampleID", "qid"]].copy()
    X = X.join(u, on="SampleID").join(static(), on="SampleID")
    if "loo" in extras:         # 学習行では回答者特徴から自分の回答を除く(leave-one-out)。検証/テスト行は可視設問に自分が無いので元のまま
        # 不採用: LOO は回答者内で y と逆相関する(y=1 の行ほど率が下がる)ため木がそれを学習し、L3 0.868→0.851 に悪化
        _, ybin_all, yord_all = target_matrices()
        vis = [q for q in train_qids if q in set(X["qid"])]
        if vis:
            idx = pd.MultiIndex.from_frame(X[["SampleID", "qid"]])
            yb = ybin_all[vis].stack(future_stack=True).reindex(idx).values
            yo = yord_all[vis].stack(future_stack=True).reindex(idx).values
            own = ~np.isnan(yb)
            n = X["u_n_answered"].values.astype(float)
            def _loo(col, yv):
                v = X[col].values.astype(float)
                X[col] = np.where(own, (v * n - np.nan_to_num(yv)) / np.maximum(n - 1, 1), v).astype("float32")
            _loo("u_yes_rate", yb); _loo("u_ord_mean", yo)
            qt_all = question_meta().set_index("qid")["qtype"]
            for t in sorted(qt_all.loc[train_qids].unique()):
                col = f"u_yes_rate_{t}"
                if col not in X.columns:
                    continue
                qs_t = [q for q in train_qids if qt_all[q] == t]
                n_t = X["SampleID"].map(ybin_all[qs_t].notna().sum(1)).values.astype(float)
                own_t = own & (X["qid"].map(qt_all).values == t)
                v = X[col].values.astype(float)
                loo_v = np.where(n_t > 1, (v * n_t - np.nan_to_num(yb)) / np.maximum(n_t - 1, 1), np.nan)
                X[col] = np.where(own_t, loo_v, v).astype("float32")
    X["q_wave"] = X["qid"].map(qinfo["wave"]).astype("float32")
    X["q_n_choices"] = X["qid"].map(qinfo["n_choices"]).astype("float32")
    X["q_base_est"] = X["qid"].map(base_rate).astype("float32")
    # テストだけに現れる qtype(do/visit/interest/loan)は学習語彙に無いので最も近い qtype へ寄せる(欠損のままだと木の既定方向に落ちる)
    X["q_type"] = X["qid"].map(qinfo["qtype"]).map(lambda t: QTYPE_FALLBACK.get(t, t))
    X["q_category"] = np.nan if xcat else X["qid"].map(qinfo["category"])
    # q_xcat: 学習側に同カテゴリの他ブランドが存在しないか(強制 or カテゴリ未対応 or L2のように抜かれている)
    if xcat or train_q is None:
        X["q_xcat"] = 1.0 if xcat else 0.0
    else:
        tcat = train_q.assign(bc=[q.split("_")[-1] for q in train_q.index])
        def _no_sibling(qid: str) -> float:
            c = qinfo.at[qid, "category"]
            if pd.isna(c):
                return 1.0
            others = tcat[(tcat["category"] == c) & (tcat["bc"] != qid.split("_")[-1])]
            return 0.0 if len(others) else 1.0
        flag = {q: _no_sibling(q) for q in qinfo.index}
        X["q_xcat"] = X["qid"].map(flag).astype("float32")
    if use_affinity:
        a = affinity_features(qinfo.reset_index(), use_pscat="pscat" in extras)
        X = X.merge(a, on=["SampleID", "qid"], how="left")
        for c in ("x_picat", "x_scale") + (("x_pscat",) if "pscat" in extras else ()):
            X[f"{c}_rel"] = X[c] - X.groupby("SampleID")[c].transform("mean")
        if "tight" in extras:   # PI_CAT 対応の密さ × 親和性(対応が密な設問ほど x_picat を強く使えるようにする)
            from category_map import picat_tightness
            X["q_tight"] = X["qid"].map(picat_tightness(qinfo)).astype("float32")
            X["x_picat_t"] = (X["x_picat_rel"].fillna(0) * X["q_tight"]).astype("float32")
            X["x_picat_tmax"] = ((X["x_picat_max"] - X.groupby("SampleID")["x_picat_max"].transform("mean")).fillna(0) * X["q_tight"]).astype("float32")
    if use_brand:
        from brand_features import NUM, attach, interaction_features, knn_transfer
        qi = attach(qinfo)
        for f in NUM:
            X[f"b_{f}"] = X["qid"].map(qi[f"b_{f}"]).astype("float32")
        X = X.merge(interaction_features(pairs, qinfo), on=["SampleID", "qid"], how="left")
        X = X.merge(knn_transfer(pairs, qinfo, train_q, k=knn_k, exclude_same_cat=xcat, both_waves="knnw" in extras,
                                 nearest="knn1" in extras), on=["SampleID", "qid"], how="left")
        rel = ["x_link", "x_knn", "x_knn_bin"] + (["x_knn1"] if "knn1" in extras else [])
        if "fam" in extras:     # 系列・同企業ブランドへの回答の直接転移
            from family import family_features
            X = X.merge(family_features(pairs, qinfo, train_q, exclude_same_cat=xcat), on=["SampleID", "qid"], how="left")
            # 親族が無い設問は kNN 転移で埋める(欠損の有無で回答者内の予測水準が割れて user-AUC が崩れるのを防ぐ)
            X["x_fam"] = X["x_fam"].fillna(X["x_knn"]); X["x_fam_bin"] = X["x_fam_bin"].fillna(X["x_knn_bin"])
            rel += ["x_fam", "x_fam_bin"]
        if "lsim" in extras:    # LLM が選んだ「回答者層が重なる」学習ブランドへの回答の重み付き転移
            from llm_sim import llm_sim_features
            X = X.merge(llm_sim_features(pairs, qinfo, train_q, exclude_same_cat=xcat), on=["SampleID", "qid"], how="left")
            X["x_lsim"] = X["x_lsim"].fillna(X["x_knn"]); X["x_lsim_bin"] = X["x_lsim_bin"].fillna(X["x_knn_bin"])
            rel += ["x_lsim", "x_lsim_bin"]
        if "knn10" in extras:   # 粗いスケールの近傍(k=10)も併用
            k10 = knn_transfer(pairs, qinfo, train_q, k=10, exclude_same_cat=xcat, both_waves="knnw" in extras)
            k10 = k10[["SampleID", "qid", "x_knn", "x_knn_bin"]].rename(columns={"x_knn": "x_knn10", "x_knn_bin": "x_knn10_bin"})
            X = X.merge(k10, on=["SampleID", "qid"], how="left")
            rel += ["x_knn10", "x_knn10_bin"]
        if "attr" in extras:    # 回答者ごとの属性→意向リッジ回帰
            from brand_features import attr_regression
            X = X.merge(attr_regression(pairs, qinfo, train_q, exclude_cat=xcat), on=["SampleID", "qid"], how="left")
            rel += ["x_attr", "x_attr_bin"]
        for c in rel:
            X[f"{c}_rel"] = X[c] - X.groupby("SampleID")[c].transform("mean")
    if "prof" in extras:        # LLM が指定した「ブランド→回答者プロファイル項目(符号付き重み)」のスコア
        from llm_prof import PROF_COLS, llm_prof_features
        X = X.merge(llm_prof_features(pairs, qinfo), on=["SampleID", "qid"], how="left")
        for c in PROF_COLS:
            X[f"{c}_rel"] = X[c] - X.groupby("SampleID")[c].transform("mean")
    if "seg" in extras:         # LLM が推定した性別×年代セグメント別肯定率(ブランド平均からの相対差)
        from llm_seg import llm_seg_features
        X = X.merge(llm_seg_features(pairs, qinfo), on=["SampleID", "qid"], how="left")
        X["x_seg_rel"] = X["x_seg"] - X.groupby("SampleID")["x_seg"].transform("mean")
    if "cm" in extras:          # テレビCM接触量(視聴番組×出稿)
        from cm_features import cm_features
        X = X.merge(cm_features(pairs, qinfo), on=["SampleID", "qid"], how="left")
        for c in ("x_cm", "x_cm_share"):
            X[f"{c}_rel"] = X[c] - X.groupby("SampleID")[c].transform("mean")
    if "type" in extras:        # 回答者の同 qtype yes 率(自ブランド除外)
        from features import type_rate_feature
        X = X.merge(type_rate_feature(pairs, qinfo, train_qids), on=["SampleID", "qid"], how="left")
    if "pinc" in extras:        # 価格 × 世帯年収: カテゴリ内で高価なブランドほど低所得層の意向が下がる、を回答者内の順位に反映する
        main = load_main().set_index("SampleID")
        inc = pd.to_numeric(main["INCOM_SA"], errors="coerce")
        inc_z = ((inc - inc.mean()) / inc.std()).fillna(0.0)
        pcols = [c for c in ("b_ext_pr_unit_rel", "b_ext_pr_price_rel", "b_price") if c in X.columns]
        for c in pcols:
            X[f"x_{c[2:]}_inc"] = (X[c].fillna(0).values * X["SampleID"].map(inc_z).values).astype("float32")
    if "rel" in extras:         # 回答の信頼度(波間一貫性・直線回答)。不真面目な回答者の予測を水準寄りに縮めるための手がかり
        from features import user_reliability
        X = X.join(user_reliability(train_qids), on="SampleID")
    if "nousvd" in extras:      # 学習行で自分の回答を含む SVD 因子を外す(学習/検証の条件差を減らす。二値で L3 +0.005)
        X = X.drop(columns=[c for c in X.columns if c.startswith("u_svd")])
    if "notype" in extras:      # qtype 別 yes 率(設問数の少ない型では自分の回答の比重が大きい)も外す
        X = X.drop(columns=[c for c in X.columns if c.startswith("u_yes_rate_")])
    if "fillu" in extras:       # 対応表の有無で欠損する交互作用特徴を回答者平均で埋める(欠損の有無で回答者内の予測水準が割れるのを防ぐ)
        fill_cols = [c for c in ("x_picat", "x_picat_max", "x_picat_first", "x_scale", "x_link", "x_cm", "x_cm_any", "x_cm_share",
                                 "x_pscat", "x_pscat_max", "x_pscat_first") if c in X.columns]
        for c in fill_cols:
            m = X[c].isna()
            X[f"{c}_na"] = m.astype("float32")          # 列構成を学習/テストで揃えるため常に作る
            if m.any():
                um = X.groupby("SampleID")[c].transform("mean")
                X[c] = X[c].fillna(um).fillna(X[c].mean())
                if f"{c}_rel" in X.columns:
                    X[f"{c}_rel"] = X[c] - X.groupby("SampleID")[c].transform("mean")
    return X


def _set_categories(X: pd.DataFrame, qtypes: list[str], cats: list[str]) -> None:
    # 語彙に無い値(テストの新タイプ・新カテゴリ)は NaN になり、LightGBM は欠損として扱う
    X["q_type"] = pd.Categorical(X["q_type"], categories=qtypes)
    X["q_category"] = pd.Categorical(X["q_category"], categories=cats)


class LinearModel:
    """二値ロジスティック回帰(GBM と帰納バイアスが異なるアンサンブル要員)。
    欠損→中央値+欠損フラグ、カテゴリ→one-hot(語彙固定なので学習/テストで列が揃う)、標準化。"""

    def __init__(self, C: float = 0.1):
        self.C = C

    def _design(self, X: pd.DataFrame) -> np.ndarray:
        Xn = X[self.num].astype(float)
        parts = [Xn.fillna(self.med), Xn[self.na_cols].isna().astype(float).add_suffix("_na")]
        for c in self.cat:
            parts.append(pd.get_dummies(X[c], prefix=c, dtype=float))
        return pd.concat(parts, axis=1).values

    def fit(self, X: pd.DataFrame, y: np.ndarray, categorical_feature: list[str]):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        self.cat = [c for c in categorical_feature if c in X.columns]
        self.num = [c for c in X.columns if c not in self.cat]
        Xn = X[self.num].astype(float)
        self.med = Xn.median()
        self.na_cols = [c for c in self.num if Xn[c].isna().any()]
        M = self._design(X)
        self.scaler = StandardScaler().fit(M)
        self.clf = LogisticRegression(C=self.C, max_iter=500).fit(self.scaler.transform(M), y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(self.scaler.transform(self._design(X)))


class ForestModel:
    """ExtraTrees / RandomForest(ランダム分割の深い木の平均 = 勾配ブースティングとは分散・バイアスの性質が違うアンサンブル要員)。
    欠損→中央値+欠損フラグ、カテゴリ→整数コード(語彙固定)。"""

    def __init__(self, params: dict):
        self.p = dict(params)

    def _design(self, X: pd.DataFrame) -> np.ndarray:
        Xn = X[self.num].astype(float)
        parts = [Xn.fillna(self.med), Xn[self.na_cols].isna().astype(float)]
        for c in self.cat:
            parts.append(pd.Series(X[c].cat.codes, index=X.index).astype(float).to_frame(c))
        return pd.concat(parts, axis=1).values.astype(np.float32)

    def fit(self, X: pd.DataFrame, y: np.ndarray, categorical_feature: list[str], weight=None):
        from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
        p = self.p
        self.cat = [c for c in categorical_feature if c in X.columns]
        self.num = [c for c in X.columns if c not in self.cat]
        Xn = X[self.num].astype(float); self.med = Xn.median(); self.na_cols = [c for c in self.num if Xn[c].isna().any()]
        cls = RandomForestClassifier if p.get("model") == "rf" else ExtraTreesClassifier
        self.m = cls(n_estimators=int(p.get("n_estimators", 300)), min_samples_leaf=int(p.get("min_child_samples", 100)),
                     max_features=p.get("feature_fraction", 0.3), n_jobs=int(p.get("n_jobs", 8)), random_state=int(p.get("seed", 0)),
                     bootstrap=bool(p.get("bootstrap", False)))
        self.m.fit(self._design(X), y, sample_weight=weight)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.m.predict_proba(self._design(X))


class CatModel:
    """CatBoost(対称木 + 順序付きターゲット統計)。LightGBM と誤りの傾向が異なるアンサンブル要員。
    params["objective"]: binary → Logloss / lambdarank → YetiRank(クエリは rank_query と同じ規則)。
    カテゴリ列は欠損を "NA" 文字列にして渡す(語彙外のテスト値も "NA" になる)。"""

    CAT_COLS = ("q_type", "q_category")

    def __init__(self, params: dict):
        self.p = dict(params)

    def _prep(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c in self.CAT_COLS:
            if c in X.columns:
                X[c] = X[c].astype(object).where(X[c].notna(), "NA").astype(str)
        return X

    def fit(self, X: pd.DataFrame, y: np.ndarray, Xfull: pd.DataFrame):
        from catboost import CatBoostClassifier, CatBoostRanker, Pool
        p = self.p
        kw = dict(iterations=int(p.get("n_estimators", 500)), learning_rate=p.get("learning_rate", 0.05),
                  depth=int(p.get("depth", 8)), l2_leaf_reg=p.get("lambda_l2", 10.0),
                  random_seed=int(p.get("seed", 0)), thread_count=int(p.get("n_jobs", 8)), verbose=False,
                  rsm=p.get("feature_fraction", 0.5) if p.get("objective") != "lambdarank" else None,
                  border_count=int(p.get("border_count", 128)))
        kw = {k: v for k, v in kw.items() if v is not None}
        self.cat = [c for c in self.CAT_COLS if c in X.columns]
        Xp = self._prep(X)
        if p.get("objective") == "lambdarank":
            rq = p.get("rank_query", "question")
            base_key = Xfull["SampleID"].astype(str) if rq == "user" else Xfull["qid"].astype(str)
            key = (base_key + "_" + Xfull["q_xcat"].astype(int).astype(str)).values
            order = np.argsort(key, kind="stable")
            pool = Pool(Xp.iloc[order], np.asarray(y)[order].astype(int), cat_features=self.cat, group_id=key[order])
            self.m = CatBoostRanker(loss_function=p.get("cat_loss", "YetiRank"), **kw).fit(pool)
            self.ranker = True
        else:
            self.m = CatBoostClassifier(loss_function="Logloss", **kw).fit(Pool(Xp, y, cat_features=self.cat))
            self.ranker = False
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.m.predict_proba(self._prep(X))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.m.predict(self._prep(X))


class BagModel:
    """バギング: ブランド(設問)単位で学習行を部分抽出した LightGBM を bag_n 本学習し、確率(または logit スコア)を平均する。
    bag_frac はブランドの抽出比率(1.0 なら行ブートストラップ無しで seed だけ変える = seed 平均)。bag_users は回答者も抽出する比率。"""

    def __init__(self, params: dict, n: int, frac: float, user_frac: float):
        self.params, self.n, self.frac, self.user_frac = params, n, frac, user_frac
        self.members: list = []

    def fit(self, Xtr: pd.DataFrame, ytr: np.ndarray, weight):
        brands = Xtr["qid"].str.split("_").str[-1].values
        ub = np.unique(brands); users = Xtr["SampleID"].values; uu = np.unique(users)
        base_seed = int(self.params.get("seed", 0))
        for i in range(self.n):
            rs = np.random.RandomState(base_seed * 100 + i)
            m = np.ones(len(Xtr), bool)
            if self.frac < 1:
                m &= np.isin(brands, rs.choice(ub, int(round(len(ub) * self.frac)), replace=False))
            if self.user_frac < 1:
                m &= np.isin(users, rs.choice(uu, int(round(len(uu) * self.user_frac)), replace=False))
            p = {**self.params, "seed": base_seed * 100 + i}
            mdl, _ = fit(Xtr[m], np.asarray(ytr)[m], p, None if weight is None else np.asarray(weight)[m])
            self.members.append(mdl)
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.members], axis=0)

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.members], axis=0)

    @property
    def booster_(self):
        return self.members[0].booster_


def fit(Xtr: pd.DataFrame, ytr: np.ndarray, params: dict = PARAMS, weight: np.ndarray | None = None):
    feats = [c for c in Xtr.columns if c not in ("SampleID", "qid")]
    params = dict(params)
    bag_n = int(params.pop("bag_n", 1)); bag_frac = float(params.pop("bag_frac", 1.0)); bag_users = float(params.pop("bag_users", 1.0))
    if bag_n > 1:
        return BagModel(params, bag_n, bag_frac, bag_users).fit(Xtr, ytr, weight), feats
    clean, uw, drop_col = params.pop("clean", None), params.pop("user_weight", None), params.pop("drop_cols", None)
    if drop_col:
        feats = [c for c in feats if not any(c.startswith(p) for p in drop_col)]
    obj = params.get("objective")
    if clean is not None or uw is not None:
        # データクレンジング: 学習行から不真面目回答者を外す/重みを下げる(検証・テスト行はそのまま)。
        # clean = 波間相関の下限(例 0.5)。user_weight = "corr"(重み=clip(波間相関,0.05,1)) / "corr2"(その2乗)
        from features import user_reliability
        rel = user_reliability(sorted(set(Xtr["qid"])))
        wc = Xtr["SampleID"].map(rel["u_wave_corr"]).fillna(rel["u_wave_corr"].median()).values
        keep = np.ones(len(Xtr), bool) if clean is None else wc >= clean
        w = np.ones(len(Xtr)) if weight is None else np.asarray(weight, float)
        if uw == "corr":
            w = w * np.clip(wc, 0.05, 1)
        elif uw == "corr2":
            w = w * np.clip(wc, 0.05, 1) ** 2
        Xtr, ytr, weight = Xtr[keep], np.asarray(ytr)[keep], w[keep]
        if clean is not None:
            print(f"    clean: 波間相関<{clean} の回答者を除外 → 学習行 {keep.sum()}/{len(keep)}")
    fit_kw = {} if weight is None else {"sample_weight": weight}
    if params.get("model") == "lr":
        model = LinearModel(C=params.get("C", 0.1)).fit(Xtr[feats], ytr, ["q_type", "q_category"])
        return model, feats
    if params.get("model") == "cat":
        model = CatModel(params).fit(Xtr[feats], ytr, Xtr)
        return model, feats
    if params.get("model") in ("et", "rf"):
        model = ForestModel(params).fit(Xtr[feats], ytr, ["q_type", "q_category"], weight)
        return model, feats
    if obj == "lambdarank":
        # クエリ=回答者 or 設問(xcat 複製行は q_xcat で別クエリにする)。lambdarank はグループ内の対順序を直接最適化する。
        # 既定の lambdarank_truncation_level=30 では上位30件の対しか見ないので、AUC 最適化に近づけるため大きくする
        p = dict(params)
        rq = p.pop("rank_query", "user")
        base_key = Xtr["SampleID"].astype(str) if rq == "user" else Xtr["qid"].astype(str)
        key = base_key + "_" + Xtr["q_xcat"].astype(int).astype(str)
        order = np.argsort(key.values, kind="stable")
        Xs, ys = Xtr.iloc[order], np.asarray(ytr)[order]
        groups = pd.Series(key.values[order]).groupby(key.values[order], sort=False).size().values
        p.setdefault("lambdarank_truncation_level", int(groups.max()) + 1)
        model = lgb.LGBMRanker(**p, label_gain=[0, 1])
        if weight is not None:
            fit_kw = {"sample_weight": np.asarray(weight)[order]}
        model.fit(Xs[feats], ys.astype(int), group=groups, categorical_feature=["q_type", "q_category"], **fit_kw)
        return model, feats
    if obj == "cross_entropy":
        # ソフトラベル(0〜1)の二値学習。ラベルのノイズ除去(同ブランド2波の平均を目的変数にする)用
        class _Soft:
            def __init__(self, m): self.m = m
            def predict_proba(self, X): p = np.clip(self.m.predict(X), 1e-6, 1 - 1e-6); return np.column_stack([1 - p, p])
            def predict(self, X): return self.m.predict(X)
            @property
            def booster_(self): return self.m.booster_
        model = lgb.LGBMRegressor(**params)
        model.fit(Xtr[feats], ytr, categorical_feature=["q_type", "q_category"], **fit_kw)
        return _Soft(model), feats
    cls = lgb.LGBMClassifier if obj == "binary" else lgb.LGBMRegressor
    model = cls(**params)
    model.fit(Xtr[feats], ytr, categorical_feature=["q_type", "q_category"], **fit_kw)
    return model, feats


def recenter(pred: np.ndarray, qids: pd.Series, base: pd.Series, alpha: float, ref: np.ndarray | None = None,
             iters: int = 6) -> np.ndarray:
    """設問ごとの予測平均を目標水準に合わせる(logit 空間で平行移動、設問内の順位は不変)。
    目標水準 = expit(alpha*logit(ベース率) + (1-alpha)*logit(モデルの設問平均))。alpha=1 で完全にベース率、0 で何もしない。
    ref: モデル水準の参照確率(行ごと)。None なら pred 自身の設問平均。ランクモデルのように水準が無意味な予測には
    二値モデルの確率を ref に渡す。平均確率が目標に一致するまで反復(1回だけの平行移動より L3 で +0.001)。
    未知カテゴリでは kNN 近傍が遠く、モデルの設問水準の誤差 > ベース率の誤差 になるため user-AUC が改善する。"""
    if alpha <= 0:
        return pred
    from scipy.special import expit
    key = qids.values
    p = np.clip(pred, 1e-4, 1 - 1e-4)
    refp = p if ref is None else np.clip(ref, 1e-4, 1 - 1e-4)
    qm0 = np.clip(pd.Series(refp).groupby(key).transform("mean").values, 1e-4, 1 - 1e-4)
    b = np.clip(qids.map(base).values.astype(float), 1e-4, 1 - 1e-4)
    tgt = logit(expit(alpha * logit(b) + (1 - alpha) * logit(qm0)))
    z = logit(p)
    delta = np.zeros(len(z))
    for _ in range(iters):
        qm = np.clip(pd.Series(expit(z + delta)).groupby(key).transform("mean").values, 1e-4, 1 - 1e-4)
        delta = delta + tgt - logit(qm)
    return expit(z + delta)


def base_rates(tr_q: pd.DataFrame, va_q: pd.DataFrame, use_brand: bool, xcat_train: bool = False
               ) -> tuple[pd.Series, pd.Series]:
    """(学習側, 検証/テスト側) のベース率推定。学習側は常に自ブランド抜き(本番と同条件)。
    use_brand=True なら llm_rate を校正したものを使う。xcat_train=True は学習側で同カテゴリも抜く。"""
    if use_brand:
        from brand_features import calibrated_rate
        return (calibrated_rate(tr_q, tr_q, exclude_self=True, exclude_cat=xcat_train), calibrated_rate(va_q, tr_q))
    return estimate_base_rate(tr_q, tr_q, exclude_self=True), estimate_base_rate(va_q, tr_q)


def build_train(train_qids: list[str], use_affinity: bool, use_brand: bool, augment_xcat: bool, knn_k: int = 5,
                extras: tuple[str, ...] = ()) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """学習行列を作る。augment_xcat=True なら「同カテゴリ無し」条件の複製を縦に積む。
    返り値: (X, long(y, y_ord 付き), tr_q)"""
    tr_q = train_qinfo(train_qids)
    tr = build_long(train_qids)
    base_tr, _ = base_rates(tr_q, tr_q, use_brand)
    Xtr = assemble(tr, tr_q, train_qids, use_affinity, base_tr, use_brand, tr_q, knn_k=knn_k, extras=extras)
    if augment_xcat:
        base_x, _ = base_rates(tr_q, tr_q, use_brand, xcat_train=True)
        Xx = assemble(tr, tr_q, train_qids, use_affinity, base_x, use_brand, tr_q, knn_k=knn_k, xcat=True, extras=extras)
        Xtr = pd.concat([Xtr, Xx], ignore_index=True)
        tr = pd.concat([tr, tr], ignore_index=True)
    return Xtr, tr, tr_q


def soft_labels(tr: pd.DataFrame, lam: float) -> np.ndarray:
    """ラベルのノイズ除去: 同じ回答者×ブランドの 2 波の二値回答の平均 m を使い、y_soft = (1-lam)*y + lam*m。
    lam=1 なら両波とも同じ目的変数(波間で食い違う回答は 0.5)、lam=0.5 なら食い違い行は 0.75/0.25 に緩める。片波しか無い場合は y のまま。"""
    bc = tr["qid"].str.split("_").str[-1]
    m = tr.groupby([tr["SampleID"], bc])["y"].transform("mean").values
    return (1 - lam) * tr["y"].values + lam * m


def predict_factory(use_affinity: bool, params: dict = PARAMS, oracle_base: bool = False, use_brand: bool = False,
                    augment_xcat: bool = False, target: str = "ord", knn_k: int = 5, extras: tuple[str, ...] = (),
                    recenter_alpha: float = 0.0):
    """target: ord=順序スコア回帰 / bin=二値分類 / rank=回答者をクエリにした LambdaRank(二値関連度)
    extras: 追加特徴の集合(EXTRAS_ALL 参照)。recenter_alpha: 設問水準をベース率に寄せる後処理(bin のみ)"""
    qtypes = sorted(question_meta()["qtype"].unique())
    cats = sorted(question_meta()["category"].dropna().unique())
    p = dict(params)
    if target == "bin":
        p["objective"] = "binary"
    if target == "rank":
        p["objective"] = "lambdarank"

    def _fit_predict(sp: Split) -> pd.DataFrame:
        Xtr, tr, tr_q = build_train(sp.train_qids, use_affinity, use_brand, augment_xcat, knn_k, extras)
        va_q = train_qinfo(sp.valid_qids)
        _, base_va = base_rates(tr_q, va_q, use_brand)
        if oracle_base:
            base_va = va_q["rate"]
        va = build_long(sp.valid_qids)
        Xva = assemble(va, va_q, sp.train_qids, use_affinity, base_va, use_brand, tr_q, knn_k=knn_k, extras=extras)
        for X in (Xtr, Xva):
            _set_categories(X, qtypes, cats)
        y = tr["y_ord"].values if target == "ord" else tr["y"].values
        pf = dict(p)
        soft = pf.pop("soft_label", None)
        if soft is not None and target == "bin":
            y = soft_labels(tr, float(soft)); pf["objective"] = "cross_entropy"
        model, feats = fit(Xtr, y, pf)
        out = Xva[["SampleID", "qid"]].copy()
        out["pred"] = model.predict_proba(Xva[feats])[:, 1] if target == "bin" else model.predict(Xva[feats])
        if recenter_alpha > 0 and target in ("bin", "rank"):
            from scipy.special import expit
            pr = out["pred"].values if target == "bin" else expit(out["pred"].values)   # ランクスコアは logit 相当とみなす
            out["pred"] = recenter(pr, out["qid"], base_va, recenter_alpha)
        if hasattr(model, "booster_"):
            _fit_predict.last_importance = pd.Series(model.booster_.feature_importance("gain"), index=feats).sort_values(ascending=False)
        return out

    return _fit_predict


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("version", choices=["v0", "v1", "v2"])
    ap.add_argument("--levels", nargs="+", default=["L1", "L2", "L3"])
    ap.add_argument("--notes", default="")
    ap.add_argument("--oracle_base", action="store_true", help="診断用: ベース率に検証設問の正解を使う")
    ap.add_argument("--static", choices=["full", "min", "none"], default="none", help="静的回答者特徴の量")
    ap.add_argument("--augment_xcat", action="store_true", help="「同カテゴリ無し」条件の学習データ拡張")
    ap.add_argument("--target", choices=["ord", "bin", "rank"], default="ord", help="順序回帰 / 二値分類 / 回答者クエリLambdaRank")
    ap.add_argument("--knn_k", type=int, default=5)
    ap.add_argument("--params", default="", help='JSON で PARAMS を上書き 例: \'{"num_leaves":31}\'')
    ap.add_argument("--name", default=None, help="LB 上の実験名(省略時は自動)")
    ap.add_argument("--extra", default="", help=f"追加特徴(カンマ区切り) 候補: {','.join(EXTRAS_ALL)}")
    ap.add_argument("--recenter", type=float, default=0.0, help="設問水準をベース率へ寄せる後処理の強さ(0〜1)")
    a = ap.parse_args()
    import json
    params = {**PARAMS, **(json.loads(a.params) if a.params else {})}
    STATIC_MODE = a.static
    use_aff = a.version in ("v1", "v2")
    use_brand = a.version == "v2"
    extras = tuple(sorted(e for e in a.extra.split(",") if e))
    assert set(extras) <= set(EXTRAS_ALL), f"不明な extra: {set(extras) - set(EXTRAS_ALL)}"
    fn = predict_factory(use_aff, params=params, oracle_base=a.oracle_base, use_brand=use_brand,
                         augment_xcat=a.augment_xcat, target=a.target, knn_k=a.knn_k, extras=extras,
                         recenter_alpha=a.recenter)
    notes = {"v0": "lgb回帰(y_ord) 回答者特徴+静的+設問特徴", "v1": "v0 + カテゴリ親和性(PI_CAT/PI_Scale)",
             "v2": "v1 + ブランド属性(llm_rate校正ベース率, 属性, 交互作用, kNN転移)"}[a.version] + (" " + a.notes if a.notes else "")
    name = a.name or (f"lgb_{a.version}" + (f"_static-{a.static}" if a.static != "none" else "")
            + ("_xcat" if a.augment_xcat else "") + (f"_{a.target}" if a.target != "ord" else "")
            + (f"_k{a.knn_k}" if a.knn_k != 5 else "") + (f"_{a.params}" if a.params else "")
            + (f"_+{'+'.join(extras)}" if extras else "") + (f"_rc{a.recenter}" if a.recenter else "")
            + ("_ORACLEBASE" if a.oracle_base else ""))
    notes += f" params={a.params} knn_k={a.knn_k}" if (a.params or a.knn_k != 5) else ""
    notes += f" extras={','.join(extras)}" if extras else ""
    notes += f" recenter={a.recenter}" if a.recenter else ""
    if a.oracle_base:
        notes = "[診断・提出不可] ベース率オラクル: " + notes
    run_experiment(name, fn, levels=tuple(a.levels), notes=notes)
    if hasattr(fn, "last_importance"):
        print("\n重要度上位(最後のfold):")
        print(fn.last_importance.head(25).to_string())
