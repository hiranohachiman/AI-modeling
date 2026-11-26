"""無回答(セッション単位の欠測)の構造を扱う。

発見したデータ構造:
  - メインデータのブランド設問(PI_0x_B*, PS_0x_B*)は、設問文に調査日(MM/DD)が入っている。
    同じ調査日の設問は「無回答者の集合」が完全に一致する(調査日 = 1 回のアンケート配信 = セッション)。
  - test.csv は 2,494 人 × 138 設問の全直積で、無回答者の行も含んでいる。
  - テスト 138 問のうち 53 問は、学習側の設問と同じ調査日に聴取されている → その日の無回答者は実測で分かる。

無回答行が target=0 として採点されている場合は
    P(y=1) = P(その日に回答する) × P(意向あり | 回答する)
なので、モデル予測に (1 − 無回答確率) を掛ける。無回答確率は
  - テスト設問と同じ調査日の学習設問がある → 実測(0 か 1)
  - 無い → 他の調査日の無回答パターンから LightGBM で予測(学習データのみで学習、日単位の交差検証で評価)
で与える。手で決めた重みは使わない(掛け算は確率の定義そのもの)。

  python nonresponse.py eval                         # 無回答予測の日単位交差検証
  python nonresponse.py make IN.csv OUT.csv --exact_only   # 同日セッションの実測無回答だけを 0 にする(確認用)
  python nonresponse.py make IN.csv OUT.csv                # 実測 + 予測無回答確率を掛ける
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import re
from functools import lru_cache

import numpy as np
import pandas as pd

from data import ART, CFG, FILES, load_defn, load_main, load_table

YEAR = 2026
HOLIDAYS = {"01/01", "01/12", "02/11", "02/23", "03/20", "04/29"}      # 調査期間内の祝日
GAPS = (0, 2, 4, 7)                                                    # 学習行の拡張: 近傍日を ±gap 日だけ隠した特徴でも学習する
BRAND_COL = re.compile(r"^(PI|PS)_0[12]_B\d+$")
CAT_COL = re.compile(r"^(PI|PS)_CAT_\d+$")


def to_date(s: str) -> dt.date:
    return dt.date(YEAR, int(s[:2]), int(s[3:]))


def dnum(s: str) -> int:
    return (to_date(s) - dt.date(YEAR, 1, 1)).days


def next_day_off(s: str) -> int:
    """翌日が休日(土日祝)か。翌営業日まで回答期間が延びる型で、無回答が少ない。"""
    n = to_date(s) + dt.timedelta(days=1)
    return int(n.weekday() >= 5 or n.strftime("%m/%d") in HOLIDAYS)


def _sig(na: np.ndarray) -> str:
    return hashlib.md5(np.packbits(na).tobytes()).hexdigest()


@lru_cache(maxsize=None)
def session_matrix() -> pd.DataFrame:
    """index=SampleID, columns=調査日(MM/DD, 昇順), 値=その日のセッションに無回答だったか。
    同じ調査日の全ブランド設問で無回答者集合が一致することを検証してから返す。"""
    main = load_main().set_index("SampleID")
    lab = load_defn().set_index("var")["label"].astype(str)
    by: dict[str, list[str]] = {}
    for c in main.columns:
        if BRAND_COL.match(c):
            m = re.search(r"[（(](\d\d/\d\d)[）)]", lab[c])
            by.setdefault(m.group(1), []).append(c)
    out = {}
    for d in sorted(by, key=dnum):
        M = main[by[d]].isna()
        assert (M.nunique(axis=1) == 1).all(), f"{d}: 同じ調査日の設問で無回答者が一致しない"
        out[d] = M.iloc[:, 0].values
    return pd.DataFrame(out, index=main.index)


@lru_cache(maxsize=None)
def static_features() -> pd.DataFrame:
    """日付の分からないセッション(カテゴリ購入意向 PI_CAT/PS_CAT の 11 回、プロファイル調査の各ブロック)での無回答率。
    回答者の全般的な無回答傾向として使う。既知の調査日と同一パターンのもの(同じセッション)は除く。"""
    main = load_main().set_index("SampleID")
    D = session_matrix()
    known = {_sig(D[c].values) for c in D.columns}
    cat, prof = {}, {}
    for c in main.columns:
        na = main[c].isna().values
        n = int(na.sum())
        if n == 0 or n > 400:                       # 全員回答 / 条件付き設問(子の年齢など)は対象外
            continue
        h = _sig(na)
        if h in known:
            continue
        (cat if CAT_COL.match(c) else prof).setdefault(h, na)
    for name in ("web", "mag"):
        t = load_table(name).set_index("SampleID").reindex(main.index)
        for c in t.columns:
            na = t[c].isna().values
            if 0 < na.sum() <= 400:
                prof.setdefault(_sig(na), na)
    f = pd.DataFrame(index=main.index)
    f["nr_cat_rate"] = np.mean(list(cat.values()), axis=0) if cat else 0.0
    f["nr_prof_rate"] = np.mean(list(prof.values()), axis=0) if prof else 0.0
    return f


def build_features(D: pd.DataFrame, target_dates: list[str], gap: int = 0) -> pd.DataFrame:
    """対象日 d の無回答を予測するための特徴(回答者 × 対象日)。D の列のうち d 自身と ±gap 日以内の日は使わない。"""
    tr = list(D.columns)
    tn = np.array([dnum(x) for x in tr])
    tfri = np.array([next_day_off(x) for x in tr], dtype=bool)
    M = D.values.astype(float)
    S = static_features().reindex(D.index)
    out = []
    for d in target_dates:
        x = dnum(d)
        use = np.abs(tn - x) > gap if d in tr else np.ones(len(tr), bool)
        use &= tn != x
        f = {"SampleID": D.index.values, "date": d, "dnum": x, "wd": to_date(d).weekday(), "fri": next_day_off(d)}
        for name, mask in (("w", use & ~tfri), ("f", use & tfri), ("a", use)):
            dist = np.abs(tn[mask] - x)
            for h in (3, 7, 15, 40, 1e6):
                w = np.exp(-dist / h)
                f[f"rate_{name}_h{int(min(h, 999))}"] = (M[:, mask] * w).sum(1) / max(w.sum(), 1e-9)
            for side, sel in (("prev", tn[mask] < x), ("next", tn[mask] > x)):
                idx = np.where(mask)[0][sel]
                if len(idx) == 0:
                    f[f"{side}_{name}"] = np.nan; f[f"{side}_{name}_gap"] = np.nan; f[f"{side}2_{name}"] = np.nan
                    continue
                order = idx[np.argsort(np.abs(tn[idx] - x))]
                f[f"{side}_{name}"] = M[:, order[0]]
                f[f"{side}_{name}_gap"] = abs(tn[order[0]] - x)
                f[f"{side}2_{name}"] = M[:, order[:2]].mean(1)
        f["nr_cat_rate"] = S["nr_cat_rate"].values
        f["nr_prof_rate"] = S["nr_prof_rate"].values
        out.append(pd.DataFrame(f))
    return pd.concat(out, ignore_index=True)


def train_rows(D: pd.DataFrame, gaps: tuple[int, ...] = GAPS) -> pd.DataFrame:
    """学習行(回答者 × 学習調査日 × gap)。ラベル y = その日の無回答。"""
    lab = D.stack().rename("y").astype(int)
    parts = []
    for g in gaps:
        F = build_features(D, list(D.columns), gap=g)
        F["y"] = lab.reindex(pd.MultiIndex.from_frame(F[["SampleID", "date"]])).values
        F["gap"] = g
        parts.append(F)
    return pd.concat(parts, ignore_index=True)


FEAT_EXCLUDE = ("SampleID", "date", "y", "gap")


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, seeds: int = 3) -> np.ndarray:
    import lightgbm as lgb
    feats = [c for c in train.columns if c not in FEAT_EXCLUDE]
    p = np.zeros(len(test))
    for s in range(seeds):
        mdl = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=200, subsample=0.8,
                                 subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, random_state=s, verbose=-1)
        mdl.fit(train[feats], train["y"])
        p += mdl.predict_proba(test[feats])[:, 1] / seeds
    return p


def lodo(eval_gap: int = 3, seeds: int = 1) -> pd.DataFrame:
    """日単位の交差検証。対象日は ±eval_gap 日以内の日を隠した特徴で予測する(テストの未知日は近傍が離れているため)。
    対象日(と ±eval_gap 日以内の日)は学習行からも除く。返り値: SampleID, date, y, p"""
    D = session_matrix()
    T = train_rows(D)
    E = T[T["gap"] == (eval_gap if eval_gap in GAPS else 0)]
    if eval_gap not in GAPS:
        E = build_features(D, list(D.columns), gap=eval_gap)
        E["y"] = D.stack().astype(int).reindex(pd.MultiIndex.from_frame(E[["SampleID", "date"]])).values
    out = []
    for d in D.columns:
        te = E[E["date"] == d]
        tr = T[(np.abs(T["dnum"] - dnum(d)) > eval_gap) & (T["date"] != d)]
        out.append(te[["SampleID", "date", "y"]].assign(p=fit_predict(tr, te, seeds)))
    return pd.concat(out, ignore_index=True)


def test_dates() -> pd.DataFrame:
    return pd.read_csv(CFG / "test_questions.csv", dtype=str)[["qid", "survey_date"]]


@lru_cache(maxsize=None)
def test_nr() -> pd.DataFrame:
    """テストの調査日ごとの無回答確率。columns: SampleID, survey_date, p_nr, exact(同日の学習セッションがあり実測で分かる)"""
    D = session_matrix()
    dates = sorted(test_dates()["survey_date"].unique(), key=dnum)
    known = [d for d in dates if d in D.columns]
    unknown = [d for d in dates if d not in D.columns]
    parts = [pd.DataFrame({"SampleID": D.index.values, "survey_date": d, "p_nr": D[d].values.astype(float), "exact": True}) for d in known]
    if unknown:
        F = build_features(D, unknown)
        p = fit_predict(train_rows(D), F)
        parts.append(pd.DataFrame({"SampleID": F["SampleID"].values, "survey_date": F["date"].values, "p_nr": p, "exact": False}))
    return pd.concat(parts, ignore_index=True)


def apply(sub: pd.DataFrame, exact_only: bool = False) -> pd.DataFrame:
    """提出ファイル(RowID, target: 回答した場合の意向確率)に (1 − 無回答確率) を掛ける。"""
    sp = sub["RowID"].str.split("x", n=1, expand=True)
    d = pd.DataFrame({"SampleID": sp[0].astype(int), "qid": sp[1]}).merge(test_dates(), on="qid", how="left")
    d = d.merge(test_nr(), on=["SampleID", "survey_date"], how="left")
    assert d["p_nr"].notna().all() and len(d) == len(sub)
    p = np.where(d["exact"].values, d["p_nr"].values, 0.0 if exact_only else d["p_nr"].values)
    out = sub[["RowID"]].copy()
    out["target"] = sub["target"].values * (1.0 - p)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("eval"); e.add_argument("--gap", type=int, nargs="+", default=[0, 4])
    m = sp.add_parser("make"); m.add_argument("inp"); m.add_argument("out"); m.add_argument("--exact_only", action="store_true")
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    if a.cmd == "eval":
        from sklearn.metrics import average_precision_score, roc_auc_score
        D = session_matrix()
        print("セッション数:", D.shape[1], " 無回答率:", round(float(D.values.mean()), 4), " 補助特徴の平均:", static_features().mean().round(4).to_dict())
        for g in a.gap:
            r = lodo(g)
            per = r.groupby("date").apply(lambda x: pd.Series({"auc": roc_auc_score(x.y, x.p), "ap": average_precision_score(x.y, x.p)}), include_groups=False)
            print(f"gap={g}: 日別平均 AUC {per.auc.mean():.4f}  AP {per.ap.mean():.4f}  較正(予測平均/実測平均) {r.p.mean() / r.y.mean():.3f}")
            r.to_parquet(ART / f"nr_lodo_gap{g}.parquet")
    else:
        sub = pd.read_csv(ART / a.inp)
        ref = pd.read_csv(FILES["sample"])
        assert (sub["RowID"].values == ref["RowID"].values).all()
        out = apply(sub, a.exact_only)
        out.to_csv(ART / a.out, index=False)
        t = test_nr()
        print("無回答確率(調査日別):\n", t.groupby(["survey_date", "exact"])["p_nr"].agg(["mean", "max"]).round(3).to_string())
        print("出力:", ART / a.out, out.shape, " 変更行:", int((out.target.values != sub.target.values).sum()),
              " うち 0 にした行:", int(((out.target.values == 0) & (sub.target.values != 0)).sum()))
