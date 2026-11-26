"""回答スタイルの設問型別分解(extra "sty")。

弱点分析(L2 OOF)で、yes 率の高い回答者ほど account/contract(事実系: 口座・契約)で予測が過大、buy/corp_aware(意向系)で
過小になっていた。u_yes_rate は全設問の平均 1 本しか無く、qtype 別 yes 率(u_yes_rate_{qtype})は学習行に自分の回答が
含まれる漏れが大きい(設問数の少ない型で特に)ため notype で外している。

ここでは漏れを避けた形で「事実系 / 意向系 / 同 qtype」の yes 率を作る:
  学習行 … 学習ブランドを 2 分割(ブランド単位、固定乱数)し、行のブランドが属さない側の設問だけで率を計算する。
           同じ半分に属する行は回答者内で同じ値になるので、LOO のように自分の y と機械的に逆相関しない。
  検証/テスト行 … 学習設問すべてで計算(設問数は約 2 倍になるが率なので水準は同じ)。
特徴: sty_all(全体), sty_fact, sty_intent, sty_t(行の qtype), 差分 sty_d_g(行の群 − 全体), sty_d_og(他群 − 全体), sty_d_t(qtype − 全体)。
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from data import question_meta, target_matrices
from features import QTYPE_FALLBACK

FACT_QTYPES = {"account", "contract", "subscribe", "car_maker"}   # 保有・契約・加入・メーカー選好 = 事実/既定の選択


def _group(t: str) -> str:
    return "fact" if t in FACT_QTYPES else "intent"


def _rates(Y: pd.DataFrame, cols: list[str], qt: pd.Series, qtypes: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=Y.index)
    out["all"] = Y[cols].mean(1) if cols else np.nan
    for g in ("fact", "intent"):
        c = [q for q in cols if _group(qt[q]) == g]
        out[g] = Y[c].mean(1) if c else np.nan
    for t in qtypes:
        c = [q for q in cols if qt[q] == t]
        out["t_" + t] = Y[c].mean(1) if c else np.nan
    return out


def brand_halves(train_qids: list[str], seed: int = 0) -> tuple[list[str], dict[str, int]]:
    """学習設問をブランド単位で 2 分割。返り値: (設問リスト, brand_code → 0/1)"""
    _, yb, _ = target_matrices()
    tq = [q for q in train_qids if q in yb.columns]
    brands = sorted({q.split("_")[-1] for q in tq})
    rng = np.random.default_rng(seed)
    rng.shuffle(brands)
    return tq, {b: i % 2 for i, b in enumerate(brands)}


# 学習行で「反対側の半分」から作り直す回答者スタイル特徴(u_yes_rate など全設問の集計)。
# これらが自分の回答込みの全体値のままだと、半分割で作った sty_* との差が自分側の半分の yes 率(自分の回答込み)を復元し
# 回答者内で y と機械的に逆相関する。全部を同じ半分割で作れば「合計」が特徴に無くなり、その逆相関は消える。
UHALF_COLS = ("u_yes_rate", "u_ord_mean", "u_ord_std", "u_top1_rate", "u_bottom1_rate")


def half_user_features(X: pd.DataFrame, train_qids: list[str], seed: int = 0, sessout: bool = False) -> pd.DataFrame:
    """X(SampleID, qid, u_* 付き)の学習行(qid が train_qids に含まれる行)について UHALF_COLS を反対側半分の値に置き換える。
    sessout=True: 反対側半分からさらに「行と同じ調査日の設問」を除く(sessout.py 参照)。"""
    from features import user_response_features
    tq, half = brand_halves(train_qids, seed)
    tqs = set(tq)
    row_half = X["qid"].map(lambda q: half.get(q.split("_")[-1], -1) if q in tqs else -1).values
    X = X.copy()
    if sessout:
        from sessout import date_map
        dm = date_map()
        row_date = X["qid"].map(dm).values
    for k in (0, 1):
        m = row_half == k
        if not m.any():
            continue
        other = [q for q in tq if half[q.split("_")[-1]] != k]
        if not sessout:
            u = user_response_features(other)
            cols = [c for c in UHALF_COLS if c in X.columns and c in u.columns]
            X.loc[m, cols] = u.loc[X.loc[m, "SampleID"].values, cols].values.astype("float32")
            continue
        for d in pd.unique(row_date[m]):
            md = m & (row_date == d)
            u = user_response_features([q for q in other if dm.get(q) != d])
            cols = [c for c in UHALF_COLS if c in X.columns and c in u.columns]
            X.loc[md, cols] = u.loc[X.loc[md, "SampleID"].values, cols].values.astype("float32")
    return X


def style_features(pairs: pd.DataFrame, qinfo: pd.DataFrame, train_qids: list[str], seed: int = 0,
                   half_qids: list[str] | None = None) -> pd.DataFrame:
    """pairs: (SampleID, qid)。qinfo: index=qid に qtype。train_qids: 回答者特徴に使ってよい設問。
    half_qids: 半分割の割り当てと「学習行かどうか」の判定に使う設問集合(既定は train_qids)。sessout で train_qids から
               行と同じ調査日の設問を除いて呼ぶときに、元の学習設問集合を渡す(行の設問自身は train_qids に無いため)。"""
    _, yb, _ = target_matrices()
    meta = question_meta().set_index("qid")
    tq_all, half = brand_halves(train_qids if half_qids is None else half_qids, seed)
    tq = [q for q in train_qids if q in yb.columns]
    tq_all_set = set(tq_all)
    qt = meta.loc[tq, "qtype"]
    qtypes = sorted(set(qt.map(lambda t: QTYPE_FALLBACK.get(t, t))))
    qt = qt.map(lambda t: QTYPE_FALLBACK.get(t, t))
    bc = pd.Series([q.split("_")[-1] for q in tq], index=tq)
    h = bc.map(half)
    R_full = _rates(yb, tq, qt, qtypes)
    R_half = {k: _rates(yb, [q for q in tq if h[q] != k], qt, qtypes) for k in (0, 1)}   # 半分 k の行は反対側の設問で計算

    X = pairs[["SampleID", "qid"]].copy()
    row_t = X["qid"].map(qinfo["qtype"]).map(lambda t: QTYPE_FALLBACK.get(t, t))
    if os.environ.get("STY_MODE", "half") == "full":   # 比較用: 学習行も全設問(自分の回答込み)で計算 = u_yes_rate と同じ扱い
        row_half = np.full(len(X), -1)
    else:
        row_half = X["qid"].map(lambda q: half.get(q.split("_")[-1], -1) if q in tq_all_set else -1).values
    sid = X["SampleID"].values
    out = {}
    for name in ("all", "fact", "intent"):
        v = R_full[name].reindex(sid).values.copy()
        for k in (0, 1):
            m = row_half == k
            v[m] = R_half[k][name].reindex(sid[m]).values
        out[name] = v
    # 行の qtype の率
    vt = np.full(len(X), np.nan)
    for t in qtypes:
        m_t = (row_t == t).values
        if not m_t.any():
            continue
        v = R_full["t_" + t].reindex(sid).values.copy()
        for k in (0, 1):
            m = row_half == k
            v[m] = R_half[k]["t_" + t].reindex(sid[m]).values
        vt[m_t] = v[m_t]
    grp = row_t.map(_group).values
    g_rate = np.where(grp == "fact", out["fact"], out["intent"])
    og_rate = np.where(grp == "fact", out["intent"], out["fact"])
    F = pd.DataFrame({
        "SampleID": X["SampleID"].values, "qid": X["qid"].values,
        "sty_all": out["all"], "sty_fact": out["fact"], "sty_intent": out["intent"], "sty_t": vt,
        "sty_d_g": g_rate - out["all"], "sty_d_og": og_rate - out["all"], "sty_d_t": vt - out["all"],
    })
    for c in F.columns[2:]:
        F[c] = F[c].astype("float32")
    return F


def catout_features(X: pd.DataFrame, qinfo: pd.DataFrame, train_qids: list[str], sty: bool = True) -> pd.DataFrame:
    """extra "catout": 回答者スタイル特徴(u_* と sty_*)を「行の設問と同じカテゴリの学習設問を除いて」作り直す。

    ねらい: 未知カテゴリのテスト設問では、学習側にそのカテゴリの回答が 1 つも無いので、スタイル特徴は純粋に「他カテゴリでの回答傾向」になる。
    ところが学習行(同カテゴリ無しを模した xcat 複製行も含む)のスタイル特徴には同カテゴリの他ブランドへの回答が混ざっていて
    (例: 美容ブランドの行の sty_t = buy 型の yes 率は半分以上が美容ブランド)、モデルは「スタイル特徴にカテゴリ固有の好みが入っている」
    前提で学習してしまう。全ての行で同カテゴリを除けば、学習・検証・テストで意味が揃い、自分の回答も入らない(半分割も不要)。
    カテゴリが学習側に無い行(未知カテゴリ)は除くものが無いので、学習設問すべてで計算した値のまま。"""
    from features import user_response_features
    _, yb, _ = target_matrices()
    meta = question_meta().set_index("qid")
    tq = [q for q in train_qids if q in yb.columns]
    tcat = meta.loc[tq, "category"]
    row_cat = X["qid"].map(qinfo["category"]).values
    X = X.copy()
    ucols = [c for c in X.columns if c.startswith("u_") and not c.startswith("u_svd") and not c.startswith("u_ae")]
    qt = meta.loc[tq, "qtype"].map(lambda t: QTYPE_FALLBACK.get(t, t))
    qtypes = sorted(set(qt))
    row_t = X["qid"].map(qinfo["qtype"]).map(lambda t: QTYPE_FALLBACK.get(t, t)).values
    sid = X["SampleID"].values
    for c in pd.unique(row_cat[pd.notna(row_cat)]):
        if c not in set(tcat):
            continue
        m = row_cat == c
        vis = [q for q in tq if tcat[q] != c]
        u = user_response_features(vis)
        for col in ucols:
            X.loc[m, col] = u[col].reindex(sid[m]).values.astype("float32") if col in u.columns else np.nan
        if sty and "sty_all" in X.columns:
            R = _rates(yb, vis, qt, qtypes)
            a = R["all"].reindex(sid[m]).values; f = R["fact"].reindex(sid[m]).values; it = R["intent"].reindex(sid[m]).values
            vt = np.full(int(m.sum()), np.nan)
            for t in qtypes:
                mt = row_t[m] == t
                if mt.any() and ("t_" + t) in R.columns:
                    vt[mt] = R["t_" + t].reindex(sid[m][mt]).values
            grp = np.array([_group(t) if isinstance(t, str) else "intent" for t in row_t[m]])
            g_rate = np.where(grp == "fact", f, it); og_rate = np.where(grp == "fact", it, f)
            for col, v in (("sty_all", a), ("sty_fact", f), ("sty_intent", it), ("sty_t", vt), ("sty_d_g", g_rate - a), ("sty_d_og", og_rate - a), ("sty_d_t", vt - a)):
                X.loc[m, col] = v.astype("float32")
    return X


if __name__ == "__main__":
    from data import target_matrices
    meta = question_meta()
    qids = meta["qid"].tolist()
    _, yb, _ = target_matrices()
    long = yb.stack(future_stack=True).dropna().rename("y").reset_index()
    long.columns = ["SampleID", "qid", "y"]
    F = style_features(long, meta.set_index("qid"), qids)
    print(F.describe().T.round(3))
    d = long.merge(F, on=["SampleID", "qid"])
    print("\n回答者内での y との相関(学習行、半分割で計算):")
    for c in ("sty_all", "sty_fact", "sty_intent", "sty_t", "sty_d_g", "sty_d_t"):
        dd = d[["SampleID", "y", c]].dropna()
        dd = dd.assign(yc=dd.y - dd.groupby("SampleID").y.transform("mean"), xc=dd[c] - dd.groupby("SampleID")[c].transform("mean"))
        print(f"  {c:12s} corr(回答者内中心化) = {np.corrcoef(dd.yc, dd.xc)[0, 1]: .4f}")
