"""fold を意識した特徴量生成。

リーク防止の原則:
  - 回答者側の集計特徴(yes率・SVD因子など)は「学習側に見えている設問列」だけから計算する
  - 抜いたブランドの PS_(認知・購入経験)列も使わない
  - ブランド側のベース率推定は学習側の設問だけから計算する
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.special import logit

from data import load_main, question_meta, target_matrices

_BRAND_COL = re.compile(r"^(PI|PS)_0[12]_B\d+$")


# ---------------------------------------------------------------- 回答者: 静的特徴(ブランド非依存)
def static_user_features() -> pd.DataFrame:
    """メインデータのうちブランド依存列(PI_/PS_ の B コード列)を除いた全数値列。index=SampleID。"""
    main = load_main().set_index("SampleID")
    cols = [c for c in main.columns if not _BRAND_COL.match(c)]
    X = main[cols].apply(pd.to_numeric, errors="coerce")
    X = X.loc[:, X.notna().any()]
    return X.add_prefix("s_")


# ---------------------------------------------------------------- 回答者: 可視設問から作る集計特徴
def user_response_features(visible_qids: list[str], n_svd: int = 10, seed: int = 0) -> pd.DataFrame:
    """visible_qids(学習側に見える設問)だけから回答者の回答スタイル特徴を作る。"""
    raw, ybin, yord = target_matrices()
    meta = question_meta().set_index("qid")
    yb, yo, r = ybin[visible_qids], yord[visible_qids], raw[visible_qids]
    f = pd.DataFrame(index=yb.index)
    f["u_n_answered"] = yb.notna().sum(1)
    f["u_yes_rate"] = yb.mean(1)
    f["u_ord_mean"] = yo.mean(1)
    f["u_ord_std"] = yo.std(1)
    f["u_top1_rate"] = (r == 1).sum(1) / f["u_n_answered"]
    nch = meta.loc[visible_qids, "n_choices"].values
    f["u_bottom1_rate"] = (r.values == nch[None, :]).sum(1) / f["u_n_answered"]
    f["u_wave2_missing"] = yb[[q for q in visible_qids if meta.loc[q, "wave"] == 2]].isna().all(1).astype(int)
    for t, g in meta.loc[visible_qids].groupby("qtype"):
        f[f"u_yes_rate_{t}"] = yb[g.index.tolist()].mean(1)
    # PS(認知) 可視ブランドのみ: 「知らない」(最大値)比率
    main = load_main().set_index("SampleID")
    ps_cols = [c for c in main.columns if c.startswith("PS_0") and c.split("_")[-1] in set(meta.loc[visible_qids, "brand_code"])]
    if ps_cols:
        ps = main[ps_cols].apply(pd.to_numeric, errors="coerce")
        f["u_ps_mean"] = ps.mean(1)
    # SVD 因子(順序スコアを列平均で補完・中心化)
    M = yo.copy()
    M = M.fillna(M.mean())
    M = M - M.mean()
    U, S, _ = np.linalg.svd(M.values, full_matrices=False)
    for k in range(min(n_svd, len(S))):
        f[f"u_svd{k}"] = U[:, k] * S[k]
    return f


def user_reliability(visible_qids: list[str]) -> pd.DataFrame:
    """回答の信頼度(不真面目回答の指標)。visible_qids だけから作る。
    u_wave_corr / u_wave_agree: 同ブランドの1波・2波の順序スコアの相関・一致率(両波とも可視なブランドのみ)
    u_max_run: 設問順に見た同じ選択肢の最長連続(直線回答)。u_mode_frac: 最頻選択肢の比率。
    EDA: 波間相関が下位 1/8(<0.53)の回答者は OOF 回答者 AUC が 0.77(L1)/0.61(L2)と全体(0.83/0.69)より大きく低い。"""
    raw, _, yord = target_matrices()
    meta = question_meta().set_index("qid").loc[visible_qids]
    f = pd.DataFrame(index=raw.index)
    w1 = meta[meta["wave"] == 1]; w2 = meta[meta["wave"] == 2]
    common = sorted(set(w1["brand_code"]) & set(w2["brand_code"]))
    q1 = [w1.index[w1["brand_code"] == b][0] for b in common]; q2 = [w2.index[w2["brand_code"] == b][0] for b in common]
    A, B = yord[q1].values, yord[q2].values
    both = ~np.isnan(A) & ~np.isnan(B)
    n = both.sum(1).astype(float)
    f["u_wave_agree"] = np.where(n > 0, (np.abs(np.nan_to_num(A - B)) < 1e-9).__and__(both).sum(1) / np.maximum(n, 1), np.nan)
    Am = np.where(both, A, np.nan); Bm = np.where(both, B, np.nan)
    ma, mb = np.nanmean(Am, 1, keepdims=True), np.nanmean(Bm, 1, keepdims=True)
    cov = np.nansum((Am - ma) * (Bm - mb), 1)
    sd = np.sqrt(np.nansum((Am - ma) ** 2, 1) * np.nansum((Bm - mb) ** 2, 1))
    f["u_wave_corr"] = np.where(sd > 0, cov / np.where(sd > 0, sd, 1), np.nan)
    f["u_wave_absdiff"] = np.nanmean(np.abs(Am - Bm), 1)
    R = raw[visible_qids].values
    runs, modes = [], []
    for row in R:
        v = row[~np.isnan(row)]
        if len(v) == 0:
            runs.append(np.nan); modes.append(np.nan); continue
        same = v[1:] == v[:-1]
        best = cur = 1
        for s in same:
            cur = cur + 1 if s else 1; best = max(best, cur)
        runs.append(best / len(v)); modes.append(np.unique(v, return_counts=True)[1].max() / len(v))
    f["u_max_run"] = runs; f["u_mode_frac"] = modes
    return f.astype("float32")


def user_discrimination(visible_qids: list[str]) -> pd.DataFrame:
    """回答者側の「ブランドこだわり度」: 同カテゴリの複数ブランド(2 波平均)に対する回答の SD を、カテゴリごとに
    回答者平均 SD で正規化して平均したもの(u_disc)。visible_qids だけから作るので、カテゴリ抜き検証では当該カテゴリを含まない。
    EDA: 16 カテゴリの split-half 相関 0.57 の安定した個人特性。u_ord_std(回答全体の SD)との相関 0.70。
    u_disc_abs: 正規化前の平均 SD。u_disc_n: 使えたカテゴリ数。"""
    _, _, yord = target_matrices()
    meta = question_meta().set_index("qid").loc[visible_qids]
    Yb = yord[visible_qids].T.groupby(meta["brand_name"]).mean().T
    cat_of = meta.drop_duplicates("brand_name").set_index("brand_name")["category"]
    norm, raw = [], []
    for c, g in cat_of.groupby(cat_of):
        if len(g) < 2:
            continue
        sd = Yb[list(g.index)].std(axis=1, ddof=1)
        raw.append(sd); norm.append(sd / sd.mean())
    f = pd.DataFrame(index=yord.index)
    N, R = pd.concat(norm, axis=1), pd.concat(raw, axis=1)
    f["u_disc"] = N.mean(1); f["u_disc_abs"] = R.mean(1); f["u_disc_n"] = N.notna().sum(1)
    return f.astype("float32")


# 学習側に無い qtype を最も近い学習 qtype に寄せる(回答者の「同タイプ yes 率」を引くため)
QTYPE_FALLBACK = {"do": "use", "visit": "use", "interest": "buy", "loan": "use"}


def type_rate_feature(pairs: pd.DataFrame, qinfo: pd.DataFrame, visible_qids: list[str], inner_folds: int = 5
                      ) -> pd.DataFrame:
    """x_type_rate: 回答者の「設問と同じ qtype」の可視設問における yes 率。
    学習側設問(自ブランドが可視)には内側ブランド fold で「自分の fold 以外」から計算する(自ブランドだけ抜く LOO は
    回答者内で目的変数と逆相関する人工特徴になるため不可)。検証/テスト設問は可視設問すべてから計算。
    x_type_rate_rel: 同 − 回答者の全体 yes 率(同じ fold 条件)。qinfo: index=qid に qtype。"""
    _, ybin, _ = target_matrices()
    meta = question_meta().set_index("qid")
    vis = meta.loc[visible_qids]
    yb = ybin[visible_qids]
    brands = sorted(vis["brand_code"].unique())
    fold_of = dict(zip(brands, np.random.RandomState(11).permutation(len(brands)) % inner_folds))
    vis = vis.assign(ifold=vis["brand_code"].map(fold_of))

    def rates(sub: pd.DataFrame) -> tuple[dict, pd.Series]:
        y = yb[sub.index.tolist()]
        r = {t: y[g.index.tolist()].mean(1) for t, g in sub.groupby("qtype")}
        return r, y.mean(1)

    full_r, full_tot = rates(vis)
    inner = {f: rates(vis[vis["ifold"] != f]) for f in range(inner_folds)}
    X = pairs[["SampleID", "qid"]].copy()
    out = pd.Series(np.nan, index=X.index, dtype=float)
    rel = pd.Series(np.nan, index=X.index, dtype=float)
    for qid, grp in X.groupby("qid").groups.items():
        own = qid.split("_")[-1]
        r, tot = inner[fold_of[own]] if own in fold_of else (full_r, full_tot)
        t = qinfo.at[qid, "qtype"]
        t = t if t in r else QTYPE_FALLBACK.get(t)
        uid = X.loc[grp, "SampleID"]
        if t is None or t not in r:
            continue
        out.loc[grp] = r[t].reindex(uid).values
        rel.loc[grp] = (r[t] - tot).reindex(uid).values
    X["x_type_rate"] = out.astype("float32")
    X["x_type_rate_rel"] = rel.astype("float32")
    return X


# ---------------------------------------------------------------- 設問側
def question_features(train_qids: list[str], all_qids: list[str]) -> pd.DataFrame:
    """設問の特徴。ベース率は train_qids の正解だけから推定(category×qtype → qtype → 全体 の順にフォールバック)。
    q_base_oracle は参照用(検証設問の正解を使うのでモデル入力には使わない)。"""
    _, ybin, yord = target_matrices()
    meta = question_meta().set_index("qid")
    q = meta.loc[all_qids, ["wave", "n_choices", "qtype", "category"]].copy()
    q["q_base_oracle"] = ybin[all_qids].mean().values
    q["q_ord_oracle"] = yord[all_qids].mean().values
    tr = meta.loc[train_qids].copy()
    tr["rate"] = ybin[train_qids].mean().values
    g_all = tr["rate"].mean()
    g_type = tr.groupby("qtype")["rate"].mean()
    g_ct = tr.groupby(["category", "qtype"])["rate"].mean()
    est = []
    for qid, row in q.iterrows():
        # 自ブランドの別波は train にあっても使わない(同ブランドは必ず同 fold なので通常は存在しない)
        if (row.category, row.qtype) in g_ct.index:
            est.append(g_ct.loc[(row.category, row.qtype)])
        elif row.qtype in g_type.index:
            est.append(g_type.loc[row.qtype])
        else:
            est.append(g_all)
    q["q_base_est"] = est
    q["q_logit_est"] = logit(np.clip(q["q_base_est"], 0.01, 0.99))
    return q


def build_long(qids: list[str]) -> pd.DataFrame:
    """ロング形式 (SampleID, qid, y, y_ord)。未回答は含めない。"""
    _, ybin, yord = target_matrices()
    a = ybin[qids].stack(future_stack=True).dropna().rename("y")
    b = yord[qids].stack(future_stack=True).dropna().rename("y_ord")
    d = pd.concat([a, b], axis=1)
    d.index.names = ["SampleID", "qid"]
    return d.reset_index()
