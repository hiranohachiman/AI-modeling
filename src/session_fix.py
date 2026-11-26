"""後段補正: 同じ調査日(= 同じ配信回)に聴取された学習ブランドへの回答で、設問内の並びを補正する。

    強い兄弟あり : logit(p') = logit(p) + b_s·s + b_dv·dv
    弱い兄弟のみ : logit(p') = logit(p) + b_do·do
    (どちらも設問ごとの平均確率を補正前に戻すので、設問の水準は変えない。同じ日の学習設問が無い設問は何もしない)

  兄弟       = 対象設問と同じ調査日に聴取された学習設問(自ブランドは除く)
  強い兄弟   = そのうち製品タイプが同じもの(学習時と同じ「同じブロックで続けて聴かれたブランド」)
  弱い兄弟   = それ以外(同じ日に聴かれた別カテゴリ・別タイプのブランド)
  s  = 強い兄弟への「その日の回答」(順序スコア)の平均
  dv = 強い兄弟の「その日の回答 − 同じブランドの別の波の回答」の平均(その日の回答者の気分・回答傾向のずれ)
  do = 弱い兄弟の「その日の回答 − 別の波の回答」の平均
  いずれも設問内で中心化し、欠損(その日に無回答など)は 0 = 補正なし。

背景: 設問文の調査日(MM/DD)が同じ設問は 1 回の配信でまとめて聴取されており、同じ日に答えたブランド同士は回答の相関が高い
  (学習ブランド同士の順序スコアの相関: 同カテゴリ・同日 0.61 / 波をまたぐと 0.49。同一ブランドの波間は 0.74)。
  モデルの転移特徴は類似ブランドへの回答を 2 波の平均・複数ブランドの平均で使うので、「同じ日の回答」の情報を使い切れていない。
  テスト 138 問のうち 53 問は学習設問と同じ調査日に聴取されている(美容 6 問は同じ製品タイプの学習ブランドと同じ日)。

係数は学習データだけから算出する(規定: 後処理のパラメータは学習データから算出したものに限る):
  現行ブレンド(blend_params_*.json)の L1 = ブランド抜き OOF 予測を offset にしたロジスティック回帰。兄弟は「その fold の学習側設問」だけ。
  ・強い兄弟の係数 (b_s, b_dv) はカテゴリ別・兄弟ブランド数別(1 / 2 / 3 以上)。s の効き方はカテゴリで符号まで変わる
    (買いたい型 +2.0、口座・契約型は負)ので、他カテゴリの係数は流用しない。
  ・学習側に「同じ日・同じ製品タイプ」の組が無いカテゴリ(飲料: 十六茶・おいしい水・午後の紅茶は製品タイプが別々)は
    強い兄弟の係数をカテゴリ単独では出せない。ただしテストでは「水 3 問↔おいしい水」「麦茶 3 問↔十六茶」のように
    同じ日・同じ製品タイプの学習ブランドがいる場合がある。そのときは買いたい型(beauty・appliance)の強い兄弟から
    学習した共通係数 fallback_buy を使う(兄弟ブランド数別。beauty↔appliance で係数を入れ替えても設問 AUC の利得は
    自カテゴリ係数と同等: beauty +0.0050 / 自 +0.0051、appliance +0.0094 / 自 +0.0082)。
  ・弱い兄弟の係数 b_do は全カテゴリ共通(別カテゴリ・別タイプ同士なので製品の好みではなく、その日の回答傾向だけを表す)。

  python session_fix.py fit --params_file blend_params_sty.json      → artifacts/session_fix.json(係数と交差検証の結果)
  blend_sub.py ... --sess session_fix.json                             → テストのブレンド結果に適用
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from data import ART, CFG, question_meta, target_matrices
from picat_stage2 import keep_level

# 学習ブランドの製品タイプ(既定はカテゴリ)。テスト側は test_questions.csv の test_category。
TRAIN_SUBTYPE = {
    "十六茶": "barley_tea", "アサヒ おいしい水": "water", "午後の紅茶 ミルクティー": "black_tea",
    "トランシーノ ホワイトCプレミアム": "beauty_supplement", "ハイチオール ホワイティア プレミアム": "beauty_supplement",
    "資生堂 ザ・コラーゲン": "beauty_supplement", "大正製薬 アルフェ": "beauty_supplement", "明治　アミノコラーゲン": "beauty_supplement",
}
# テスト側の製品タイプの上書き: 同じ調査日・同じ回(PI_02)に、学習ブランドと 1 つの表で聴かれたと判断したブランド。
#   03/03 PI_02 = {アサヒ おいしい水(学習), い・ろ・は・す天然水, サントリー天然水, サントリー天然水きりっと果実, クリスタルガイザー}
#   03/06 PI_02 = {午後の紅茶 ミルクティー(学習), CALPIS濃いめ, ジョージアカフェラテ, 綾鷹濃い抹茶ラテ, カルピスウォーター}
#   03/05 PI_02 = {十六茶(学習), 爽健美茶, やかんの麦茶, グリーンダカラやさしい麦茶} は test_category が同じ barley_tea なので上書き不要。
# 根拠(データの構造): その日・その回の飲料設問はこの組だけで、test_question.csv でも連続して並ぶ(きりっと果実は水 2 つの間)。
#   学習側では、同じ表なら製品が多少違っても同日の連動の上乗せは変わらない(コラーゲン系の表: アルフェとの組 +0.10 / コラーゲン同士 +0.10)。
#   同じ日でも別の表なら小さい(十六茶↔おいしい水 02/06: +0.04。この 2 つは 2 回目では別の日に、それぞれ上の組で聴かれている)。
# SESSION_SETS=0 で無効(水 3 問・麦茶系 3 問だけを強い兄弟にした版 = submission_ens_sty_rfz_ss3.csv の再現用)。
TEST_SUBTYPE = {
    "サントリー天然水きりっと果実": "water",
    "CALPIS濃いめ": "black_tea", "ジョージアカフェラテ": "black_tea", "綾鷹濃い抹茶ラテ": "black_tea", "カルピスウォーター": "black_tea",
}
NBIN = 3            # 兄弟ブランド数の区分: 1 / 2 / 3 以上
MIN_Q = 4           # (カテゴリ, 兄弟数) の学習設問がこれ未満なら、そのカテゴリ全体の係数を使う


def train_table() -> pd.DataFrame:
    m = question_meta().set_index("qid")[["brand_code", "wave", "brand_name", "survey_date", "qtype", "category"]].copy()
    m["subtype"] = [TRAIN_SUBTYPE.get(b, c) for b, c in zip(m.brand_name, m.category)]
    return m


def test_table() -> pd.DataFrame:
    t = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str}).set_index("qid")
    t = t[["brand_code", "wave", "brand_name", "survey_date", "qtype", "train_category", "test_category"]].rename(columns={"train_category": "category"})
    import os
    over = TEST_SUBTYPE if os.environ.get("SESSION_SETS", "1") == "1" else {}
    t["subtype"] = [over.get(b, c) for b, c in zip(t["brand_name"], t["test_category"])]
    return t


def strong_categories(tm: pd.DataFrame) -> set[str]:
    """学習側に「同じ日・同じ製品タイプ・別ブランド」の組があるカテゴリ。"""
    g = tm.groupby(["category", "survey_date", "subtype"])["brand_code"].nunique()
    return set(g[g >= 2].index.get_level_values(0))


def _other_wave(tm: pd.DataFrame) -> dict:
    q_of = {(r.brand_code, int(r.wave)): q for q, r in tm.iterrows()}
    return {q: q_of.get((r.brand_code, 3 - int(r.wave))) for q, r in tm.iterrows()}


def question_features(row, tm: pd.DataFrame, visible: set, yord: pd.DataFrame, strong_cats: set, other: dict) -> tuple[pd.DataFrame, int, int]:
    """1 設問分の (s, dv, do)(index=SampleID、中心化前)と、強い兄弟・弱い兄弟のブランド数。
    row: survey_date, brand_code, subtype, category を持つ。visible: 使ってよい学習設問。"""
    c = tm[(tm.survey_date == row.survey_date) & (tm.brand_code != row.brand_code)]
    c = c.loc[np.array([q in visible for q in c.index], dtype=bool)]
    na = pd.Series(np.nan, index=yord.index)
    if not len(c):
        return pd.DataFrame({"s": na, "dv": na, "do": na}), 0, 0
    # 強い兄弟 = 同じ製品タイプ。カテゴリが strong_cats に入っているかは係数推定側の話で、特徴自体は subtype 一致だけで作る
    # (飲料は学習に同 subtype 同日組が無く strong_cats 外だが、テストの水・麦茶は学習ブランドと同 subtype 同日になる)
    _ = strong_cats  # 呼び出し互換のため受け取る(特徴判定には使わない)
    is_strong = (c.subtype == row.subtype).values
    st, wk = list(c.index[is_strong]), list(c.index[~is_strong])

    def diff(qs):
        ds = [yord[x] - yord[other[x]] for x in qs if other.get(x) in visible]
        return pd.concat(ds, axis=1).mean(1) if ds else na

    s = yord[st].mean(1) if st else na
    return pd.DataFrame({"s": s, "dv": diff(st), "do": diff(wk)}), len(st), len(wk)


def _fit(Z: np.ndarray, y: np.ndarray, off: np.ndarray, l2: float = 1e-3, iters: int = 60) -> np.ndarray:
    """logit(p) = off + a + Z·b の b(ニュートン法、ごく弱い L2。切片 a は罰則なし)。返り値は b のみ。"""
    X = np.column_stack([np.ones(len(Z)), Z]); w = np.zeros(X.shape[1])
    R = l2 * np.eye(X.shape[1]); R[0, 0] = 0.0
    for _ in range(iters):
        p = expit(off + X @ w)
        g = X.T @ (y - p) - R @ w
        H = (X * (p * (1 - p))[:, None]).T @ X + R
        step = np.linalg.solve(H, g); w = w + step
        if np.abs(step).max() < 1e-8:
            break
    return w[1:]


def oof_blend(params_file: str, level: str = "L1") -> pd.DataFrame:
    """現行ブレンドの OOF 予測(blend_sub.py と同じ手順: 設問内相対 logit の加重平均 → 水準 → 再センタリング)。"""
    import fit_blend
    from model_lgb import recenter
    prm = json.loads((ART / params_file).read_text())
    names, rank, w, alpha = prm["configs"], prm["rank_configs"], np.array(prm["weights"], float), prm["alpha"]
    fit_blend.LEVELS = [level]
    bases = fit_blend.base_tables()
    d = fit_blend.load_level(names, level).reset_index(drop=True)
    w = w / w.sum()
    key = d["fold"].astype(str) + "_" + d["qid"].astype(str)
    Z = logit(d[names]); Zc = Z - Z.groupby(key.values).transform("mean")
    z = (Zc.values * w[None, :]).sum(1)
    bn = [n for n in names if n not in rank]; wb = np.array([w[names.index(n)] for n in bn])
    ref = (d[bn].values * wb[None, :]).sum(1) / wb.sum()
    lvl = logit(np.clip(pd.Series(ref).groupby(key.values).transform("mean").values, 1e-4, 1 - 1e-4))
    p = expit(z + lvl); out = np.zeros(len(d))
    for f, g in d.groupby("fold"):
        idx = g.index.values
        out[idx] = recenter(p[idx], g["qid"], bases[(level, f)], alpha, ref=ref[idx])
    return d[["SampleID", "qid", "y", "fold"]].assign(p=out)


def oof_frame(params_file: str, level: str = "L1") -> pd.DataFrame:
    """OOF 予測に兄弟特徴を付ける。兄弟は各 fold の学習側設問だけから取る。"""
    from folds import splits
    tm = train_table(); _, _, yord = target_matrices()
    sc = strong_categories(tm); other = _other_wave(tm)
    D = oof_blend(params_file, level)
    feats, info = [], {}
    for sp in splits(level):
        vis = set(sp.train_qids)
        for q in sp.valid_qids:
            F, n, nw = question_features(tm.loc[q], tm, vis, yord, sc, other)
            F = F.reset_index().rename(columns={F.index.name or "index": "SampleID"}); F["qid"] = q; F["fold"] = sp.fold
            feats.append(F); info[(sp.fold, q)] = (n, nw)
    F = pd.concat(feats, ignore_index=True)
    D = D.merge(F, on=["SampleID", "qid", "fold"], how="left")
    D["key"] = D["fold"].astype(str) + "_" + D["qid"].astype(str)
    D["n"] = [info[(f, q)][0] for f, q in zip(D.fold, D.qid)]; D["nw"] = [info[(f, q)][1] for f, q in zip(D.fold, D.qid)]
    for c in ("s", "dv", "do"):
        D[c + "_z"] = (D[c] - D.groupby("key")[c].transform("mean")).fillna(0.0)
    D["cat"] = D["qid"].map(tm["category"]); D["qt"] = D["qid"].map(tm["qtype"])
    D["l0"] = logit(np.clip(D["p"].values, 1e-5, 1 - 1e-5)); D["qm"] = D.groupby("key")["p"].transform("mean")
    D["nb"] = np.minimum(D["n"], NBIN)
    return D


def estimate(D: pd.DataFrame) -> dict:
    """係数を出す。strong[カテゴリ][兄弟数区分] = (b_s, b_dv)、strong[カテゴリ]["all"] = カテゴリ全体、weak = b_do。
    fallback_buy = 買いたい型(beauty・appliance)の強い兄弟をまとめて出した共通係数(カテゴリ係数が無い buy 設問向け)。"""
    y = D["y"].values.astype(float)
    strong: dict = {}
    for c, g in D[D.n > 0].groupby("cat"):
        strong[c] = {"all": [float(v) for v in _fit(g[["s_z", "dv_z"]].values, g.y.values.astype(float), g.l0.values)], "n_q_all": int(g.key.nunique())}
        for nb, h in g.groupby("nb"):
            if h.key.nunique() >= MIN_Q:
                strong[c][str(int(nb))] = [float(v) for v in _fit(h[["s_z", "dv_z"]].values, h.y.values.astype(float), h.l0.values)]
                strong[c][f"n_q_{int(nb)}"] = int(h.key.nunique())
    wk = (D.nw > 0).values
    weak = float(_fit(D.loc[wk, ["do_z"]].values, y[wk], D.loc[wk, "l0"].values)[0]) if wk.any() else 0.0
    # 買いたい型の共通係数(学習に同 subtype 同日組が無いカテゴリ=飲料のテスト用水・麦茶向け)
    buy_cats = [c for c in ("beauty", "appliance") if c in strong]
    fallback_buy, fallback_by_n = None, {}
    if buy_cats:
        g = D[(D.n > 0) & D.cat.isin(buy_cats)]
        if len(g) and g.key.nunique() >= MIN_Q:
            fallback_buy = [float(v) for v in _fit(g[["s_z", "dv_z"]].values, g.y.values.astype(float), g.l0.values)]
            # 兄弟ブランド数別(s・dv は兄弟の平均なので、兄弟 1 件だと dv の効き方が半分程度になる。カテゴリ別係数と同じ区分にする)
            for nb, h in g.groupby("nb"):
                if h.key.nunique() >= MIN_Q:
                    fallback_by_n[str(int(nb))] = [float(v) for v in _fit(h[["s_z", "dv_z"]].values, h.y.values.astype(float), h.l0.values)]
    return {"strong": strong, "weak": weak, "weak_n_q": int(D.loc[wk, "key"].nunique()),
            "fallback_buy": fallback_buy, "fallback_buy_by_n": fallback_by_n, "fallback_buy_cats": buy_cats}


def strong_coef(coef: dict, cat, n: int):
    """(b_s, b_dv)。カテゴリの係数が無ければ買いたい型の共通係数(兄弟数別があればそれ、無ければ全体)。それも無ければ None。"""
    c = coef["strong"].get(cat)
    if c is None:
        return (coef.get("fallback_buy_by_n") or {}).get(str(min(int(n), NBIN)), coef.get("fallback_buy"))
    return c.get(str(min(int(n), NBIN)), c["all"])


def apply_frame(D: pd.DataFrame, coef: dict) -> np.ndarray:
    """D(l0, key, qm, s_z, dv_z, do_z, n, nw, cat)に係数を当てた確率。強い兄弟があれば強い兄弟の式、無ければ弱い兄弟の式。"""
    add = np.zeros(len(D))
    for (c, n), g in D[D.n > 0].groupby(["cat", "n"]):
        b = strong_coef(coef, c, n)
        if b is not None:
            add[D.index.get_indexer(g.index)] = b[0] * g.s_z.values + b[1] * g.dv_z.values
    wk = ((D.n == 0) & (D.nw > 0)).values
    add[wk] = coef["weak"] * D.loc[wk, "do_z"].values
    out = D["p"].values.astype(float).copy()
    m = add != 0
    if m.any():
        touched = D["key"].isin(D.loc[m, "key"].unique()).values
        out[touched] = keep_level(D.loc[touched, "l0"].values + add[touched], D.loc[touched, "key"].values, D.loc[touched, "qm"].values)
    return out


def fit(params_file: str, out: str, level: str = "L1") -> dict:
    from metric import competition_score, fast_auc
    pd.set_option("display.width", 240)
    D = oof_frame(params_file, level).reset_index(drop=True)
    coef = estimate(D)
    print(f"=== 係数(全 fold、{level} OOF)")
    for c, v in coef["strong"].items():
        print(f"  強い兄弟 {c:15s} 全体 s {v['all'][0]:+.3f} / dv {v['all'][1]:+.3f}({v['n_q_all']} 問)  "
              + "  ".join(f"兄弟 {k} 件: s {v[k][0]:+.3f} / dv {v[k][1]:+.3f}({v['n_q_' + k]} 問)" for k in ("1", "2", "3") if k in v))
    print(f"  弱い兄弟 do {coef['weak']:+.3f}({coef['weak_n_q']} 問)")
    if coef.get("fallback_buy"):
        print(f"  fallback_buy(買いたい型共通 {coef.get('fallback_buy_cats')}): s {coef['fallback_buy'][0]:+.3f} / dv {coef['fallback_buy'][1]:+.3f}  "
              + "  ".join(f"兄弟 {k} 件: s {v[0]:+.3f} / dv {v[1]:+.3f}" for k, v in sorted((coef.get("fallback_buy_by_n") or {}).items())))
    # 交差検証: 他の fold(= 他のブランド)の OOF だけで係数を出して、その fold に当てる
    D["p2"] = D["p"].values
    for f in sorted(D.fold.unique()):
        cf = estimate(D[D.fold != f])
        va = D[D.fold == f]
        D.loc[va.index, "p2"] = apply_frame(va, cf)
    s0 = [competition_score(g, p="p") for _, g in D.groupby("fold")]; s1 = [competition_score(g, p="p2") for _, g in D.groupby("fold")]
    g0, g1 = float(np.mean([s.gmean for s in s0])), float(np.mean([s.gmean for s in s1]))
    du = float(np.mean([s.auc_user for s in s1]) - np.mean([s.auc_user for s in s0])); dq = float(np.mean([s.auc_question for s in s1]) - np.mean([s.auc_question for s in s0]))
    print(f"\n=== {level} perfold gmean(交差検証の補正): {g0:.5f} → {g1:.5f} ({g1 - g0:+.5f})  回答者 AUC {du:+.5f} / 設問 AUC {dq:+.5f}")
    print("fold 別:", [(round(a.gmean, 4), round(b.gmean - a.gmean, 4)) for a, b in zip(s0, s1)])
    rows = []
    for k, h in D.groupby("key"):
        rows.append({"cat": h.cat.iloc[0], "kind": "強" if h.n.iloc[0] > 0 else ("弱" if h.nw.iloc[0] > 0 else "なし"),
                     "a0": fast_auc(h.y.values, h.p.values), "a1": fast_auc(h.y.values, h.p2.values)})
    Q = pd.DataFrame(rows); Q["d"] = Q.a1 - Q.a0
    T = Q.groupby(["kind", "cat"]).agg(設問数=("d", "size"), 補正前=("a0", "mean"), 補正後=("a1", "mean"), 差=("d", "mean"), 上がった割合=("d", lambda x: float((x > 0).mean())))
    print("--- 設問 AUC(兄弟の種類 × カテゴリ)"); print(T.round(4).to_string())
    res = {"coef": coef, "blend_params": params_file, "level": level,
           "oof_gmean_cv": {"before": round(g0, 5), "after": round(g1, 5), "d_user": round(du, 5), "d_question": round(dq, 5)},
           "question_auc_cv": {f"{k[0]}|{k[1]}": {"n": int(r.設問数), "before": round(float(r.補正前), 5), "after": round(float(r.補正後), 5)} for k, r in T.iterrows()},
           "procedure": "現行ブレンドの L1(ブランド抜き)OOF を offset にしたロジスティック回帰で、同じ調査日に聴取された学習ブランドへの回答"
                        "(強い兄弟 = 同じ製品タイプ: その日の回答 s と、その日 − 別の波の差 dv。弱い兄弟 = それ以外: 差 do)の係数を算出。"
                        "強い兄弟はカテゴリ別・兄弟ブランド数別、弱い兄弟は共通。テストでは同じ調査日の学習設問がある設問にだけ足し、設問平均の確率は補正前に戻す"}
    (ART / out).write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print("保存:", ART / out)
    return res


def test_frame(pred: np.ndarray, sample_ids: pd.Series, qids: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """テストのブレンド結果に兄弟特徴を付けた表(apply_frame に渡せる形)と、設問ごとの兄弟の要約。可視 = 学習 188 設問すべて。"""
    tm = train_table(); tt = test_table(); _, _, yord = target_matrices()
    sc = strong_categories(tm); other = _other_wave(tm); vis = set(tm.index)  # sc は question_features 互換のため渡す
    p = np.clip(np.asarray(pred, float), 1e-5, 1 - 1e-5)
    D = pd.DataFrame({"SampleID": sample_ids.values, "qid": qids.values, "p": p})
    feats, info = [], []
    for q in pd.unique(D["qid"]):
        r = tt.loc[q]
        F, n, nw = question_features(r, tm, vis, yord, sc, other)
        if n == 0 and nw == 0:
            continue
        F = F.reset_index().rename(columns={F.index.name or "index": "SampleID"}); F["qid"] = q
        feats.append(F)
        c = tm[(tm.survey_date == r.survey_date) & (tm.brand_code != r.brand_code)]
        st = (c.subtype == r.subtype).values
        info.append({"qid": q, "brand_name": r.brand_name, "survey_date": r.survey_date, "test_category": r.test_category, "n": n, "nw": nw,
                     "強い兄弟": " / ".join(c.brand_name[st]), "弱い兄弟": " / ".join(c.brand_name[~st])})
    D = D.merge(pd.concat(feats, ignore_index=True), on=["SampleID", "qid"], how="left") if feats else D.assign(s=np.nan, dv=np.nan, do=np.nan)
    I = pd.DataFrame(info).set_index("qid") if info else pd.DataFrame(columns=["n", "nw"])
    D["key"] = D["qid"]
    D["n"] = D["qid"].map(I["n"]).fillna(0).astype(int); D["nw"] = D["qid"].map(I["nw"]).fillna(0).astype(int)
    for c in ("s", "dv", "do"):
        D[c + "_z"] = (D[c] - D.groupby("key")[c].transform("mean")).fillna(0.0)
    D["cat"] = D["qid"].map(tt["category"])
    D["l0"] = logit(D["p"].values); D["qm"] = D.groupby("key")["p"].transform("mean")
    return D, I


def apply_test(pred: np.ndarray, sample_ids: pd.Series, qids: pd.Series, sess_file: str) -> np.ndarray:
    """テストのブレンド結果(再センタリング後の確率)に補正を当てる。同じ調査日の学習設問が無い設問の値は変えない。"""
    prm = json.loads((ART / sess_file).read_text()); coef = prm["coef"]
    D, I = test_frame(pred, sample_ids, qids)
    out = apply_frame(D, coef)
    I = I.copy()
    cat_of = D.groupby("qid")["cat"].first()

    def _desc(q, r) -> str:
        if r.n > 0:
            b = strong_coef(coef, cat_of[q], r.n)
            return "なし" if b is None else "s %+.2f / dv %+.2f" % tuple(b)
        return "do %+.2f" % coef["weak"]

    I["係数"] = [_desc(q, r) for q, r in I.iterrows()]
    chg = pd.Series(np.abs(out - D["p"].values) > 1e-12).groupby(D["qid"].values).any()
    print(f"同日兄弟の後段補正(session_fix): 対象 {int(chg.sum())} 問 / {qids.nunique()} 問(強い兄弟 {int((I.n > 0).sum())} 問、弱い兄弟のみ {int(((I.n == 0) & (I.nw > 0)).sum())} 問)")
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60); pd.set_option("display.max_rows", 200)
    print(I[["brand_name", "survey_date", "test_category", "n", "nw", "係数", "強い兄弟"]].to_string())
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit"])
    ap.add_argument("--params_file", default="blend_params_sty.json")
    ap.add_argument("--out", default="session_fix.json")
    ap.add_argument("--level", default="L1")
    a = ap.parse_args()
    fit(a.params_file, a.out, a.level)
