"""後段補正: 回答者ごとの「全体的な高さ」を、プロファイルから予測した値へ γ だけ寄せる。

    u_i  = ブレンド予測の設問内相対 logit を、回答者 i の全設問で平均したもの(その回答者が全体にどれだけ高く予測されているか)
    hu_i = u_i を個票プロファイル(ブランド設問以外の全項目)から当てた値(回答者 5 分割の交差当てはめ、LightGBM)
    logit(p'_ij) = logit(p_ij) + γ·(hu_i − u_i)     → その後、設問ごとの平均確率を補正前に戻す

  回答者ごとに全設問へ同じ量を足すだけなので、回答者内の並び(回答者別 AUC)は変わらない。変わるのは設問内の並び(設問別 AUC)。
  補正の計算には目的変数を使わない(u も hu も予測値とプロファイルだけから作る)ので、テストでもそのまま計算できる。

背景: 回答者の高さ u は主に「学習ブランドへの回答の yes 率」から来ている。そのうちカテゴリ別の購入意向・購入頻度など
  プロファイルで説明できる部分は新しいカテゴリにもよく当てはまるが、説明できない部分(特定のブランド表での答え方の癖)は
  新しいカテゴリでは当てはまりが弱い。学習データの 3 種類の検証で、γ = 0.2 のとき
    混在検証 LM +0.0008 / カテゴリ抜き L2 +0.0010 / ブランド抜き L1 +0.0002(設問別 AUC は +0.0016 / +0.0023 / +0.0002)。

γ は学習データだけから算出する(規定: 後処理のパラメータは学習データから算出したものに限る):
  現行ブレンドの交差検証予測(LM・L2・L1)に補正を当て、3 つの検証の「fold 平均 gmean の改善」の平均が最大になる γ を 0.05 刻みで選ぶ。

  python resp_level.py fit --params_file blend_params_sty.json      → artifacts/resp_level.json
  blend_sub.py ... --resp resp_level.json                           → テストのブレンド結果に適用(同日兄弟の補正の後)
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from data import ART
from picat_stage2 import keep_level

GRID = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4)
LGB_PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=40, colsample_bytree=0.3, subsample=0.8,
                  subsample_freq=1, reg_lambda=10.0, verbose=-1, n_jobs=4, random_state=0)


def user_level(z: np.ndarray, key: np.ndarray, sid: np.ndarray) -> pd.Series:
    """u_i: 設問内相対 logit の回答者平均(index = SampleID)。"""
    rel = z - pd.Series(z).groupby(key).transform("mean").values
    return pd.Series(rel).groupby(sid).mean()


def profile_fit(u: pd.Series) -> pd.Series:
    """u(index = SampleID)をプロファイル全項目から当てた値。回答者 5 分割の交差当てはめ(分割は SampleID 昇順に固定乱数)。"""
    import lightgbm as lgb
    from features import static_user_features
    S = static_user_features(); S = S.loc[:, S.nunique() > 1]
    u = u.sort_index()
    X = S.reindex(u.index); k = np.random.RandomState(0).permutation(len(u)) % 5; h = np.zeros(len(u))
    for j in range(5):
        m = lgb.LGBMRegressor(**LGB_PARAMS).fit(X[k != j], u.values[k != j]); h[k == j] = m.predict(X[k == j])
    return pd.Series(h, index=u.index)


def shift(p: np.ndarray, sid: np.ndarray, key: np.ndarray) -> np.ndarray:
    """行ごとの (hu_i − u_i)。p: 確率、sid: 回答者、key: 設問(検証では fold_qid)。"""
    z = logit(np.clip(np.asarray(p, float), 1e-5, 1 - 1e-5))
    u = user_level(z, key, sid); hu = profile_fit(u)
    return (hu - u).reindex(sid).values


def apply(p: np.ndarray, sid: np.ndarray, key: np.ndarray, gamma: float, d: np.ndarray | None = None) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-5, 1 - 1e-5)
    if gamma == 0:
        return p
    d = shift(p, sid, key) if d is None else d
    qm = pd.Series(p).groupby(key).transform("mean").values
    return keep_level(logit(p) + gamma * d, key, qm)


def lm_blend(params_file: str) -> pd.DataFrame:
    """混在検証 LM での現行ブレンドの交差検証予測(blend_sub.py と同じ手順。構成は params の test_tags、OOF は artifacts/oof/lm_{tag}__LM.parquet)。"""
    import fit_blend
    from model_lgb import recenter
    prm = json.loads((ART / params_file).read_text())
    tags, w, alpha = prm["test_tags"], np.array(prm["weights"], float), prm["alpha"]
    rank = [tags[prm["configs"].index(c)] for c in prm["rank_configs"]]
    fit_blend.LEVELS = ["LM"]; bases = fit_blend.base_tables()
    frame, z, raws = None, 0.0, []
    for t, wt in zip(tags, w / w.sum()):
        d = pd.read_parquet(ART / "oof" / f"lm_{t}__LM.parquet")
        if frame is None:
            frame = d[["SampleID", "qid", "y", "fold"]].sort_values(["fold", "qid", "SampleID"]).reset_index(drop=True)
        d = frame[["SampleID", "qid"]].merge(d, on=["SampleID", "qid"], how="left")
        assert not d["pred"].isna().any(), t
        zz = logit(np.clip(d["pred"].values.astype(float), 1e-4, 1 - 1e-4))
        z = z + wt * (zz - pd.Series(zz).groupby(frame["qid"].values).transform("mean").values)
        if t not in rank and t.startswith("hp_bin_") and t.endswith("_sty"):      # 水準の参照 = 二値 LGB(sty)3 本の再センタリング前の確率
            raws.append(np.clip(d["raw"].values.astype(float), 1e-4, 1 - 1e-4))
    assert len(raws) == 3, len(raws)
    ref = np.mean(raws, axis=0)
    lvl = logit(np.clip(pd.Series(ref).groupby(frame["qid"].values).transform("mean").values, 1e-4, 1 - 1e-4))
    p = expit(z + lvl); out = np.zeros(len(frame))
    for k, g in frame.groupby("fold"):
        idx = g.index.values
        out[idx] = recenter(p[idx], g["qid"], bases[("LM", k)], alpha, ref=ref[idx])
    return frame.assign(p=out)


def cv_table(D: pd.DataFrame) -> pd.DataFrame:
    """D(SampleID, qid, y, fold, p)に各 γ を当てたときの fold 別 gmean・回答者 AUC・設問 AUC。"""
    from metric import competition_score
    D = D.reset_index(drop=True)
    key = (D["fold"].astype(str) + "_" + D["qid"]).values
    d = np.zeros(len(D))
    for _, g in D.groupby("fold"):                          # fold ごとに「その fold の検証設問」を 1 つのテスト集合とみなして u, hu を作る
        idx = g.index.values
        d[idx] = shift(D["p"].values[idx], D["SampleID"].values[idx], key[idx])
    rows = []
    for gam in GRID:
        p2 = apply(D["p"].values, D["SampleID"].values, key, gam, d)
        for f, g in D.assign(pred=p2).groupby("fold"):
            s = competition_score(g)
            rows.append({"gamma": gam, "fold": int(f), "gmean": s.gmean, "user": s.auc_user, "question": s.auc_question})
    return pd.DataFrame(rows)


def fit(params_file: str, out: str) -> dict:
    import session_fix as SF
    res, gains = {}, {}
    for lv in ("LM", "L2", "L1"):
        D = lm_blend(params_file) if lv == "LM" else SF.oof_blend(params_file, lv)
        T = cv_table(D).groupby("gamma")[["gmean", "user", "question"]].mean()
        gains[lv] = T["gmean"] - T.loc[0.0, "gmean"]
        res[lv] = {str(g): {"gmean": round(float(r.gmean), 5), "d_gmean": round(float(r.gmean - T.loc[0.0, "gmean"]), 5),
                            "d_question": round(float(r.question - T.loc[0.0, "question"]), 5)} for g, r in T.iterrows()}
        print(f"=== {lv}: " + "  ".join(f"γ={g}: {(T.loc[g, 'gmean'] - T.loc[0.0, 'gmean']) * 1e4:+.1f}" for g in GRID) + "  (gmean の差 ×1e-4)", flush=True)
    mean_gain = pd.concat(gains, axis=1).mean(axis=1)
    gamma = float(mean_gain.idxmax())
    out_d = {"gamma": gamma, "mean_gain": {str(g): round(float(v), 6) for g, v in mean_gain.items()}, "cv": res, "blend_params": params_file,
             "procedure": "現行ブレンドの交差検証予測(混在検証 LM・カテゴリ抜き L2・ブランド抜き L1)に補正を当て、3 つの検証の fold 平均 gmean の改善の平均が最大の γ を"
                          " 0.05 刻みの格子から選ぶ。補正 = 回答者の全体的な高さ u を、プロファイルから交差当てはめで予測した hu へ γ だけ寄せる(目的変数は使わない)。"}
    (ART / out).write_text(json.dumps(out_d, ensure_ascii=False, indent=2))
    print(f"γ = {gamma}(3 検証の平均の改善 {mean_gain.max() * 1e4:+.1f} ×1e-4)  保存: {ART / out}")
    return out_d


def apply_test(pred: np.ndarray, sample_ids: pd.Series, qids: pd.Series, resp_file: str) -> np.ndarray:
    gamma = float(json.loads((ART / resp_file).read_text())["gamma"])
    p = np.clip(np.asarray(pred, float), 1e-5, 1 - 1e-5)
    d = shift(p, sample_ids.values, qids.values)
    out = apply(p, sample_ids.values, qids.values, gamma, d)
    print(f"回答者の高さの補正(resp_level): γ = {gamma}  (hu − u) の SD {np.std(d):.3f}  補正量の SD(logit){gamma * np.std(d):.3f}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit"])
    ap.add_argument("--params_file", default="blend_params_sty.json")
    ap.add_argument("--out", default="resp_level.json")
    a = ap.parse_args()
    fit(a.params_file, a.out)
