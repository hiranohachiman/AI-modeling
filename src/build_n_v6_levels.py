"""n 系列: m2 の設問内順位はそのまま使い、設問の水準(肯定率)だけを差し替える。

使う推定(どちらも logit 尺度):
  v6   : 共通プロンプトの few-shot LLM 推定(config/llm_rates_v6。テスト側カテゴリを狙った記述なし、Web 検索なし、2 回の平均)
  校正 : brand_features.calibrated_rate(LLM_RATE_COL=llm_rate_ens。学習側の検証と同じ作り方)

役と式(係数はすべて学習 188 問だけで当てはめる。学習側の検証は config/llm_rates_v6/scripts):
  既知役      : アンカー(学習 188 問)に「同じカテゴリ群・同じ設問形・同じ小分類」がある設問。
                水準 = aK + wK * v6 + (1 - wK) * 校正            (ブランド抜き 5 分割の v6 と校正で当てはめ)
  それ以外    : U(カテゴリ群抜き)、V(カテゴリ 1 つ抜き)、S(小分類か設問形だけ抜き)の観測を合わせて当てはめ。
    buy 型以外 : 水準 = aN + wN * v6 + (1 - wN) * 校正
    buy 型     : 水準 = グループ平均(校正) + wW * (v6 のグループ内の差) + (1 - wW) * (校正のグループ内の差)
                 グループ = テストの細かいカテゴリ。学習側では、カテゴリ・小分類の水準は校正のほうが正確で(誤差 0.07〜0.09 対 0.20〜0.34)、
                 グループ内のブランド間の差は v6 のほうが正確(0.15 対 0.175)だった。

公開 LB のスコアや LB 探索の記録は、係数にも役の割り当てにも使っていない。

出力(artifacts/submission_*.csv)。m2 から n1 まで 1 段ずつ差し替えたもの:
  n2_m2rank_v6within       グループ(テストの細かいカテゴリ)の平均は m2 のまま、グループ内の差だけ新しい水準
  n3_m2rank_v6within_kgrp  n2 + 既知役 7 グループの平均も新しい水準
  n4_m2rank_v6_exbuygrp    n3 + buy 型以外の未知 13 グループの平均も新しい水準(m2 のままなのは buy 型の未知 16 グループの平均だけ)
  n1_m2rank_v6lvl          全 138 問を新しい水準へ(m2 の水準は一切使わない)
"""
from __future__ import annotations

import glob
import json
import os
import sys
import warnings

os.environ["CAL_QTYPE_FIX"] = "1"
os.environ["BRAND_ATTR_FILE"] = "brand_attributes_v2.csv"
os.environ["LLM_RATE_COL"] = "llm_rate_ens"
os.environ.pop("BASE_RATE_MODE", None)
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from data import ART, CFG, FILES, question_meta
from model_lgb import base_rates, train_qinfo
from predict_test import to_unit

V6 = CFG / "llm_rates_v6"
BASE_TAG = "m2_w55_3f_u55"

# 既知役として扱うテストの細かいカテゴリ(アンカーに同じ小分類・同じ設問形がある)
#   茶・水      : アンカーに 十六茶、午後の紅茶 ミルクティー、アサヒ おいしい水
#   美容         : アンカーに美容液・ジェル 10 ブランドと、飲む美容・美白内服 5 ブランド
#   銀行         : アンカーに 4 行
# 飲料のうちビール・コーヒー・炭酸・乳酸菌などは、同じ小分類のアンカーが無いので既知役にしない。
# 車種(フィット・リーフ・セレナ)も、アンカーが軽自動車だけなので既知役にしない。
KNOWN_FINE = {"green_tea", "barley_tea", "black_tea", "water", "beauty", "beauty_supplement", "bank"}


def L(p) -> np.ndarray:
    return logit(np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3))


def rm(e) -> float:
    return float(np.sqrt(np.nanmean(np.asarray(e, float) ** 2)))


def fit_conv(v: np.ndarray, c: np.ndarray, y: np.ndarray, intercept: bool = True) -> tuple[float, float]:
    """y ~ 切片 + w*v + (1-w)*c (0 <= w <= 1) の最小二乗。"""
    best = None
    for w1 in np.linspace(0, 1, 1001):
        q = w1 * v + (1 - w1) * c
        ic = (y - q).mean() if intercept else 0.0
        s = ((y - q - ic) ** 2).sum()
        if best is None or s < best[0]:
            best = (s, ic, w1)
    return float(best[1]), float(best[2])


def read_runs(pattern: str) -> pd.Series:
    fs = sorted(glob.glob(str(V6 / pattern)))
    assert fs, pattern
    d = pd.concat([pd.read_csv(f) for f in fs])
    assert d.qid.is_unique and d.rate_pct.between(0.5, 95.0).all()
    return d.set_index("qid").rate_pct


def fit_stack() -> dict:
    """学習 188 問の水準表から係数を当てはめる。"""
    T = pd.read_csv(V6 / "work" / "train_levels.csv").set_index("qid")
    assert len(T) == 188
    aK, wK = fit_conv(T.v6K.values, T.cal_L1.values, T.truth.values)
    obs = []
    for role, v, c in (("U", "v6U", "cal_L2"), ("V", "v6V", "cal_V"), ("S", "v6S", "cal_S")):
        d = T[T[v].notna()]
        obs.append(pd.DataFrame({"role": role, "g": d.fine.values, "v": d[v].values, "c": d[c].values, "y": d.truth.values}))
    O = pd.concat(obs, ignore_index=True)
    aN, wN = fit_conv(O.v.values, O.c.values, O.y.values)
    key = [O.role, O.g]
    dv, dc, dy = (O[k] - O.groupby(key)[k].transform("mean") for k in ("v", "c", "y"))
    _, wW = fit_conv(dv.values, dc.values, dy.values, intercept=False)
    return {"aK": aK, "wK": wK, "aN": aN, "wN": wN, "wW": wW, "n_obs_nonK": int(len(O))}


def shift_to_level(z: np.ndarray, key: np.ndarray, target_logit: pd.Series, iters: int = 60) -> np.ndarray:
    """設問ごとに logit を平行移動して、平均確率を expit(target_logit) に合わせる。クリップしないので設問内の順位は変わらない。"""
    codes, uniq = pd.factorize(key)
    tgt = expit(target_logit.reindex(uniq).values.astype(float))
    n = np.bincount(codes)
    delta = np.zeros(len(uniq))
    for _ in range(iters):
        m = np.bincount(codes, weights=expit(z + delta[codes])) / n
        step = logit(tgt) - logit(np.clip(m, 1e-9, 1 - 1e-9))
        delta += step
        if np.abs(step).max() < 1e-12:
            break
    m = np.bincount(codes, weights=expit(z + delta[codes])) / n
    assert np.abs(m - tgt).max() < 1e-9, np.abs(m - tgt).max()
    return z + delta[codes]


def main() -> None:
    qm = question_meta()
    tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str}).set_index("qid")

    # ---- 係数(学習データだけ)
    P = fit_stack()
    print(f"係数: 既知役 切片 {P['aK']:+.4f} v6 の重み {P['wK']:.3f} | それ以外(buy 型以外) 切片 {P['aN']:+.4f} v6 の重み {P['wN']:.3f} | それ以外(buy 型) グループ内の v6 の重み {P['wW']:.3f}")

    # ---- テストの校正ベース率(学習側と同じ作り方)
    te_q = tq[["wave", "n_choices", "qtype", "train_category", "brand_name", "picat", "scale", "test_category"]].rename(columns={"train_category": "category"})
    _, cal = base_rates(train_qinfo(qm["qid"].tolist()), te_q, True)
    cal = L(cal.reindex(tq.index).values)

    # ---- テストの v6(2 回の平均)と役
    va = read_runs("runs/T*/out_a.csv").reindex(tq.index)
    vb = read_runs("runs_b/T*/out_b.csv").reindex(tq.index)
    assert va.notna().all() and vb.notna().all()
    pairs = set(zip(qm.category, qm.qtype))
    D = pd.DataFrame({"brand": tq.brand_name, "cat": tq.test_category, "qtype": tq.qtype, "v6": (L(va / 100) + L(vb / 100)) / 2, "cal": cal}, index=tq.index)
    D["known"] = D.cat.isin(KNOWN_FINE)
    assert all((c, t) in pairs for c, t in zip(tq.train_category[D.known], tq.qtype[D.known])), "既知役の設問に、学習に無い(カテゴリ群, 設問形)がある"
    D["buy"] = D.qtype == "buy"
    D["role"] = np.where(D.known, "既知役", np.where(D.buy, "他・buy 型", "他・buy 型以外"))
    gm = lambda s: s.groupby(D.cat).transform("mean")
    lvK = P["aK"] + P["wK"] * D.v6 + (1 - P["wK"]) * D.cal
    lvN = P["aN"] + P["wN"] * D.v6 + (1 - P["wN"]) * D.cal
    lvB = gm(D.cal) + P["wW"] * (D.v6 - gm(D.v6)) + (1 - P["wW"]) * (D.cal - gm(D.cal))
    D["n1"] = np.where(D.known, lvK, np.where(D.buy, lvB, lvN))

    # ---- 土台(m2)の予測。提出 CSV の target は設問内で値がすべて異なるので、順位はこちらから復元する
    tp = pd.read_parquet(ART / f"testpred_{BASE_TAG}.parquet")
    sub = pd.read_csv(ART / f"submission_{BASE_TAG}.csv")
    sample = pd.read_csv(FILES["sample"])
    assert len(tp) == len(sub) == len(sample) == 344172
    assert (tp.RowID.values == sample.RowID.values).all() and (sub.RowID.values == sample.RowID.values).all()
    lo, hi = float(tp.pred.min()), float(tp.pred.max())
    p0 = lo + sub.target.values.astype(float) * (hi - lo)
    assert np.abs(p0 - tp.pred.values.astype(float)).max() < 1e-6
    z0 = logit(p0)
    key = tp.qid.values
    D["m2"] = L(pd.Series(p0).groupby(key).mean().reindex(D.index).values)
    D["d"] = D.n1 - D.m2
    # m2 から n1 まで、1 段ずつ差し替える。全体の高さ(全設問に共通の平行移動。順位には影響しない)は m2 にそろえる
    off = float(D.d.mean())
    within = D.n1 - gm(D.n1)
    g_new, g_old = gm(D.n1) - off, gm(D.m2)
    D["n2"] = g_old + within                                              # グループ内の差だけ新しい水準
    D["n3"] = np.where(D.known, g_new, g_old) + within                    # + 既知役のグループ平均
    D["n4"] = np.where(D.known | ~D.buy, g_new, g_old) + within           # + buy 型以外のグループ平均(残りは buy 型の未知グループの平均だけ)
    assert np.allclose(g_new + within, D.n1 - off)
    print("役: " + " / ".join(f"{k} {v} 問" for k, v in D.role.value_counts().items()))
    print(f"新しい水準 − m2 の水準 (logit): 全体 平均 {D.d.mean():+.4f} RMS {rm(D.d):.4f} | グループ平均の差 RMS {rm(gm(D.d) - D.d.mean()):.4f} | グループ内の差 RMS {rm(D.d - gm(D.d)):.4f}")
    for r, g in D.groupby("role"):
        print(f"  {r}: 平均 {g.d.mean():+.4f} RMS {rm(g.d):.4f}")

    variants = {"n1_m2rank_v6lvl": D.n1, "n2_m2rank_v6within": D.n2, "n3_m2rank_v6within_kgrp": D.n3, "n4_m2rank_v6_exbuygrp": D.n4}
    order0 = pd.Series(p0).groupby(key).rank(method="first").values
    for tag, lvl in variants.items():
        z = shift_to_level(z0, key, lvl)
        pred = expit(z)
        # 検査: 行数・並び・値域・設問内の順位が土台と同じ
        assert np.isfinite(pred).all() and pred.min() > 0 and pred.max() < 1
        assert (pd.Series(pred).groupby(key).rank(method="first").values == order0).all(), "設問内の順位が変わった"
        t = to_unit(pred)
        assert np.isfinite(t).all() and t.min() >= 0.0 and t.max() <= 1.0
        q_min = int(pd.Series(t).groupby(key).nunique().min())
        u_min = int(pd.Series(t).groupby(tp.SampleID.values).nunique().min())
        assert q_min == 2494, q_min
        pd.DataFrame({"RowID": tp.RowID, "SampleID": tp.SampleID, "qid": tp.qid, "pred": pred.astype(np.float32)}).to_parquet(ART / f"testpred_{tag}.parquet", index=False)
        pd.DataFrame({"RowID": tp.RowID, "target": t}).to_csv(ART / f"submission_{tag}.csv", index=False)
        chk = pd.read_csv(ART / f"submission_{tag}.csv")
        assert len(chk) == 344172 and (chk.RowID.values == sample.RowID.values).all() and chk.target.between(0, 1).all()
        rho = np.corrcoef(pd.Series(chk.target.values).rank().values, pd.Series(sub.target.values).rank().values)[0, 1]
        print(f"  PASS & SAVED -> submission_{tag}.csv | m2 との水準差 RMS {rm(lvl - D.m2 - (lvl - D.m2).mean()):.4f} (全体の平行移動を除く) | 平均 {pred.mean():.4f} | m2 との全体順位相関 {rho:.4f} | 回答者内の一意値 最小 {u_min}/138 設問内 {q_min}/2494")

    D.to_csv(V6 / "work" / "test_levels_n.csv")
    json.dump(P, open(V6 / "work" / "stack_params_n.json", "w"), indent=1)
    g = D.groupby(["role", "cat"]).agg(n=("n1", "size"), v6=("v6", lambda s: expit(s).mean() * 100), cal=("cal", lambda s: expit(s).mean() * 100), n1=("n1", lambda s: expit(s).mean() * 100), m2=("m2", lambda s: expit(s).mean() * 100), d=("d", "mean"))
    print(g.round(2).to_string())


if __name__ == "__main__":
    sys.exit(main())
