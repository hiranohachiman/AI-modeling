"""後段補正: テスト設問の会社と同一の学習ブランドへの PS(認知・好感度など)で、設問内の並びを補正する。

  対象は「テストのブランド名が学習ブランド名と一致(または会社名一致)し、学習側に PS 列がある設問」だけ。
  現状の対応(名前の完全一致で機械的に決めたもの):
    ・三井不動産(favor) ← PS_01/02_B00001442(三井不動産_企業認知の好感度、5 段階)
    ・トヨタ自動車(favor) ← PS_01/02_B00005849(トヨタの所有・認知、7 段階)

  係数は学習データだけから算出する(規定: 後処理のパラメータは学習データから算出したものに限る):
    学習の favor 型設問(生命保険 5 社・自動車保険 3 社 × 2 回 = 16 問)で、同じブランドの PS を現行ブレンドの L1 OOF を
    offset にしたロジスティック回帰にかける。PS は符号反転(大きいほど前向き)して設問内で標準化する。
    テストの PS は対象設問とは別の調査日に聴取されたものなので、学習側でも「もう一方の回(約 1 か月違い)の PS」だけを使う。
    同じ回の PS は PI と同じ配信回で聴かれていて連動が強く(係数 1.20)、それを混ぜると係数が過大になる(別の回だけなら 0.72)。
  適用時は、学習側 2 回分の PS の平均(どちらも対象設問とは別の日)を設問内で標準化して足し、設問平均の確率を補正前に戻す。

  python same_brand_ps.py fit --params_file blend_params_sty.json  → artifacts/same_brand_ps.json
  python same_brand_ps.py apply --sub submission_ens_sty_rfz_ss.csv --out submission_ens_sty_rfz_ss_ps.csv
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import logit

from data import ART, ROOT, load_main, question_meta
from picat_stage2 import keep_level

# テスト qid → 学習 brand_code。名前一致で機械的に決めた対応のみ。
PAIRS = [
    {"test_qid": "PI_01_B00003481", "train_brand": "B00001442", "name": "三井不動産", "group": "favor"},
    {"test_qid": "PI_01_B00003483", "train_brand": "B00005849", "name": "トヨタ自動車", "group": "favor"},
]

# v2 拡張ペア(全て学習データの OOF CV で設問 AUC 上昇を確認した 3 グループのみ)
PAIRS_V2 = PAIRS + [
    {"test_qid": "PI_01_B00003552", "train_brand": "B00005851", "name": "フィット←ホンダ", "group": "maker_car"},
    {"test_qid": "PI_01_B00003529", "train_brand": "B00005850", "name": "リーフ←日産", "group": "maker_car"},
    {"test_qid": "PI_01_B00004168", "train_brand": "B00005850", "name": "セレナ←日産", "group": "maker_car"},
    {"test_qid": "PI_02_B00005857", "train_brand": "B00005572", "name": "プリオール←美リフトゲル", "group": "series_buy"},
    {"test_qid": "PI_02_B00005872", "train_brand": "B00005869", "name": "ONEBYKOSEマスク←美容液", "group": "series_buy"},
    {"test_qid": "PI_02_B00005317", "train_brand": "B00004991,B00004995", "name": "トランシーノEX←学習2品", "group": "series_buy"},
    {"test_qid": "PI_02_B00005868", "train_brand": "B00004991,B00004995", "name": "トランシーノマスク←学習2品", "group": "series_buy"},
    {"test_qid": "PI_01_B00005391", "train_brand": "B00003557", "name": "午後の紅茶シリーズ←ミルクティー", "group": "series_buy"},
]


def _ps(main: pd.DataFrame, brand: str, wave: int, sids) -> np.ndarray:
    """PS_{wave}_{brand} を符号反転して返す(元は 1 が最も前向きなので、大きいほど前向きにする)。列が無ければ NaN。"""
    c = f"PS_{int(wave):02d}_{brand}"
    if c not in main.columns:
        return np.full(len(sids), np.nan)
    return -pd.to_numeric(main[c].reindex(sids), errors="coerce").values.astype(float)


def _ps_multi(main: pd.DataFrame, brands_csv: str, sids) -> np.ndarray:
    """カンマ区切りの学習 brand_code 群の 2 波分 PS 平均(符号反転)。"""
    arrs = [_ps(main, b.strip(), w, sids) for b in brands_csv.split(",") for w in (1, 2)]
    M = np.vstack(arrs)
    with np.errstate(all="ignore"):
        return np.nanmean(M, axis=0)


def _zscore(x: np.ndarray, key: np.ndarray) -> np.ndarray:
    """設問内で標準化。欠損と分散 0 は 0(補正なし)。"""
    s = pd.Series(x)
    g = s.groupby(key)
    z = (s - g.transform("mean")) / g.transform("std").replace(0, np.nan)
    return z.fillna(0.0).values


def favor_frame(params_file: str, level: str = "L1") -> pd.DataFrame:
    """学習の favor 型設問の OOF 予測に、同じブランドの PS(同じ回 x_same / もう一方の回 x_other)を付けた表。"""
    import session_fix as SF
    main = load_main().set_index("SampleID")
    meta = question_meta().set_index("qid")
    D = SF.oof_blend(params_file, level).reset_index(drop=True)
    D["qt"] = D.qid.map(meta.qtype); D["brand"] = D.qid.map(meta.brand_code); D["wave"] = D.qid.map(meta.wave).astype(int)
    D["key"] = D.fold.astype(str) + "_" + D.qid
    D["l0"] = logit(np.clip(D.p.values, 1e-5, 1 - 1e-5))
    D["qm"] = D.groupby("key").p.transform("mean")
    F = D[D.qt == "favor"].copy().reset_index(drop=True)
    xs, xo = np.full(len(F), np.nan), np.full(len(F), np.nan)
    for (b, w), idx in F.groupby(["brand", "wave"]).groups.items():
        rows = np.asarray(idx); sid = F.SampleID.values[rows]
        xs[rows] = _ps(main, b, w, sid); xo[rows] = _ps(main, b, 3 - w, sid)
    F["x_same"], F["x_other"] = xs, xo
    return F


def _fit_cv(F: pd.DataFrame, col: str) -> dict:
    """列 col の係数(全 fold)と、fold 抜きで当てたときの設問 AUC の変化。"""
    import session_fix as SF
    from metric import fast_auc
    g = F[F[col].notna()].copy()
    g["xz"] = _zscore(g[col].values, g.key.values)
    b = float(SF._fit(g[["xz"]].values, g.y.values.astype(float), g.l0.values)[0])
    g["p2"] = g.p.values
    for f in sorted(g.fold.unique()):
        tr = g[g.fold != f]; va = (g.fold == f).values
        if va.sum() == 0 or tr.key.nunique() < 2:
            continue
        bf = float(SF._fit(tr[["xz"]].values, tr.y.values.astype(float), tr.l0.values)[0])
        g.loc[va, "p2"] = keep_level(g.l0.values[va] + bf * g.xz.values[va], g.key.values[va], g.qm.values[va])
    qa = g.groupby("key")[["y", "p", "p2"]].apply(lambda h: pd.Series({"a0": fast_auc(h.y.values, h.p.values), "a1": fast_auc(h.y.values, h.p2.values)}))
    return {"b": round(b, 5), "n_q": int(len(qa)), "q_auc_before": round(float(qa.a0.mean()), 5), "q_auc_after_cv": round(float(qa.a1.mean()), 5),
            "n_q_up": int((qa.a1 > qa.a0).sum())}


def _fit_custom_pairs(D: pd.DataFrame, main: pd.DataFrame, pair_defs: list[tuple[str, str]]) -> dict:
    """学習設問 (target_qid, train_brands_csv) のリストから offset ロジスティック回帰の係数と LOO 設問 AUC を算出。"""
    import session_fix as SF
    from metric import fast_auc
    rows = []
    for tq, bcsv in pair_defs:
        sub = D[D.qid == tq].copy()
        if not len(sub):
            continue
        x = _ps_multi(main, bcsv, sub.SampleID.values)
        m = np.isfinite(x)
        if m.sum() < 100:
            continue
        sub["xz"] = _zscore(x, sub.key.values)
        rows.append(sub)
    G = pd.concat(rows, ignore_index=True)
    b = float(SF._fit(G[["xz"]].values, G.y.values.astype(float), G.l0.values)[0])
    G["p2"] = G.p.values
    for q in sorted(G.qid.unique()):
        tr = G[G.qid != q]; va = (G.qid == q).values
        if va.sum() == 0 or tr.qid.nunique() < 1:
            continue
        bf = float(SF._fit(tr[["xz"]].values, tr.y.values.astype(float), tr.l0.values)[0])
        G.loc[va, "p2"] = keep_level(G.l0.values[va] + bf * G.xz.values[va], G.key.values[va], G.qm.values[va])
    qa = G.groupby("key")[["y", "p", "p2"]].apply(lambda h: pd.Series({"a0": fast_auc(h.y.values, h.p.values), "a1": fast_auc(h.y.values, h.p2.values)}))
    return {"b": round(b, 5), "n_q": int(len(qa)), "q_auc_before": round(float(qa.a0.mean()), 5),
            "q_auc_after_cv": round(float(qa.a1.mean()), 5), "n_q_up": int((qa.a1 > qa.a0).sum())}


def fit(params_file: str, out: str, level: str = "L1", v2: bool = False) -> dict:
    """学習 OOF を offset にしたロジスティック回帰で同社/親メーカー/同シリーズ PS の係数を算出する。"""
    import session_fix as SF
    F = favor_frame(params_file, level)
    other, same = _fit_cv(F, "x_other"), _fit_cv(F, "x_same")
    res = {
        "b_favor": other["b"],
        "pairs": PAIRS_V2 if v2 else PAIRS,
        "blend_params": params_file,
        "level": level,
        "cv_other_wave": other,
        "ref_same_wave": same,
        "procedure": "学習の favor 型設問で、同じブランドの『もう一方の回(別の調査日)』の PS(符号反転・設問内標準化)を"
                     "現行ブレンド L1 OOF の offset にしたロジスティック回帰。v2 では親メーカーPS→車種PI(N BOX←ホンダ)と"
                     "同シリーズ別商品PS→美容PI(トランシーノ2品間)の係数も同様に学習OOFから算出し、計10問に適用する。",
    }
    if v2:
        main = load_main().set_index("SampleID")
        D = SF.oof_blend(params_file, level).reset_index(drop=True)
        D["key"] = D.fold.astype(str) + "_" + D.qid
        D["l0"] = logit(np.clip(D.p.values, 1e-5, 1 - 1e-5))
        D["qm"] = D.groupby("key").p.transform("mean")
        mc = _fit_custom_pairs(D, main, [("PI_01_B00003526", "B00005851"), ("PI_02_B00003526", "B00005851")])
        sb = _fit_custom_pairs(D, main, [
            ("PI_01_B00004991", "B00004995"), ("PI_02_B00004991", "B00004995"),
            ("PI_01_B00004995", "B00004991"), ("PI_02_B00004995", "B00004991"),
        ])
        res["b_by_group"] = {"favor": other["b"], "maker_car": mc["b"], "series_buy": sb["b"]}
        res["cv_maker_car"] = mc
        res["cv_series_buy"] = sb
        print(f"b_maker_car = {mc['b']:.3f}  設問AUC {mc['q_auc_before']:.4f} → {mc['q_auc_after_cv']:.4f} ({mc['n_q_up']}/{mc['n_q']})")
        print(f"b_series_buy= {sb['b']:.3f}  設問AUC {sb['q_auc_before']:.4f} → {sb['q_auc_after_cv']:.4f} ({sb['n_q_up']}/{sb['n_q']})")
    (ART / out).write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"b_favor(別の回の PS)= {other['b']:.3f}  設問 AUC {other['q_auc_before']:.4f} → {other['q_auc_after_cv']:.4f}"
          f"({other['n_q_up']}/{other['n_q']} 問で上昇)   参考: 同じ回の PS だと b = {same['b']:.3f}")
    print("保存:", ART / out)
    return res


def apply_to_pred(pred: np.ndarray, sample_ids: pd.Series, qids: pd.Series, prm_file: str) -> np.ndarray:
    """テスト予測に同社 PS 補正を当てる。対象外の設問は変えない。対象設問の平均確率は補正前に戻す。"""
    prm = json.loads((ART / prm_file).read_text())
    b_map = prm.get("b_by_group", {"favor": float(prm["b_favor"])})
    main = load_main().set_index("SampleID")
    out = np.asarray(pred, float).copy()
    p = np.clip(out, 1e-5, 1 - 1e-5)
    n_touch = 0
    for pair in prm["pairs"]:
        qid = pair["test_qid"]
        m = (qids.values == qid)
        if not m.any():
            continue
        grp = pair.get("group", "favor")
        b = float(b_map[grp])
        sids = sample_ids.values[m]
        x = _ps_multi(main, pair["train_brand"], sids)
        key = np.array([qid] * int(m.sum()))
        xz = _zscore(x, key)
        qm = np.full(int(m.sum()), p[m].mean())
        out[m] = keep_level(logit(p[m]) + b * xz, key, qm)
        n_touch += 1
        rho = pd.Series(p[m]).corr(pd.Series(out[m]), method="spearman")
        print(f"  同社PS補正[{grp}]: {pair['name']}({qid}) ← {pair['train_brand']}  b={b:+.3f}  PS有効={int(np.isfinite(x).sum())}/{len(x)}"
              f"  設問平均 {p[m].mean():.4f} → {out[m].mean():.4f}  補正前後の順位相関 {rho:.4f}")
    print(f"同社PS後段補正(same_brand_ps): 対象 {n_touch} 問")
    return out


def apply_submission(sub_name: str, out_name: str, prm_file: str) -> None:
    sub = pd.read_csv(ART / sub_name)
    tt = pd.read_csv(ROOT / "test.csv", usecols=["RowID", "SampleID", "QuestionID"])
    assert len(sub) == len(tt) and (sub["RowID"].values == tt["RowID"].values).all()
    pred = apply_to_pred(sub["target"].values, tt["SampleID"], tt["QuestionID"], prm_file)
    out = sub.copy()
    out["target"] = pred
    path = ART / out_name
    out.to_csv(path, index=False)
    d = np.abs(out["target"].values - sub["target"].values)
    print(f"出力: {path}  変化行={(d > 1e-12).mean():.4f}  mean|Δ|={d[d > 1e-12].mean():.5f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "apply"])
    ap.add_argument("--params_file", default="blend_params_sty.json")
    ap.add_argument("--out_prm", default="same_brand_ps.json")
    ap.add_argument("--sub", default="submission_ens_sty_rfz_ss.csv")
    ap.add_argument("--out", default="submission_ens_sty_rfz_ss_ps.csv")
    ap.add_argument("--level", default="L1")
    ap.add_argument("--v2", action="store_true")
    a = ap.parse_args()
    if a.cmd == "fit":
        fit(a.params_file, a.out_prm, a.level, v2=a.v2)
    else:
        apply_submission(a.sub, a.out, a.out_prm)
