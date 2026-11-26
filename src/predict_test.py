"""本番予測: 学習188設問すべてで学習し、test.csv の 344,172 行を予測して提出ファイルを書く。

  python predict_test.py --version v2 --augment_xcat --target bin --seeds 3 --tag lgb_v2_xcat_bin
  python predict_test.py --version v1                                    # 旧構成

出力は sample_submission.csv と同じ RowID 順・列名(RowID, target)。target は [0,1] に単調写像。
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from scipy.special import expit

import model_lgb
from data import ART, CFG, FILES, question_meta
from model_lgb import PARAMS, _set_categories, assemble, base_rates, build_train, fit, fix_rel_reference, recenter


def to_unit(p: np.ndarray) -> np.ndarray:
    """単調変換で [0,1] に収める(順位は一切変えない)。"""
    p = np.asarray(p, dtype=float)
    lo, hi = p.min(), p.max()
    return (p - lo) / (hi - lo) if hi > lo else np.full_like(p, 0.5)


def main(seeds: int, use_affinity: bool, use_brand: bool, augment_xcat: bool, target: str, tag: str,
         extras: tuple[str, ...] = (), params: dict | None = None, recenter_alpha: float = 0.0) -> None:
    meta = question_meta()
    all_qids = meta["qid"].tolist()
    tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str})
    test = pd.read_csv(FILES["test"]).rename(columns={"QuestionID": "qid"})
    sample = pd.read_csv(FILES["sample"])
    assert (test["RowID"].values == sample["RowID"].values).all(), "test と sample_submission の行順が違う"

    # 学習側: 全188設問(CV と同じ手順)
    Xtr, tr, tr_q = build_train(all_qids, use_affinity, use_brand, augment_xcat, extras=extras)

    # テスト側: 設問情報を学習側と同じ列構成にする(category は学習語彙へ対応させた train_category)
    te_q = tq.set_index("qid")[["wave", "n_choices", "qtype", "train_category", "brand_name", "picat", "scale", "test_category"]].rename(
        columns={"train_category": "category"})      # test_category は indiv(回答者×未知カテゴリ)特徴の対応に使う
    _, base_te = base_rates(tr_q, te_q, use_brand)
    Xte = assemble(test[["SampleID", "qid"]], te_q, all_qids, use_affinity, base_te, use_brand, tr_q, extras=extras)
    Xte_cur = None
    if "relfix" in extras:          # *_rel の基準をテスト 138 問ではなく学習設問集合での回答者平均に固定(CV と同じ)
        if os.environ.get("RELFIX_SAVE_CUR"):   # 比較用: 同じ学習済みモデルで従来基準(テスト 138 問)の予測も testpred_{tag}__cur に保存
            Xte_cur = Xte
        Xte = fix_rel_reference(Xte, Xtr, len(Xtr) // 2 if augment_xcat else len(Xtr))

    qtypes = sorted(meta["qtype"].unique())
    cats = sorted(meta["category"].dropna().unique())
    for X in (Xtr, Xte) + (() if Xte_cur is None else (Xte_cur,)):
        _set_categories(X, qtypes, cats)
    assert list(Xtr.columns) == list(Xte.columns), "学習とテストで列がずれている"

    p = {**PARAMS, **(params or {})}
    if target == "bin":
        p["objective"] = "binary"
    if target == "rank":
        p["objective"] = "lambdarank"
    y = tr["y_ord"].values if target == "ord" else tr["y"].values
    preds = np.zeros(len(Xte)); preds_cur = np.zeros(len(Xte))
    for s in range(seeds):
        model, feats = fit(Xtr, y, {**p, "seed": s})
        pr = model.predict_proba(Xte[feats])[:, 1] if target == "bin" else model.predict(Xte[feats])
        if target == "rank":
            pr = expit(pr)          # ランクスコアは logit 相当とみなして確率スケールへ
        preds += pr / seeds
        if Xte_cur is not None:
            prc = model.predict_proba(Xte_cur[feats])[:, 1] if target == "bin" else model.predict(Xte_cur[feats])
            preds_cur += (expit(prc) if target == "rank" else prc) / seeds
        print(f"seed {s} done", flush=True)
    if Xte_cur is not None:
        pd.DataFrame({"RowID": test["RowID"], "SampleID": test["SampleID"], "qid": test["qid"], "pred": preds_cur}).to_parquet(ART / f"testpred_{tag}__cur.parquet")
    if target in ("bin", "rank") and recenter_alpha > 0:
        preds = recenter(preds, test["qid"], base_te, recenter_alpha)

    sub = pd.DataFrame({"RowID": test["RowID"], "target": to_unit(preds)})
    out = ART / f"submission_{tag}.csv"
    if not os.environ.get("PT_NO_SUB"):     # ブレンド用の構成別予測だけ欲しいとき(PT_NO_SUB=1)は構成別の提出 CSV(15MB)を書かない
        sub.to_csv(out, index=False)
    # 生の予測確率も保存(複数構成のランク平均 blend_sub.py 用)
    pd.DataFrame({"RowID": test["RowID"], "SampleID": test["SampleID"], "qid": test["qid"], "pred": preds}).to_parquet(ART / f"testpred_{tag}.parquet")

    # 健全性チェック
    print("\n出力:", out, sub.shape)
    print("欠損:", int(sub["target"].isna().sum()), " 範囲:", round(sub.target.min(), 3), "-", round(sub.target.max(), 3))
    chk = test[["SampleID", "qid"]].copy(); chk["pred"] = preds
    bq = chk.groupby("qid")["pred"].mean().rename("pred_mean").to_frame().join(tq.set_index("qid")[["brand_name", "test_category"]])
    bq["base_est"] = base_te
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
    print("\n設問別の予測平均(下位10・上位10):")
    print(pd.concat([bq.sort_values("pred_mean").head(10), bq.sort_values("pred_mean").tail(10)]).round(3).to_string())
    print("\n回答者内で138設問の予測値ユニーク数(中央値):", chk.groupby("SampleID")["pred"].nunique().median())
    print("テストの新しい qtype(学習語彙外→QTYPE_FALLBACK で既知 qtype に寄せる):", sorted(set(tq.qtype) - set(qtypes)))
    print("q_xcat=1(学習側に同カテゴリ無し)の設問数:", int(Xte.groupby("qid")["q_xcat"].first().sum()), "/", len(tq))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=["v0", "v1", "v2"], default="v2")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--augment_xcat", action="store_true")
    ap.add_argument("--target", choices=["ord", "bin", "rank"], default="bin")
    ap.add_argument("--static", choices=["full", "min", "none"], default="none")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--extra", default="", help="追加特徴(カンマ区切り、model_lgb.EXTRAS_ALL 参照)")
    ap.add_argument("--params", default="", help="JSON で PARAMS を上書き")
    ap.add_argument("--recenter", type=float, default=0.0, help="設問水準をベース率へ寄せる後処理の強さ(0〜1)")
    a = ap.parse_args()
    import json
    model_lgb.STATIC_MODE = a.static
    use_aff = a.version in ("v1", "v2")
    use_brand = a.version == "v2"
    extras = tuple(sorted(e for e in a.extra.split(",") if e))
    tag = a.tag or (f"lgb_{a.version}" + ("_xcat" if a.augment_xcat else "") + (f"_{a.target}" if a.target != "ord" else "")
                    + (f"_+{'+'.join(extras)}" if extras else ""))
    main(a.seeds, use_aff, use_brand, a.augment_xcat, a.target, tag, extras=extras,
         params=json.loads(a.params) if a.params else None, recenter_alpha=a.recenter)
