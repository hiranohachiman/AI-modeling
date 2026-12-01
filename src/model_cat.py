"""Phase 2-4 異種モデル: CatBoost 対称木 (Oblivious Trees) モデル。

LightGBM (leaf-wise) と完全異なる木構造（全ノード同一分割の対称木 + Ordered Target Statistics）で
未知カテゴリ (L2) の高次交互作用を強く正則化しつつ直交性を生む。

使い方:
  CAT_SCALE=pibin SCALE_FIX=1 CAL_QTYPE_FIX=1 BRAND_ATTR_FILE=brand_attributes_v2.csv \
    LLM_RATE_COL=llm_rate_fs LLM_VAR=1 STY_MODE=half AE_K=16 \
    python3 src/model_cat.py --extra ae,cmtarg,fam,indiv,indiv2,inv,lsim,notype,nousvd,p2emb,prof,pscat,relfix,scitem,sty,uhalf \
    --target bin --levels L1 L2 L3 --name p3_super_cat --predict_test --seeds 2
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, CatBoostRegressor, Pool

from data import ART, CFG, FILES, question_meta
from features import build_long
from folds import splits as make_splits
from metric import competition_score
from model_lgb import assemble, base_rates, build_train, fix_rel_reference, recenter, train_qinfo

CAT_COLS = ("q_type", "q_category")
DROP_COLS = ("SampleID", "qid")


def _prep_cat(X: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    Z = X[feats].copy()
    for c in CAT_COLS:
        if c in Z.columns:
            Z[c] = Z[c].astype(object).fillna("__NA__").astype(str)
    return Z


def _fit_cb(Xtr: pd.DataFrame, y: np.ndarray, feats: list[str], target: str,
            iterations: int, lr: float, depth: int, l2: float, rsm: float,
            seed: int, threads: int, group_ids: np.ndarray | None = None):
    cat_idx = [i for i, c in enumerate(feats) if c in CAT_COLS]
    tr_df = _prep_cat(Xtr, feats)
    common = dict(
        iterations=iterations,
        learning_rate=lr,
        depth=depth,
        l2_leaf_reg=l2,
        rsm=rsm,
        random_strength=1.5,
        subsample=0.8,
        bootstrap_type="Bernoulli",
        random_seed=seed,
        thread_count=threads,
        verbose=False,
        allow_writing_files=False,
    )
    if target == "qrank":
        assert group_ids is not None
        order = np.argsort(group_ids, kind="mergesort")
        pool = Pool(tr_df.iloc[order], label=y[order].astype(np.float32),
                    group_id=group_ids[order], cat_features=cat_idx)
        m = CatBoostRanker(loss_function="PairLogit:max_pairs=500", **common)
    elif target == "yrkq":
        assert group_ids is not None
        order = np.argsort(group_ids, kind="mergesort")
        pool = Pool(tr_df.iloc[order], label=y[order].astype(np.float32),
                    group_id=group_ids[order], cat_features=cat_idx)
        common_y = {k: v for k, v in common.items() if k != "rsm"}
        m = CatBoostRanker(loss_function="YetiRank", **common_y)
    elif target == "bin":
        pool = Pool(tr_df, label=y, cat_features=cat_idx)
        m = CatBoostClassifier(loss_function="Logloss", **common)
    else:
        pool = Pool(tr_df, label=y, cat_features=cat_idx)
        m = CatBoostRegressor(loss_function="RMSE", **common)
    m.fit(pool)
    return m, cat_idx


def _pred_cb(m, X: pd.DataFrame, feats: list[str], cat_idx: list[int], target: str) -> np.ndarray:
    pool = Pool(_prep_cat(X, feats), cat_features=cat_idx)
    if target == "bin":
        return m.predict_proba(pool)[:, 1]
    if target in ("qrank", "yrkq"):
        from scipy.special import expit
        # Return sigmoid(raw_score) in (0, 1) so downstream logit/recenter works seamlessly!
        return expit(np.clip(m.predict(pool), -12.0, 12.0))
    return m.predict(pool)


def run_cv(levels: list[str], extras: tuple[str, ...], target: str, name: str,
           augment_xcat: bool, recenter_alpha: float,
           iterations: int, lr: float, depth: int, l2: float, rsm: float,
           threads: int, seed: int) -> None:
    oof_dir = ART / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    for lvl in levels:
        t0 = time.time()
        splits = make_splits(lvl)
        parts = []
        fold_scores = []
        for sp in splits:
            ft0 = time.time()
            Xtr, tr, tr_q = build_train(sp.train_qids, True, True, augment_xcat, extras=extras)
            va_q = train_qinfo(sp.valid_qids)
            _, base_va = base_rates(tr_q, va_q, True)
            va = build_long(sp.valid_qids)
            Xva = assemble(va, va_q, sp.train_qids, True, base_va, True, tr_q, extras=extras)
            if "relfix" in extras:
                Xva = fix_rel_reference(Xva, Xtr, len(Xtr) // 2 if augment_xcat else len(Xtr))
            feats = [c for c in Xtr.columns if c not in DROP_COLS]
            y = tr["y_ord"].values if target == "ord" else tr["y"].values
            gids = None
            if target in ("qrank", "yrkq"):
                half = len(Xtr) // 2 if augment_xcat else len(Xtr)
                blk = (np.arange(len(Xtr)) >= half).astype(int)
                gids = pd.factorize(Xtr["qid"].astype(str) + "_" + pd.Series(blk).astype(str))[0].astype(np.int64)
            m, cat_idx = _fit_cb(Xtr, y, feats, target, iterations, lr, depth, l2, rsm, seed, threads, group_ids=gids)
            raw = _pred_cb(m, Xva, feats, cat_idx, target)
            pred = recenter(raw, Xva["qid"], base_va, recenter_alpha) if (recenter_alpha > 0 and target in ("bin", "qrank", "yrkq")) else raw
            out = Xva[["SampleID", "qid"]].copy()
            out["fold"] = sp.fold
            out["y"] = va["y"].values
            out["raw"] = raw.astype("float32")
            out["pred"] = pred.astype("float32")
            sc = competition_score(out)
            fold_scores.append(sc.gmean)
            parts.append(out)
            print(f"  [{name} {lvl}] fold{sp.fold} ({time.time()-ft0:.1f}s): {sc}", flush=True)
        oof = pd.concat(parts, ignore_index=True)
        sc_all = competition_score(oof)
        p_out = oof_dir / f"{name}__{lvl}.parquet"
        oof.to_parquet(p_out, index=False)
        print(f"[{name} {lvl}] ({time.time()-t0:.1f}s) perfold={np.mean(fold_scores):.5f} | {sc_all} -> {p_out}", flush=True)


def run_test(extras: tuple[str, ...], target: str, name: str, augment_xcat: bool, recenter_alpha: float,
             iterations: int, lr: float, depth: int, l2: float, rsm: float,
             threads: int, seeds: int) -> None:
    t0 = time.time()
    meta = question_meta()
    all_qids = meta["qid"].tolist()
    tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str})
    test = pd.read_csv(FILES["test"]).rename(columns={"QuestionID": "qid"})
    Xtr, tr, tr_q = build_train(all_qids, True, True, augment_xcat, extras=extras)
    te_q = tq.set_index("qid")[["wave", "n_choices", "qtype", "train_category", "brand_name", "picat", "scale", "test_category"]].rename(
        columns={"train_category": "category"})
    _, base_te = base_rates(tr_q, te_q, True)
    Xte = assemble(test[["SampleID", "qid"]], te_q, all_qids, True, base_te, True, tr_q, extras=extras)
    if "relfix" in extras:
        Xte = fix_rel_reference(Xte, Xtr, len(Xtr) // 2 if augment_xcat else len(Xtr))
    feats = [c for c in Xtr.columns if c not in DROP_COLS]
    assert list(Xtr.columns) == list(Xte.columns)
    y = tr["y_ord"].values if target == "ord" else tr["y"].values
    gids = None
    if target in ("qrank", "yrkq"):
        half = len(Xtr) // 2 if augment_xcat else len(Xtr)
        blk = (np.arange(len(Xtr)) >= half).astype(int)
        gids = pd.factorize(Xtr["qid"].astype(str) + "_" + pd.Series(blk).astype(str))[0].astype(np.int64)
    preds = np.zeros(len(Xte), dtype=np.float64)
    for s in range(seeds):
        m, cat_idx = _fit_cb(Xtr, y, feats, target, iterations, lr, depth, l2, rsm, 42 + s * 100, threads, group_ids=gids)
        preds += _pred_cb(m, Xte, feats, cat_idx, target) / seeds
        print(f"  [{name} test] seed {s} done ({time.time()-t0:.1f}s)", flush=True)
    if target in ("bin", "qrank", "yrkq") and recenter_alpha > 0:
        preds = recenter(preds, test["qid"], base_te, recenter_alpha)
    p_out = ART / f"testpred_{name}.parquet"
    pd.DataFrame({"RowID": test["RowID"], "SampleID": test["SampleID"], "qid": test["qid"], "pred": preds.astype("float32")}).to_parquet(p_out, index=False)
    print(f"[{name} test] saved -> {p_out} range=[{preds.min():.4f}, {preds.max():.4f}] mean={preds.mean():.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", required=True)
    ap.add_argument("--target", choices=["bin", "ord", "qrank", "yrkq"], default="bin")
    ap.add_argument("--levels", nargs="+", default=["L1", "L2", "L3"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--no_xcat", action="store_true")
    ap.add_argument("--recenter", type=float, default=1.0)
    ap.add_argument("--iterations", type=int, default=3500)
    ap.add_argument("--lr", type=float, default=0.035)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--l2", type=float, default=12.0)
    ap.add_argument("--rsm", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--predict_test", action="store_true")
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    extras = tuple(x for x in a.extra.split(",") if x)
    if a.levels:
        run_cv(a.levels, extras, a.target, a.name, not a.no_xcat, a.recenter,
               a.iterations, a.lr, a.depth, a.l2, a.rsm, a.threads, a.seed)
    if a.predict_test:
        run_test(extras, a.target, a.name, not a.no_xcat, a.recenter,
                 a.iterations, a.lr, a.depth, a.l2, a.rsm, a.threads, a.seeds)
