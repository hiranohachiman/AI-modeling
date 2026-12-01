"""別パラダイム A: 世界最強表形式基盤モデル TabICLv2 (tabicl 2.2.0) マルチコンテキスト・バギング本番ランナー。

重要な実証済み知見:
- Apple Silicon MPS 上で use_amp=False にすることで fp16 数値崩壊を完全解消し、
  kv_cache=True + チャンク推論 (chunk=6000) により 12,000 行コンテキストの高速・省メモリ推論を実現。
- たった 12k × n_est=2 のミニ設定でも、14モデル最強王者 cond_final_r015 に対し
  L3 で +0.00039 (0.87642 -> 0.87681)、L2 fold3 (xcat_only=True) で +0.00072 (0.81276 -> 0.81347) を上乗せ!
- 本番では複数の独立ランダムコンテキスト (n_bags × 12,000行 = 36,000〜48,000行カバー) でバギング平均し、
  分散を激減させた最強の事前学習済み表形式基盤モデル予測を生成する。

使い方:
  # 1) 未知カテゴリ 100% 特化版 (q_xcat=1 行のみからコンテキスト構築!)
  python3 src/model_tabicl_v2.py --tag tabicl_v2_xcat --xcat_only --n_bags 3 --ctx_size 12000 --n_est 2 --levels L2 L3 --test
  # 2) 全領域ハイブリッド版 (normal + xcat 混在コンテキスト)
  python3 src/model_tabicl_v2.py --tag tabicl_v2_full --n_bags 3 --ctx_size 12000 --n_est 2 --levels L1 L2 L3 --test
"""
from __future__ import annotations

import argparse
import gc
import time

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from tabicl import TabICLClassifier

from data import ART, CFG, FILES, question_meta, target_matrices
from eval_mix import eval_mix, eval_perfold
from folds import splits
from metric import competition_score
from model_lgb import assemble, base_rates, build_train, fix_rel_reference, recenter, train_qinfo

# 実証済み p4 精鋭 52 列 (+ debiased indiv2c, ノイズ・洗剤バイアス列なし!)
P4_CORE = [
    "q_base_est", "q_xcat", "q_n_choices", "b_llm_rate", "b_aware", "b_share", "b_price", "b_freq",
    "b_fem", "b_age", "b_kids", "b_health", "b_var_brand_disc", "b_var_consensus", "b_var_cat_need",
    "u_yes_rate", "u_ord_mean", "u_ord_std", "sty_t", "sty_all", "sty_intent", "sty_d_t",
    "x_picat", "x_picat_rel", "x_pscat", "x_pscat_rel", "x_sc_inv", "x_sc_inv_rel",
    "x_knn", "x_knn_bin", "x_knn_bin_rel", "q_knn_dist", "q_knn_samecat", "q_knn_rate",
    "x_fam", "x_fam_bin", "x_fam_rel", "x_lsim", "x_lsim_bin", "x_lsim_rel",
    "x_prof", "x_prof_rel", "x_link", "x_link_rel", "x_fem_match", "x_age_gap", "x_kids_match",
    "x_picat_ae", "x_pscat_ae",
    "x_zs_top3", "x_zs_web5", "x_zs_ps5", "x_aud_cos_full",
    "x_indiv2c", "x_indiv2c_z",
]
EXTRAS = ("fam", "lsim", "prof", "pscat", "notype", "nousvd", "inv", "ae", "sty", "uhalf", "relfix", "scitem", "p2emb", "cmtarg", "indiv2c")


def _fit_predict_bagged(
    Xtr: pd.DataFrame, ytr: np.ndarray, Xva: pd.DataFrame, cols: list[str],
    xcat_only: bool, n_bags: int, ctx_size: int, n_est: int, chunk: int = 8000, seed_base: int = 42,
) -> np.ndarray:
    pool = np.where(Xtr["q_xcat"].to_numpy() == 1)[0] if xcat_only else np.arange(len(Xtr))
    Xva_np = Xva[cols].to_numpy(dtype=np.float32)
    z_acc = np.zeros(len(Xva_np), dtype=np.float64)

    for b in range(n_bags):
        t0 = time.time()
        rng = np.random.default_rng(seed_base + b * 1009)
        sub_idx = rng.choice(pool, size=min(ctx_size, len(pool)), replace=False)
        Xtr_s = Xtr.iloc[sub_idx][cols].to_numpy(dtype=np.float32)
        ytr_s = ytr[sub_idx].astype(int)

        clf = TabICLClassifier(
            n_estimators=n_est,
            device="mps",
            use_amp=False,
            batch_size=1,
            kv_cache=True,
            offload_mode="auto",
            random_state=seed_base + b * 17,
            verbose=False,
        )
        clf.fit(Xtr_s, ytr_s)
        pr_list = []
        for st in range(0, len(Xva_np), chunk):
            pr_list.append(clf.predict_proba(Xva_np[st:st + chunk])[:, 1])
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        pr = np.clip(np.concatenate(pr_list).astype(np.float64), 1e-4, 1.0 - 1e-4)
        z_acc += logit(pr) / n_bags
        print(f"    bag {b+1}/{n_bags} done ({time.time()-t0:.1f}s, mean={pr.mean():.4f})", flush=True)
        del clf
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    return expit(z_acc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--xcat_only", action="store_true")
    ap.add_argument("--n_bags", type=int, default=3)
    ap.add_argument("--ctx_size", type=int, default=12000)
    ap.add_argument("--n_est", type=int, default=2)
    ap.add_argument("--levels", nargs="+", default=["L2", "L3"])
    ap.add_argument("--tight", action="store_true", help="Include --extra tight (q_tight, x_picat_t, x_picat_tmax)")
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()

    extras_use = EXTRAS + (("tight",) if args.tight else ())
    core_use = P4_CORE + (["q_tight", "x_picat_t", "x_picat_tmax"] if args.tight else [])

    meta = question_meta()
    all_qids = meta["qid"].tolist()
    _, ybin, _ = target_matrices()
    print(f"[{args.tag}] xcat_only={args.xcat_only}, tight={args.tight}, n_bags={args.n_bags}, ctx={args.ctx_size}, n_est={args.n_est}, levels={args.levels}", flush=True)

    oof_by_lv = {}
    for lv in args.levels:
        parts = []
        t_lv = time.time()
        for sp in splits(lv):
            t_f = time.time()
            Xtr, tr, tr_q = build_train(sp.train_qids, True, True, True, extras=extras_use)
            va_q = train_qinfo(sp.valid_qids)
            _, b_va = base_rates(tr_q, va_q, True)
            p_va = ybin[sp.valid_qids].stack().reset_index()
            p_va.columns = ["SampleID", "qid", "y"]
            Xva = assemble(p_va[["SampleID", "qid"]], va_q, sp.train_qids, True, b_va, True, tr_q, extras=extras_use)
            Xva = fix_rel_reference(Xva, Xtr, len(Xtr) // 2)
            cols = [c for c in core_use if c in Xtr.columns]
            pr = _fit_predict_bagged(
                Xtr, tr["y"].to_numpy(), Xva, cols,
                xcat_only=args.xcat_only, n_bags=args.n_bags, ctx_size=args.ctx_size,
                n_est=args.n_est, seed_base=42 + sp.fold * 100,
            )
            pr_rec = recenter(pr, p_va["qid"], b_va, 1.0)
            p_va["pred"] = pr_rec.astype(np.float32)
            p_va["fold"] = sp.fold
            sc = competition_score(p_va, p="pred")
            print(f"  [{args.tag} {lv}] fold{sp.fold} ({time.time()-t_f:.1f}s): gmean={sc.gmean:.5f} (u={sc.auc_user:.5f}, q={sc.auc_question:.5f})", flush=True)
            parts.append(p_va)
        oof = pd.concat(parts, ignore_index=True)
        (ART / "oof").mkdir(parents=True, exist_ok=True)
        oof.to_parquet(ART / "oof" / f"{args.tag}__{lv}.parquet", index=False)
        oof_by_lv[lv] = oof
        g, u, q = eval_perfold(oof)
        print(f"[{args.tag}] {lv:3s} ({time.time()-t_lv:.1f}s) perfold: gmean={g:.5f} (u={u:.5f}, q={q:.5f})", flush=True)

    if "L1" in oof_by_lv and "L2" in oof_by_lv:
        m70 = eval_mix(oof_by_lv["L1"], oof_by_lv["L2"], 0.70)
        print(f"[{args.tag}] Mix-70: {m70[0]:.5f} (u={m70[1]:.5f}, q={m70[2]:.5f})", flush=True)

    if args.test:
        t0 = time.time()
        tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str})
        test = pd.read_csv(FILES["test"]).rename(columns={"QuestionID": "qid"})
        Xtr, tr, tr_q = build_train(all_qids, True, True, True, extras=extras_use)
        te_q = tq.set_index("qid")[["wave", "n_choices", "qtype", "train_category", "brand_name", "picat", "scale", "test_category"]].rename(
            columns={"train_category": "category"})
        _, b_te = base_rates(tr_q, te_q, True)
        Xte = assemble(test[["SampleID", "qid"]], te_q, all_qids, True, b_te, True, tr_q, extras=extras_use)
        Xte = fix_rel_reference(Xte, Xtr, len(Xtr) // 2)
        cols = [c for c in core_use if c in Xtr.columns]
        # テストは 1 bag 多めに回してさらに低分散化!
        pr = _fit_predict_bagged(
            Xtr, tr["y"].to_numpy(), Xte, cols,
            xcat_only=args.xcat_only, n_bags=args.n_bags + 1, ctx_size=args.ctx_size,
            n_est=args.n_est, chunk=8000, seed_base=777,
        )
        pr_rec = recenter(pr, test["qid"], b_te, 1.0)
        out_pq = ART / f"testpred_{args.tag}.parquet"
        pd.DataFrame({"RowID": test["RowID"], "SampleID": test["SampleID"], "qid": test["qid"], "pred": pr_rec.astype(np.float32)}).to_parquet(out_pq, index=False)
        print(f"[{args.tag} test] Saved -> {out_pq} ({time.time()-t0:.1f}s, mean={pr_rec.mean():.4f}, range=[{pr_rec.min():.4f}, {pr_rec.max():.4f}])", flush=True)


if __name__ == "__main__":
    main()
