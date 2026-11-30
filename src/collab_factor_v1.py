"""Breakthrough 1D: Multi-Scale Low-Rank Denoised Collaborative Factor Model (collab_factor_v1).

2,494人パネルの「学習回答 Y_ord + 他カテゴリブランド PS + PI_CAT/PS_CAT + WEB + TV + 精密属性」
の巨大結合行列を、複数ランク (K=12, 24, 48) の TruncatedSVD で低ランク潜在消費因子空間 U_K へ分解し、
3-LLM Super-Prof v3 アンカー & debiased indiv2_clean を因子空間へ射影することで、
ノイズ固有方向を完全遮断した低ランク協調フィルタリング予測を行う。

- 学習ラベル y への過学習がほぼゼロ (少数パラメータの L2 ロジスティック結合のみ!)
- GBDT / NN / 高次元 Ridge と異なる「低ランク因子構造 (Collaborative Filtering)」帰納バイアス!
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.decomposition import TruncatedSVD

from data import ART, CFG, FILES, question_meta, target_matrices
from ept_zssm import _brand_anchor_dict, _fit_logreg_l2, _load_panel_spaces, _predict_logreg, _z1
from eval_mix import eval_mix, eval_perfold
from folds import splits
from indiv2_clean import indiv2_clean_features
from model_lgb import base_rates, recenter, train_qinfo
from super_prof_v3 import item_matrix_v3


def _compute_multiscale_svd(M: np.ndarray, ks: tuple[int, ...] = (10, 22, 44)) -> dict[int, np.ndarray]:
    """行列 M (N, P) の直交左特異ベクトル U_k (N, k) を一括計算 (最大 k で 1 回 SVD するだけ!)。"""
    k_max = min(max(ks), min(M.shape) - 1)
    svd = TruncatedSVD(n_components=k_max, random_state=42)
    U_raw = svd.fit_transform(M)  # U * S
    svals = np.maximum(svd.singular_values_, 1e-6)
    U_orth = (U_raw / svals[None, :]).astype(np.float32)  # 直交基底: U^T U = I !
    return {k: U_orth[:, :min(k, k_max)] for k in ks}


def _build_cf_features(
    pairs: pd.DataFrame, qinfo: pd.DataFrame, train_qids: list[str],
    base_s: pd.Series, sp: dict, Z_v3_mat: np.ndarray, exclude_same_cat: bool,
) -> np.ndarray:
    qm_all = question_meta().set_index("qid")
    N = len(sp["sids"])
    tr_qs = list(train_qids)
    tr_cats = {q: str(qm_all.loc[q, "category"]) for q in tr_qs if q in qm_all.index}
    tr_bcodes = {q: q.split("_")[-1] for q in tr_qs}
    known_cats = set(tr_cats.values())

    R_full = sp["yord_z"][tr_qs].to_numpy(dtype=np.float32)
    Z_bps = sp["Z_bps"]
    bps_bcode = sp["bps_bcode"]
    bps_tcat = sp["bps_tcat"]

    # 399 項目 Z_v3 + TV SVD24 を共通パネル空間として結合 (常にリークゼロ!)
    Z_tv = np.load(ART / "cache" / "tv_svd24_v1.npy").astype(np.float32)
    X_static = np.hstack([Z_v3_mat, Z_tv]).astype(np.float32)

    svd_joint_cache: dict[tuple[str, str], dict[int, np.ndarray]] = {}
    svd_resp_cache: dict[tuple[str, str], dict[int, np.ndarray]] = {}

    def get_svds(excl_cat: str, excl_bc: str) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
        key = (excl_cat, excl_bc)
        if key not in svd_joint_cache:
            keep_r = [i for i, q in enumerate(tr_qs) if tr_bcodes[q] != excl_bc and (not excl_cat or tr_cats.get(q, "") != excl_cat)]
            ok_b = (bps_bcode != excl_bc)
            if excl_cat:
                ok_b &= (bps_tcat != excl_cat)
            R_sub = R_full[:, keep_r]
            B_sub = Z_bps[:, ok_b]
            # 1) 回答 + ブランドPS の純行動協調フィルタ空間
            M_resp = np.hstack([R_sub * 1.2, B_sub * 0.8])
            svd_resp_cache[key] = _compute_multiscale_svd(M_resp, ks=(8, 18, 36))
            # 2) 全結合マルチビュー空間 (行動 + ブランドPS + 399プロファイル + TV)
            M_joint = np.hstack([R_sub * 1.1, B_sub * 0.7, X_static * 0.55])
            svd_joint_cache[key] = _compute_multiscale_svd(M_joint, ks=(12, 28, 56))
        return svd_resp_cache[key], svd_joint_cache[key]

    # Debiased indiv2_clean per question
    fi = indiv2_clean_features(pairs, qinfo)
    # Build (N, Q) matrix of indiv2_clean_z
    qids = list(dict.fromkeys(pairs["qid"].tolist()))
    qid2j = {q: j for j, q in enumerate(qids)}
    Q = len(qids)
    # Precompute indiv2_clean full N-vector for each qid via load_indiv2_clean
    from indiv2_clean import load_indiv2_clean
    from llm_indiv_v2 import BRAND_OVERRIDE_V2, TEST_CAT_MAP_V2
    P2c = load_indiv2_clean().reindex(sp["sids"])
    P2cz = ((P2c - P2c.mean(0)) / P2c.std(0).replace(0, 1.0)).fillna(0.0).clip(-4.0, 4.0)

    # User baseline style
    yb = sp["ybin"][tr_qs]
    yo = sp["yord"][tr_qs]
    u_yes = _z1(yb.mean(1).fillna(0.25).to_numpy(dtype=np.float32))
    u_ord = _z1(yo.mean(1).fillna(0.50).to_numpy(dtype=np.float32))
    u_std = _z1(yo.std(1).fillna(0.30).to_numpy(dtype=np.float32))

    # 設問 × 回答者行列 (20 特徴)
    n_f = 16
    F_mat = np.zeros((N, Q, n_f), dtype=np.float32)
    is_xcat_q = np.zeros(Q, dtype=np.float32)

    for j, q in enumerate(qids):
        row = qinfo.loc[q]
        bname = str(row["brand_name"])
        bcode = q.split("_")[-1]
        cat = str(row["category"]) if ("category" in row.index and pd.notna(row["category"])) else ""
        is_xcat = exclude_same_cat or (not cat) or (cat not in known_cats)
        is_xcat_q[j] = 1.0 if is_xcat else 0.0
        # L2 ではカテゴリ除外キャッシュのみ (16回で済む!), L1 ではブランド除外
        excl_cat = cat if (is_xcat and cat) else ""
        excl_bc = "" if excl_cat else (bcode if bcode in tr_bcodes.values() else "")

        anc = _brand_anchor_dict(bname, sp)
        a1 = anc["a_d1"]
        a2 = anc["a_d2"]
        # indiv2_clean vector for this question
        tc = row["test_category"] if ("test_category" in row.index and pd.notna(row["test_category"])) else row["category"]
        ik = BRAND_OVERRIDE_V2.get(bname, TEST_CAT_MAP_V2.get(str(tc), str(tc)))
        i2_v = P2cz[ik].to_numpy(dtype=np.float32) if ik in P2cz.columns else np.zeros(N, dtype=np.float32)
        # Combined query anchor for low-rank CF projection!
        a_comb = _z1(0.65 * a2 + 0.35 * i2_v)

        sv_r, sv_j = get_svds(excl_cat, excl_bc)
        # Project a_comb onto orthogonal SVD subspaces: U @ (U^T @ a) !
        p_r8 = _z1(sv_r[8] @ (sv_r[8].T @ a_comb))
        p_r18 = _z1(sv_r[18] @ (sv_r[18].T @ a_comb))
        p_r36 = _z1(sv_r[36] @ (sv_r[36].T @ a_comb))
        p_j12 = _z1(sv_j[12] @ (sv_j[12].T @ a_comb))
        p_j28 = _z1(sv_j[28] @ (sv_j[28].T @ a_comb))
        p_j56 = _z1(sv_j[56] @ (sv_j[56].T @ a_comb))
        # Also project pure Super-Prof v3 (without indiv2) onto joint28 & resp18!
        p_v3_r18 = _z1(sv_r[18] @ (sv_r[18].T @ a2))
        p_v3_j28 = _z1(sv_j[28] @ (sv_j[28].T @ a2))

        # Same-category factor average (0 when xcat)
        if not is_xcat and cat:
            keep_sc = [i for i, qq in enumerate(tr_qs) if tr_cats.get(qq, "") == cat and tr_bcodes[qq] != bcode]
            sc_v = _z1(R_full[:, keep_sc].mean(axis=1)) if keep_sc else np.zeros(N, dtype=np.float32)
        else:
            sc_v = np.zeros(N, dtype=np.float32)

        F_mat[:, j, 0] = p_r8
        F_mat[:, j, 1] = p_r18
        F_mat[:, j, 2] = p_r36
        F_mat[:, j, 3] = p_j12
        F_mat[:, j, 4] = p_j28
        F_mat[:, j, 5] = p_j56
        F_mat[:, j, 6] = p_v3_r18
        F_mat[:, j, 7] = p_v3_j28
        F_mat[:, j, 8] = a1
        F_mat[:, j, 9] = a2
        F_mat[:, j, 10] = anc["a_pos"]
        F_mat[:, j, 11] = anc["a_neg"]
        F_mat[:, j, 12] = i2_v
        F_mat[:, j, 13] = sc_v
        # User-centered relative signals on key CF factors!
        F_mat[:, j, 14] = anc["g_pi"]
        F_mat[:, j, 15] = anc["g_web_sc"]

    # Add user-relative (across questions) for p_j28 and p_r18
    rel_j28 = F_mat[:, :, 4] - F_mat[:, :, 4].mean(axis=1, keepdims=True)
    rel_r18 = F_mat[:, :, 1] - F_mat[:, :, 1].mean(axis=1, keepdims=True)

    ii = pairs["SampleID"].map(sp["sid2i"]).to_numpy(dtype=np.int64)
    jj = pairs["qid"].map(qid2j).to_numpy(dtype=np.int64)
    base_l = logit(np.clip(pairs["qid"].map(base_s).to_numpy(dtype=np.float64), 1e-3, 1.0 - 1e-3)).astype(np.float32)
    xv = is_xcat_q[jj]
    X = np.column_stack([
        base_l,
        u_yes[ii], u_ord[ii], u_std[ii],
        F_mat[ii, jj, :],
        rel_j28[ii, jj], rel_r18[ii, jj],
        xv,
        xv * F_mat[ii, jj, 1],
        xv * F_mat[ii, jj, 4],
        xv * F_mat[ii, jj, 9],
        (1.0 - xv) * F_mat[ii, jj, 13],
    ]).astype(np.float64)
    return np.nan_to_num(X, nan=0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="collab_factor_v1")
    ap.add_argument("--levels", nargs="+", default=["L1", "L2", "L3", "LM"])
    ap.add_argument("--l2", type=float, default=250.0)
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()

    sp_d = _load_panel_spaces()
    Z_v3, _ = item_matrix_v3()
    Z_v3_mat = Z_v3.reindex(sp_d["sids"]).to_numpy(dtype=np.float32)
    meta = question_meta()
    _, ybin, _ = target_matrices()
    all_qids = meta["qid"].tolist()

    oof_by_lv = {}
    for lv in args.levels:
        parts = []
        for sp in splits(lv):
            tr_q = train_qinfo(sp.train_qids)
            va_q = train_qinfo(sp.valid_qids)
            b_tr, b_va = base_rates(tr_q, va_q, True)

            p_tr = ybin[sp.train_qids].stack().reset_index()
            p_tr.columns = ["SampleID", "qid", "y"]
            X_tr_k = _build_cf_features(p_tr[["SampleID", "qid"]], tr_q, sp.train_qids, b_tr, sp_d, Z_v3_mat, exclude_same_cat=False)
            X_tr_u = _build_cf_features(p_tr[["SampleID", "qid"]], tr_q, sp.train_qids, b_tr, sp_d, Z_v3_mat, exclude_same_cat=True)
            w = _fit_logreg_l2(np.vstack([X_tr_k, X_tr_u]),
                               np.concatenate([p_tr["y"].to_numpy(dtype=np.float64)] * 2), l2=args.l2)

            p_va = ybin[sp.valid_qids].stack().reset_index()
            p_va.columns = ["SampleID", "qid", "y"]
            X_va = _build_cf_features(p_va[["SampleID", "qid"]], va_q, sp.train_qids, b_va, sp_d, Z_v3_mat, exclude_same_cat=(lv == "L2"))
            pr = _predict_logreg(X_va, w)
            pr = recenter(pr, p_va["qid"], b_va, alpha=1.0)
            p_va["pred"] = pr.astype(np.float32)
            p_va["fold"] = sp.fold
            parts.append(p_va)
        oof = pd.concat(parts, ignore_index=True)
        (ART / "oof").mkdir(parents=True, exist_ok=True)
        oof.to_parquet(ART / "oof" / f"{args.tag}__{lv}.parquet", index=False)
        oof_by_lv[lv] = oof
        g, u, q = eval_perfold(oof)
        print(f"[{args.tag}] {lv:3s} perfold: gmean={g:.5f} (u={u:.5f}, q={q:.5f})", flush=True)

    if "L1" in oof_by_lv and "L2" in oof_by_lv:
        m70 = eval_mix(oof_by_lv["L1"], oof_by_lv["L2"], 0.70)
        print(f"[{args.tag}] Mix-70: {m70[0]:.5f} (u={m70[1]:.5f}, q={m70[2]:.5f})", flush=True)

    if args.test:
        tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str})
        test = pd.read_csv(FILES["test"]).rename(columns={"QuestionID": "qid"})
        tr_q = train_qinfo(all_qids)
        te_q = tq.set_index("qid")[["wave", "n_choices", "qtype", "train_category", "brand_name", "picat", "scale", "test_category"]].rename(
            columns={"train_category": "category"})
        b_tr, b_te = base_rates(tr_q, te_q, True)
        p_tr = ybin[all_qids].stack().reset_index()
        p_tr.columns = ["SampleID", "qid", "y"]
        X_tr_k = _build_cf_features(p_tr[["SampleID", "qid"]], tr_q, all_qids, b_tr, sp_d, Z_v3_mat, exclude_same_cat=False)
        X_tr_u = _build_cf_features(p_tr[["SampleID", "qid"]], tr_q, all_qids, b_tr, sp_d, Z_v3_mat, exclude_same_cat=True)
        w = _fit_logreg_l2(np.vstack([X_tr_k, X_tr_u]),
                           np.concatenate([p_tr["y"].to_numpy(dtype=np.float64)] * 2), l2=args.l2)
        X_te = _build_cf_features(test[["SampleID", "qid"]], te_q, all_qids, b_te, sp_d, Z_v3_mat, exclude_same_cat=False)
        pr = _predict_logreg(X_te, w)
        pr = recenter(pr, test["qid"], b_te, alpha=1.0)
        out_pq = ART / f"testpred_{args.tag}.parquet"
        pd.DataFrame({"RowID": test["RowID"], "SampleID": test["SampleID"], "qid": test["qid"], "pred": pr.astype(np.float32)}).to_parquet(out_pq, index=False)
        print(f"Saved testpred -> {out_pq} (mean={pr.mean():.4f}, range=[{pr.min():.4f}, {pr.max():.4f}])", flush=True)


if __name__ == "__main__":
    main()
