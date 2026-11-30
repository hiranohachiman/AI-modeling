"""Phase 3+4 異種線形モデル: 全 1,579 プロファイル + indiv2 + 学習回答 の閉形式 Ridge 係数転移モデル (coef_v2)。

旧 coef_transfer.py (286列のみ) からの 3 大拡張:
1. full_profile_v1 の全 1,579 非ブランド特徴 (WEB 538 + MAG 132 + TRAIN路線 + GOODS2 + PI/PS_CAT + 症状/趣味/価値観)
   + 回答スタイル + indiv2(41列) + 学習ブランド回答ベクトル を統合した高次元表現上で設問別 Ridge 係数 β_k を閉形式で一括学習。
2. 未知ブランド j の係数転移に、LLM 類似ブランド(llm_sim) だけでなく、
   ruri-v3 + E5-large 設問埋め込み類似度(item_q_embeds_v2.npz) と ブランド属性 kNN を併用。
3. さらに、1,321 補助設問 (PI_CAT/CAT_INFO/TRAIN/GOODS2等) の直接ゼロショット線形予測も
   埋め込み類似度 Top-K で融合し、学習フォールドの calibrated_rate で recenter。

実行時間: L1 + L2 + L3 + test 合計 ~30 秒 (CPU のみ、libomp 競合ゼロ)。
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from brand_features import NUM, attach, calibrated_rate
from data import ART, CFG, FILES, question_meta, target_matrices
from folds import splits as make_splits
from full_profile import load_full_profile
from llm_sim import load_sim
from metric import competition_score
from model_lgb import recenter, train_qinfo


def _load_embeds() -> tuple[dict[str, int], np.ndarray, np.ndarray]:
    z = np.load(ART / "cache" / "item_q_embeds_v2.npz", allow_pickle=True)
    keys = [str(k) for k in z["ids"]]
    k2i = {k: i for i, k in enumerate(keys)}
    return k2i, z["E_query"].astype(np.float32), z["E_passage"].astype(np.float32)


def _solve_ridge_multi(X: np.ndarray, Y: np.ndarray, lam: float) -> np.ndarray:
    """欠損を含む複数ターゲットに対し、欠損は 0 埋め(列中心化済み)・重み付き閉形式 Ridge を解く。
    X: (N, D), Y: (N, M) (NaN あり、平均中心化済み) -> W: (D, M)
    """
    N, D = X.shape
    M = Y.shape[1]
    W = np.zeros((D, M), dtype=np.float32)
    XtX = X.T @ X
    reg = np.eye(D, dtype=np.float64) * lam
    # 欠損マスクが同じ列をまとめて解く高速化（多くは同一波で同一回答者集合）
    # 近似なし厳密解: 設問ごと有効回答者数で Cholesky 1 回
    A_full = XtX.astype(np.float64) + reg
    # 高速化のため、有効マスク率 > 0.90 の列は共通 (X^T X + lam I) を使い、それ未満だけ個別 Cholesky
    L_full = np.linalg.cholesky(A_full)
    for j in range(M):
        y = Y[:, j]
        ok = ~np.isnan(y)
        n_ok = int(ok.sum())
        if n_ok < 30:
            continue
        yv = y[ok].astype(np.float64)
        yv = yv - yv.mean()
        if np.std(yv) < 1e-6:
            continue
        if n_ok >= int(0.92 * N):
            rhs = X[ok].T @ yv
            w = np.linalg.solve(L_full.T, np.linalg.solve(L_full, rhs))
        else:
            Xo = X[ok].astype(np.float64)
            A = Xo.T @ Xo + reg * (n_ok / N)
            w = np.linalg.solve(A, Xo.T @ yv)
        W[:, j] = w.astype(np.float32)
    return W


class CoefTransferV2:
    def __init__(self, lam: float = 800.0, lam_resp: float = 400.0, use_indiv2: bool = True,
                 w_sim: float = 0.45, w_emb: float = 0.40, w_knn: float = 0.15,
                 emb_temp: float = 0.08, top_k_emb: int = 12, k_attr: int = 6):
        self.lam = lam
        self.lam_resp = lam_resp
        self.use_indiv2 = use_indiv2
        self.w_sim, self.w_emb, self.w_knn = w_sim, w_emb, w_knn
        self.emb_temp, self.top_k_emb, self.k_attr = emb_temp, top_k_emb, k_attr

    def _build_base_user_matrix(self) -> tuple[np.ndarray, np.ndarray]:
        sids, _, Xz, pmeta = load_full_profile()
        keep = (pmeta["kind"] != "brand_ps").values
        Z = np.nan_to_num(Xz[:, keep], nan=0.0).clip(-4.0, 4.0).astype(np.float32)
        self.Z_nonbrand = Z
        self.nonbrand_cols = pmeta.loc[keep, "col"].astype(str).tolist()
        parts = [Z]
        self.P2_z = None
        self.P2_rel_z = None
        if self.use_indiv2:
            try:
                from llm_indiv_v2 import load_indiv_v2
                P2 = load_indiv_v2().reindex(sids)
                P2z_df = ((P2 - P2.mean(0)) / P2.std(0).replace(0, 1.0)).fillna(0.0).clip(-4.0, 4.0)
                P2rel = P2.sub(P2.mean(axis=1), axis=0)
                P2rel_z_df = ((P2rel - P2rel.mean(0)) / P2rel.std(0).replace(0, 1.0)).fillna(0.0).clip(-4.0, 4.0)
                self.P2_z = P2z_df
                self.P2_rel_z = P2rel_z_df
                parts.append(P2z_df.values.astype(np.float32) * 2.2)
            except Exception as e:
                print(f"  [coef_v2] indiv2 skipped: {e}")
        return sids, np.hstack(parts)

    def fit(self, tr_q: pd.DataFrame, train_qids: list[str]) -> "CoefTransferV2":
        self.train_qids = list(train_qids)
        self.sids, self.Z_base = self._build_base_user_matrix()
        self.sid2i = {int(s): i for i, s in enumerate(self.sids)}
        _, ybin, yord = target_matrices()
        ybin = ybin.reindex(self.sids)
        yord = yord.reindex(self.sids)

        # スタイル特徴 (学習設問のみ)
        yb = ybin[self.train_qids]
        yo = yord[self.train_qids]
        style = np.column_stack([
            yb.mean(1).fillna(0.2).values,
            yo.mean(1).fillna(0.5).values,
            yo.std(1).fillna(0.3).values,
        ]).astype(np.float32)
        self.style = (style - style.mean(0)) / (style.std(0) + 1e-6)
        self.R = (yo - yo.mean(0)).fillna(0.0).values.astype(np.float32)

        # 1) 非ブランドプロファイル (+ indiv2 + style) からの係数 β_prof
        X_prof = np.hstack([self.Z_base, self.style * 3.0]).astype(np.float32)
        # 2) 他ブランド回答ベクトル R からの係数 β_resp (自ブランド列は学習時にゼロマスクして個別解)
        Y_bin = yb.values.astype(np.float32)
        Y_ord = yo.values.astype(np.float32)
        # binary + ordinal ハイブリッドターゲット (信号密度が大幅アップ!)
        Y_hyb = 0.65 * (Y_bin - np.nanmean(Y_bin, axis=0, keepdims=True)) + 0.35 * (Y_ord - np.nanmean(Y_ord, axis=0, keepdims=True))

        W_prof = _solve_ridge_multi(X_prof, Y_hyb, lam=self.lam)  # (D_prof, M_tr)

        # ブランドコードごとに自ブランド抜き R で W_resp を解く
        q_bcodes = [q.split("_")[-1] for q in self.train_qids]
        M_tr = len(self.train_qids)
        W_resp = np.zeros((M_tr, M_tr), dtype=np.float32)
        RtR = (self.R.T @ self.R).astype(np.float64)
        reg_r = np.eye(M_tr, dtype=np.float64) * self.lam_resp
        b_to_cols: dict[str, list[int]] = {}
        for j, bc in enumerate(q_bcodes):
            b_to_cols.setdefault(bc, []).append(j)
        for bc, cols in b_to_cols.items():
            # 自ブランド列をマスクして他ブランドのみで回帰
            keep_c = [c for c in range(M_tr) if c not in cols]
            Rk = self.R[:, keep_c].astype(np.float64)
            A = Rk.T @ Rk + np.eye(len(keep_c)) * self.lam_resp
            L = np.linalg.cholesky(A)
            for j in cols:
                y = Y_hyb[:, j]
                ok = ~np.isnan(y)
                if int(ok.sum()) < 30:
                    continue
                yv = y[ok].astype(np.float64)
                yv = yv - yv.mean()
                rhs = Rk[ok].T @ yv
                wk = np.linalg.solve(L.T, np.linalg.solve(L, rhs))
                W_resp[keep_c, j] = wk.astype(np.float32)

        # ブランド単位の係数に集約
        tq = tr_q.copy()
        tq["brand_code"] = q_bcodes
        self.brand_w_prof: dict[str, np.ndarray] = {}
        self.brand_w_resp: dict[str, np.ndarray] = {}
        self.brand_name: dict[str, str] = {}
        self.brand_cat: dict[str, str] = {}
        self.brand_qids: dict[str, list[str]] = {}
        for bc, g in tq.groupby("brand_code"):
            idxs = [self.train_qids.index(q) for q in g.index]
            self.brand_w_prof[bc] = W_prof[:, idxs].mean(1)
            self.brand_w_resp[bc] = W_resp[:, idxs].mean(1)
            self.brand_name[bc] = str(g["brand_name"].iloc[0]).replace("_企業認知", "")
            self.brand_cat[bc] = str(g["category"].iloc[0])
            self.brand_qids[bc] = list(g.index)
        self.name_to_code = {v: k for k, v in self.brand_name.items()}
        self.brand_list = sorted(self.brand_w_prof.keys())

        # 埋め込み類似度用 (設問クエリ埋め込みの平均をブランドベクトル化 + 非ブランド項目パッセージ埋め込み)
        self.k2i, self.Eq, self.Ep = _load_embeds()
        self.P_emb = np.vstack([self.Ep[self.k2i[c]] for c in self.nonbrand_cols]).astype(np.float32)
        self.P_emb /= np.maximum(np.linalg.norm(self.P_emb, axis=1, keepdims=True), 1e-8)
        # CM ターゲット層親和度キャッシュ (任意)
        self.cm_cos: dict[str, np.ndarray] = {}
        cm_p = ART / "cache" / "cm_target_v1.npz"
        if cm_p.exists():
            cz = np.load(cm_p, allow_pickle=True)
            cm_sids = cz["sids"].astype(int)
            cm_qids = [str(q) for q in cz["qids"]]
            if "aud_cos_full" in cz.files:
                mat = cz["aud_cos_full"].astype(np.float32)
                order_u = np.array([int(np.where(cm_sids == s)[0][0]) for s in self.sids])
                mat = mat[order_u]
                for j, q in enumerate(cm_qids):
                    v = mat[:, j]
                    if np.isfinite(v).mean() > 0.5 and np.nanstd(v) > 1e-6:
                        self.cm_cos[q] = np.nan_to_num(v, nan=float(np.nanmean(v)))
        B_emb = []
        for bc in self.brand_list:
            vecs = [self.Eq[self.k2i[q]] for q in self.brand_qids[bc] if q in self.k2i]
            v = np.mean(vecs, axis=0) if vecs else np.zeros(self.Eq.shape[1], dtype=np.float32)
            v = v / (np.linalg.norm(v) + 1e-8)
            B_emb.append(v)
        self.B_emb = np.vstack(B_emb).astype(np.float32)

        # 属性 kNN 用
        tb = attach(tq.drop_duplicates("brand_code").set_index("brand_code"))
        self.attr_codes = tb.index.tolist()
        A = tb[["b_" + f for f in NUM]].astype(float)
        self.attr_mu, self.attr_sd = A.mean(), A.std().replace(0, 1)
        self.attr = ((A - self.attr_mu) / self.attr_sd).fillna(0).values

        # LLM 類似ブランド
        sim = load_sim()
        self.sim = {t: list(zip(g["neighbor"], g["weight"])) for t, g in sim.groupby("target")}
        self.X_prof = X_prof
        return self

    def _transfer_weights(self, qid: str, row: pd.Series, exclude_same_cat: bool) -> dict[str, float]:
        own = qid.split("_")[-1]
        bname = str(row["brand_name"]).replace("_企業認知", "")
        cat = str(row["category"]) if pd.notna(row.get("category")) else ""
        ok = lambda bc: bc != own and bc in self.brand_w_prof and not (exclude_same_cat and cat and self.brand_cat.get(bc) == cat)

        # 1) LLM sim
        d_sim: dict[str, float] = {}
        for nb, wt in self.sim.get(bname, []):
            bc = self.name_to_code.get(nb)
            if bc is not None and ok(bc):
                d_sim[bc] = d_sim.get(bc, 0.0) + float(wt)
        if d_sim:
            s = sum(d_sim.values())
            d_sim = {k: v / s for k, v in d_sim.items()}

        # 2) ruri+E5 embedding top-K softmax
        d_emb: dict[str, float] = {}
        if qid in self.k2i:
            qv = self.Eq[self.k2i[qid]]
            qv = qv / (np.linalg.norm(qv) + 1e-8)
            sims = self.B_emb @ qv
            cand = [(i, float(sims[i])) for i, bc in enumerate(self.brand_list) if ok(bc)]
            cand.sort(key=lambda t: t[1], reverse=True)
            top = cand[:self.top_k_emb]
            if top:
                mx = top[0][1]
                exps = [np.exp((s - mx) / self.emb_temp) for _, s in top]
                tot = sum(exps)
                for (i, _), e in zip(top, exps):
                    d_emb[self.brand_list[i]] = float(e / tot)

        # 3) 属性 kNN
        qa = attach(pd.DataFrame([row]).assign(brand_name=row["brand_name"]))
        v = ((qa[["b_" + f for f in NUM]].astype(float).iloc[0] - self.attr_mu) / self.attr_sd).fillna(0).values
        dist = np.sqrt(((self.attr - v) ** 2).sum(1))
        order = [self.attr_codes[i] for i in np.argsort(dist) if ok(self.attr_codes[i])][:self.k_attr]
        d_knn = {bc: 1.0 / len(order) for bc in order} if order else {}

        # 統合重み
        weights: dict[str, float] = {}
        ws = [(d_sim, self.w_sim), (d_emb, self.w_emb), (d_knn, self.w_knn)]
        active_w = sum(w for d, w in ws if d)
        for d, w in ws:
            if not d:
                continue
            scale = w / active_w
            for bc, val in d.items():
                weights[bc] = weights.get(bc, 0.0) + scale * val
        return weights

    def predict(self, pairs: pd.DataFrame, qinfo: pd.DataFrame, base: pd.Series,
                exclude_same_cat: bool = False, alpha_resp: float = 0.55,
                w_direct_indiv2: float = 0.28, w_emb_direct: float = 0.0,
                w_cm: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """raw 確率と recenter 済み確率を返す。"""
        from llm_indiv_v2 import BRAND_OVERRIDE_V2, TEST_CAT_MAP_V2
        raw = np.zeros(len(pairs), dtype=np.float64)
        # 回答者インデックス配列
        u_idx = pairs["SampleID"].map(self.sid2i).values
        for qid, g in pairs.groupby("qid", sort=False):
            row = qinfo.loc[qid]
            wts = self._transfer_weights(qid, row, exclude_same_cat)
            wp = np.zeros(self.X_prof.shape[1], dtype=np.float64)
            wr = np.zeros(self.R.shape[1], dtype=np.float64)
            for bc, w in wts.items():
                wp += w * self.brand_w_prof[bc]
                wr += w * self.brand_w_resp[bc]
            sp = self.X_prof @ wp
            sr = self.R @ wr
            # 両成分を標準化してから融合 (プロファイル転移と回答転移のスケールを安定化)
            sp = (sp - sp.mean()) / (sp.std() + 1e-6)
            sr = (sr - sr.mean()) / (sr.std() + 1e-6)
            score = (1.0 - alpha_resp) * sp + alpha_resp * sr
            # 1) 埋め込み Top-K ゼロショット直結プロファイル信号 (京急線/洗剤/ローン/肩こり腰痛等を自動発見!)
            if w_emb_direct > 0 and qid in self.k2i:
                qv = self.Eq[self.k2i[qid]]
                qv = qv / (np.linalg.norm(qv) + 1e-8)
                sims = self.P_emb @ qv
                top_idx = np.argsort(-sims)[:24]
                top_s = sims[top_idx]
                ok_t = top_s > 0.22
                if ok_t.any():
                    top_idx = top_idx[ok_t]
                    top_s = top_s[ok_t]
                    ew = np.exp((top_s - top_s.max()) / 0.06)
                    ew /= ew.sum()
                    se = self.Z_nonbrand[:, top_idx] @ ew
                    se = (se - se.mean()) / (se.std() + 1e-6)
                    score = (1.0 - w_emb_direct) * score + w_emb_direct * se
            # 2) CM ターゲット層親和度 (直交ゼロショット信号)
            if w_cm > 0 and qid in self.cm_cos:
                sc_v = self.cm_cos[qid]
                sc_v = (sc_v - sc_v.mean()) / (sc_v.std() + 1e-6)
                score = (1.0 - w_cm) * score + w_cm * sc_v
            # 3) indiv2 当該カテゴリ直接ゼロショット信号の融合 (未知カテゴリで絶大な威力!)
            if self.P2_z is not None and w_direct_indiv2 > 0:
                bname = str(row["brand_name"]) if "brand_name" in row.index else ""
                if bname in BRAND_OVERRIDE_V2:
                    ik = BRAND_OVERRIDE_V2[bname]
                else:
                    tc = row["test_category"] if ("test_category" in row.index and pd.notna(row["test_category"])) else row["category"]
                    ik = TEST_CAT_MAP_V2.get(str(tc), str(tc))
                if ik in self.P2_z.columns:
                    si = 0.65 * self.P2_z[ik].values + 0.35 * self.P2_rel_z[ik].values
                    si = (si - si.mean()) / (si.std() + 1e-6)
                    score = (1.0 - w_direct_indiv2) * score + w_direct_indiv2 * si
            # ベース率 logit を足して確率化
            b_rate = float(np.clip(base.loc[qid], 0.01, 0.99))
            z = logit(b_rate) + 1.15 * score
            idx = g.index.values
            raw[idx] = expit(z[u_idx[idx]])
        rec = recenter(raw, pairs["qid"], base, 1.0)
        return raw.astype(np.float32), rec.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", nargs="+", default=["L1", "L2", "L3"])
    ap.add_argument("--tag", default="coef_v2")
    ap.add_argument("--lam", type=float, default=900.0)
    ap.add_argument("--lam_resp", type=float, default=450.0)
    ap.add_argument("--alpha_resp", type=float, default=0.50)
    ap.add_argument("--w_direct_indiv2", type=float, default=0.28)
    ap.add_argument("--w_emb_direct", type=float, default=0.0)
    ap.add_argument("--w_cm", type=float, default=0.0)
    ap.add_argument("--no_indiv2", action="store_true")
    ap.add_argument("--predict_test", action="store_true")
    a = ap.parse_args()

    oof_dir = ART / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    for lvl in a.levels:
        t0 = time.time()
        splits = make_splits(lvl)
        parts, fsc = [], []
        for sp in splits:
            tr_q = train_qinfo(sp.train_qids)
            va_q = train_qinfo(sp.valid_qids)
            base_va = calibrated_rate(va_q, tr_q)
            from features import build_long
            va = build_long(sp.valid_qids)
            mdl = CoefTransferV2(lam=a.lam, lam_resp=a.lam_resp, use_indiv2=not a.no_indiv2).fit(tr_q, sp.train_qids)
            raw, pred = mdl.predict(va, va_q, base_va, exclude_same_cat=(lvl == "L2"), alpha_resp=a.alpha_resp,
                                    w_direct_indiv2=a.w_direct_indiv2, w_emb_direct=a.w_emb_direct, w_cm=a.w_cm)
            out = va[["SampleID", "qid"]].copy()
            out["fold"] = sp.fold
            out["y"] = va["y"].values
            out["raw"] = raw
            out["pred"] = pred
            sc = competition_score(out)
            fsc.append(sc.gmean)
            parts.append(out)
        oof = pd.concat(parts, ignore_index=True)
        sc_all = competition_score(oof)
        p_out = oof_dir / f"{a.tag}__{lvl}.parquet"
        oof.to_parquet(p_out, index=False)
        print(f"[{a.tag} {lvl}] ({time.time()-t0:.1f}s) perfold={np.mean(fsc):.5f} | {sc_all} -> {p_out}", flush=True)

    if a.predict_test:
        t0 = time.time()
        meta = question_meta()
        all_qids = meta["qid"].tolist()
        tr_q = train_qinfo(all_qids)
        tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str})
        test = pd.read_csv(FILES["test"]).rename(columns={"QuestionID": "qid"})
        te_q = tq.set_index("qid")[["wave", "n_choices", "qtype", "train_category", "brand_name", "picat", "scale", "test_category"]].rename(
            columns={"train_category": "category"})
        base_te = calibrated_rate(te_q, tr_q)
        mdl = CoefTransferV2(lam=a.lam, lam_resp=a.lam_resp, use_indiv2=not a.no_indiv2).fit(tr_q, all_qids)
        raw, pred = mdl.predict(test[["SampleID", "qid"]], te_q, base_te, exclude_same_cat=False, alpha_resp=a.alpha_resp,
                                w_direct_indiv2=a.w_direct_indiv2, w_emb_direct=a.w_emb_direct, w_cm=a.w_cm)
        p_out = ART / f"testpred_{a.tag}.parquet"
        pd.DataFrame({"RowID": test["RowID"], "SampleID": test["SampleID"], "qid": test["qid"], "pred": pred}).to_parquet(p_out, index=False)
        print(f"[{a.tag} test] ({time.time()-t0:.1f}s) saved -> {p_out} range=[{pred.min():.4f}, {pred.max():.4f}]", flush=True)


if __name__ == "__main__":
    main()
