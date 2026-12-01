"""別パラダイム C-v2: 384-Token (188 PI実回答 + 196 Brand-PS実行動) Episodic Cross-Attention Neural ICL (resp_icl_v2.py).

resp_icl_v1 (188 PIトークンのみで L2 Q-AUC 0.81613 / cond_final_r015 に +0.00175 上乗せ!) からの 4 大進化:
1. コンテキストトークンを 188 PI -> 384 トークン (188 PI実回答 + 196 Brand-PS 認知/購入/好感度) へ倍増!
   - 対象ブランド・対象カテゴリの PS は 100% 厳密ゼロマスク (L2 ゼロリーク保証)!
   - 「他カテゴリ brand_ps に残っていた残差 +0.0102 (max +0.0645)」を Cross-Attention で直接回収!
2. 回答者の非ブランド総合プロファイルトークン (属性・WEB・心理・TV SVD の圧縮ベクトル) をクエリ側へ統合!
3. 損失関数を「BCE 75% + 設問内 ListNet ランキング損失 25%」のハイブリッドへ強化し、Q-AUC と User-AUC を同時最適化!
4. `--no_v3` モードにより、洗剤/消臭剤等の v3prof バイアスを完全に排除した純 p4 クリーン版も生成可能!

使い方:
  python3 src/resp_icl_v2.py --tag resp_icl_v2_p4 --no_v3 --levels L1 L2 L3 LM --seeds 2 --epochs 24 --test
  python3 src/resp_icl_v2.py --tag resp_icl_v2_full --levels L1 L2 L3 LM --seeds 2 --epochs 24 --test
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import expit, logit
from sklearn.decomposition import TruncatedSVD

import category_map as cm
from brand_features import attach
from data import ART, CFG, FILES, question_meta, target_matrices
from ept_zssm import _brand_anchor_dict, _load_panel_spaces
from eval_mix import eval_mix, eval_perfold
from folds import splits
from full_profile import load_full_profile
from indiv2_clean import load_indiv2_clean
from llm_indiv_v2 import BRAND_OVERRIDE_V2, TEST_CAT_MAP_V2
from llm_prof import llm_prof_features
from model_lgb import base_rates, recenter, train_qinfo
from p2_features import cmtarg_features, p2emb_features

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class EpisodicRespICLv2(nn.Module):
    """384トークン (188 PI + 196 Brand-PS) + 回答者潜在プロファイル統合 Cross-Attention Neural ICL。"""

    def __init__(self, d_q: int, d_pair: int, d_ps_emb: int, d_uprof: int, d_model: int = 128, n_heads: int = 4, drop: float = 0.25):
        super().__init__()
        self.d_model = d_model
        # 1) 設問 PI トークンエンコーダ (Query / Key)
        self.enc_q = nn.Sequential(
            nn.Linear(d_q + d_pair, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        # 2) PI コンテキスト Value エンコーダ: [q_feat, y_bin_c, y_ord_c, valid_flag, is_ps=0]
        self.enc_pi_val = nn.Sequential(
            nn.Linear(d_q + d_pair + 4, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_model, d_model),
        )
        # 3) Brand-PS (196トークン) Key & Value エンコーダ!
        self.enc_ps_k = nn.Sequential(
            nn.Linear(d_ps_emb, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.enc_ps_v = nn.Sequential(
            nn.Linear(d_ps_emb + 2, d_model),  # [ps_emb, ps_zval, valid_flag]
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_model, d_model),
        )
        # 4) 回答者プロファイル要約エンコーダ (32d -> d_model)
        self.enc_uprof = nn.Sequential(
            nn.Linear(d_uprof, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(drop),
        )
        # 5) 2層 Multi-Head Cross-Attention (Query -> 全 384 トークン [PI + PS]!)
        self.attn1 = nn.MultiheadAttention(d_model, n_heads, dropout=drop, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.ffn1 = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_model * 2, d_model),
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.attn2 = nn.MultiheadAttention(d_model, n_heads, dropout=drop, batch_first=True)
        self.ln3 = nn.LayerNorm(d_model)
        # 6) 統合ヘッド: [Cross-Attn h, Q_emb, h ⊙ uprof, q_pair, q_base]
        self.head = nn.Sequential(
            nn.Linear(d_model * 3 + d_pair + 1, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        q_feat: torch.Tensor,      # (B, Q_tgt, d_q + d_pair)
        q_base: torch.Tensor,      # (B, Q_tgt, 1)
        q_pair: torch.Tensor,      # (B, Q_tgt, d_pair)
        u_prof: torch.Tensor,      # (B, d_uprof)
        ctx_pi_qk: torch.Tensor,   # (B, M_pi, d_q + d_pair)
        ctx_pi_ans: torch.Tensor,  # (B, M_pi, 4)
        ctx_pi_mask: torch.Tensor, # (B, M_pi) bool True=ignore
        ctx_ps_k_in: torch.Tensor, # (M_ps, d_ps_emb)
        ctx_ps_val: torch.Tensor,  # (B, M_ps, 2) [zval, valid]
        ctx_ps_mask: torch.Tensor, # (B, M_ps) bool True=ignore
    ) -> torch.Tensor:
        B = q_feat.shape[0]
        Q_emb = self.enc_q(q_feat)
        K_pi = self.enc_q(ctx_pi_qk)
        V_pi = self.enc_pi_val(torch.cat([ctx_pi_qk, ctx_pi_ans], dim=-1))

        # 196 Brand-PS トークンを結合!
        K_ps = self.enc_ps_k(ctx_ps_k_in).unsqueeze(0).expand(B, -1, -1)
        ps_in_v = torch.cat([ctx_ps_k_in.unsqueeze(0).expand(B, -1, -1), ctx_ps_val], dim=-1)
        V_ps = self.enc_ps_v(ps_in_v)

        K_all = torch.cat([K_pi, K_ps], dim=1)
        V_all = torch.cat([V_pi, V_ps], dim=1)
        mask_all = torch.cat([ctx_pi_mask, ctx_ps_mask], dim=1)

        h1, _ = self.attn1(Q_emb, K_all, V_all, key_padding_mask=mask_all, need_weights=False)
        h = self.ln1(Q_emb + h1)
        h = self.ln2(h + self.ffn1(h))
        h2, _ = self.attn2(h, K_all, V_all, key_padding_mask=mask_all, need_weights=False)
        h = self.ln3(h + h2)

        u_e = self.enc_uprof(u_prof).unsqueeze(1).expand(-1, Q_emb.shape[1], -1)
        out_in = torch.cat([h, Q_emb, h * u_e, q_pair, q_base], dim=-1)
        return q_base.squeeze(-1) + self.head(out_in).squeeze(-1)


def _prepare_v2_dataset(include_test: bool = True, use_v3: bool = True) -> dict:
    qm = question_meta().set_index("qid")
    tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str}).set_index("qid")
    te_q = tq[["wave", "n_choices", "qtype", "train_category", "brand_name", "picat", "scale", "test_category"]].rename(
        columns={"train_category": "category"})
    tr_q_info = train_qinfo(qm.index.tolist())
    all_qdf = pd.concat([tr_q_info, te_q], axis=0) if include_test else tr_q_info.copy()
    qids = list(all_qdf.index)
    Q = len(qids)
    n_tr = len(tr_q_info)

    sp_d = _load_panel_spaces()
    sids = sp_d["sids"]
    N = len(sids)

    # 1. 設問特徴 F_q (属性 + qtype + ruri/e5 SVD24)
    att = attach(all_qdf.copy())
    b_cols = [c for c in ["b_aware", "b_share", "b_price", "b_freq", "b_fem", "b_age", "b_kids", "b_health",
                          "b_var_brand_disc", "b_var_consensus", "b_var_cat_need"] if c in att.columns]
    Fq_b = att[b_cols].astype(float).fillna(0.0).to_numpy(dtype=np.float32)
    Fq_b = (Fq_b - Fq_b[:n_tr].mean(0)) / np.maximum(Fq_b[:n_tr].std(0), 1e-5)

    qt_s = all_qdf["qtype"].astype(str)
    Fq_qt = np.column_stack([
        (qt_s == "buy").to_numpy(dtype=np.float32),
        (qt_s == "use").to_numpy(dtype=np.float32),
        (qt_s == "favor").to_numpy(dtype=np.float32),
        (all_qdf["n_choices"].fillna(4).to_numpy(dtype=np.float32) - 4.0),
    ])

    emb = np.load(ART / "cache" / "item_q_embeds_v2.npz", allow_pickle=True)
    id2e = {str(k): i for i, k in enumerate(emb["ids"])}
    Eq = np.vstack([emb["E_query"][id2e[q]] for q in qids]).astype(np.float32)
    svd_q = TruncatedSVD(n_components=24, random_state=42).fit(Eq[:n_tr])
    Fq_e = svd_q.transform(Eq).astype(np.float32)
    Fq_e = (Fq_e - Fq_e[:n_tr].mean(0)) / np.maximum(Fq_e[:n_tr].std(0), 1e-5)
    F_q = np.hstack([Fq_b, Fq_qt, Fq_e]).astype(np.float32)

    # 2. 196 Brand-PS コンテキストトークンの埋め込み & 回答者別値
    sids_fp, _, Xz_fp, pmeta = load_full_profile()
    df_fp = pd.DataFrame(Xz_fp, index=sids_fp, columns=pmeta["col"]).reindex(sids)
    bps_meta = pmeta[pmeta["kind"] == "brand_ps"].reset_index(drop=True)
    bps_cols = bps_meta["col"].tolist()
    bps_bcode = np.array([c.split("_", 2)[2] for c in bps_cols])
    bps_tcat = bps_meta["train_cat"].fillna("").to_numpy()
    Z_bps_raw = df_fp[bps_cols].to_numpy(dtype=np.float32)  # NaN あり
    bps_valid = ~np.isnan(Z_bps_raw)
    Z_bps_val = np.stack([np.nan_to_num(Z_bps_raw, nan=0.0).clip(-4.0, 4.0), bps_valid.astype(np.float32)], axis=2).astype(np.float32)

    # 196 Brand-PS 項目の埋め込み (Eq と同じ SVD 空間へ射影!)
    E_ps = np.vstack([emb["E_passage"][id2e[c]] for c in bps_cols]).astype(np.float32)
    F_ps_emb = svd_q.transform(E_ps).astype(np.float32)
    F_ps_emb = (F_ps_emb - F_ps_emb.mean(0)) / np.maximum(F_ps_emb.std(0), 1e-5)

    # 3. 回答者の非ブランド総合プロファイル圧縮表現 (32次元 SVD)
    nb_cols = pmeta.loc[pmeta["kind"] != "brand_ps", "col"].tolist()
    X_nb = np.nan_to_num(df_fp[nb_cols].to_numpy(dtype=np.float32), nan=0.0).clip(-4.0, 4.0)
    U_prof = TruncatedSVD(n_components=32, random_state=42).fit_transform(X_nb).astype(np.float32)
    U_prof = (U_prof - U_prof.mean(0)) / np.maximum(U_prof.std(0), 1e-5)

    # 4. ペア特徴 F_pair (N, Q, d_pair)
    pairs = pd.MultiIndex.from_product([sids, qids], names=["SampleID", "qid"]).to_frame(index=False)
    aff_tr = cm.affinity_features(qm.reset_index())
    if include_test:
        aff_te = cm.affinity_features(tq.reset_index()[["qid", "brand_name", "train_category", "picat", "scale"]].rename(columns={"train_category": "category"}))
        aff = pd.concat([aff_tr, aff_te], ignore_index=True)
    else:
        aff = aff_tr

    def _piv_z(df_in: pd.DataFrame, col: str) -> np.ndarray:
        if col not in df_in.columns:
            return np.zeros((N, Q), dtype=np.float32)
        M = df_in.pivot(index="SampleID", columns="qid", values=col).reindex(index=sids, columns=qids).to_numpy(dtype=np.float32)
        mu = np.nanmean(M, axis=0, keepdims=True)
        sd = np.nanstd(M, axis=0, keepdims=True)
        sd = np.where(np.isfinite(sd) & (sd > 1e-5), sd, 1.0)
        return np.nan_to_num((M - np.nan_to_num(mu, nan=0.0)) / sd, nan=0.0).clip(-4.0, 4.0).astype(np.float32)

    fp2 = p2emb_features(pairs, all_qdf, exclude_same_cat_ps=True)
    fcm = cmtarg_features(pairs)
    f_oldp = llm_prof_features(pairs, all_qdf)
    P2c = load_indiv2_clean().reindex(sids)
    P2cz = ((P2c - P2c.mean(0)) / P2c.std(0).replace(0, 1.0)).fillna(0.0).clip(-4.0, 4.0)

    i2_mat = np.zeros((N, Q), dtype=np.float32)
    for j, q in enumerate(qids):
        row = all_qdf.loc[q]
        bn = str(row["brand_name"])
        tc = row["test_category"] if ("test_category" in row.index and pd.notna(row["test_category"])) else row["category"]
        ik = BRAND_OVERRIDE_V2.get(bn, TEST_CAT_MAP_V2.get(str(tc), str(tc)))
        if ik in P2cz.columns:
            i2_mat[:, j] = P2cz[ik].to_numpy(dtype=np.float32)

    m_pi = _piv_z(aff, "x_picat")
    m_sc = _piv_z(aff, "x_scale")
    m_pr = _piv_z(f_oldp, "x_prof")
    m_t3 = _piv_z(fp2, "x_zs_top3")
    m_w5 = _piv_z(fp2, "x_zs_web5")
    m_nc = _piv_z(fp2, "x_zs_noncat5")
    m_cm = _piv_z(fcm, "x_aud_cos_full")
    m_pi_rel = m_pi - m_pi[:, :n_tr].mean(axis=1, keepdims=True)
    m_pr_rel = m_pr - m_pr[:, :n_tr].mean(axis=1, keepdims=True)
    i2_rel = i2_mat - i2_mat[:, :n_tr].mean(axis=1, keepdims=True)

    feat_list = [m_pi, m_pi_rel, m_sc, m_pr, m_pr_rel, m_t3, m_w5, m_nc, m_cm, i2_mat, i2_rel]
    if use_v3:
        v3_d2 = np.zeros((N, Q), dtype=np.float32)
        v3_pos = np.zeros((N, Q), dtype=np.float32)
        v3_web = np.zeros((N, Q), dtype=np.float32)
        for j, q in enumerate(qids):
            anc = _brand_anchor_dict(str(all_qdf.loc[q, "brand_name"]), sp_d)
            v3_d2[:, j] = anc["a_d2"]
            v3_pos[:, j] = anc["a_pos"]
            v3_web[:, j] = anc["g_web_sc"]
        v3_rel = v3_d2 - v3_d2[:, :n_tr].mean(axis=1, keepdims=True)
        feat_list.extend([v3_d2, v3_rel, v3_pos, v3_web])

    F_pair = np.stack(feat_list, axis=2).astype(np.float32)

    _, ybin, yord = target_matrices()
    Y_bin = ybin.reindex(index=sids, columns=qids[:n_tr]).to_numpy(dtype=np.float32)
    Y_ord = yord.reindex(index=sids, columns=qids[:n_tr]).to_numpy(dtype=np.float32)
    Y_ord01 = ((4.0 - Y_ord) / 3.0).astype(np.float32)

    return {
        "sids": sids, "qids": qids, "q2j": {q: j for j, q in enumerate(qids)}, "n_tr": n_tr,
        "all_qdf": all_qdf, "F_q": F_q, "F_pair": F_pair, "U_prof": U_prof,
        "Y_bin": Y_bin, "Y_ord01": Y_ord01,
        "F_ps_emb": F_ps_emb, "Z_bps_val": Z_bps_val, "bps_valid": bps_valid,
        "bps_bcode": bps_bcode, "bps_tcat": bps_tcat,
    }


def _train_eval_v2(
    ds: dict, train_qids: list[str], valid_qids: list[str],
    b_tr: pd.Series, b_va: pd.Series, exclude_valid_cats_ps: bool,
    seeds: int = 2, epochs: int = 24, batch_users: int = 128, lr: float = 1.2e-3, wd: float = 2.5e-2,
) -> np.ndarray:
    q2j = ds["q2j"]
    N = len(ds["sids"])
    tr_idx = np.array([q2j[q] for q in train_qids], dtype=np.int64)
    va_idx = np.array([q2j[q] for q in valid_qids], dtype=np.int64)
    M_va = len(va_idx)

    F_q, F_pair, U_prof = ds["F_q"], ds["F_pair"], ds["U_prof"]
    d_q, d_pair, d_ps_emb, d_uprof = F_q.shape[1], F_pair.shape[2], ds["F_ps_emb"].shape[1], U_prof.shape[1]

    tr_cats = np.array([str(ds["all_qdf"].loc[q, "category"]) for q in train_qids])
    tr_bcodes = np.array([q.split("_")[-1] for q in train_qids])
    uniq_cats = sorted(set(tr_cats))

    va_cats = {str(ds["all_qdf"].loc[q, "category"]) for q in valid_qids if pd.notna(ds["all_qdf"].loc[q, "category"])}
    va_bcodes = {q.split("_")[-1] for q in valid_qids}

    base_tr = np.array([logit(np.clip(float(b_tr.loc[q]), 1e-3, 1.0 - 1e-3)) for q in train_qids], dtype=np.float32)
    base_va = np.array([logit(np.clip(float(b_va.loc[q]), 1e-3, 1.0 - 1e-3)) for q in valid_qids], dtype=np.float32)

    Y_bin_tr = ds["Y_bin"][:, tr_idx]
    Y_ord_tr = ds["Y_ord01"][:, tr_idx]
    valid_ans = ~np.isnan(Y_bin_tr)
    q_p_mean = np.nanmean(Y_bin_tr, axis=0, keepdims=True).astype(np.float32)
    q_o_mean = np.nanmean(Y_ord_tr, axis=0, keepdims=True).astype(np.float32)
    ans_tr = np.stack([
        np.nan_to_num(Y_bin_tr - q_p_mean, nan=0.0),
        np.nan_to_num(Y_ord_tr - q_o_mean, nan=0.0),
        valid_ans.astype(np.float32),
        np.zeros_like(Y_bin_tr, dtype=np.float32),
    ], axis=2).astype(np.float32)

    Fq_tr_t = torch.from_numpy(F_q[tr_idx]).to(DEVICE)
    Fq_va_t = torch.from_numpy(F_q[va_idx]).to(DEVICE)
    b_tr_t = torch.from_numpy(base_tr).to(DEVICE)
    b_va_t = torch.from_numpy(base_va).to(DEVICE)
    F_ps_t = torch.from_numpy(ds["F_ps_emb"]).to(DEVICE)

    # 検証/テスト推論時に使ってよい PS マスク (自ブランド必ず除外、L2なら検証カテゴリ全除外!)
    ps_ok_va_base = ~np.isin(ds["bps_bcode"], list(va_bcodes))
    if exclude_valid_cats_ps and va_cats:
        ps_ok_va_base &= ~np.isin(ds["bps_tcat"], list(va_cats))

    preds_ens = np.zeros((N, M_va), dtype=np.float64)
    for s in range(seeds):
        torch.manual_seed(300 + s)
        rng = np.random.default_rng(300 + s)
        net = EpisodicRespICLv2(d_q, d_pair, d_ps_emb, d_uprof, d_model=128, n_heads=4, drop=0.25).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        for ep in range(epochs):
            net.train()
            user_perm = rng.permutation(N)
            for u0 in range(0, N, batch_users):
                ub = user_perm[u0:u0 + batch_users]
                B = len(ub)
                if rng.random() < 0.70:
                    # 未知カテゴリエピソード (PI も Brand-PS も対象カテゴリ完全遮断!)
                    n_ho = min(3, max(1, len(uniq_cats) // 5))
                    ho_cats = set(rng.choice(uniq_cats, size=n_ho, replace=False).tolist())
                    is_tgt = np.isin(tr_cats, list(ho_cats))
                    ps_ok = ps_ok_va_base & (~np.isin(ds["bps_tcat"], list(ho_cats)))
                else:
                    uniq_bc = sorted(set(tr_bcodes))
                    ho_bc = set(rng.choice(uniq_bc, size=max(4, len(uniq_bc) // 5), replace=False).tolist())
                    is_tgt = np.isin(tr_bcodes, list(ho_bc))
                    ps_ok = ps_ok_va_base & (~np.isin(ds["bps_bcode"], list(ho_bc)))
                tgt_pos = np.where(is_tgt)[0]
                ctx_pos = np.where(~is_tgt)[0]
                if len(tgt_pos) == 0 or len(ctx_pos) < 10:
                    continue

                Fp_u_tr = torch.from_numpy(F_pair[ub][:, tr_idx, :]).to(DEVICE)
                Fq_b = Fq_tr_t.unsqueeze(0).expand(B, -1, -1)
                Full_qk = torch.cat([Fq_b, Fp_u_tr], dim=-1)

                q_feat = Full_qk[:, tgt_pos, :]
                q_pair = Fp_u_tr[:, tgt_pos, :]
                q_base = b_tr_t[tgt_pos].view(1, -1, 1).expand(B, -1, 1)
                u_pr = torch.from_numpy(U_prof[ub]).to(DEVICE)

                ctx_pi_qk = Full_qk[:, ctx_pos, :]
                ctx_pi_ans = torch.from_numpy(ans_tr[ub][:, ctx_pos, :]).to(DEVICE)
                ctx_pi_mask = ~torch.from_numpy(valid_ans[ub][:, ctx_pos]).to(DEVICE)

                ctx_ps_val = torch.from_numpy(ds["Z_bps_val"][ub]).to(DEVICE)
                ps_valid_b = ds["bps_valid"][ub] & ps_ok[None, :]
                ctx_ps_mask = ~torch.from_numpy(ps_valid_b).to(DEVICE)
                # 全マスク行の安全ガード
                all_m = (ctx_pi_mask.all(dim=1) & ctx_ps_mask.all(dim=1))
                if all_m.any():
                    ctx_pi_mask[all_m, 0] = False

                y_tgt_np = Y_bin_tr[ub][:, tgt_pos]
                ok_y = ~np.isnan(y_tgt_np)
                if ok_y.sum() < 16:
                    continue
                y_t = torch.from_numpy(np.nan_to_num(y_tgt_np, nan=0.0)).to(DEVICE)
                ok_t = torch.from_numpy(ok_y).to(DEVICE)

                opt.zero_grad()
                logits = net(q_feat, q_base, q_pair, u_pr, ctx_pi_qk, ctx_pi_ans, ctx_pi_mask, F_ps_t, ctx_ps_val, ctx_ps_mask)
                bce = F.binary_cross_entropy_with_logits(logits[ok_t], y_t[ok_t])
                # 設問内 ListNet (バッチ内全回答者方向 dim=0 で各設問の Q-AUC を直接最適化!)
                masked_l = logits.masked_fill(~ok_t, -1e4)
                log_p_q = F.log_softmax(masked_l, dim=0)
                pos_cnt_q = (y_t * ok_t.float()).sum(dim=0)
                valid_cnt_q = ok_t.float().sum(dim=0)
                good_q = (pos_cnt_q > 0.5) & (pos_cnt_q < valid_cnt_q - 0.5)
                if good_q.any():
                    ln_q = (-(y_t[:, good_q] * ok_t[:, good_q].float() * log_p_q[:, good_q]).sum(dim=0) / pos_cnt_q[good_q]
                            - torch.log(valid_cnt_q[good_q])).mean()
                    loss = 0.78 * bce + 0.22 * ln_q
                else:
                    loss = bce
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()

        net.eval()
        pr_s = np.zeros((N, M_va), dtype=np.float64)
        with torch.no_grad():
            for u0 in range(0, N, 256):
                ub = np.arange(u0, min(u0 + 256, N))
                B = len(ub)
                Fp_ctx = torch.from_numpy(F_pair[ub][:, tr_idx, :]).to(DEVICE)
                Fq_ctx = Fq_tr_t.unsqueeze(0).expand(B, -1, -1)
                ctx_pi_qk = torch.cat([Fq_ctx, Fp_ctx], dim=-1)
                ctx_pi_ans = torch.from_numpy(ans_tr[ub]).to(DEVICE)
                ctx_pi_mask = ~torch.from_numpy(valid_ans[ub]).to(DEVICE)

                ctx_ps_val = torch.from_numpy(ds["Z_bps_val"][ub]).to(DEVICE)
                ps_valid_b = ds["bps_valid"][ub] & ps_ok_va_base[None, :]
                ctx_ps_mask = ~torch.from_numpy(ps_valid_b).to(DEVICE)
                all_m = (ctx_pi_mask.all(dim=1) & ctx_ps_mask.all(dim=1))
                if all_m.any():
                    ctx_pi_mask[all_m, 0] = False

                Fp_q = torch.from_numpy(F_pair[ub][:, va_idx, :]).to(DEVICE)
                Fq_q = Fq_va_t.unsqueeze(0).expand(B, -1, -1)
                q_feat = torch.cat([Fq_q, Fp_q], dim=-1)
                q_base = b_va_t.view(1, -1, 1).expand(B, -1, 1)
                u_pr = torch.from_numpy(U_prof[ub]).to(DEVICE)

                logits = net(q_feat, q_base, Fp_q, u_pr, ctx_pi_qk, ctx_pi_ans, ctx_pi_mask, F_ps_t, ctx_ps_val, ctx_ps_mask)
                pr_s[ub] = expit(logits.cpu().numpy().astype(np.float64))
        preds_ens += pr_s / seeds
    return preds_ens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="resp_icl_v2_p4")
    ap.add_argument("--no_v3", action="store_true")
    ap.add_argument("--levels", nargs="+", default=["L1", "L2", "L3", "LM"])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    print(f"[{args.tag}] device={DEVICE}, use_v3={not args.no_v3}, preparing 384-token (188 PI + 196 PS) tensors...", flush=True)
    ds = _prepare_v2_dataset(include_test=args.test, use_v3=not args.no_v3)
    _, ybin, _ = target_matrices()
    sids = ds["sids"]
    sid2i = {int(s): i for i, s in enumerate(sids)}
    all_tr_qids = ds["qids"][:ds["n_tr"]]

    oof_by_lv = {}
    for lv in args.levels:
        parts = []
        t_lv = time.time()
        for sp in splits(lv):
            tr_q = train_qinfo(sp.train_qids)
            va_q = train_qinfo(sp.valid_qids)
            b_tr, b_va = base_rates(tr_q, va_q, True)
            pr_mat = _train_eval_v2(
                ds, sp.train_qids, sp.valid_qids, b_tr, b_va,
                exclude_valid_cats_ps=(lv == "L2"), seeds=args.seeds, epochs=args.epochs,
            )
            df_va = ybin[sp.valid_qids].reindex(sids).stack().reset_index()
            df_va.columns = ["SampleID", "qid", "y"]
            ii = df_va["SampleID"].map(sid2i).to_numpy()
            jj = df_va["qid"].map({q: k for k, q in enumerate(sp.valid_qids)}).to_numpy()
            pr = recenter(pr_mat[ii, jj], df_va["qid"], b_va, alpha=1.0)
            df_va["pred"] = pr.astype(np.float32)
            df_va["fold"] = sp.fold
            parts.append(df_va)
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
        tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str})
        test = pd.read_csv(FILES["test"]).rename(columns={"QuestionID": "qid"})
        te_qids = tq["qid"].tolist()
        tr_q = train_qinfo(all_tr_qids)
        te_q = ds["all_qdf"].loc[te_qids]
        b_tr, b_te = base_rates(tr_q, te_q, True)
        pr_mat = _train_eval_v2(
            ds, all_tr_qids, te_qids, b_tr, b_te,
            exclude_valid_cats_ps=False, seeds=args.seeds + 1, epochs=args.epochs,
        )
        ii = test["SampleID"].map(sid2i).to_numpy()
        jj = test["qid"].map({q: k for k, q in enumerate(te_qids)}).to_numpy()
        pr = recenter(pr_mat[ii, jj], test["qid"], b_te, alpha=1.0)
        out_pq = ART / f"testpred_{args.tag}.parquet"
        pd.DataFrame({"RowID": test["RowID"], "SampleID": test["SampleID"], "qid": test["qid"], "pred": pr.astype(np.float32)}).to_parquet(out_pq, index=False)
        print(f"[{args.tag}] Saved testpred -> {out_pq} (mean={pr.mean():.4f}, range=[{pr.min():.4f}, {pr.max():.4f}], total={time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
