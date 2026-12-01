"""別パラダイム C: Episodic Cross-Attention Neural In-Context Learner (resp_icl_transformer.py).

従来の縦方向 GBDT/Two-Tower NN と 180 度異なる、回答者の「実際の学習設問回答シーケンス」に直接
Multi-Head Cross-Attention を張る Episodic Meta-Learning Transformer (PyTorch MPS):

仕組み:
1. 回答者 i の「コンテキスト集合」= 学習設問 k=1..M_ctx における観測タプル
   (設問埋め込み e_k, ブランド属性 b_k, 設問タイプ qtype_k, 回答者×設問親和性 x_{ik},
    実際の二値回答 y_{ik}^bin, 実際の順序回答 y_{ik}^ord, 回答有無マスク m_{ik})。
   さらに 98 ブランド PS (対象カテゴリ完全除外!) の応答もコンテキストトークンとして同時入力!
2. 「クエリ設問 q」= (設問埋め込み e_q, ブランド属性 b_q, 設問タイプ qtype_q, 回答者×設問親和性 x_{iq})。
3. クエリ設問 q が回答者 i の過去の全実回答トークンに Multi-Head Cross-Attention を張り、
   「この回答者 i が過去どのタイプの設問・どのブランド群に 1 を付け、どれに 0 を付けたか」を
   動的に読み出して、未知カテゴリ設問 q の回答確率を直接予測する!
4. 学習時は毎エポック、学習 16 カテゴリからランダムに 1〜3 カテゴリを丸ごと抜いてクエリ役にし、
   残りカテゴリの実回答だけをコンテキストにする「Episodic Leave-Category-Out Meta-Training」を実行!
   -> テスト未知 70 問と全く同じ構造 (他カテゴリの実回答から未知カテゴリを推論) を直接 End-to-End 最適化!

使い方:
  python3 src/resp_icl_transformer.py --tag resp_icl_v1 --levels L1 L2 L3 LM --seeds 2 --epochs 18 --test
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
from brand_features import attach, calibrated_rate
from data import ART, CFG, FILES, question_meta, target_matrices
from ept_zssm import _brand_anchor_dict, _load_panel_spaces
from eval_mix import eval_mix, eval_perfold
from folds import splits
from full_profile import load_full_profile
from indiv2_clean import load_indiv2_clean
from llm_indiv_v2 import BRAND_OVERRIDE_V2, TEST_CAT_MAP_V2
from metric import competition_score
from model_lgb import base_rates, recenter, train_qinfo
from p2_features import cmtarg_features, p2emb_features

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class EpisodicRespICL(nn.Module):
    """回答者の過去実回答シーケンス (N_batch, M_ctx, d_ctx) に対する Multi-Head Cross-Attention ICL。"""

    def __init__(self, d_q: int, d_pair: int, d_ans: int = 3, d_model: int = 96, n_heads: int = 4, drop: float = 0.25):
        super().__init__()
        self.d_model = d_model
        # クエリ/キー共通の「設問 + ペア親和性」エンコーダ
        self.enc_qk = nn.Sequential(
            nn.Linear(d_q + d_pair, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        # コンテキスト Value エンコーダ: 「設問 + ペア親和性 + 実回答(y_bin, y_ord, valid_mask)」
        self.enc_val = nn.Sequential(
            nn.Linear(d_q + d_pair + d_ans, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_model, d_model),
        )
        # 2層 Cross-Attention + Residual FFN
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
        # 直接ベースヘッド + Cross-Attention 統合出力ヘッド
        self.head = nn.Sequential(
            nn.Linear(d_model * 2 + d_pair + 1, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        q_feat: torch.Tensor,      # (B, Q_tgt, d_q + d_pair)
        q_base: torch.Tensor,      # (B, Q_tgt, 1)  calibrated logit base rate
        q_pair: torch.Tensor,      # (B, Q_tgt, d_pair)
        ctx_qk: torch.Tensor,      # (B, M_ctx, d_q + d_pair)
        ctx_ans: torch.Tensor,     # (B, M_ctx, 3)  [y_bin_centered, y_ord_centered, valid_mask]
        ctx_mask: torch.Tensor,    # (B, M_ctx) bool: True = IGNORE (self/same-cat/missing)
    ) -> torch.Tensor:
        Q_emb = self.enc_qk(q_feat)
        K_emb = self.enc_qk(ctx_qk)
        V_emb = self.enc_val(torch.cat([ctx_qk, ctx_ans], dim=-1))

        # Layer 1 Cross-Attention: 各クエリ設問が回答者の全過去回答にアテンションを張る
        h1, _ = self.attn1(Q_emb, K_emb, V_emb, key_padding_mask=ctx_mask, need_weights=False)
        h = self.ln1(Q_emb + h1)
        h = self.ln2(h + self.ffn1(h))
        # Layer 2 Cross-Attention: 1段目の文脈表現で再度過去回答を精査
        h2, _ = self.attn2(h, K_emb, V_emb, key_padding_mask=ctx_mask, need_weights=False)
        h = self.ln3(h + h2)

        out_in = torch.cat([h, Q_emb, q_pair, q_base], dim=-1)
        return q_base.squeeze(-1) + self.head(out_in).squeeze(-1)


def _prepare_all_question_tensors(include_test: bool = True) -> dict:
    """学習 188 問 (+ テスト 138 問) すべての設問特徴 F_q (Q_tot, d_q) と
    回答者×設問ペア特徴 F_pair (N, Q_tot, d_pair) を完全ゼロリークで一括構築。"""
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

    # 1. 設問側特徴 F_q: ブランド属性 + qtype ワンホット + ruri/e5 SVD24
    att = attach(all_qdf.copy())
    b_cols = [c for c in ["b_aware", "b_share", "b_price", "b_freq", "b_fem", "b_age", "b_kids", "b_health",
                          "b_var_brand_disc", "b_var_consensus", "b_var_cat_need"] if c in att.columns]
    Fq_b = att[b_cols].astype(float).fillna(0.0).to_numpy(dtype=np.float32)
    Fq_b = (Fq_b - Fq_b[:n_tr].mean(0)) / np.maximum(Fq_b[:n_tr].std(0), 1e-5)

    # qtype グループ (buy / use / favor / other) + n_choices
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
    svd = TruncatedSVD(n_components=24, random_state=42).fit(Eq[:n_tr])
    Fq_e = svd.transform(Eq).astype(np.float32)
    Fq_e = (Fq_e - Fq_e[:n_tr].mean(0)) / np.maximum(Fq_e[:n_tr].std(0), 1e-5)

    F_q = np.hstack([Fq_b, Fq_qt, Fq_e]).astype(np.float32)

    # 2. ペア特徴 F_pair (N, Q, d_pair): 非ブランドプロファイルとの親和性のみ (完全ゼロリーク!)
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
        M = np.nan_to_num((M - np.nan_to_num(mu, nan=0.0)) / sd, nan=0.0).clip(-4.0, 4.0)
        return M.astype(np.float32)

    fp2 = p2emb_features(pairs, all_qdf, exclude_same_cat_ps=True)
    fcm = cmtarg_features(pairs)
    P2c = load_indiv2_clean().reindex(sids)
    P2cz = ((P2c - P2c.mean(0)) / P2c.std(0).replace(0, 1.0)).fillna(0.0).clip(-4.0, 4.0)

    v3_d2 = np.zeros((N, Q), dtype=np.float32)
    v3_pos = np.zeros((N, Q), dtype=np.float32)
    v3_neg = np.zeros((N, Q), dtype=np.float32)
    v3_pi = np.zeros((N, Q), dtype=np.float32)
    v3_web = np.zeros((N, Q), dtype=np.float32)
    v3_demo = np.zeros((N, Q), dtype=np.float32)
    i2_mat = np.zeros((N, Q), dtype=np.float32)
    for j, q in enumerate(qids):
        row = all_qdf.loc[q]
        bn = str(row["brand_name"])
        anc = _brand_anchor_dict(bn, sp_d)
        v3_d2[:, j] = anc["a_d2"]
        v3_pos[:, j] = anc["a_pos"]
        v3_neg[:, j] = anc["a_neg"]
        v3_pi[:, j] = anc["g_pi"]
        v3_web[:, j] = anc["g_web_sc"]
        v3_demo[:, j] = anc["g_demo"]
        tc = row["test_category"] if ("test_category" in row.index and pd.notna(row["test_category"])) else row["category"]
        ik = BRAND_OVERRIDE_V2.get(bn, TEST_CAT_MAP_V2.get(str(tc), str(tc)))
        if ik in P2cz.columns:
            i2_mat[:, j] = P2cz[ik].to_numpy(dtype=np.float32)

    m_pi = _piv_z(aff, "x_picat")
    m_sc = _piv_z(aff, "x_scale")
    m_t3 = _piv_z(fp2, "x_zs_top3")
    m_w5 = _piv_z(fp2, "x_zs_web5")
    m_nc = _piv_z(fp2, "x_zs_noncat5")
    m_cm = _piv_z(fcm, "x_aud_cos_full")

    # 回答者内相対 (m_pi_rel, v3_d2_rel, i2_rel) も入れる
    m_pi_rel = m_pi - m_pi[:, :n_tr].mean(axis=1, keepdims=True)
    v3_d2_rel = v3_d2 - v3_d2[:, :n_tr].mean(axis=1, keepdims=True)
    i2_rel = i2_mat - i2_mat[:, :n_tr].mean(axis=1, keepdims=True)

    F_pair = np.stack([
        m_pi, m_pi_rel, m_sc, m_t3, m_w5, m_nc, m_cm,
        v3_d2, v3_d2_rel, v3_pos, v3_neg, v3_pi, v3_web, v3_demo, i2_mat, i2_rel,
    ], axis=2).astype(np.float32)

    _, ybin, yord = target_matrices()
    Y_bin = ybin.reindex(index=sids, columns=qids[:n_tr]).to_numpy(dtype=np.float32)
    Y_ord = yord.reindex(index=sids, columns=qids[:n_tr]).to_numpy(dtype=np.float32)
    # 順序スコアを [0,1] (高いほど肯定) へ正規化
    Y_ord01 = ((4.0 - Y_ord) / 3.0).astype(np.float32)

    return {
        "sids": sids,
        "qids": qids,
        "q2j": {q: j for j, q in enumerate(qids)},
        "n_tr": n_tr,
        "all_qdf": all_qdf,
        "F_q": F_q,
        "F_pair": F_pair,
        "Y_bin": Y_bin,
        "Y_ord01": Y_ord01,
    }


def _train_eval_fold(
    ds: dict, train_qids: list[str], valid_qids: list[str],
    b_tr: pd.Series, b_va: pd.Series,
    seeds: int = 2, epochs: int = 18, batch_users: int = 128, lr: float = 1.5e-3, wd: float = 2e-2,
) -> np.ndarray:
    """Episodic Leave-Category-Out Meta-Training で学習し、valid_qids 全予測行列 (N, Q_va) を返す。"""
    q2j = ds["q2j"]
    N = len(ds["sids"])
    tr_idx = np.array([q2j[q] for q in train_qids], dtype=np.int64)
    va_idx = np.array([q2j[q] for q in valid_qids], dtype=np.int64)
    M_tr = len(tr_idx)
    M_va = len(va_idx)

    F_q = ds["F_q"]
    F_pair = ds["F_pair"]
    d_q = F_q.shape[1]
    d_pair = F_pair.shape[2]

    # 学習設問のカテゴリ ID & ブランドコード (エピソード分割・自己マスク用)
    tr_cats = np.array([str(ds["all_qdf"].loc[q, "category"]) for q in train_qids])
    tr_bcodes = np.array([q.split("_")[-1] for q in train_qids])
    uniq_cats = sorted(set(tr_cats))

    # ベース率 logit
    base_tr = np.array([logit(np.clip(float(b_tr.loc[q]), 1e-3, 1.0 - 1e-3)) for q in train_qids], dtype=np.float32)
    base_va = np.array([logit(np.clip(float(b_va.loc[q]), 1e-3, 1.0 - 1e-3)) for q in valid_qids], dtype=np.float32)

    # コンテキスト用の全回答者×全学習設問テンソル (CPU常駐、ミニバッチのみ MPS 転送)
    Y_bin_tr = ds["Y_bin"][:, tr_idx]       # (N, M_tr), NaN あり
    Y_ord_tr = ds["Y_ord01"][:, tr_idx]
    valid_ans = ~np.isnan(Y_bin_tr)
    # 回答トークンの値: [y_bin - base_prob, y_ord01 - 0.5, valid_flag] (設問平均を引いた純個人偏差も情報になる!)
    q_p_mean = np.nanmean(Y_bin_tr, axis=0, keepdims=True).astype(np.float32)
    q_o_mean = np.nanmean(Y_ord_tr, axis=0, keepdims=True).astype(np.float32)
    ans_tr = np.stack([
        np.nan_to_num(Y_bin_tr - q_p_mean, nan=0.0),
        np.nan_to_num(Y_ord_tr - q_o_mean, nan=0.0),
        valid_ans.astype(np.float32),
    ], axis=2).astype(np.float32)  # (N, M_tr, 3)

    Fq_tr_t = torch.from_numpy(F_q[tr_idx]).to(DEVICE)   # (M_tr, d_q)
    Fq_va_t = torch.from_numpy(F_q[va_idx]).to(DEVICE)   # (M_va, d_q)
    b_tr_t = torch.from_numpy(base_tr).to(DEVICE)        # (M_tr,)
    b_va_t = torch.from_numpy(base_va).to(DEVICE)        # (M_va,)

    preds_ens = np.zeros((N, M_va), dtype=np.float64)
    for s in range(seeds):
        torch.manual_seed(200 + s)
        rng = np.random.default_rng(200 + s)
        net = EpisodicRespICL(d_q=d_q, d_pair=d_pair, d_ans=3, d_model=96, n_heads=4, drop=0.25).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        for ep in range(epochs):
            net.train()
            user_perm = rng.permutation(N)
            # エピソード学習: 各ミニバッチごとに、学習設問から「既知モード (ランダム 25% ブランド抜き)」と
            # 「未知カテゴリモード (ランダム 2〜3 カテゴリ丸ごと抜き!)」を半々でサンプリングして学習!
            for u0 in range(0, N, batch_users):
                ub = user_perm[u0:u0 + batch_users]
                B = len(ub)
                if rng.random() < 0.65:
                    # 未知カテゴリエピソード (テスト未知70問の完全シミュレーション!)
                    n_ho = min(3, max(1, len(uniq_cats) // 5))
                    ho_cats = set(rng.choice(uniq_cats, size=n_ho, replace=False).tolist())
                    is_tgt = np.isin(tr_cats, list(ho_cats))
                else:
                    # 既知ブランド抜きエピソード (テスト既知68問のシミュレーション!)
                    uniq_bc = sorted(set(tr_bcodes))
                    ho_bc = set(rng.choice(uniq_bc, size=max(4, len(uniq_bc) // 5), replace=False).tolist())
                    is_tgt = np.isin(tr_bcodes, list(ho_bc))
                tgt_pos = np.where(is_tgt)[0]
                ctx_pos = np.where(~is_tgt)[0]
                if len(tgt_pos) == 0 or len(ctx_pos) < 10:
                    continue

                # Build batch tensors on MPS
                Fp_u_tr = torch.from_numpy(F_pair[ub][:, tr_idx, :]).to(DEVICE)  # (B, M_tr, d_pair)
                Fq_b = Fq_tr_t.unsqueeze(0).expand(B, -1, -1)                    # (B, M_tr, d_q)
                Full_qk = torch.cat([Fq_b, Fp_u_tr], dim=-1)

                q_feat = Full_qk[:, tgt_pos, :]
                q_pair = Fp_u_tr[:, tgt_pos, :]
                q_base = b_tr_t[tgt_pos].view(1, -1, 1).expand(B, -1, 1)

                ctx_qk = Full_qk[:, ctx_pos, :]
                ctx_ans = torch.from_numpy(ans_tr[ub][:, ctx_pos, :]).to(DEVICE)
                # 無回答のコンテキストトークンをマスク
                ctx_valid = torch.from_numpy(valid_ans[ub][:, ctx_pos]).to(DEVICE)
                ctx_mask = ~ctx_valid
                # 万一全マスク行があれば先頭1個だけ開ける (NaN 防止)
                all_m = ctx_mask.all(dim=1)
                if all_m.any():
                    ctx_mask[all_m, 0] = False

                y_tgt_np = Y_bin_tr[ub][:, tgt_pos]
                ok_y = ~np.isnan(y_tgt_np)
                if ok_y.sum() < 16:
                    continue
                y_t = torch.from_numpy(np.nan_to_num(y_tgt_np, nan=0.0)).to(DEVICE)
                ok_t = torch.from_numpy(ok_y).to(DEVICE)

                opt.zero_grad()
                logits = net(q_feat, q_base, q_pair, ctx_qk, ctx_ans, ctx_mask)
                loss = F.binary_cross_entropy_with_logits(logits[ok_t], y_t[ok_t])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()

        # 推論: 全学習設問 (tr_idx) をコンテキストにして valid_qids (va_idx) を一括予測!
        net.eval()
        pr_s = np.zeros((N, M_va), dtype=np.float64)
        with torch.no_grad():
            for u0 in range(0, N, 256):
                ub = np.arange(u0, min(u0 + 256, N))
                B = len(ub)
                Fp_ctx = torch.from_numpy(F_pair[ub][:, tr_idx, :]).to(DEVICE)
                Fq_ctx = Fq_tr_t.unsqueeze(0).expand(B, -1, -1)
                ctx_qk = torch.cat([Fq_ctx, Fp_ctx], dim=-1)
                ctx_ans = torch.from_numpy(ans_tr[ub]).to(DEVICE)
                ctx_mask = ~torch.from_numpy(valid_ans[ub]).to(DEVICE)
                all_m = ctx_mask.all(dim=1)
                if all_m.any():
                    ctx_mask[all_m, 0] = False

                Fp_q = torch.from_numpy(F_pair[ub][:, va_idx, :]).to(DEVICE)
                Fq_q = Fq_va_t.unsqueeze(0).expand(B, -1, -1)
                q_feat = torch.cat([Fq_q, Fp_q], dim=-1)
                q_base = b_va_t.view(1, -1, 1).expand(B, -1, 1)

                logits = net(q_feat, q_base, Fp_q, ctx_qk, ctx_ans, ctx_mask)
                pr_s[ub] = expit(logits.cpu().numpy().astype(np.float64))
        preds_ens += pr_s / seeds
    return preds_ens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="resp_icl_v1")
    ap.add_argument("--levels", nargs="+", default=["L1", "L2", "L3", "LM"])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    print(f"[{args.tag}] device={DEVICE}, preparing full episodic tensors...", flush=True)
    ds = _prepare_all_question_tensors(include_test=args.test)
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
            pr_mat = _train_eval_fold(ds, sp.train_qids, sp.valid_qids, b_tr, b_va, seeds=args.seeds, epochs=args.epochs)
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
        pr_mat = _train_eval_fold(ds, all_tr_qids, te_qids, b_tr, b_te, seeds=args.seeds + 1, epochs=args.epochs)
        ii = test["SampleID"].map(sid2i).to_numpy()
        jj = test["qid"].map({q: k for k, q in enumerate(te_qids)}).to_numpy()
        pr = recenter(pr_mat[ii, jj], test["qid"], b_te, alpha=1.0)
        out_pq = ART / f"testpred_{args.tag}.parquet"
        pd.DataFrame({"RowID": test["RowID"], "SampleID": test["SampleID"], "qid": test["qid"], "pred": pr.astype(np.float32)}).to_parquet(out_pq, index=False)
        print(f"[{args.tag}] Saved testpred -> {out_pq} (mean={pr.mean():.4f}, range=[{pr.min():.4f}, {pr.max():.4f}], total={time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
