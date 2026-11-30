"""Phase 3: 1,500+ 練習設問（補助設問 + 本設問）を用いた Zero-Shot Cross-Attention + Signed Bilinear メタ学習モデル。

特徴:
- 入力回答者表現は全非ブランドプロファイル 1,579 列 (MAIN + WEB 538 + MAG 132)。
  学習ブランド PS は入力に含めないため、既知・未知・テストの全設問が 100% 同一条件。
- 訓練タスクは学習フォールドの PI 本設問だけでなく、配布データ内の全補助設問
  （PI_CAT / PS_CAT / PI_Scale / CAT_INFO / GOODS / STORE / RAIL / STATION / WEB / MAG / SYM / HOB / SEN / 他カテゴリ brand_ps ≒ 1,300+ 問）を
  厳密な自己グループ・検証カテゴリ遮断マスク付きで同時学習する。
- Cross-Attention（ピンポイント直結項目の自動発見）+ Signed Bilinear（負相関・広域プロファイル重み生成）
  + User/Question Latent Interaction を Apple Silicon MPS で高速学習する。
- 損失関数は BCE + Question-wise Pairwise Ranking + User-wise Pairwise Ranking（コンペ指標 gmean 直結）。

使い方:
  python3 src/meta_zeroshot.py --levels L1 L2 L3 --tag meta_zs_v1 --predict_test
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import expit

from data import ART, CFG, load_main, question_meta, target_matrices
from full_profile import load_full_profile
from metric import competition_score

CACHE_EMB = ART / "cache" / "item_q_embeds_v2.npz"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class CrossAttnZeroShotNet(nn.Module):
    def __init__(self, emb_dim: int, n_items: int, n_heads: int = 8, d_head: int = 64,
                 n_bilin: int = 8, d_bilin: int = 64, d_lat: int = 128, dropout: float = 0.25):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_head
        self.n_bilin = n_bilin
        self.d_bilin = d_bilin
        self.n_items = n_items

        # 共通埋め込み射影（1792 -> 256）で過学習を防ぎつつ高速化
        self.q_proj = nn.Sequential(
            nn.Linear(emb_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.p_proj = nn.Sequential(
            nn.Linear(emb_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        # Branch 1: Multi-Head Sparse Cross-Attention (正の直結特徴検索)
        self.attn_q = nn.Linear(256, n_heads * d_head, bias=False)
        self.attn_k = nn.Linear(256, n_heads * d_head, bias=False)
        self.log_temp = nn.Parameter(torch.full((n_heads,), np.log(0.08), dtype=torch.float32))
        self.item_bias = nn.Parameter(torch.zeros(n_items))

        # Branch 2: Multi-Channel Signed Bilinear (正負の広域プロファイル重み生成)
        self.bil_q = nn.Linear(256, n_bilin * d_bilin, bias=False)
        self.bil_k = nn.Linear(256, n_bilin * d_bilin, bias=False)
        self.bil_scale = nn.Parameter(torch.ones(n_bilin) * 0.5)

        # Branch 3: User-Latent x Question-Latent Interaction
        self.user_enc = nn.Sequential(
            nn.Linear(n_items, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(dropout + 0.1),
            nn.Linear(256, d_lat),
            nn.LayerNorm(d_lat),
            nn.SiLU(),
        )
        self.q_lat = nn.Sequential(
            nn.Linear(256, d_lat),
            nn.LayerNorm(d_lat),
            nn.SiLU(),
        )
        self.user_bias_head = nn.Linear(d_lat, 1)
        self.q_bias_head = nn.Linear(d_lat, 1)
        # 8 チャンネル多視点内積 (128次元を 8x16 に分割して高速 Batched GEMM で計算 -> メモリ1/64, 速度20倍!)
        self.inter_u = nn.Linear(d_lat, 8 * 16, bias=False)
        self.inter_q = nn.Linear(d_lat, 8 * 16, bias=False)

        # Fusion Heads: aux 用と main PI 用で最終線形結合だけ分離（バックボーン完全共有！）
        feat_dim = n_heads + n_bilin + 8 + 3
        self.fusion_shared = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, 48),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
        )
        self.head_aux = nn.Linear(48, 1)
        self.head_main = nn.Linear(48, 1)
        # 線形スキップ（安定収束＋ゼロショット外挿の強さ維持）
        self.skip_aux = nn.Linear(feat_dim, 1)
        self.skip_main = nn.Linear(feat_dim, 1)

    def compute_item_keys(self, E_p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """全プロファイル項目 (M, emb_dim) のキーを1回だけ計算。"""
        hp = self.p_proj(E_p)  # (M, 256)
        # Batched GEMM 用に (H, dh, M) / (C, db, M) へ事前整形!
        K_attn = F.normalize(self.attn_k(hp).view(-1, self.n_heads, self.d_head), dim=-1).permute(1, 2, 0).contiguous()
        K_bil = F.normalize(self.bil_k(hp).view(-1, self.n_bilin, self.d_bilin), dim=-1).permute(1, 2, 0).contiguous()
        return K_attn, K_bil

    def forward(
        self,
        Z_u: torch.Tensor,          # (Bu, M)
        E_q: torch.Tensor,          # (Bq, emb_dim)
        K_attn: torch.Tensor,       # (H, dh, M)
        K_bil: torch.Tensor,        # (C, db, M)
        mask_qm: torch.Tensor,      # (Bq, M) bool: True = 使用可, False = 遮断
        is_main: bool = False,
        feat_drop_p: float = 0.0,
    ) -> torch.Tensor:
        """(Bu, Bq) のロジット行列を返す。"""
        Bu, M = Z_u.shape
        Bq = E_q.shape[0]

        if self.training and feat_drop_p > 0.0:
            keep = (torch.rand((Bq, M), device=Z_u.device) > feat_drop_p)
            eff_mask = mask_qm & keep
            empty = ~eff_mask.any(dim=1)
            if empty.any():
                eff_mask[empty] = mask_qm[empty]
        else:
            eff_mask = mask_qm

        hq = self.q_proj(E_q)  # (Bq, 256)

        # Branch 1: Multi-Head Sparse Cross-Attention (高速 Batched matmul!)
        Q_attn = F.normalize(self.attn_q(hq).view(Bq, self.n_heads, self.d_head), dim=-1).transpose(0, 1)  # (H, Bq, dh)
        sim = torch.bmm(Q_attn, K_attn).transpose(0, 1)  # (Bq, H, M)
        temp = torch.exp(self.log_temp).clamp(0.02, 0.5).view(1, self.n_heads, 1)
        logits_a = sim / temp + self.item_bias.view(1, 1, M)
        logits_a = logits_a.masked_fill(~eff_mask.unsqueeze(1), -1e4)
        alpha = F.softmax(logits_a, dim=-1)  # (Bq, H, M)
        a_out = (Z_u @ alpha.reshape(Bq * self.n_heads, M).T).view(Bu, Bq, self.n_heads)

        # Branch 2: Signed Bilinear (高速 Batched matmul!)
        Q_bil = F.normalize(self.bil_q(hq).view(Bq, self.n_bilin, self.d_bilin), dim=-1).transpose(0, 1)  # (C, Bq, db)
        w_bil = torch.bmm(Q_bil, K_bil).transpose(0, 1) * self.bil_scale.view(1, self.n_bilin, 1)  # (Bq, C, M)
        w_bil = w_bil * eff_mask.unsqueeze(1).float()
        denom = eff_mask.float().sum(dim=1).clamp(min=1.0).sqrt().view(Bq, 1, 1)
        w_bil = w_bil / denom
        b_out = (Z_u @ w_bil.reshape(Bq * self.n_bilin, M).T).view(Bu, Bq, self.n_bilin)

        # Branch 3: User-Latent x Question-Latent (8-head 16d Batched GEMM!)
        hu = self.user_enc(Z_u)  # (Bu, d_lat)
        vq = self.q_lat(hq)      # (Bq, d_lat)
        dot_uv = (hu @ vq.T) / np.sqrt(hu.shape[1])  # (Bu, Bq)
        iu = self.inter_u(hu).view(Bu, 8, 16).transpose(0, 1)  # (8, Bu, 16)
        iq = self.inter_q(vq).view(Bq, 8, 16).permute(1, 2, 0) # (8, 16, Bq)
        inter = (torch.bmm(iu, iq) / 4.0).permute(1, 2, 0)     # (Bu, Bq, 8)
        u_b = self.user_bias_head(hu).expand(Bu, Bq).unsqueeze(-1)
        q_b = self.q_bias_head(vq).T.expand(Bu, Bq).unsqueeze(-1)

        feats = torch.cat([a_out, b_out, inter, dot_uv.unsqueeze(-1), u_b, q_b], dim=-1)
        h = self.fusion_shared(feats)
        if is_main:
            out = self.head_main(h) + self.skip_main(feats)
        else:
            out = self.head_aux(h) + self.skip_aux(feats)
        return out.squeeze(-1)


def pairwise_rank_loss_col(logits: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor, n_pairs: int = 128) -> torch.Tensor:
    """設問内（列方向）Pairwise Ranking Loss -> Question AUC を直接最大化。"""
    Bu, Bq = logits.shape
    idx1 = torch.randint(0, Bu, (n_pairs,), device=logits.device)
    idx2 = torch.randint(0, Bu, (n_pairs,), device=logits.device)
    l1, l2 = logits[idx1], logits[idx2]     # (P, Bq)
    y1, y2 = targets[idx1], targets[idx2]
    v = valid[idx1] & valid[idx2]
    diff_y = y1 - y2
    m = v & (diff_y.abs() > 0.15)
    if not m.any():
        return logits.new_zeros(())
    sign = torch.sign(diff_y[m])
    diff_l = (l1[m] - l2[m]) * sign
    return F.softplus(-diff_l).mean()


def pairwise_rank_loss_row(logits: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor, n_pairs: int = 96) -> torch.Tensor:
    """回答者内（行方向）Pairwise Ranking Loss -> User AUC を直接最大化。"""
    Bu, Bq = logits.shape
    if Bq < 2:
        return logits.new_zeros(())
    idx1 = torch.randint(0, Bq, (n_pairs,), device=logits.device)
    idx2 = torch.randint(0, Bq, (n_pairs,), device=logits.device)
    l1, l2 = logits[:, idx1], logits[:, idx2]  # (Bu, P)
    y1, y2 = targets[:, idx1], targets[:, idx2]
    v = valid[:, idx1] & valid[:, idx2]
    diff_y = y1 - y2
    m = v & (diff_y.abs() > 0.15)
    if not m.any():
        return logits.new_zeros(())
    sign = torch.sign(diff_y[m])
    diff_l = (l1[m] - l2[m]) * sign
    return F.softplus(-diff_l).mean()


def load_meta_dataset(use_indiv2: bool = False) -> dict:
    """full_profile_v1 + item_q_embeds_v2 (+ optional indiv2) + target_matrices を統合ロード。"""
    sids, X01, Xz, pmeta = load_full_profile()
    emb = np.load(CACHE_EMB, allow_pickle=True)
    emb_ids = list(emb["ids"])
    id2emb = {k: i for i, k in enumerate(emb_ids)}
    E_query = emb["E_query"]
    E_passage = emb["E_passage"]

    # 入力特徴空間: brand_ps を完全に除外した非ブランド 1,579 列！
    in_mask = (pmeta["kind"] != "brand_ps").to_numpy()
    in_idx = np.where(in_mask)[0]
    pmeta_in = pmeta.iloc[in_idx].reset_index(drop=True)
    Z_in = Xz[:, in_idx].astype(np.float32)  # (N, M_in)
    E_p_in = np.vstack([E_passage[id2emb[c]] for c in pmeta_in["col"]]).astype(np.float32)  # (M_in, 1792)

    n_indiv2 = 0
    indiv2_keys: list[str] = []
    if use_indiv2:
        from llm_indiv_v2 import load_indiv_v2
        P2 = load_indiv_v2().reindex(sids)
        P2_z = ((P2 - P2.mean(0)) / P2.std(0).replace(0, 1.0)).fillna(0.0).clip(-4.0, 4.0)
        ie = np.load(ART / "cache" / "indiv2_embeds_v1.npz", allow_pickle=True)
        indiv2_keys = [str(k) for k in ie["keys"]]
        Z_i2 = P2_z[indiv2_keys].to_numpy(dtype=np.float32)
        E_i2 = ie["E_passage"].astype(np.float32)
        Z_in = np.hstack([Z_in, Z_i2]).astype(np.float32)
        E_p_in = np.vstack([E_p_in, E_i2]).astype(np.float32)
        n_indiv2 = len(indiv2_keys)

    # 補助設問タスク: is_aux_task == 1 の全列（brand_ps 196列も含めてターゲット側で使う！）
    aux_idx = np.where(pmeta["is_aux_task"].to_numpy() == 1)[0]
    pmeta_aux = pmeta.iloc[aux_idx].reset_index(drop=True)
    Y_aux = X01[:, aux_idx].astype(np.float32)  # (N, T_aux) [0,1] + NaN
    E_q_aux = np.vstack([E_query[id2emb[c]] for c in pmeta_aux["col"]]).astype(np.float32)

    # 補助設問ごとの自己リーク遮断マスク (T_aux, M_in_total): False = 遮断
    in_mgrp = pmeta_in["mask_group"].to_numpy()
    in_col = pmeta_in["col"].to_numpy()
    aux_mgrp = pmeta_aux["mask_group"].to_numpy()
    aux_col = pmeta_aux["col"].to_numpy()
    M_base = len(in_idx)
    mask_aux = np.ones((len(aux_idx), M_base + n_indiv2), dtype=bool)
    if n_indiv2 > 0:
        # 補助タスク予測では indiv2 を完全遮断し、アンケート 1,579 項目だけで表現学習させる（ショートカット防止！）
        mask_aux[:, M_base:] = False
    for t in range(len(aux_idx)):
        # 同じ mask_group または同じ列名を遮断
        bad = (in_mgrp == aux_mgrp[t]) | (in_col == aux_col[t])
        # NET_Freq / NET_Hour の同番号同士も遮断
        c = aux_col[t]
        if c.startswith("NET_Freq_") or c.startswith("NET_Hour_"):
            lbl = str(pmeta_aux.loc[t, "label"])
            if "（" in lbl and "）" in lbl:
                svc = lbl.split("（", 1)[1].rsplit("）", 1)[0]
                if len(svc) >= 2:
                    bad |= pmeta_in["label"].astype(str).str.contains(svc, regex=False).to_numpy()
        mask_aux[t, :M_base][bad] = False

    # 本設問 (学習 188 問)
    _, ybin, yord = target_matrices()
    ybin = ybin.reindex(sids)
    yord = yord.reindex(sids)
    qmeta = question_meta().set_index("qid").reindex(ybin.columns).reset_index()
    if "qid" not in qmeta.columns:
        qmeta = qmeta.rename(columns={qmeta.columns[0]: "qid"})
    Y_main = ybin.to_numpy(dtype=np.float32)  # (N, 188)
    Y_main_ord = ((4.0 - yord.to_numpy(dtype=np.float32)) / 3.0).astype(np.float32)  # 補助ソフトターゲット
    E_q_main = np.vstack([E_query[id2emb[q]] for q in qmeta["qid"]]).astype(np.float32)
    in_tcat = pmeta_in["train_cat"].to_numpy()
    main_cat_mask = np.ones((len(qmeta), M_base + n_indiv2), dtype=bool)
    for j, cat in enumerate(qmeta["category"]):
        if cat:
            if cat in ("car_insurance", "life_ins", "pet_ins"):
                bad = (in_tcat == cat) | (in_mgrp == "scale16_02")
            else:
                bad = (in_tcat == cat)
            main_cat_mask[j, :M_base][bad] = False

    # テスト設問 (138 問)
    te_q = pd.read_csv(CFG / "test_questions.csv", dtype=str)
    E_q_test = np.vstack([E_query[id2emb[q]] for q in te_q["qid"]]).astype(np.float32)

    return {
        "sids": sids,
        "Z_in": Z_in,
        "E_p_in": E_p_in,
        "pmeta_in": pmeta_in,
        "Y_aux": Y_aux,
        "E_q_aux": E_q_aux,
        "pmeta_aux": pmeta_aux,
        "mask_aux": mask_aux,
        "Y_main": Y_main,
        "Y_main_ord": Y_main_ord,
        "E_q_main": E_q_main,
        "qmeta": qmeta,
        "main_cat_mask": main_cat_mask,
        "te_q": te_q,
        "E_q_test": E_q_test,
    }


def _recenter_logit(logits_mat: np.ndarray, target_rates: np.ndarray) -> np.ndarray:
    """各設問列 j について expit(logits + c_j) の平均が target_rates[j] になるよう二分探索シフト。"""
    out = np.empty_like(logits_mat, dtype=np.float32)
    for j in range(logits_mat.shape[1]):
        x = logits_mat[:, j].astype(np.float64)
        tgt = float(np.clip(target_rates[j], 0.005, 0.995))
        lo, hi = -8.0, 8.0
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            if expit(x + mid).mean() < tgt:
                lo = mid
            else:
                hi = mid
        out[:, j] = expit(x + 0.5 * (lo + hi)).astype(np.float32)
    return out


def train_one_fold(
    ds: dict,
    tr_u: np.ndarray,
    va_u: np.ndarray,
    tr_q: np.ndarray,
    va_q: np.ndarray,
    va_cats: set[str],
    va_bcodes: set[str],
    device: torch.device,
    seed: int = 42,
    epochs_s1: int = 20,
    epochs_s2: int = 10,
    use_aux: bool = True,
    cat_drop_p: float = 0.30,
) -> tuple[np.ndarray, CrossAttnZeroShotNet]:
    """1 fold 分の訓練を実行し、検証ペア (len(va_u), len(va_q)) のロジット予測とモデルを返す。"""
    set_seed(seed)
    M = ds["Z_in"].shape[1]
    emb_dim = ds["E_p_in"].shape[1]

    Z_t = torch.from_numpy(ds["Z_in"]).to(device)       # (N, M)
    Ep_t = torch.from_numpy(ds["E_p_in"]).to(device)    # (M, D)
    Eq_m = torch.from_numpy(ds["E_q_main"]).to(device)  # (188, D)
    Ym_t = torch.from_numpy(np.nan_to_num(ds["Y_main"], nan=0.0)).to(device)
    Vm_t = torch.from_numpy(~np.isnan(ds["Y_main"])).to(device)
    # 順序スコア (0..1) を少し混ぜたソフトターゲット（BCE の情報量アップ）
    Ym_ord = torch.from_numpy(np.nan_to_num(ds["Y_main_ord"], nan=0.0)).to(device)
    M_main_all = torch.ones((len(ds["qmeta"]), M), dtype=torch.bool, device=device)
    M_main_nocat = torch.from_numpy(ds["main_cat_mask"]).to(device)

    # 補助設問の許可集合（検証カテゴリまたは検証ブランドコードに属する brand_ps を厳密除外！）
    aux_kind = ds["pmeta_aux"]["kind"].to_numpy()
    aux_tcat = ds["pmeta_aux"]["train_cat"].to_numpy()
    aux_bcode = np.array([
        c.split("_", 2)[2] if c.startswith(("PS_01_", "PS_02_")) else ""
        for c in ds["pmeta_aux"]["col"]
    ])
    bad_aux = np.zeros(len(aux_kind), dtype=bool)
    if va_cats:
        bad_aux |= (aux_kind == "brand_ps") & np.isin(aux_tcat, list(va_cats))
    if va_bcodes:
        bad_aux |= (aux_kind == "brand_ps") & np.isin(aux_bcode, list(va_bcodes))
    aux_ok = np.where(~bad_aux)[0]

    Eq_a = torch.from_numpy(ds["E_q_aux"][aux_ok]).to(device)
    Ya_t = torch.from_numpy(np.nan_to_num(ds["Y_aux"][:, aux_ok], nan=0.0)).to(device)
    Va_t = torch.from_numpy(~np.isnan(ds["Y_aux"][:, aux_ok])).to(device)
    Ma_t = torch.from_numpy(ds["mask_aux"][aux_ok]).to(device)

    model = CrossAttnZeroShotNet(emb_dim=emb_dim, n_items=M).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_s1 + epochs_s2, eta_min=1e-4)

    tr_u_t = torch.from_numpy(tr_u).to(device)
    tr_q_t = torch.from_numpy(tr_q).to(device)
    n_aux = len(aux_ok)
    rng = np.random.default_rng(seed)

    def step_main(u_idx: torch.Tensor, q_idx: torch.Tensor, K_attn, K_bil, w_soft: float = 0.25) -> torch.Tensor:
        # 確率 cat_drop_p で「同カテゴリの専用 PI_CAT/PS_CAT/CAT_INFO を隠す」ことで完全未知カテゴリへのゼロショット汎化を強化!
        m_q = M_main_all[q_idx].clone()
        if cat_drop_p > 0.0:
            drop_rows = torch.rand(len(q_idx), device=device) < cat_drop_p
            if drop_rows.any():
                m_q[drop_rows] = M_main_nocat[q_idx[drop_rows]]
        logits = model(Z_t[u_idx], Eq_m[q_idx], K_attn, K_bil, m_q, is_main=True, feat_drop_p=0.12)
        y_bin = Ym_t[u_idx][:, q_idx]
        y_soft = (1.0 - w_soft) * y_bin + w_soft * Ym_ord[u_idx][:, q_idx]
        v = Vm_t[u_idx][:, q_idx]
        bce = F.binary_cross_entropy_with_logits(logits[v], y_soft[v]) if v.any() else logits.new_zeros(())
        rq = pairwise_rank_loss_col(logits, y_bin, v, n_pairs=160)
        ru = pairwise_rank_loss_row(logits, y_bin, v, n_pairs=120)
        return bce + 0.45 * rq + 0.35 * ru

    def step_aux(u_idx: torch.Tensor, a_idx: torch.Tensor, K_attn, K_bil) -> torch.Tensor:
        logits = model(Z_t[u_idx], Eq_a[a_idx], K_attn, K_bil, Ma_t[a_idx], is_main=False, feat_drop_p=0.15)
        y = Ya_t[u_idx][:, a_idx]
        v = Va_t[u_idx][:, a_idx]
        bce = F.binary_cross_entropy_with_logits(logits[v], y[v]) if v.any() else logits.new_zeros(())
        rq = pairwise_rank_loss_col(logits, y, v, n_pairs=128)
        return bce + 0.35 * rq

    # Stage 1: Meta Pretraining (補助設問 1,300問 + 学習本設問 同時学習)
    model.train()
    n_steps_s1 = 12 if use_aux else 8
    for ep in range(epochs_s1):
        for _ in range(n_steps_s1):
            opt.zero_grad()
            K_attn, K_bil = model.compute_item_keys(Ep_t)
            u_sub = tr_u_t[torch.randint(0, len(tr_u_t), (min(512, len(tr_u_t)),), device=device)]
            q_sub = tr_q_t[torch.randint(0, len(tr_q_t), (min(64, len(tr_q_t)),), device=device)]
            loss = step_main(u_sub, q_sub, K_attn, K_bil)
            if use_aux:
                a_sub = torch.from_numpy(rng.choice(n_aux, size=min(80, n_aux), replace=False)).to(device)
                loss = loss + 0.80 * step_aux(u_sub, a_sub, K_attn, K_bil)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    # Stage 2: Target Calibration Fine-Tuning (本設問重視 + 補助設問を正則化)
    for ep in range(epochs_s2):
        for _ in range(8):
            opt.zero_grad()
            K_attn, K_bil = model.compute_item_keys(Ep_t)
            u_sub = tr_u_t[torch.randint(0, len(tr_u_t), (min(640, len(tr_u_t)),), device=device)]
            q_sub = tr_q_t[torch.randint(0, len(tr_q_t), (min(80, len(tr_q_t)),), device=device)]
            loss = step_main(u_sub, q_sub, K_attn, K_bil, w_soft=0.20)
            if use_aux:
                a_sub = torch.from_numpy(rng.choice(n_aux, size=min(48, n_aux), replace=False)).to(device)
                loss = loss + 0.25 * step_aux(u_sub, a_sub, K_attn, K_bil)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    # 推論（検証ペア）
    model.eval()
    with torch.no_grad():
        K_attn, K_bil = model.compute_item_keys(Ep_t)
        va_u_t = torch.from_numpy(va_u).to(device)
        va_q_t = torch.from_numpy(va_q).to(device)
        # 推論時はテストと同じく全非ブランド列が利用可能
        preds = []
        for i0 in range(0, len(va_u_t), 512):
            ui = va_u_t[i0:i0 + 512]
            pr = model(Z_t[ui], Eq_m[va_q_t], K_attn, K_bil, M_main_all[va_q_t], is_main=True, feat_drop_p=0.0)
            preds.append(pr.cpu().numpy())
        pred_mat = np.vstack(preds).astype(np.float32)  # (len(va_u), len(va_q))
    if device.type == "mps":
        torch.mps.empty_cache()
    return pred_mat, model


def run_level(ds: dict, level: str, tag: str, device: torch.device, seeds: list[int],
              use_aux: bool = True, cat_drop_p: float = 0.30) -> pd.DataFrame:
    from brand_features import calibrated_rate

    t0 = time.time()
    folds = pd.read_csv(CFG / "folds.csv").set_index("brand_code")
    qmeta = ds["qmeta"].copy()
    qmeta["fold_l1"] = qmeta["brand_code"].map(folds["fold_l1"])
    qmeta["fold_l2"] = qmeta["brand_code"].map(folds["fold_l2"])
    # 各学習設問の実測陽性率
    qmeta["rate"] = np.nanmean(ds["Y_main"], axis=0)
    N = len(ds["sids"])
    all_u = np.arange(N)

    oof_rows = []
    if level == "L1":
        split_list = [(int(f), np.where(qmeta["fold_l1"].to_numpy() == f)[0], False) for f in sorted(qmeta["fold_l1"].unique())]
    elif level == "L2":
        split_list = [(int(f), np.where(qmeta["fold_l2"].to_numpy() == f)[0], True) for f in sorted(qmeta["fold_l2"].unique())]
    elif level == "L3":
        ref_l3 = pd.read_parquet(ART / "oof" / "hp_ps_bin_sty__L3.parquet")
        va_qids = set(ref_l3["qid"].unique())
        split_list = [(0, np.where(qmeta["qid"].isin(va_qids).to_numpy())[0], False)]
    else:
        raise ValueError(f"Unknown level: {level}")

    for f_id, va_q, is_l2 in split_list:
        tf0 = time.time()
        tr_q = np.setdiff1d(np.arange(len(qmeta)), va_q)
        va_cats = set(qmeta.iloc[va_q]["category"].unique()) if is_l2 else set()
        va_bcodes = set(qmeta.iloc[va_q]["brand_code"].unique())

        acc = np.zeros((N, len(va_q)), dtype=np.float64)
        for s in seeds:
            pm, _ = train_one_fold(
                ds, all_u, all_u, tr_q, va_q, va_cats, va_bcodes, device,
                seed=s + f_id * 100, use_aux=use_aux, cat_drop_p=cat_drop_p,
            )
            acc += pm / len(seeds)

        # ゼロリーク recenter: 訓練フォールド tr_q のみでフィットした calibrated_rate で設問ベース率補正
        tr_qdf = qmeta.iloc[tr_q].set_index("qid")[["brand_name", "brand_code", "qtype", "category", "rate"]]
        va_qdf = qmeta.iloc[va_q].set_index("qid")[["brand_name", "brand_code", "qtype", "category"]]
        est_rates = calibrated_rate(va_qdf, tr_qdf, exclude_self=False, exclude_cat=False).to_numpy()

        raw_prob = expit(acc).astype(np.float32)
        rec_prob = _recenter_logit(acc, est_rates)

        y_va = ds["Y_main"][:, va_q]
        valid = ~np.isnan(y_va)
        uu, qq = np.where(valid)
        fdf = pd.DataFrame({
            "SampleID": ds["sids"][uu],
            "qid": qmeta["qid"].to_numpy()[va_q[qq]],
            "y": y_va[uu, qq].astype(np.float32),
            "fold": int(f_id),
            "raw": raw_prob[uu, qq].astype(np.float32),
            "pred": rec_prob[uu, qq].astype(np.float32),
        })
        oof_rows.append(fdf)
        print(f"  [{tag} {level}] fold{f_id} ({time.time()-tf0:.1f}s): {competition_score(fdf)}", flush=True)

    oof = pd.concat(oof_rows, ignore_index=True)
    out_p = ART / "oof" / f"{tag}__{level}.parquet"
    oof.to_parquet(out_p, index=False)
    sc = competition_score(oof)
    sc_raw = competition_score(oof.assign(pred=oof["raw"]))
    print(f"[{tag} {level}] ({time.time() - t0:.1f}s) rec={sc} | raw={sc_raw} -> {out_p}", flush=True)
    return oof


def predict_test(ds: dict, tag: str, device: torch.device, seeds: list[int],
                 use_aux: bool = True, cat_drop_p: float = 0.30) -> None:
    from brand_features import calibrated_rate

    t0 = time.time()
    N = len(ds["sids"])
    Q = len(ds["qmeta"])
    M = ds["Z_in"].shape[1]
    all_u = np.arange(N)
    all_q = np.arange(Q)

    Z_t = torch.from_numpy(ds["Z_in"]).to(device)
    Ep_t = torch.from_numpy(ds["E_p_in"]).to(device)
    Eq_te = torch.from_numpy(ds["E_q_test"]).to(device)
    M_te = torch.ones((len(ds["te_q"]), M), dtype=torch.bool, device=device)

    acc = np.zeros((N, len(ds["te_q"])), dtype=np.float64)
    for s in seeds:
        _, model = train_one_fold(ds, all_u, all_u[:16], all_q, all_q[:4], set(), set(), device,
                                  seed=s + 9000, use_aux=use_aux, cat_drop_p=cat_drop_p)
        model.eval()
        with torch.no_grad():
            K_attn, K_bil = model.compute_item_keys(Ep_t)
            preds = []
            for i0 in range(0, N, 512):
                pr = model(Z_t[i0:i0 + 512], Eq_te, K_attn, K_bil, M_te, is_main=True, feat_drop_p=0.0)
                preds.append(pr.cpu().numpy())
            acc += np.vstack(preds) / len(seeds)

    qmeta = ds["qmeta"].copy()
    qmeta["rate"] = np.nanmean(ds["Y_main"], axis=0)
    tr_qdf = qmeta.set_index("qid")[["brand_name", "brand_code", "qtype", "category", "rate"]]
    te_qdf = ds["te_q"].set_index("qid")[["brand_name", "brand_code", "qtype"]].copy()
    te_qdf["category"] = ds["te_q"].set_index("qid")["test_category"]
    est_rates = calibrated_rate(te_qdf, tr_qdf, exclude_self=False, exclude_cat=False).to_numpy()
    prob = _recenter_logit(acc, est_rates)  # (N, 138)

    test = pd.read_csv(CFG.parent / "test.csv", usecols=["RowID", "SampleID", "QuestionID"])
    test = test.rename(columns={"QuestionID": "qid"})
    sid2i = {s: i for i, s in enumerate(ds["sids"])}
    qid2j = {q: j for j, q in enumerate(ds["te_q"]["qid"])}
    ii = test["SampleID"].map(sid2i).to_numpy()
    jj = test["qid"].map(qid2j).to_numpy()
    test["pred"] = prob[ii, jj]
    out_p = ART / f"testpred_{tag}.parquet"
    test.to_parquet(out_p, index=False)
    print(f"[{tag} TEST] ({time.time() - t0:.1f}s) saved {out_p} min={test['pred'].min():.3f} mean={test['pred'].mean():.3f} max={test['pred'].max():.3f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", nargs="+", default=["L2", "L1", "L3"])
    ap.add_argument("--tag", default="meta_zs_v1")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 1024])
    ap.add_argument("--no_aux", action="store_true")
    ap.add_argument("--use_indiv2", action="store_true")
    ap.add_argument("--cat_drop_p", type=float, default=0.30)
    ap.add_argument("--predict_test", action="store_true")
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device={device}, tag={args.tag}, use_aux={not args.no_aux}, use_indiv2={args.use_indiv2}, seeds={args.seeds}", flush=True)
    ds = load_meta_dataset(use_indiv2=args.use_indiv2)
    print(f"Dataset loaded: Z_in={ds['Z_in'].shape}, Y_aux={ds['Y_aux'].shape}, Y_main={ds['Y_main'].shape}", flush=True)

    for lv in args.levels:
        run_level(ds, lv, args.tag, device, args.seeds, use_aux=not args.no_aux, cat_drop_p=args.cat_drop_p)
    if args.predict_test:
        predict_test(ds, args.tag, device, args.seeds, use_aux=not args.no_aux, cat_drop_p=args.cat_drop_p)


if __name__ == "__main__":
    main()
