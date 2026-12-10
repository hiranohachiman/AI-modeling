"""Episodic Cross-Attention Neural ICL (resp_icl_v3) 本格ハイパラ探索 & Top-2 自動フル学習ランナー.

1. 384-Token データセット (CAT_SCALE=sem + q_tight 拡張付き!) を最初に 1 回だけ構築して再利用。
2. 12 構成の本格ハイパラ探索を L2 (未知カテゴリ 5-fold, 1-seed) で実行:
   - d_model (96/128/160/224), n_heads (4/8), n_cross (2/3), use_self_attn (True/False),
   - drop (0.15〜0.45), lr (6e-4〜2.5e-3), wd (1e-2〜1.2e-1), batch_users (64/128/256), epochs (20/28/36),
   - loss weights (w_bce, w_lnq, w_lnu), listnet_temp (0.7/1.0/1.4), label_smooth (0.0/0.02), p_xcat (0.45/0.60/0.75)
3. 100% 学習データ指標 (L2 GMean, Q-AUC, W_FMCG, HARD10) で自動ランキングし、
   artifacts/tune_respicl_results.json に全試行ログを保存。
4. 上位 2 つの異種ベスト構成を全 L1 + L2 + L3 + LM (3-seed OOF) + 5-seed Test でフル学習・保存:
   -> tuned_respicl_1, tuned_respicl_2
"""
from __future__ import annotations

import gc
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import expit, logit

os.environ["CAT_SCALE"] = "sem"
os.environ["SCALE_FIX"] = "1"
os.environ["CAL_QTYPE_FIX"] = "1"
os.environ["BRAND_ATTR_FILE"] = "brand_attributes_v2.csv"
os.environ["LLM_RATE_COL"] = "llm_rate_fs_v2"
os.environ["LLM_VAR"] = "1"

from category_map import picat_tightness
from data import ART, CFG, FILES, question_meta, target_matrices
from eval_mix import eval_mix, eval_perfold
from folds import splits as make_splits
from model_lgb import base_rates, recenter, train_qinfo
from resp_icl_v2 import _prepare_v2_dataset
from slice_eval import evaluate_oof_slices

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class EpisodicRespICLTunable(nn.Module):
    def __init__(
        self, d_q: int, d_pair: int, d_ps_emb: int, d_uprof: int,
        d_model: int = 160, n_heads: int = 4, drop: float = 0.25,
        use_self_attn: bool = True, n_cross: int = 2,
    ):
        super().__init__()
        self.use_self_attn = use_self_attn
        self.n_cross = n_cross
        self.enc_q = nn.Sequential(
            nn.Linear(d_q + d_pair, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Dropout(drop),
            nn.Linear(d_model, d_model), nn.LayerNorm(d_model),
        )
        self.enc_pi_val = nn.Sequential(
            nn.Linear(d_q + d_pair + 4, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Dropout(drop),
            nn.Linear(d_model, d_model),
        )
        self.enc_ps_k = nn.Sequential(
            nn.Linear(d_ps_emb, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Dropout(drop),
            nn.Linear(d_model, d_model), nn.LayerNorm(d_model),
        )
        self.enc_ps_v = nn.Sequential(
            nn.Linear(d_ps_emb + 2, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Dropout(drop),
            nn.Linear(d_model, d_model),
        )
        self.enc_uprof = nn.Sequential(
            nn.Linear(d_uprof, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Dropout(drop),
        )
        self.cross_layers = nn.ModuleList([
            nn.MultiheadAttention(d_model, n_heads, dropout=drop, batch_first=True) for _ in range(n_cross)
        ])
        self.cross_lns = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_cross)])
        self.ffns = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, d_model * 2), nn.SiLU(), nn.Dropout(drop), nn.Linear(d_model * 2, d_model))
            for _ in range(n_cross)
        ])
        self.ffn_lns = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_cross)])
        if use_self_attn:
            self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=drop, batch_first=True)
            self.ln_sa = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model * 3 + d_pair + 1, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Dropout(drop),
            nn.Linear(d_model, 1),
        )

    def forward(
        self, q_feat, q_base, q_pair, u_prof,
        ctx_pi_qk, ctx_pi_ans, ctx_pi_mask,
        ctx_ps_k_in, ctx_ps_val, ctx_ps_mask,
    ) -> torch.Tensor:
        B = q_feat.shape[0]
        Q_emb = self.enc_q(q_feat)
        K_pi = self.enc_q(ctx_pi_qk)
        V_pi = self.enc_pi_val(torch.cat([ctx_pi_qk, ctx_pi_ans], dim=-1))
        K_ps = self.enc_ps_k(ctx_ps_k_in).unsqueeze(0).expand(B, -1, -1)
        V_ps = self.enc_ps_v(torch.cat([ctx_ps_k_in.unsqueeze(0).expand(B, -1, -1), ctx_ps_val], dim=-1))
        K_all = torch.cat([K_pi, K_ps], dim=1)
        V_all = torch.cat([V_pi, V_ps], dim=1)
        mask_all = torch.cat([ctx_pi_mask, ctx_ps_mask], dim=1)

        h = Q_emb
        for i in range(self.n_cross):
            hi, _ = self.cross_layers[i](h, K_all, V_all, key_padding_mask=mask_all, need_weights=False)
            h = self.cross_lns[i](h + hi)
            h = self.ffn_lns[i](h + self.ffns[i](h))
            if i == 0 and self.use_self_attn:
                hs, _ = self.self_attn(h, h, h, need_weights=False)
                h = self.ln_sa(h + hs)

        u_e = self.enc_uprof(u_prof).unsqueeze(1).expand(-1, Q_emb.shape[1], -1)
        out_in = torch.cat([h, Q_emb, h * u_e, q_pair, q_base], dim=-1)
        return q_base.squeeze(-1) + self.head(out_in).squeeze(-1)


def _train_eval_cfg(
    ds: dict, train_qids: list[str], valid_qids: list[str],
    b_tr: pd.Series, b_va: pd.Series, exclude_valid_cats_ps: bool,
    cfg: dict, seeds: int = 1,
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

    ps_ok_va_base = ~np.isin(ds["bps_bcode"], list(va_bcodes))
    if exclude_valid_cats_ps and va_cats:
        ps_ok_va_base &= ~np.isin(ds["bps_tcat"], list(va_cats))

    epochs = int(cfg["epochs"])
    batch_users = int(cfg["batch_users"])
    lr = float(cfg["lr"])
    wd = float(cfg["wd"])
    w_bce, w_lnq, w_lnu = float(cfg["w_bce"]), float(cfg["w_lnq"]), float(cfg["w_lnu"])
    temp = float(cfg.get("listnet_temp", 1.0))
    ls = float(cfg.get("label_smooth", 0.0))
    p_xcat = float(cfg.get("p_xcat", 0.50))

    preds_ens = np.zeros((N, M_va), dtype=np.float64)
    for s in range(seeds):
        torch.manual_seed(600 + s * 41)
        rng = np.random.default_rng(600 + s * 41)
        net = EpisodicRespICLTunable(
            d_q, d_pair, d_ps_emb, d_uprof,
            d_model=int(cfg["d_model"]), n_heads=int(cfg["n_heads"]),
            drop=float(cfg["drop"]), use_self_attn=bool(cfg["use_self_attn"]),
            n_cross=int(cfg.get("n_cross", 2)),
        ).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        for _ in range(epochs):
            net.train()
            user_perm = rng.permutation(N)
            for u0 in range(0, N, batch_users):
                ub = user_perm[u0:u0 + batch_users]
                B = len(ub)
                r_mode = rng.random()
                if r_mode < p_xcat:
                    n_ho = min(3, max(1, len(uniq_cats) // 5))
                    ho_cats = set(rng.choice(uniq_cats, size=n_ho, replace=False).tolist())
                    is_tgt = np.isin(tr_cats, list(ho_cats))
                    ps_ok = ps_ok_va_base & (~np.isin(ds["bps_tcat"], list(ho_cats)))
                elif r_mode < p_xcat + 0.30:
                    ho_cats = set(rng.choice(uniq_cats, size=min(2, len(uniq_cats) // 6), replace=False).tolist())
                    rem_bc = sorted(set(tr_bcodes[~np.isin(tr_cats, list(ho_cats))]))
                    ho_bc = set(rng.choice(rem_bc, size=max(3, len(rem_bc) // 8), replace=False).tolist()) if rem_bc else set()
                    is_tgt = np.isin(tr_cats, list(ho_cats)) | np.isin(tr_bcodes, list(ho_bc))
                    ps_ok = ps_ok_va_base & (~np.isin(ds["bps_tcat"], list(ho_cats))) & (~np.isin(ds["bps_bcode"], list(ho_bc)))
                else:
                    uniq_bc = sorted(set(tr_bcodes))
                    ho_bc = set(rng.choice(uniq_bc, size=max(5, len(uniq_bc) // 5), replace=False).tolist())
                    is_tgt = np.isin(tr_bcodes, list(ho_bc))
                    ps_ok = ps_ok_va_base & (~np.isin(ds["bps_bcode"], list(ho_bc)))

                tgt_pos = np.where(is_tgt)[0]
                ctx_pos = np.where(~is_tgt)[0]
                if len(tgt_pos) < 4 or len(ctx_pos) < 10:
                    continue

                Fp_u_tr = torch.from_numpy(F_pair[ub][:, tr_idx, :]).to(DEVICE)
                Full_qk = torch.cat([Fq_tr_t.unsqueeze(0).expand(B, -1, -1), Fp_u_tr], dim=-1)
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
                all_m = ctx_pi_mask.all(dim=1) & ctx_ps_mask.all(dim=1)
                if all_m.any():
                    ctx_pi_mask[all_m, 0] = False

                y_tgt_np = Y_bin_tr[ub][:, tgt_pos]
                ok_y = ~np.isnan(y_tgt_np)
                if ok_y.sum() < 16:
                    continue
                y_raw = torch.from_numpy(np.nan_to_num(y_tgt_np, nan=0.0)).to(DEVICE)
                y_bce = y_raw * (1.0 - ls) + 0.5 * ls if ls > 0.0 else y_raw
                ok_t = torch.from_numpy(ok_y).to(DEVICE)

                opt.zero_grad()
                logits = net(q_feat, q_base, q_pair, u_pr, ctx_pi_qk, ctx_pi_ans, ctx_pi_mask, F_ps_t, ctx_ps_val, ctx_ps_mask)
                loss = w_bce * F.binary_cross_entropy_with_logits(logits[ok_t], y_bce[ok_t])

                if w_lnq > 0.0 or w_lnu > 0.0:
                    masked_l = (logits / temp).masked_fill(~ok_t, -1e4)
                    if w_lnq > 0.0:
                        log_p_q = F.log_softmax(masked_l, dim=0)
                        pos_q = (y_raw * ok_t.float()).sum(dim=0)
                        val_q = ok_t.float().sum(dim=0)
                        good_q = (pos_q > 0.5) & (pos_q < val_q - 0.5)
                        if good_q.any():
                            ln_q = (-(y_raw[:, good_q] * ok_t[:, good_q].float() * log_p_q[:, good_q]).sum(dim=0) / pos_q[good_q]
                                    - torch.log(val_q[good_q])).mean()
                            loss = loss + w_lnq * ln_q
                    if w_lnu > 0.0:
                        log_p_u = F.log_softmax(masked_l, dim=1)
                        pos_u = (y_raw * ok_t.float()).sum(dim=1)
                        val_u = ok_t.float().sum(dim=1)
                        good_u = (pos_u > 0.5) & (pos_u < val_u - 0.5)
                        if good_u.any():
                            ln_u = (-(y_raw[good_u] * ok_t[good_u].float() * log_p_u[good_u]).sum(dim=1) / pos_u[good_u]
                                    - torch.log(val_u[good_u])).mean()
                            loss = loss + w_lnu * ln_u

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
                ctx_pi_qk = torch.cat([Fq_tr_t.unsqueeze(0).expand(B, -1, -1), Fp_ctx], dim=-1)
                ctx_pi_ans = torch.from_numpy(ans_tr[ub]).to(DEVICE)
                ctx_pi_mask = ~torch.from_numpy(valid_ans[ub]).to(DEVICE)
                ctx_ps_val = torch.from_numpy(ds["Z_bps_val"][ub]).to(DEVICE)
                ctx_ps_mask = ~torch.from_numpy(ds["bps_valid"][ub] & ps_ok_va_base[None, :]).to(DEVICE)
                all_m = ctx_pi_mask.all(dim=1) & ctx_ps_mask.all(dim=1)
                if all_m.any():
                    ctx_pi_mask[all_m, 0] = False

                Fp_q = torch.from_numpy(F_pair[ub][:, va_idx, :]).to(DEVICE)
                q_feat = torch.cat([Fq_va_t.unsqueeze(0).expand(B, -1, -1), Fp_q], dim=-1)
                q_base = b_va_t.view(1, -1, 1).expand(B, -1, 1)
                u_pr = torch.from_numpy(U_prof[ub]).to(DEVICE)
                logits = net(q_feat, q_base, Fp_q, u_pr, ctx_pi_qk, ctx_pi_ans, ctx_pi_mask, F_ps_t, ctx_ps_val, ctx_ps_mask)
                pr_s[ub] = expit(logits.cpu().numpy().astype(np.float64))
        preds_ens += pr_s / seeds
        del net, opt, sched
    del Fq_tr_t, Fq_va_t, b_tr_t, b_va_t, F_ps_t
    gc.collect()
    if DEVICE.type == "mps":
        torch.mps.empty_cache()
    return preds_ens


SEARCH_CONFIGS: list[tuple[str, dict]] = [
    # 0. Current v3_dual baseline
    ("R00_base_v3",    dict(d_model=160, n_heads=4, n_cross=2, use_self_attn=True,  drop=0.25, lr=1.1e-3, wd=2.5e-2, batch_users=128, epochs=24, w_bce=0.72, w_lnq=0.14, w_lnu=0.14, listnet_temp=1.0, label_smooth=0.0,  p_xcat=0.50)),
    # 1. Stronger regularization (drop=0.35, wd=6e-2) + 32 epochs
    ("R01_reg_ep32",   dict(d_model=160, n_heads=4, n_cross=2, use_self_attn=True,  drop=0.35, lr=1.0e-3, wd=6.0e-2, batch_users=128, epochs=32, w_bce=0.72, w_lnq=0.14, w_lnu=0.14, listnet_temp=1.0, label_smooth=0.0,  p_xcat=0.50)),
    # 2. Heavy reg (drop=0.40, wd=1e-1) + compact d_model=128 + 30 ep
    ("R02_compact_reg",dict(d_model=128, n_heads=4, n_cross=2, use_self_attn=True,  drop=0.40, lr=1.2e-3, wd=1.0e-1, batch_users=128, epochs=30, w_bce=0.72, w_lnq=0.14, w_lnu=0.14, listnet_temp=1.0, label_smooth=0.0,  p_xcat=0.55)),
    # 3. High capacity (d_model=224, n_heads=8) + strong drop=0.35 + wd=5e-2
    ("R03_wide224_8h", dict(d_model=224, n_heads=8, n_cross=2, use_self_attn=True,  drop=0.35, lr=8.0e-4, wd=5.0e-2, batch_users=128, epochs=28, w_bce=0.72, w_lnq=0.14, w_lnu=0.14, listnet_temp=1.0, label_smooth=0.01, p_xcat=0.55)),
    # 4. Q-AUC heavy ListNet (0.55 BCE + 0.30 LN_Q + 0.15 LN_U, temp=0.8)
    ("R04_qheavy_t08", dict(d_model=160, n_heads=4, n_cross=2, use_self_attn=True,  drop=0.30, lr=1.1e-3, wd=4.0e-2, batch_users=128, epochs=28, w_bce=0.55, w_lnq=0.30, w_lnu=0.15, listnet_temp=0.8, label_smooth=0.0,  p_xcat=0.55)),
    # 5. Pure BCE + label_smooth=0.02 + self_attn (clean calibration!)
    ("R05_pure_bce",   dict(d_model=160, n_heads=4, n_cross=2, use_self_attn=True,  drop=0.30, lr=1.1e-3, wd=5.0e-2, batch_users=128, epochs=28, w_bce=1.00, w_lnq=0.00, w_lnu=0.00, listnet_temp=1.0, label_smooth=0.02, p_xcat=0.55)),
    # 6. Mild Dual ListNet (0.85 BCE + 0.08 LN_Q + 0.07 LN_U) + batch=64 (higher SGD noise!)
    ("R06_mild_b64",   dict(d_model=160, n_heads=4, n_cross=2, use_self_attn=True,  drop=0.30, lr=8.0e-4, wd=4.0e-2, batch_users=64,  epochs=24, w_bce=0.85, w_lnq=0.08, w_lnu=0.07, listnet_temp=1.0, label_smooth=0.0,  p_xcat=0.55)),
    # 7. Deep 3-layer Cross-Attention + drop=0.35 + wd=6e-2
    ("R07_deep3x",     dict(d_model=128, n_heads=4, n_cross=3, use_self_attn=True,  drop=0.35, lr=1.0e-3, wd=6.0e-2, batch_users=128, epochs=28, w_bce=0.72, w_lnq=0.14, w_lnu=0.14, listnet_temp=1.0, label_smooth=0.0,  p_xcat=0.55)),
    # 8. No Self-Attention ablation + Dual ListNet + high xcat episodic ratio (0.68)
    ("R08_nosa_xcat68",dict(d_model=160, n_heads=4, n_cross=2, use_self_attn=False, drop=0.30, lr=1.1e-3, wd=5.0e-2, batch_users=128, epochs=28, w_bce=0.72, w_lnq=0.14, w_lnu=0.14, listnet_temp=1.0, label_smooth=0.0,  p_xcat=0.68)),
    # 9. High LR (1.8e-3) + strong drop=0.40 + batch=256 + 34 ep + temp=1.3
    ("R09_hiLR_b256",  dict(d_model=160, n_heads=8, n_cross=2, use_self_attn=True,  drop=0.40, lr=1.8e-3, wd=6.0e-2, batch_users=256, epochs=34, w_bce=0.68, w_lnq=0.18, w_lnu=0.14, listnet_temp=1.3, label_smooth=0.01, p_xcat=0.60)),
    # 10. Strong Dual ListNet (0.50 BCE + 0.25 LN_Q + 0.25 LN_U) + strong reg
    ("R10_dual50_reg", dict(d_model=160, n_heads=4, n_cross=2, use_self_attn=True,  drop=0.35, lr=1.0e-3, wd=6.0e-2, batch_users=128, epochs=30, w_bce=0.50, w_lnq=0.25, w_lnu=0.25, listnet_temp=1.0, label_smooth=0.0,  p_xcat=0.60)),
    # 11. Compact 96d fast-generalizing + heavy xcat (0.65) + mild dual
    ("R11_mini96_reg", dict(d_model=96,  n_heads=4, n_cross=2, use_self_attn=True,  drop=0.30, lr=1.5e-3, wd=6.0e-2, batch_users=128, epochs=32, w_bce=0.75, w_lnq=0.15, w_lnu=0.10, listnet_temp=1.0, label_smooth=0.01, p_xcat=0.65)),
]


def _eval_level(ds: dict, lv: str, cfg: dict, ybin: pd.DataFrame, qm: pd.DataFrame, seeds: int) -> tuple[dict, pd.DataFrame]:
    sids = ds["sids"]
    sid2i = {int(s): i for i, s in enumerate(sids)}
    parts = []
    for sp in make_splits(lv):
        tr_q = train_qinfo(sp.train_qids)
        va_q = train_qinfo(sp.valid_qids)
        b_tr, b_va = base_rates(tr_q, va_q, True)
        pr_mat = _train_eval_cfg(ds, sp.train_qids, sp.valid_qids, b_tr, b_va, exclude_valid_cats_ps=(lv == "L2"), cfg=cfg, seeds=seeds)
        df_va = ybin[sp.valid_qids].reindex(sids).stack().reset_index()
        df_va.columns = ["SampleID", "qid", "y"]
        ii = df_va["SampleID"].map(sid2i).to_numpy()
        jj = df_va["qid"].map({q: k for k, q in enumerate(sp.valid_qids)}).to_numpy()
        df_va["pred"] = recenter(pr_mat[ii, jj], df_va["qid"], b_va, alpha=1.0).astype(np.float32)
        df_va["fold"] = sp.fold
        parts.append(df_va)
    oof = pd.concat(parts, ignore_index=True)
    return evaluate_oof_slices(oof, qm), oof


def main() -> None:
    t0 = time.time()
    qm = question_meta().set_index("qid")
    qm["tight"] = picat_tightness(qm)
    _, ybin, _ = target_matrices()

    print("=== [PHASE 1] Preparing 384-Token Resp-ICL Dataset (CAT_SCALE=sem + q_tight!) ===", flush=True)
    ds = _prepare_v2_dataset(include_test=True, use_v3=True)
    # Append q_tight (PI_CAT tightness) into F_q for all train+test questions!
    qt_s = picat_tightness(ds["all_qdf"]).reindex(ds["qids"]).fillna(0.0).to_numpy(dtype=np.float32)
    qt_z = ((qt_s - qt_s[:ds["n_tr"]].mean()) / max(qt_s[:ds["n_tr"]].std(), 1e-6))[:, None]
    ds["F_q"] = np.concatenate([ds["F_q"], qt_z], axis=1).astype(np.float32)
    print(f"  Dataset ready: F_q={ds['F_q'].shape}, F_pair={ds['F_pair'].shape}, U_prof={ds['U_prof'].shape}", flush=True)

    print(f"\n=== [PHASE 2] Running {len(SEARCH_CONFIGS)} Resp-ICL Transformer Hyperparameter Trials on L2 5-Fold ===", flush=True)
    results = []
    for tid, cfg in SEARCH_CONFIGS:
        tt = time.time()
        r, _ = _eval_level(ds, "L2", cfg, ybin, qm, seeds=1)
        comp = 0.50 * r["gmean"] + 0.20 * r["q_auc"] + 0.15 * r["w_fmcg"] + 0.15 * r["hard10"]
        rec = {"id": tid, "comp": comp, "sec": round(time.time() - tt, 1), **r, "cfg": cfg}
        results.append(rec)
        print(
            f"  {tid:16s} ({rec['sec']:5.1f}s) | L2={r['gmean']:.5f} (u={r['u_auc']:.4f}, q={r['q_auc']:.4f}) | "
            f"W_FMCG={r['w_fmcg']:.5f} | tight={r['tight_hi']:.5f} | HARD10={r['hard10']:.5f} | comp={comp:.5f}",
            flush=True,
        )

    results.sort(key=lambda x: x["comp"], reverse=True)
    (ART / "tune_respicl_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("\n=== [PHASE 2 SUMMARY] Top 5 Tuned Resp-ICL Configurations ===", flush=True)
    for rank, rec in enumerate(results[:5], 1):
        print(f"  #{rank} {rec['id']:16s} | L2={rec['gmean']:.5f} (q={rec['q_auc']:.4f}) | W_FMCG={rec['w_fmcg']:.5f} | HARD10={rec['hard10']:.5f} | comp={rec['comp']:.5f}", flush=True)

    # Select Top-2 diverse winners
    selected = [results[0]]
    for rec in results[1:]:
        if rec["cfg"]["w_bce"] != results[0]["cfg"]["w_bce"] or rec["cfg"]["d_model"] != results[0]["cfg"]["d_model"]:
            selected.append(rec)
            break
    if len(selected) < 2:
        selected.append(results[1])

    print("\n=== [PHASE 3] Full Multi-Seed Training (L1+L2+L3+LM [3-seed OOF] + 5-seed Test) for Top-2 Resp-ICL ===", flush=True)
    tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str})
    test = pd.read_csv(FILES["test"]).rename(columns={"QuestionID": "qid"})
    te_qids = tq["qid"].tolist()
    all_tr_qids = ds["qids"][:ds["n_tr"]]
    tr_q_all = train_qinfo(all_tr_qids)
    te_q = ds["all_qdf"].loc[te_qids]
    b_tr_all, b_te_all = base_rates(tr_q_all, te_q, True)
    sid2i = {int(s): i for i, s in enumerate(ds["sids"])}
    ii_te = test["SampleID"].map(sid2i).to_numpy()
    jj_te = test["qid"].map({q: k for k, q in enumerate(te_qids)}).to_numpy()

    for idx_w, rec in enumerate(selected, 1):
        name = f"tuned_respicl_{idx_w}"
        print(f"\n  >>> Winner #{idx_w} -> {name} (from {rec['id']}): {rec['cfg']}", flush=True)
        for lv in ("L1", "L2", "L3", "LM"):
            rlv, oof = _eval_level(ds, lv, rec["cfg"], ybin, qm, seeds=3)
            oof.to_parquet(ART / "oof" / f"{name}__{lv}.parquet", index=False)
            print(f"    [{name} {lv:2s} 3-seed] gmean={rlv['gmean']:.5f} (u={rlv['u_auc']:.5f}, q={rlv['q_auc']:.5f}) | "
                  f"W_FMCG={rlv['w_fmcg']:.5f} | tight={rlv['tight_hi']:.5f} | HARD10={rlv['hard10']:.5f}", flush=True)
        pr_mat = _train_eval_cfg(ds, all_tr_qids, te_qids, b_tr_all, b_te_all, exclude_valid_cats_ps=False, cfg=rec["cfg"], seeds=5)
        pr_te = recenter(pr_mat[ii_te, jj_te], test["qid"], b_te_all, alpha=1.0)
        pd.DataFrame({"RowID": test["RowID"], "SampleID": test["SampleID"], "qid": test["qid"], "pred": pr_te.astype(np.float32)}).to_parquet(
            ART / f"testpred_{name}.parquet", index=False
        )
        print(f"    [{name} TEST 5-seed] saved -> testpred_{name}.parquet (mean={pr_te.mean():.4f}, range=[{pr_te.min():.4f}, {pr_te.max():.4f}])", flush=True)

    print(f"\n=== ALL RESP-ICL TUNING & TOP-2 FULL TRAINING COMPLETE ({time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
