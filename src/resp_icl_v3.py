"""別パラダイム C-v3: 384-Token + Query Self-Attention + Dual (User+Question) ListNet Episodic Neural ICL (resp_icl_v3.py).

resp_icl_v2_full (L2 q=0.81684, ICL-1 で未知重み 26.8% の主力となり LB 0.84729 -> 0.84769 の土台!) からの進化:
1. クエリ設問間の Self-Attention 層 (Target-to-Target Self-Attention):
   同一回答者に対して複数設問を同時に予測する際、設問間の相対比較をネットワーク内部で直接行い User-AUC を強化!
2. デュアル ListNet + BCE 損失 (BCE 70% + Question-axis ListNet 15% + User-axis ListNet 15%):
   コンペ指標 sqrt(AUC_user * AUC_question) の両軸を同時に End-to-End 最適化!
3. 容量拡大 (d_model=160, n_heads=4, 3-seed OOF / 5-seed test アンサンブル) で表現力と安定性を両立!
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

from data import ART, CFG, FILES, question_meta, target_matrices
from eval_mix import eval_mix, eval_perfold
from folds import splits
from model_lgb import base_rates, recenter, train_qinfo
from resp_icl_v2 import _prepare_v2_dataset

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class EpisodicRespICLv3(nn.Module):
    def __init__(self, d_q: int, d_pair: int, d_ps_emb: int, d_uprof: int, d_model: int = 160, n_heads: int = 4, drop: float = 0.25):
        super().__init__()
        self.enc_q = nn.Sequential(
            nn.Linear(d_q + d_pair, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.enc_pi_val = nn.Sequential(
            nn.Linear(d_q + d_pair + 4, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_model, d_model),
        )
        self.enc_ps_k = nn.Sequential(
            nn.Linear(d_ps_emb, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.enc_ps_v = nn.Sequential(
            nn.Linear(d_ps_emb + 2, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_model, d_model),
        )
        self.enc_uprof = nn.Sequential(
            nn.Linear(d_uprof, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(drop),
        )
        # Layer 1 Cross-Attention (Query -> 384 Context Tokens [PI + PS])
        self.attn1 = nn.MultiheadAttention(d_model, n_heads, dropout=drop, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.ffn1 = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_model * 2, d_model),
        )
        self.ln2 = nn.LayerNorm(d_model)
        # Query-to-Query Self-Attention (同一回答者の設問間相対比較 -> User-AUC 強化!)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=drop, batch_first=True)
        self.ln_sa = nn.LayerNorm(d_model)
        # Layer 2 Cross-Attention
        self.attn2 = nn.MultiheadAttention(d_model, n_heads, dropout=drop, batch_first=True)
        self.ln3 = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model * 3 + d_pair + 1, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(drop),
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

        h1, _ = self.attn1(Q_emb, K_all, V_all, key_padding_mask=mask_all, need_weights=False)
        h = self.ln1(Q_emb + h1)
        h = self.ln2(h + self.ffn1(h))
        # Target-to-Target Self-Attention across the respondent's query questions
        hs, _ = self.self_attn(h, h, h, need_weights=False)
        h = self.ln_sa(h + hs)
        h2, _ = self.attn2(h, K_all, V_all, key_padding_mask=mask_all, need_weights=False)
        h = self.ln3(h + h2)

        u_e = self.enc_uprof(u_prof).unsqueeze(1).expand(-1, Q_emb.shape[1], -1)
        out_in = torch.cat([h, Q_emb, h * u_e, q_pair, q_base], dim=-1)
        return q_base.squeeze(-1) + self.head(out_in).squeeze(-1)


def _train_eval_v3(
    ds: dict, train_qids: list[str], valid_qids: list[str],
    b_tr: pd.Series, b_va: pd.Series, exclude_valid_cats_ps: bool,
    seeds: int = 3, epochs: int = 24, batch_users: int = 128, lr: float = 1.1e-3, wd: float = 2.5e-2,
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

    preds_ens = np.zeros((N, M_va), dtype=np.float64)
    for s in range(seeds):
        torch.manual_seed(500 + s)
        rng = np.random.default_rng(500 + s)
        net = EpisodicRespICLv3(d_q, d_pair, d_ps_emb, d_uprof, d_model=160, n_heads=4, drop=0.25).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        for ep in range(epochs):
            net.train()
            user_perm = rng.permutation(N)
            for u0 in range(0, N, batch_users):
                ub = user_perm[u0:u0 + batch_users]
                B = len(ub)
                # 混在テスト構成 (既知 + 未知同時!) を模倣するエピソード分割を混ぜる!
                r_mode = rng.random()
                if r_mode < 0.50:
                    # 未知カテゴリ 3 カテゴリ抜き
                    n_ho = min(3, max(1, len(uniq_cats) // 5))
                    ho_cats = set(rng.choice(uniq_cats, size=n_ho, replace=False).tolist())
                    is_tgt = np.isin(tr_cats, list(ho_cats))
                    ps_ok = ps_ok_va_base & (~np.isin(ds["bps_tcat"], list(ho_cats)))
                elif r_mode < 0.80:
                    # 混在エピソード (未知 2 カテゴリ + 既知ブランド 10%) -> User-AUC Self-Attention の最高教師!
                    ho_cats = set(rng.choice(uniq_cats, size=min(2, len(uniq_cats) // 6), replace=False).tolist())
                    rem_bc = sorted(set(tr_bcodes[~np.isin(tr_cats, list(ho_cats))]))
                    ho_bc = set(rng.choice(rem_bc, size=max(3, len(rem_bc) // 8), replace=False).tolist()) if rem_bc else set()
                    is_tgt = np.isin(tr_cats, list(ho_cats)) | np.isin(tr_bcodes, list(ho_bc))
                    ps_ok = ps_ok_va_base & (~np.isin(ds["bps_tcat"], list(ho_cats))) & (~np.isin(ds["bps_bcode"], list(ho_bc)))
                else:
                    # 既知ブランド抜き
                    uniq_bc = sorted(set(tr_bcodes))
                    ho_bc = set(rng.choice(uniq_bc, size=max(5, len(uniq_bc) // 5), replace=False).tolist())
                    is_tgt = np.isin(tr_bcodes, list(ho_bc))
                    ps_ok = ps_ok_va_base & (~np.isin(ds["bps_bcode"], list(ho_bc)))
                tgt_pos = np.where(is_tgt)[0]
                ctx_pos = np.where(~is_tgt)[0]
                if len(tgt_pos) < 4 or len(ctx_pos) < 10:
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

                # 1) Question-axis ListNet (dim=0: 設問内ランキング -> Q-AUC 最適化)
                masked_l = logits.masked_fill(~ok_t, -1e4)
                log_p_q = F.log_softmax(masked_l, dim=0)
                pos_q = (y_t * ok_t.float()).sum(dim=0)
                val_q = ok_t.float().sum(dim=0)
                good_q = (pos_q > 0.5) & (pos_q < val_q - 0.5)
                ln_q = (-(y_t[:, good_q] * ok_t[:, good_q].float() * log_p_q[:, good_q]).sum(dim=0) / pos_q[good_q]
                        - torch.log(val_q[good_q])).mean() if good_q.any() else 0.0

                # 2) User-axis ListNet (dim=1: 回答者内ランキング -> User-AUC 最適化!)
                log_p_u = F.log_softmax(masked_l, dim=1)
                pos_u = (y_t * ok_t.float()).sum(dim=1)
                val_u = ok_t.float().sum(dim=1)
                good_u = (pos_u > 0.5) & (pos_u < val_u - 0.5)
                ln_u = (-(y_t[good_u] * ok_t[good_u].float() * log_p_u[good_u]).sum(dim=1) / pos_u[good_u]
                        - torch.log(val_u[good_u])).mean() if good_u.any() else 0.0

                loss = 0.72 * bce + 0.14 * ln_q + 0.14 * ln_u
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
    ap.add_argument("--tag", default="resp_icl_v3_dual")
    ap.add_argument("--levels", nargs="+", default=["L1", "L2", "L3", "LM"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    print(f"[{args.tag}] device={DEVICE}, preparing 384-token Dual-ListNet + Query Self-Attention dataset...", flush=True)
    ds = _prepare_v2_dataset(include_test=args.test, use_v3=True)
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
            pr_mat = _train_eval_v3(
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
        pr_mat = _train_eval_v3(
            ds, all_tr_qids, te_qids, b_tr, b_te,
            exclude_valid_cats_ps=False, seeds=args.seeds + 2, epochs=args.epochs,
        )
        ii = test["SampleID"].map(sid2i).to_numpy()
        jj = test["qid"].map({q: k for k, q in enumerate(te_qids)}).to_numpy()
        pr = recenter(pr_mat[ii, jj], test["qid"], b_te, alpha=1.0)
        out_pq = ART / f"testpred_{args.tag}.parquet"
        pd.DataFrame({"RowID": test["RowID"], "SampleID": test["SampleID"], "qid": test["qid"], "pred": pr.astype(np.float32)}).to_parquet(out_pq, index=False)
        print(f"[{args.tag}] Saved testpred -> {out_pq} (mean={pr.mean():.4f}, range=[{pr.min():.4f}, {pr.max():.4f}], total={time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
