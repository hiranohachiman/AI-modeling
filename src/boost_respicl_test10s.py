"""Resp-ICL テスト推論 超低分散化 (既存 5-seed + 新規 7-seed = 12-seed Test アンサンブル).

100% 規定準拠: ハイパラ・OOF・ブレンド重みは一切変更せず、テスト推論時のモンテカルロ seed 分散のみを低減する。
出力:
  - artifacts/testpred_tuned_respicl_1_12s.parquet
  - artifacts/testpred_tuned_respicl_2_12s.parquet
"""
from __future__ import annotations

import gc
import json
import os
import time

import torch
import numpy as np
import pandas as pd
from scipy.special import expit, logit

os.environ["CAT_SCALE"] = "sem"
os.environ["SCALE_FIX"] = "1"
os.environ["CAL_QTYPE_FIX"] = "1"
os.environ["BRAND_ATTR_FILE"] = "brand_attributes_v2.csv"
os.environ["LLM_RATE_COL"] = "llm_rate_fs_v2"
os.environ["LLM_VAR"] = "1"

from category_map import picat_tightness
from data import ART, CFG, FILES
from model_lgb import base_rates, recenter, train_qinfo
from resp_icl_v2 import _prepare_v2_dataset
from tune_respicl import DEVICE, EpisodicRespICLTunable

EXTRA_SEEDS = [1009, 1103, 1201, 1307, 1409, 1511, 1607]

CONFIGS = {
    "tuned_respicl_1": dict(d_model=96,  n_heads=4, n_cross=2, use_self_attn=True, drop=0.30, lr=1.5e-3, wd=0.06, batch_users=128, epochs=32, w_bce=0.75, w_lnq=0.15, w_lnu=0.10, listnet_temp=1.0, label_smooth=0.01, p_xcat=0.65),
    "tuned_respicl_2": dict(d_model=128, n_heads=4, n_cross=2, use_self_attn=True, drop=0.40, lr=1.2e-3, wd=0.10, batch_users=128, epochs=30, w_bce=0.72, w_lnq=0.14, w_lnu=0.14, listnet_temp=1.0, label_smooth=0.00, p_xcat=0.55),
}


def _train_one_seed_test(ds: dict, train_qids: list[str], te_qids: list[str], b_tr: pd.Series, b_te: pd.Series, cfg: dict, seed: int) -> np.ndarray:
    import torch.nn.functional as F
    q2j = ds["q2j"]
    N = len(ds["sids"])
    tr_idx = np.array([q2j[q] for q in train_qids], dtype=np.int64)
    va_idx = np.array([q2j[q] for q in te_qids], dtype=np.int64)
    M_va = len(va_idx)

    F_q, F_pair, U_prof = ds["F_q"], ds["F_pair"], ds["U_prof"]
    d_q, d_pair, d_ps_emb, d_uprof = F_q.shape[1], F_pair.shape[2], ds["F_ps_emb"].shape[1], U_prof.shape[1]
    tr_cats = np.array([str(ds["all_qdf"].loc[q, "category"]) for q in train_qids])
    tr_bcodes = np.array([q.split("_")[-1] for q in train_qids])
    uniq_cats = sorted(set(tr_cats))
    va_bcodes = {q.split("_")[-1] for q in te_qids}

    base_tr = np.array([logit(np.clip(float(b_tr.loc[q]), 1e-3, 1.0 - 1e-3)) for q in train_qids], dtype=np.float32)
    base_va = np.array([logit(np.clip(float(b_te.loc[q]), 1e-3, 1.0 - 1e-3)) for q in te_qids], dtype=np.float32)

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

    epochs, batch_users = int(cfg["epochs"]), int(cfg["batch_users"])
    w_bce, w_lnq, w_lnu = float(cfg["w_bce"]), float(cfg["w_lnq"]), float(cfg["w_lnu"])
    temp, ls, p_xcat = float(cfg["listnet_temp"]), float(cfg["label_smooth"]), float(cfg["p_xcat"])

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = EpisodicRespICLTunable(
        d_q, d_pair, d_ps_emb, d_uprof,
        d_model=int(cfg["d_model"]), n_heads=int(cfg["n_heads"]),
        drop=float(cfg["drop"]), use_self_attn=bool(cfg["use_self_attn"]), n_cross=int(cfg["n_cross"]),
    ).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["wd"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for _ in range(epochs):
        net.train()
        user_perm = rng.permutation(N)
        for u0 in range(0, N, batch_users):
            ub = user_perm[u0:u0 + batch_users]
            B = len(ub)
            r_mode = rng.random()
            if r_mode < p_xcat:
                ho_cats = set(rng.choice(uniq_cats, size=min(3, max(1, len(uniq_cats) // 5)), replace=False).tolist())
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

            tgt_pos, ctx_pos = np.where(is_tgt)[0], np.where(~is_tgt)[0]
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
            ctx_ps_mask = ~torch.from_numpy(ds["bps_valid"][ub] & ps_ok[None, :]).to(DEVICE)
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
            masked_l = (logits / temp).masked_fill(~ok_t, -1e4)
            if w_lnq > 0.0:
                log_p_q = F.log_softmax(masked_l, dim=0)
                pos_q, val_q = (y_raw * ok_t.float()).sum(dim=0), ok_t.float().sum(dim=0)
                good_q = (pos_q > 0.5) & (pos_q < val_q - 0.5)
                if good_q.any():
                    loss = loss + w_lnq * (-(y_raw[:, good_q] * ok_t[:, good_q].float() * log_p_q[:, good_q]).sum(dim=0) / pos_q[good_q] - torch.log(val_q[good_q])).mean()
            if w_lnu > 0.0:
                log_p_u = F.log_softmax(masked_l, dim=1)
                pos_u, val_u = (y_raw * ok_t.float()).sum(dim=1), ok_t.float().sum(dim=1)
                good_u = (pos_u > 0.5) & (pos_u < val_u - 0.5)
                if good_u.any():
                    loss = loss + w_lnu * (-(y_raw[good_u] * ok_t[good_u].float() * log_p_u[good_u]).sum(dim=1) / pos_u[good_u] - torch.log(val_u[good_u])).mean()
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

    del net, opt, sched, Fq_tr_t, Fq_va_t, b_tr_t, b_va_t, F_ps_t
    gc.collect()
    if DEVICE.type == "mps":
        torch.mps.empty_cache()
    return pr_s


def main() -> None:
    t0 = time.time()
    print("=== [BOOST 1/2] Resp-ICL 12-Seed Ultra-Low-Variance Test Inference ===", flush=True)
    ds = _prepare_v2_dataset(include_test=True, use_v3=True)
    qt_s = picat_tightness(ds["all_qdf"]).reindex(ds["qids"]).fillna(0.0).to_numpy(dtype=np.float32)
    qt_z = ((qt_s - qt_s[:ds["n_tr"]].mean()) / max(qt_s[:ds["n_tr"]].std(), 1e-6))[:, None]
    ds["F_q"] = np.concatenate([ds["F_q"], qt_z], axis=1).astype(np.float32)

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

    for name, cfg in CONFIGS.items():
        tt = time.time()
        old_df = pd.read_parquet(ART / f"testpred_{name}.parquet")
        p_old = np.clip(old_df["pred"].to_numpy(dtype=np.float64), 1e-4, 1.0 - 1e-4)
        pr_extra = np.zeros((len(ds["sids"]), len(te_qids)), dtype=np.float64)
        for k, sd in enumerate(EXTRA_SEEDS, 1):
            pr_extra += _train_one_seed_test(ds, all_tr_qids, te_qids, b_tr_all, b_te_all, cfg, sd) / len(EXTRA_SEEDS)
            print(f"  [{name}] extra seed {k}/{len(EXTRA_SEEDS)} (seed={sd}) done ({time.time()-tt:.1f}s)", flush=True)
        p_new = recenter(np.clip(pr_extra[ii_te, jj_te], 1e-4, 1.0 - 1e-4), test["qid"], b_te_all, alpha=1.0)
        # Exact 5/12 old + 7/12 new in logit space -> exact 12-seed average!
        z_12 = (5.0 / 12.0) * logit(p_old) + (7.0 / 12.0) * logit(np.clip(p_new, 1e-4, 1.0 - 1e-4))
        p_12 = recenter(expit(z_12), test["qid"], b_te_all, alpha=1.0)
        out_pq = ART / f"testpred_{name}_12s.parquet"
        pd.DataFrame({"RowID": test["RowID"], "SampleID": test["SampleID"], "qid": test["qid"], "pred": p_12.astype(np.float32)}).to_parquet(out_pq, index=False)
        corr = float(np.corrcoef(logit(p_old), logit(np.clip(p_12, 1e-4, 1.0 - 1e-4)))[0, 1])
        print(f"  SAVED -> {out_pq.name} (12-seed, corr_vs_5s={corr:.5f}, mean={p_12.mean():.4f}, {time.time()-tt:.1f}s)", flush=True)

    print(f"=== RESP-ICL 12-SEED BOOST DONE ({time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
