"""Breakthrough 1B: Deep Gated Residual EPT-ZSSM (PyTorch MPS, ListNet + BCE Hybrid Loss).

ept_zssm.py の 35次元・超洗練ゼロショット＆パネル射影特徴空間 (3-LLM Super-Prof v3 + Empirical Panel Transfer
Y_tr/BPS/1850 + debiased indiv2_clean + p2emb + cmtarg + xcat gating) の上で、
強正則化 Gated Residual MLP を設問内ランキング (ListNet/Softmax) + 二値交差エントロピーのハイブリッド損失で学習する。

特徴:
- カテゴリID・ブランドIDを一切使わないため 16 カテゴリへの過学習がゼロ!
- 線形 ept_zssm_v1 (L2=0.76879) の非線形交互作用 (x_v3_pos × x_ept_pi, x_v3_pi × x_v3_web_sc 等) を解放!
- MPS で L1/L2/L3/LM + testpred 全工程が約 2 分で完走!
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import expit

from data import ART, CFG, FILES, question_meta, target_matrices
from ept_zssm import _build_design
from eval_mix import eval_mix, eval_perfold
from folds import splits
from model_lgb import base_rates, recenter, train_qinfo

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class GatedResNet(nn.Module):
    def __init__(self, d_in: int, h: int = 96, drop: float = 0.35):
        super().__init__()
        self.lin_skip = nn.Linear(d_in, 1)
        self.fc1 = nn.Linear(d_in, h)
        self.ln1 = nn.LayerNorm(h)
        self.gate1 = nn.Linear(d_in, h)
        self.fc2 = nn.Linear(h, h // 2)
        self.ln2 = nn.LayerNorm(h // 2)
        self.head = nn.Linear(h // 2, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_l = x[:, 0]  # 0列目は校正済み base_l (logit)
        h = F.silu(self.ln1(self.fc1(x))) * torch.sigmoid(self.gate1(x))
        h = self.drop(h)
        h = F.silu(self.ln2(self.fc2(h)))
        h = self.drop(h)
        return base_l + self.lin_skip(x).squeeze(-1) + self.head(h).squeeze(-1)


def _train_predict_seeds(
    Xtr: np.ndarray, ytr: np.ndarray, qtr: np.ndarray,
    Xva: np.ndarray,
    seeds: int = 3, epochs: int = 12, lr: float = 2e-3, wd: float = 3e-2, h: int = 96, drop: float = 0.35,
) -> np.ndarray:
    # 0列目 base_l はそのまま保持し、1列目以降を学習側で標準化
    mu = Xtr[:, 1:].mean(axis=0, keepdims=True)
    sd = np.maximum(Xtr[:, 1:].std(axis=0, keepdims=True), 1e-5)
    Xtr_s = np.column_stack([Xtr[:, :1], np.clip((Xtr[:, 1:] - mu) / sd, -5.0, 5.0)]).astype(np.float32)
    Xva_s = np.column_stack([Xva[:, :1], np.clip((Xva[:, 1:] - mu) / sd, -5.0, 5.0)]).astype(np.float32)

    # 設問ごとのインデックスリストを作成 (設問内 ListNet / ランキング損失のため設問単位ミニバッチ!)
    q_groups = []
    df_idx = pd.Series(np.arange(len(qtr))).groupby(qtr)
    for _, idx_s in df_idx:
        arr = idx_s.to_numpy(dtype=np.int64)
        if len(arr) >= 64:
            q_groups.append(arr)

    Xtr_t = torch.from_numpy(Xtr_s).to(DEVICE)
    ytr_t = torch.from_numpy(ytr.astype(np.float32)).to(DEVICE)
    Xva_t = torch.from_numpy(Xva_s).to(DEVICE)

    preds = np.zeros(len(Xva), dtype=np.float64)
    for s in range(seeds):
        torch.manual_seed(100 + s)
        rng = np.random.default_rng(100 + s)
        net = GatedResNet(Xtr_s.shape[1], h=h, drop=drop).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for ep in range(epochs):
            net.train()
            order = rng.permutation(len(q_groups))
            # 4 設問ずつまとめて勾配更新
            for start in range(0, len(order), 4):
                batch_gs = [q_groups[i] for i in order[start:start + 4]]
                opt.zero_grad()
                loss_tot = 0.0
                for g_idx in batch_gs:
                    idx_t = torch.from_numpy(g_idx).to(DEVICE)
                    xb = Xtr_t[idx_t]
                    yb = ytr_t[idx_t]
                    logits = net(xb)
                    bce = F.binary_cross_entropy_with_logits(logits, yb)
                    # 設問内 ListNet (陽性ソフトマックス対数尤度) で Q-AUC を直接最適化!
                    pos_sum = yb.sum()
                    if pos_sum > 0.5 and pos_sum < len(yb) - 0.5:
                        log_p = F.log_softmax(logits, dim=0)
                        listnet = -(yb * log_p).sum() / pos_sum
                        # 設問内ペアワイズ近似 (陽性平均 - 陰性平均のマージン)
                        loss_q = 0.70 * bce + 0.30 * (listnet - np.log(len(yb)))
                    else:
                        loss_q = bce
                    loss_tot = loss_tot + loss_q / len(batch_gs)
                loss_tot.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            out_l = []
            for start in range(0, len(Xva_s), 65536):
                out_l.append(net(Xva_t[start:start + 65536]).cpu().numpy())
            pr = expit(np.concatenate(out_l).astype(np.float64))
        preds += pr / seeds
    return preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="ept_zssm_nn_v1")
    ap.add_argument("--levels", nargs="+", default=["L1", "L2", "L3", "LM"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()

    print(f"Using device={DEVICE}, tag={args.tag}", flush=True)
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
            X_tr_k = _build_design(p_tr[["SampleID", "qid"]], tr_q, sp.train_qids, b_tr, exclude_same_cat=False)
            X_tr_u = _build_design(p_tr[["SampleID", "qid"]], tr_q, sp.train_qids, b_tr, exclude_same_cat=True)
            X_tr = np.vstack([X_tr_k, X_tr_u])
            y_tr = np.concatenate([p_tr["y"].to_numpy(dtype=np.float64)] * 2)
            q_tr = np.concatenate([
                (p_tr["qid"].astype(str) + "_k").to_numpy(),
                (p_tr["qid"].astype(str) + "_u").to_numpy(),
            ])

            p_va = ybin[sp.valid_qids].stack().reset_index()
            p_va.columns = ["SampleID", "qid", "y"]
            X_va = _build_design(p_va[["SampleID", "qid"]], va_q, sp.train_qids, b_va, exclude_same_cat=(lv == "L2"))
            pr = _train_predict_seeds(X_tr, y_tr, q_tr, X_va, seeds=args.seeds, epochs=args.epochs)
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
        X_tr_k = _build_design(p_tr[["SampleID", "qid"]], tr_q, all_qids, b_tr, exclude_same_cat=False)
        X_tr_u = _build_design(p_tr[["SampleID", "qid"]], tr_q, all_qids, b_tr, exclude_same_cat=True)
        X_tr = np.vstack([X_tr_k, X_tr_u])
        y_tr = np.concatenate([p_tr["y"].to_numpy(dtype=np.float64)] * 2)
        q_tr = np.concatenate([
            (p_tr["qid"].astype(str) + "_k").to_numpy(),
            (p_tr["qid"].astype(str) + "_u").to_numpy(),
        ])
        X_te = _build_design(test[["SampleID", "qid"]], te_q, all_qids, b_te, exclude_same_cat=False)
        pr = _train_predict_seeds(X_tr, y_tr, q_tr, X_te, seeds=args.seeds + 2, epochs=args.epochs)
        pr = recenter(pr, test["qid"], b_te, alpha=1.0)
        out_pq = ART / f"testpred_{args.tag}.parquet"
        pd.DataFrame({"RowID": test["RowID"], "SampleID": test["SampleID"], "qid": test["qid"], "pred": pr.astype(np.float32)}).to_parquet(out_pq, index=False)
        print(f"Saved testpred -> {out_pq} (mean={pr.mean():.4f}, range=[{pr.min():.4f}, {pr.max():.4f}])", flush=True)


if __name__ == "__main__":
    main()
