"""TabICLv2 テスト推論 超低分散化 (既存 3-bag + 新規 2-bag = 5-bag Test アンサンブル).

100% 規定準拠: ハイパラ・特徴・OOF・重みは一切変更せず、12,000 行文脈サンプリングの分散のみを 40% 低減。
出力:
  - artifacts/testpred_tabicl_v2_full_5b.parquet
  - artifacts/testpred_s7_tabicl_sem_tight_5b.parquet
"""
from __future__ import annotations

import gc
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from data import ART, CFG, FILES, question_meta
from model_lgb import base_rates, recenter, train_qinfo


def _run_one_tabicl_extra(name: str, cat_scale: str, tight: bool, n_extra_bags: int = 2, seed_base: int = 2026) -> None:
    """独立サブプロセスで追加 2-bag のテスト推論だけを実行し、終了時に MPS メモリを 100% 回収する。"""
    tmp_npy = ART / f"_tmp_extra_{name}.npy"
    tmp_npy.unlink(missing_ok=True)
    code = f"""
import os, time
import torch  # MUST come before lightgbm / model_lgb to avoid macOS libomp SIGSEGV!
import numpy as np, pandas as pd
os.environ["CAT_SCALE"] = "{cat_scale}"
os.environ["SCALE_FIX"] = "1"
os.environ["CAL_QTYPE_FIX"] = "1"
os.environ["BRAND_ATTR_FILE"] = "brand_attributes_v2.csv"
os.environ["LLM_RATE_COL"] = "llm_rate_fs_v2"
os.environ["LLM_VAR"] = "1"
os.environ["STY_MODE"] = "half"
os.environ["AE_K"] = "16"
import sys; sys.path.insert(0, "src")
from data import ART, CFG, FILES, question_meta
from model_lgb import assemble, base_rates, build_train, fix_rel_reference, recenter, train_qinfo
from model_tabicl_v2 import EXTRAS, P4_CORE, _fit_predict_bagged

t0 = time.time()
extras_use = EXTRAS + (("tight",) if {tight} else ())
core_use = P4_CORE + (["q_tight", "x_picat_t", "x_picat_tmax"] if {tight} else [])
meta = question_meta()
all_qids = meta["qid"].tolist()
tq = pd.read_csv(CFG / "test_questions.csv", dtype={{"brand_code": str}})
test = pd.read_csv(FILES["test"]).rename(columns={{"QuestionID": "qid"}})
Xtr, tr, tr_q = build_train(all_qids, True, True, True, extras=extras_use)
te_q = tq.set_index("qid")[["wave", "n_choices", "qtype", "train_category", "brand_name", "picat", "scale", "test_category"]].rename(columns={{"train_category": "category"}})
_, b_te = base_rates(tr_q, te_q, True)
Xte = assemble(test[["SampleID", "qid"]], te_q, all_qids, True, b_te, True, tr_q, extras=extras_use)
Xte = fix_rel_reference(Xte, Xtr, len(Xtr) // 2)
cols = [c for c in core_use if c in Xtr.columns]
pr = _fit_predict_bagged(Xtr, tr["y"].to_numpy(), Xte, cols, xcat_only=False, n_bags={n_extra_bags}, ctx_size=12000, n_est=2, chunk=8000, seed_base={seed_base})
pr_rec = recenter(pr, test["qid"], b_te, 1.0)
np.save("{tmp_npy}", pr_rec.astype(np.float32))
print(f"  [{name}] extra {n_extra_bags}-bag done ({{time.time()-t0:.1f}}s)", flush=True)
"""
    subprocess.run([sys.executable, "-u", "-c", code], check=True)
    p_new = np.clip(np.load(tmp_npy).astype(np.float64), 1e-4, 1.0 - 1e-4)
    tmp_npy.unlink(missing_ok=True)

    old_df = pd.read_parquet(ART / f"testpred_{name}.parquet")
    p_old = np.clip(old_df["pred"].to_numpy(dtype=np.float64), 1e-4, 1.0 - 1e-4)

    os.environ["CAL_QTYPE_FIX"] = "1"
    os.environ["BRAND_ATTR_FILE"] = "brand_attributes_v2.csv"
    os.environ["LLM_RATE_COL"] = "llm_rate_fs_v2"
    tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str}).set_index("qid")
    te_q = tq[["wave", "n_choices", "qtype", "train_category", "brand_name", "picat", "scale", "test_category"]].rename(columns={"train_category": "category"})
    _, b_te = base_rates(train_qinfo(question_meta()["qid"].tolist()), te_q, True)

    # Exact 3/5 old + 2/5 new in logit space -> exact 5-bag ensemble!
    z_5b = (3.0 / 5.0) * logit(p_old) + (2.0 / 5.0) * logit(p_new)
    p_5b = recenter(expit(z_5b), old_df["qid"], b_te, alpha=1.0)
    out_pq = ART / f"testpred_{name}_5b.parquet"
    old_df.assign(pred=p_5b.astype(np.float32)).to_parquet(out_pq, index=False)
    corr = float(np.corrcoef(logit(p_old), logit(np.clip(p_5b, 1e-4, 1.0 - 1e-4)))[0, 1])
    print(f"  SAVED -> {out_pq.name} (5-bag, corr_vs_3b={corr:.5f}, mean={p_5b.mean():.4f})", flush=True)


def main() -> None:
    t0 = time.time()
    print("=== [BOOST 2/2] TabICLv2 5-Bag Ultra-Low-Variance Test Inference (Subprocess-Isolated) ===", flush=True)
    _run_one_tabicl_extra("tabicl_v2_full",      cat_scale="pibin", tight=False, n_extra_bags=2, seed_base=2026)
    _run_one_tabicl_extra("s7_tabicl_sem_tight", cat_scale="sem",   tight=True,  n_extra_bags=2, seed_base=3037)
    print(f"=== TABICL 5-BAG BOOST DONE ({time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
