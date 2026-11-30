"""Phase 5: indiv2 の 42パート間バッチバイアス完全除去 (属性制御 Debiased Part Fixed-Effect Removal)。

発見された問題:
- respondents_part01..42 は SampleID 昇順で分割されており、AGE (R^2=0.115) / SEX_CD (R^2=0.095) に偏りがある。
- 一方で別々の LLM サブエージェントが 60 人ずつ独立に採点したため、パートごとの甘辛バイアスが乗っている
  (例: gpt56 の denture_care はパート間 R^2=0.331、haircare=0.236、beverage=0.337)。
- 単純にパート平均を引くと真の性別・年齢差まで消えてしまうため、
  「基本属性 + PI_CAT/PS_CAT 平均 (X_ctrl) で線形回帰した残差に対するパート固定効果 (Batch FE)」だけを
  推定して引き去り、さらに全列の train/test 分布スケールを揃える。
"""
from __future__ import annotations

import glob
from functools import lru_cache

import numpy as np
import pandas as pd

from data import CFG, load_main
from llm_indiv_v2 import BRAND_OVERRIDE_V2, DIR, KEYS_V2, TEST_CAT_MAP_V2


def _load_part_ids() -> pd.Series:
    sid2part = {}
    for i, f in enumerate(sorted(glob.glob(str(DIR / "respondents_part*.csv")))):
        for sid in pd.read_csv(f, usecols=["SampleID"])["SampleID"]:
            sid2part[int(sid)] = i
    return pd.Series(sid2part, name="part")


def _control_matrix(sids: pd.Index) -> np.ndarray:
    """真の回答者属性差 (性別/年齢/婚姻/子有無/年収/住居/県/PI_CAT全体平均) を表す制御行列。"""
    m = load_main().set_index("SampleID").reindex(sids)
    age = pd.to_numeric(m["AGE"], errors="coerce").fillna(40.0)
    sex = (pd.to_numeric(m["SEX_CD"], errors="coerce") == 2).astype(float)
    mar = (pd.to_numeric(m["MARRIAGE"], errors="coerce") == 2).astype(float)
    chd = (pd.to_numeric(m["CHILD_CD"], errors="coerce") == 1).astype(float)
    inc = pd.to_numeric(m["INCOM_SA"], errors="coerce").fillna(6.0)
    pi_cols = [f"PI_CAT_{k:02d}" for k in range(1, 57) if f"PI_CAT_{k:02d}" in m.columns]
    pi_m = m[pi_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1).fillna(2.5)
    X = np.column_stack([sex, age, age ** 2, mar, chd, inc, pi_m, sex * age])
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    return X


def _debiased_part_fe_remove(df: pd.DataFrame, part_ids: np.ndarray, X_ctrl: np.ndarray, lam_fe: float = 15.0) -> pd.DataFrame:
    """y ~ X_ctrl * beta + D_part * gamma (Part FE のみに弱い Ridge lam_fe) を同時最小二乗し、
    純粋なバッチバイアス D_part * gamma だけを引き去る!"""
    n_parts = int(part_ids.max()) + 1
    N = len(df)
    D_part = np.zeros((N, n_parts), dtype=np.float64)
    D_part[np.arange(N), part_ids] = 1.0
    # sum(gamma)=0 の制約の代わりに弱い L2 でパート平均の基準を保持
    A_design = np.hstack([np.ones((N, 1)), X_ctrl, D_part])
    P = A_design.shape[1]
    reg = np.zeros(P, dtype=np.float64)
    reg[1:1 + X_ctrl.shape[1]] = 5.0
    reg[1 + X_ctrl.shape[1]:] = lam_fe
    AtA = A_design.T @ A_design + np.diag(reg)
    Y = df.to_numpy(dtype=np.float64)
    W = np.linalg.solve(AtA, A_design.T @ Y)  # (P, K)
    gamma = W[1 + X_ctrl.shape[1]:, :]  # (n_parts, K)
    gamma = gamma - gamma.mean(axis=0, keepdims=True)
    Y_clean = Y - D_part @ gamma
    return pd.DataFrame(np.clip(Y_clean, 0.0, 0.99), index=df.index, columns=df.columns)


@lru_cache(maxsize=2)
def load_indiv2_clean(w_opus: float = 0.78, w_gpt: float = 0.22) -> pd.DataFrame:
    part_ser = _load_part_ids()
    raw = {}
    for mname in ("opus55", "gpt56"):
        files = sorted(glob.glob(str(DIR / f"indiv2_{mname}_part*.csv")))
        if not files:
            continue
        d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).drop_duplicates("SampleID").set_index("SampleID")
        if len(d) >= 2494 and d[KEYS_V2].isna().sum().sum() == 0:
            raw[mname] = d[KEYS_V2].astype(float) / 100.0
    ref_idx = raw["opus55"].index
    pids = part_ser.reindex(ref_idx).to_numpy(dtype=int)
    X_ctrl = _control_matrix(ref_idx)

    cleaned = {}
    for mname, df in raw.items():
        cleaned[mname] = _debiased_part_fe_remove(df.reindex(ref_idx), pids, X_ctrl, lam_fe=12.0)

    # 列ごと z-score 合議 (スケール差とバッチ差を両方完全排除)
    z_acc = None
    wmap = {"opus55": w_opus, "gpt56": w_gpt}
    tot = sum(w for m, w in wmap.items() if m in cleaned)
    for m, w in wmap.items():
        if m not in cleaned:
            continue
        df = cleaned[m]
        z = (df - df.mean(0)) / df.std(0).replace(0, 1.0)
        z_acc = z * (w / tot) if z_acc is None else z_acc + z * (w / tot)
    ref = cleaned["opus55"]
    out = (z_acc * ref.std(0) + ref.mean(0)).clip(0.0, 0.99)
    return out


def indiv2_clean_features(pairs: pd.DataFrame, qinfo: pd.DataFrame) -> pd.DataFrame:
    P = load_indiv2_clean()
    X = pairs[["SampleID", "qid"]].copy()
    keys = []
    for q in qinfo.index:
        bname = str(qinfo.loc[q, "brand_name"]) if "brand_name" in qinfo.columns else ""
        if bname in BRAND_OVERRIDE_V2:
            keys.append(BRAND_OVERRIDE_V2[bname])
            continue
        tc = qinfo.loc[q, "test_category"] if ("test_category" in qinfo.columns and pd.notna(qinfo.loc[q, "test_category"])) else qinfo.loc[q, "category"]
        k = TEST_CAT_MAP_V2.get(str(tc), str(tc))
        keys.append(k if k in P.columns else "")
    q2k = pd.Series(keys, index=qinfo.index)
    kser = X["qid"].map(q2k)
    P_z = (P - P.mean(0)) / P.std(0).replace(0, 1.0)
    # 重要: train 16列と test 25列で平均シフトしないよう、z-score 空間での回答者平均との差を使う!
    u_z_mean = P_z.mean(axis=1)
    sid2r = {int(s): i for i, s in enumerate(P.index)}
    k2c = {k: j for j, k in enumerate(P.columns)}
    vals = np.full(len(X), np.nan, dtype=np.float32)
    zvals = np.full(len(X), np.nan, dtype=np.float32)
    zrel = np.full(len(X), np.nan, dtype=np.float32)
    ok = kser.isin(k2c).to_numpy()
    if ok.any():
        ii = X.loc[ok, "SampleID"].map(sid2r).to_numpy(dtype=np.int64)
        jj = kser[ok].map(k2c).to_numpy(dtype=np.int64)
        vals[ok] = P.to_numpy(dtype=np.float32)[ii, jj]
        zvals[ok] = P_z.to_numpy(dtype=np.float32)[ii, jj]
        zrel[ok] = zvals[ok] - u_z_mean.to_numpy(dtype=np.float32)[ii]
    X["x_indiv2c"] = vals
    X["x_indiv2c_z"] = zvals
    X["x_indiv2c_zrel"] = zrel
    return X


if __name__ == "__main__":
    from sklearn.metrics import roc_auc_score
    from data import question_meta, target_matrices
    from llm_indiv_v2 import load_indiv_v2

    _, ybin, _ = target_matrices()
    qm = question_meta().set_index("qid")
    P_raw = load_indiv_v2(weights_spec="opus55:0.85,gpt56:0.15")
    P_cln = load_indiv2_clean(0.78, 0.22)
    a_raw, a_cln = [], []
    for q in qm.index:
        cat = qm.loc[q, "category"]
        if cat not in P_raw.columns:
            continue
        y = ybin[q].dropna()
        if y.nunique() < 2:
            continue
        a_raw.append(roc_auc_score(y, P_raw.loc[y.index, cat]))
        a_cln.append(roc_auc_score(y, P_cln.loc[y.index, cat]))
    print(f"indiv2 raw (0.85/0.15) Q-AUC = {np.mean(a_raw):.5f} -> debiased clean (0.78/0.22) Q-AUC = {np.mean(a_cln):.5f} ({np.mean(a_cln)-np.mean(a_raw):+.5f})")
