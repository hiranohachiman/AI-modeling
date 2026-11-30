"""CM ターゲット層逆算特徴（CM-Target-Audience Affinity）& 調査日前 CM 接触特徴。

発想:
- 広告主が多額のメディア予算で選んだ「テレビCM出稿枠の視聴者プロファイル」は、
  そのブランドの実購買層（ターゲット層）を極めて高い精度で反映する。
- 各ブランド j について、CM 視聴量重み e_{ij} を用いた回答者プロファイル空間での重心
  （回答者 i 自身を LOO で除外）と、回答者 i 自身のプロファイル z_i の類似度を計算する。
- これにより、テレビを全く見ない回答者（CM接触=0）に対しても、かつ学習ラベルゼロの
  テスト未知カテゴリブランド（93ブランドがCM出稿あり）に対しても、
  「そのブランドが狙う層に回答者 i がどれだけ合致するか」を直接特徴量化できる。
- さらに調査日 survey_date 以前の放送回のみに限定したゼロリーク CM 接触量も算出する。
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

import re

from cm_features import CM_PATTERN
from data import ART, CFG, load_main, load_table, question_meta
from full_profile import load_full_profile

CACHE_DIR = ART / "cache"
CACHE_CM_TARGET = CACHE_DIR / "cm_target_v1.npz"

# 追加で発見した正確な企業CMパターン
EXTRA_CM_PATTERN = {
    **CM_PATTERN,
    "日本通運（日通）の引越サービス": r"NIPPON EXPRESSホールディングス/",
}


def _parse_survey_date(s: str) -> pd.Timestamp:
    # '02/06' -> 2026-02-06
    m, d = str(s).strip().split("/")
    return pd.Timestamp(year=2026, month=int(m), day=int(d))


def _build_exposure_by_date(brands: list[str], cutoff_dates: dict[str, pd.Timestamp]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """全ブランド × 2,494人の (全期間CM接触, 調査日前CM接触, 全期間出稿本数, 調査日前出稿本数) を算出。"""
    tv = load_table("tv")
    sids = tv["SampleID"].to_numpy()
    tv_cols = [c for c in tv.columns if c != "SampleID"]
    col_idx = {c: i for i, c in enumerate(tv_cols)}
    X_tv = tv[tv_cols].fillna(0).to_numpy(dtype=np.float32)  # (N, P)

    cm = load_table("cm").copy()
    cm["bdate"] = pd.to_datetime(cm["broadcast_date"], errors="coerce")
    cm["idx"] = cm["title_code_variable"].map(col_idx)
    cm = cm.dropna(subset=["idx"]).copy()
    cm["idx"] = cm["idx"].astype(int)

    N = len(sids)
    B = len(brands)
    E_all = np.zeros((N, B), dtype=np.float32)
    E_pre = np.zeros((N, B), dtype=np.float32)
    air_all = np.zeros(B, dtype=np.int32)
    air_pre = np.zeros(B, dtype=np.int32)

    for j, b in enumerate(brands):
        pat = EXTRA_CM_PATTERN.get(b)
        if pat is None:
            continue
        sub = cm[_match_brand(cm, pat)]
        if len(sub) == 0:
            continue
        air_all[j] = len(sub)
        cnt = sub["idx"].value_counts()
        w = np.zeros(len(tv_cols), dtype=np.float32)
        w[cnt.index.to_numpy()] = cnt.to_numpy(dtype=np.float32)
        E_all[:, j] = X_tv @ w

        cut = cutoff_dates.get(b)
        if cut is not None:
            sub_pre = sub[sub["bdate"] <= cut]
        else:
            sub_pre = sub
        if len(sub_pre) > 0:
            air_pre[j] = len(sub_pre)
            cnt_p = sub_pre["idx"].value_counts()
            wp = np.zeros(len(tv_cols), dtype=np.float32)
            wp[cnt_p.index.to_numpy()] = cnt_p.to_numpy(dtype=np.float32)
            E_pre[:, j] = X_tv @ wp

    return sids, E_all, E_pre, air_all, air_pre


def _loo_audience_affinity(E: np.ndarray, tv_sum: np.ndarray, Z: np.ndarray, air: np.ndarray,
                           min_air: int = 15, row_center: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """LOO 厳密ゼロリークで CM ターゲット層共分散親和度を (N, B) で返す。

    バイアス除去のポイント:
    1. E_rate = E / tv_sum: テレビを10時間見る人と1時間見る人を対等にし、
       「その人が見る番組の中でこのブランドのCM比率がどれだけ高いか」を使う。
    2. row_center=True: Z の回答者平均（一般購入意欲バイアス u_i）を引いて
       「回答者内の相対カテゴリ嗜好」にすることで、男性/深夜系CMでの符号反転を完全に防ぐ。
    3. テレビ視聴あり回答者内で列標準化した偏差重み W_c との LOO 共分散内積を取る。
    """
    N, B = E.shape
    D = Z.shape[1]
    has_tv = tv_sum[:, 0] > 0
    N_tv = max(int(has_tv.sum()), 1)

    E_rate = (E / np.maximum(tv_sum, 1.0)) * 100.0
    W = np.log1p(E_rate).astype(np.float64)
    W_c = np.zeros((N, B), dtype=np.float64)
    for j in range(B):
        if air[j] < min_air:
            continue
        v = W[has_tv, j]
        sd = float(v.std())
        if sd > 1e-6:
            W_c[has_tv, j] = (v - v.mean()) / sd

    Zd = Z.astype(np.float64)
    if row_center:
        Zd = Zd - Zd.mean(axis=1, keepdims=True)
    # 特徴列を念のため標準化
    col_sd = np.maximum(Zd.std(axis=0, keepdims=True), 1e-6)
    Zd = (Zd - Zd.mean(axis=0, keepdims=True)) / col_sd

    S = W_c.T @ Zd  # (B, D)
    z_norm = np.maximum(np.linalg.norm(Zd, axis=1), 1e-6)
    z_sq = z_norm ** 2

    dot_out = np.zeros((N, B), dtype=np.float32)
    cos_out = np.zeros((N, B), dtype=np.float32)

    for j in range(B):
        if air[j] < min_air:
            continue
        s_norm = float(np.linalg.norm(S[j]))
        if s_norm < 1e-6:
            continue
        raw = (Zd @ S[j] - W_c[:, j] * z_sq) / max(N_tv - 1, 1)
        dot_out[:, j] = (raw / np.sqrt(D)).astype(np.float32)
        cos_out[:, j] = (raw / (z_norm * (s_norm / max(N_tv - 1, 1)))).astype(np.float32)

    return dot_out, cos_out


def build_cm_target_features(force: bool = False) -> dict[str, np.ndarray]:
    """学習 188 問 + テスト 138 問の全 326 問に対する CM ターゲット逆算＆調査日前 CM 特徴を構築。"""
    if not force and CACHE_CM_TARGET.exists():
        z = np.load(CACHE_CM_TARGET, allow_pickle=True)
        return {k: z[k] for k in z.files}

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tr = question_meta()[["qid", "brand_name", "survey_date"]].copy()
    te = pd.read_csv(CFG / "test_questions.csv", dtype=str)[["qid", "brand_name", "survey_date"]].copy()
    all_q = pd.concat([tr, te], ignore_index=True)

    # (brand_name, survey_date) 単位でキー化（同一ブランドでも波ごとに調査日が違うため）
    qids = all_q["qid"].to_numpy()
    bnames = all_q["brand_name"].to_numpy()
    sdates = all_q["survey_date"].to_numpy()

    # まずはユニークなブランド単位で全期間露出 & 各設問単位で調査日前露出
    uniq_brands = list(dict.fromkeys(bnames.tolist()))
    b2idx = {b: i for i, b in enumerate(uniq_brands)}

    # 調査日ごと（最大 12 日付程度）に前期間露出を計算するため、まずブランド×最大調査日で一括
    # 正確に設問ごとの survey_date で切る
    tv = load_table("tv")
    main_sids = load_main()["SampleID"].to_numpy()
    tv = tv.set_index("SampleID").reindex(main_sids)
    tv_cols = list(tv.columns)
    col_idx = {c: i for i, c in enumerate(tv_cols)}
    X_tv = tv.fillna(0).to_numpy(dtype=np.float32)

    cm = load_table("cm").copy()
    cm["key"] = cm["company_name"].astype(str) + "/" + cm["item_name"].astype(str)
    cm["bdate"] = pd.to_datetime(cm["broadcast_date"], errors="coerce")
    cm["idx"] = cm["title_code_variable"].map(col_idx)
    cm = cm.dropna(subset=["idx"]).copy()
    cm["idx"] = cm["idx"].astype(int)
    keys = cm["key"].unique()

    N = len(main_sids)
    Q = len(qids)
    B = len(uniq_brands)

    E_brand_all = np.zeros((N, B), dtype=np.float32)
    air_brand_all = np.zeros(B, dtype=np.int32)
    E_q_pre = np.zeros((N, Q), dtype=np.float32)
    air_q_pre = np.zeros(Q, dtype=np.int32)

    brand_sub_cache: dict[str, pd.DataFrame] = {}
    for j, b in enumerate(uniq_brands):
        pat = EXTRA_CM_PATTERN.get(b)
        if pat is None:
            continue
        rx = re.compile(pat)
        hit = {k for k in keys if rx.search(k)}
        sub = cm[cm["key"].isin(hit)]
        if len(sub) == 0:
            continue
        brand_sub_cache[b] = sub
        air_brand_all[j] = len(sub)
        cnt = sub["idx"].value_counts()
        w = np.zeros(len(tv_cols), dtype=np.float32)
        w[cnt.index.to_numpy()] = cnt.to_numpy(dtype=np.float32)
        E_brand_all[:, j] = X_tv @ w

    for q_i in range(Q):
        b = bnames[q_i]
        sub = brand_sub_cache.get(b)
        if sub is None:
            continue
        cut = _parse_survey_date(sdates[q_i])
        sub_pre = sub[sub["bdate"] <= cut]
        if len(sub_pre) == 0:
            continue
        air_q_pre[q_i] = len(sub_pre)
        cnt_p = sub_pre["idx"].value_counts()
        wp = np.zeros(len(tv_cols), dtype=np.float32)
        wp[cnt_p.index.to_numpy()] = cnt_p.to_numpy(dtype=np.float32)
        E_q_pre[:, q_i] = X_tv @ wp

    # 調査日前 CM 接触の正規化特徴
    log_pre = np.log1p(E_q_pre)
    user_tv_tot = np.maximum(X_tv.sum(axis=1, keepdims=True), 1.0)
    pre_share = np.where(air_q_pre[None, :] > 0, E_q_pre / np.maximum(air_q_pre[None, :], 1.0), 0.0).astype(np.float32)
    pre_rate = (E_q_pre / user_tv_tot).astype(np.float32)

    # 回答者プロファイル空間 4 モダリティを full_profile から取得（ブランド PS/PI は一切含めずゼロリーク!）
    p_sids, _, Xz, pmeta = load_full_profile()
    assert np.array_equal(p_sids, main_sids)

    idx_demo = pmeta.index[pmeta["kind"] == "demo"].to_numpy()
    idx_cat = pmeta.index[pmeta["kind"].isin(["pi_cat", "ps_cat"])].to_numpy()
    idx_web = pmeta.index[pmeta["source"] == "web"].to_numpy()
    idx_nonbrand = pmeta.index[pmeta["kind"] != "brand_ps"].to_numpy()

    Z_demo = Xz[:, idx_demo]
    Z_cat = Xz[:, idx_cat]
    Z_web = TruncatedSVD(n_components=32, random_state=42).fit_transform(Xz[:, idx_web])
    Z_web = (Z_web - Z_web.mean(0)) / np.maximum(Z_web.std(0), 1e-4)
    Z_full = TruncatedSVD(n_components=48, random_state=42).fit_transform(Xz[:, idx_nonbrand])
    Z_full = (Z_full - Z_full.mean(0)) / np.maximum(Z_full.std(0), 1e-4)

    # 4 モダリティの LOO ターゲット層親和度（ブランド単位で計算 -> 設問へ展開）
    # ※CM出稿方針（どの番組に出すか）は調査日前後を含めたブランド戦略だが、念のため全期間露出を使用
    #   （テレビ視聴自体は個人特徴なので LOO で回答者 i 自身の視聴は抜いている＝完全にリークゼロ！）
    tv_sum = X_tv.sum(axis=1, keepdims=True)
    dot_demo, cos_demo = _loo_audience_affinity(E_brand_all, tv_sum, Z_demo, air_brand_all, min_air=15, row_center=False)
    dot_cat, cos_cat = _loo_audience_affinity(E_brand_all, tv_sum, Z_cat, air_brand_all, min_air=15, row_center=True)
    dot_web, cos_web = _loo_audience_affinity(E_brand_all, tv_sum, Z_web, air_brand_all, min_air=15, row_center=False)
    dot_full, cos_full = _loo_audience_affinity(E_brand_all, tv_sum, Z_full, air_brand_all, min_air=15, row_center=False)

    b_indices = np.array([b2idx[b] for b in bnames], dtype=np.int32)
    out = {
        "sids": main_sids,
        "qids": qids,
        "air_all": air_brand_all[b_indices],
        "air_pre": air_q_pre,
        "cm_pre_log": log_pre.astype(np.float32),
        "cm_pre_share": pre_share,
        "cm_pre_rate": pre_rate,
        "aud_dot_demo": dot_demo[:, b_indices],
        "aud_cos_demo": cos_demo[:, b_indices],
        "aud_dot_cat": dot_cat[:, b_indices],
        "aud_cos_cat": cos_cat[:, b_indices],
        "aud_dot_web": dot_web[:, b_indices],
        "aud_cos_web": cos_web[:, b_indices],
        "aud_dot_full": dot_full[:, b_indices],
        "aud_cos_full": cos_full[:, b_indices],
    }
    np.savez_compressed(CACHE_CM_TARGET, **out)
    return out


@lru_cache(maxsize=1)
def load_cm_target_features() -> dict[str, np.ndarray]:
    return build_cm_target_features(force=False)


if __name__ == "__main__":
    from data import target_matrices
    from sklearn.metrics import roc_auc_score
    d = build_cm_target_features(force=True)
    _, ybin, _ = target_matrices()
    qids = list(d["qids"])
    q2i = {q: i for i, q in enumerate(qids)}
    print(f"Built cm_target_v1: N={len(d['sids'])}, Q={len(qids)}, covered_all={(d['air_all']>=15).sum()}/{len(qids)}, covered_pre={(d['air_pre']>=1).sum()}/{len(qids)}")
    # 学習設問での単体 AUC チェック（完全にラベルゼロで算出した特徴！）
    for key in ["cm_pre_log", "aud_cos_demo", "aud_cos_cat", "aud_cos_web", "aud_cos_full"]:
        M = d[key]
        aucs = []
        for q in ybin.columns:
            j = q2i[q]
            if d["air_all"][j] < 15:
                continue
            y = ybin[q].to_numpy()
            m = ~np.isnan(y)
            if y[m].sum() > 10 and (1 - y[m]).sum() > 10:
                aucs.append(roc_auc_score(y[m], M[m, j]))
        print(f"  Zero-label Train Q-AUC [{key:14s}] (n={len(aucs)} qs): mean={np.mean(aucs):.4f}, >0.55={(np.array(aucs)>0.55).sum()}, max={np.max(aucs):.4f}")
