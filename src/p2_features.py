"""Phase 2: 2,000 列未使用データ解放 + CM ターゲット逆算 + 全 98 ブランド PS 転移特徴モジュール。

model_lgb.py / predict_test.py / nn_hybrid.py の extras から呼び出せる 2 つの新特徴パック:
1. `p2emb`:
   - `item_q_embeds_v2.npz` (ruri-v3-310m + multilingual-e5-large, 異方性除去済み 1,792d) と
     `full_profile_v1.npz` (全 1,775 列、CAT_SCALE=sem & 向き完全統一) を用いて、
     各設問 q に意味的に最も近いプロファイル項目を自動検索し、回答者 i のスコアを算出する:
     - `x_zs_top1`: 非ブランド 1,579 列中の最近傍 1 項目の標準化値
     - `x_zs_top3`: 上位 3 項目の類似度加重平均
     - `x_zs_top10`: 上位 10 項目の類似度加重平均
     - `x_zs_web5`: WEB 全 538 列 (CAT_INFO 112 + NET_Freq/Hour/OTHER/WOMAN + MOBILE + PC) 中の上位 5 項目の加重平均
     - `x_zs_noncat5`: PI_CAT / PS_CAT 以外の行動・デモグラ・店舗・路線・耐久財・症状・趣味・雑誌・Web 1,467 列中の上位 5 項目の加重平均
     - `x_zs_maxsim`: 最近傍項目との最大類似度（信頼度ゲート）
     - `x_zs_ps5`: 他カテゴリ `brand_ps` (98ブランド×2波=196列) 中の上位 5 ブランドの類似度加重平均
       ※厳密ゼロリーク: L1/L3 では自ブランド除外、L2/xcat では同カテゴリブランド全除外！
     - さらに主要特徴の回答者内相対値 (`*_rel`) と設問内相対値 (`*_brel`)。
2. `cmtarg`:
   - `cm_target_v1.npz`（LOO バイアス除去済み CM ターゲット層重心親和度 & 調査日前 CM 接触量）:
     - `x_cm_pre_log`, `x_cm_pre_share`, `x_cm_pre_rate`
     - `x_aud_cos_demo`, `x_aud_cos_cat`, `x_aud_cos_web`, `x_aud_cos_full`
     - `x_aud_dot_full`, `q_cm_has_aud`
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from cm_target_features import load_cm_target_features
from data import ART
from full_profile import load_full_profile

CACHE_EMB = ART / "cache" / "item_q_embeds_v2.npz"


@lru_cache(maxsize=1)
def _load_emb_and_profile() -> dict:
    sids, X01, Xz, pmeta = load_full_profile()
    emb = np.load(CACHE_EMB, allow_pickle=True)
    emb_ids = list(emb["ids"])
    id2emb = {k: i for i, k in enumerate(emb_ids)}
    E_query = emb["E_query"].astype(np.float32)
    E_passage = emb["E_passage"].astype(np.float32)

    sid2row = {int(s): i for i, s in enumerate(sids)}

    # サブセット定義
    idx_nonbrand = np.where((pmeta["kind"] != "brand_ps").to_numpy())[0]
    idx_web = np.where((pmeta["source"] == "web").to_numpy())[0]
    idx_noncat = np.where(~pmeta["kind"].isin(["brand_ps", "pi_cat", "ps_cat"]).to_numpy())[0]
    idx_bps = np.where((pmeta["kind"] == "brand_ps").to_numpy())[0]

    # 各プロファイル項目の passage 埋め込み (M, D)
    E_p_all = np.vstack([E_passage[id2emb[c]] for c in pmeta["col"]]).astype(np.float32)
    bps_bcode = np.array([c.split("_", 2)[2] for c in pmeta.iloc[idx_bps]["col"]])
    bps_tcat = pmeta.iloc[idx_bps]["train_cat"].to_numpy()

    return {
        "sids": sids,
        "sid2row": sid2row,
        "Xz": Xz.astype(np.float32),
        "pmeta": pmeta,
        "id2emb": id2emb,
        "E_query": E_query,
        "E_p_all": E_p_all,
        "idx_nonbrand": idx_nonbrand,
        "idx_web": idx_web,
        "idx_noncat": idx_noncat,
        "idx_bps": idx_bps,
        "bps_bcode": bps_bcode,
        "bps_tcat": bps_tcat,
    }


def _weighted_topk_matrix(
    E_q: np.ndarray,        # (Q, D)
    E_p: np.ndarray,        # (K_pool, D)
    Z_pool: np.ndarray,     # (N, K_pool)
    top_k: int,
    temp: float = 0.08,
    valid_mask: np.ndarray | None = None,  # (Q, K_pool) bool
) -> tuple[np.ndarray, np.ndarray]:
    """(N, Q) の類似度加重 Top-K 特徴行列と (Q,) の最大類似度を返す。"""
    sims = E_q @ E_p.T  # (Q, K_pool)
    if valid_mask is not None:
        sims = np.where(valid_mask, sims, -1e4)
    Q, Kp = sims.shape
    k = min(top_k, Kp)
    part = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
    W = np.zeros((Q, Kp), dtype=np.float32)
    max_sim = np.zeros(Q, dtype=np.float32)
    for j in range(Q):
        idx = part[j]
        s = sims[j, idx]
        # 負の類似度しか無い場合は 0 出力
        mx = float(np.max(s))
        max_sim[j] = mx
        if mx <= -100.0:
            continue
        w = np.exp((s - mx) / temp)
        w = w / np.maximum(w.sum(), 1e-6)
        W[j, idx] = w.astype(np.float32)
    # (N, K_pool) @ (K_pool, Q) -> (N, Q)
    mat = Z_pool @ W.T
    return mat.astype(np.float32), max_sim


def p2emb_features(
    pairs: pd.DataFrame,
    qinfo: pd.DataFrame,
    exclude_same_cat_ps: bool = False,
    known_cats: set[str] | None = None,
) -> pd.DataFrame:
    """pairs (SampleID, qid) に 2,000 列ゼロショット検索特徴パックを付与して返す。

    qinfo: index=qid, brand_code (任意), category (任意) を持つ DataFrame。
    exclude_same_cat_ps=True: すべての設問で brand_ps プールから同カテゴリブランドを除外する (xcat 複製行)。
    known_cats: 学習側に存在するカテゴリ集合。ここに含まれないカテゴリの設問は自動的に同カテゴリ brand_ps を除外する (L2 ゼロリーク保証)。
    """
    d = _load_emb_and_profile()
    qids = list(dict.fromkeys(pairs["qid"].tolist()))
    qid2j = {q: j for j, q in enumerate(qids)}

    # 設問埋め込み (Q, D)
    E_q = np.vstack([d["E_query"][d["id2emb"][q]] for q in qids]).astype(np.float32)
    Xz = d["Xz"]
    Ep = d["E_p_all"]

    # 1. 非ブランド 1,579 列から Top-1 / Top-3 / Top-10
    inb = d["idx_nonbrand"]
    m_top1, max_sim = _weighted_topk_matrix(E_q, Ep[inb], Xz[:, inb], top_k=1, temp=0.05)
    m_top3, _ = _weighted_topk_matrix(E_q, Ep[inb], Xz[:, inb], top_k=3, temp=0.06)
    m_top10, _ = _weighted_topk_matrix(E_q, Ep[inb], Xz[:, inb], top_k=10, temp=0.08)

    # 2. WEB 全 538 列 (CAT_INFO 112 + NET + MOBILE + PC) から Top-5
    iweb = d["idx_web"]
    m_web5, max_web_sim = _weighted_topk_matrix(E_q, Ep[iweb], Xz[:, iweb], top_k=5, temp=0.07)

    # 3. PI_CAT/PS_CAT 以外の純粋行動・デモグラ・路線・店舗・耐久財・症状・趣味・Web・雑誌 1,467 列から Top-5
    inc = d["idx_noncat"]
    m_noncat5, _ = _weighted_topk_matrix(E_q, Ep[inc], Xz[:, inc], top_k=5, temp=0.07)

    # 4. 他ブランド PS_01/02 (196 列) から Top-5（自ブランド必ず除外、xcat または未知カテゴリなら同カテゴリ全除外！）
    ibps = d["idx_bps"]
    bps_mask = np.ones((len(qids), len(ibps)), dtype=bool)
    for j, q in enumerate(qids):
        bcode = q.split("_")[-1]
        bps_mask[j, d["bps_bcode"] == bcode] = False
        cat = str(qinfo.loc[q, "category"]) if (q in qinfo.index and "category" in qinfo.columns) else ""
        is_unknown_cat = (known_cats is not None) and (not cat or cat == "nan" or cat not in known_cats)
        if (exclude_same_cat_ps or is_unknown_cat) and cat and cat != "nan":
            bps_mask[j, d["bps_tcat"] == cat] = False
    m_ps5, max_ps_sim = _weighted_topk_matrix(E_q, Ep[ibps], Xz[:, ibps], top_k=5, temp=0.07, valid_mask=bps_mask)

    # ペア展開
    ii = pairs["SampleID"].map(d["sid2row"]).to_numpy(dtype=np.int64)
    jj = pairs["qid"].map(qid2j).to_numpy(dtype=np.int64)

    out = pairs[["SampleID", "qid"]].copy()
    out["x_zs_top1"] = m_top1[ii, jj]
    out["x_zs_top3"] = m_top3[ii, jj]
    out["x_zs_top10"] = m_top10[ii, jj]
    out["x_zs_web5"] = m_web5[ii, jj]
    out["x_zs_noncat5"] = m_noncat5[ii, jj]
    out["x_zs_ps5"] = m_ps5[ii, jj]
    out["q_zs_maxsim"] = max_sim[jj]
    out["q_zs_websim"] = max_web_sim[jj]
    out["q_zs_pssim"] = max_ps_sim[jj]
    # 信頼度ゲート掛け（高類似度設問ほど強く効かせる）
    out["x_zs_top3_g"] = (out["x_zs_top3"] * np.clip(out["q_zs_maxsim"], 0.0, 1.0)).astype(np.float32)
    out["x_zs_web5_g"] = (out["x_zs_web5"] * np.clip(out["q_zs_websim"], 0.0, 1.0)).astype(np.float32)
    return out


def cmtarg_features(pairs: pd.DataFrame) -> pd.DataFrame:
    """pairs (SampleID, qid) に CM ターゲット層逆算特徴 & 調査日前 CM 接触量を付与。"""
    d = load_cm_target_features()
    sid2i = {int(s): i for i, s in enumerate(d["sids"])}
    qid2j = {str(q): j for j, q in enumerate(d["qids"])}

    ii = pairs["SampleID"].map(sid2i).to_numpy(dtype=np.int64)
    jj = pairs["qid"].map(qid2j).fillna(-1).to_numpy(dtype=np.int64)
    ok = jj >= 0
    jj_safe = np.where(ok, jj, 0)

    out = pairs[["SampleID", "qid"]].copy()
    for src_k, dst_k in [
        ("cm_pre_log", "x_cm_pre_log"),
        ("cm_pre_share", "x_cm_pre_share"),
        ("cm_pre_rate", "x_cm_pre_rate"),
        ("aud_cos_demo", "x_aud_cos_demo"),
        ("aud_cos_cat", "x_aud_cos_cat"),
        ("aud_cos_web", "x_aud_cos_web"),
        ("aud_cos_full", "x_aud_cos_full"),
        ("aud_dot_full", "x_aud_dot_full"),
    ]:
        vals = d[src_k][ii, jj_safe].astype(np.float32)
        if not ok.all():
            vals = np.where(ok, vals, np.nan).astype(np.float32)
        # CM 未出稿ブランド (air_all < 15) は NaN にして GBDT が欠損分岐できるようにする!
        if src_k.startswith("aud_"):
            has = (d["air_all"][jj_safe] >= 15) & ok
            vals = np.where(has, vals, np.nan).astype(np.float32)
        else:
            has = (d["air_pre"][jj_safe] >= 1) & ok
            vals = np.where(has, vals, np.nan).astype(np.float32)
        out[dst_k] = vals

    out["q_cm_air_pre"] = np.where(ok, np.log1p(d["air_pre"][jj_safe]), np.nan).astype(np.float32)
    return out


if __name__ == "__main__":
    from sklearn.metrics import roc_auc_score
    from data import question_meta, target_matrices

    _, ybin, _ = target_matrices()
    qm = question_meta().set_index("qid")
    # 全学習ペアで xcat=True (未知カテゴリ厳密条件!) の単体ゼロラベル Q-AUC をチェック!
    pairs = ybin.stack().reset_index()
    pairs.columns = ["SampleID", "qid", "y"]
    f1 = p2emb_features(pairs[["SampleID", "qid"]], qm, exclude_same_cat_ps=True)
    f2 = cmtarg_features(pairs[["SampleID", "qid"]])
    df = pd.concat([pairs, f1.drop(columns=["SampleID", "qid"]), f2.drop(columns=["SampleID", "qid"])], axis=1)
    print("=== Zero-label Train Q-AUC (exclude_same_cat_ps=True, 188 questions) ===")
    for col in ["x_zs_top1", "x_zs_top3", "x_zs_top10", "x_zs_web5", "x_zs_noncat5", "x_zs_ps5",
                "x_aud_cos_full", "x_aud_cos_cat", "x_cm_pre_log"]:
        aucs = []
        for q, g in df.groupby("qid"):
            sub = g.dropna(subset=[col])
            if len(sub) > 100 and sub["y"].nunique() == 2 and sub[col].std() > 1e-6:
                aucs.append(roc_auc_score(sub["y"], sub[col]))
        a = np.array(aucs)
        print(f"  {col:16s} (n={len(a):3d} qs): mean={a.mean():.4f}, median={np.median(a):.4f}, >0.60={(a>0.60).sum():3d}, max={a.max():.4f}")
