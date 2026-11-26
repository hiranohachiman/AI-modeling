"""未使用だった回答者側データからの「カテゴリ関与」特徴。

1. Web利用状況 CAT_INFO_CC_SS_MX: カテゴリ別情報検索(CC=1〜16 は PI_Scale と同じカテゴリ、SS=1 公式サイト 2 SNS 3 口コミサイト
   4 知人 5 販売員 6 その他 7 特に検索しない; 0/1)。設問の scale(カテゴリ対応)を介して回答者×設問に落とす。
2. 雑誌閲読状況 W01_Q030B001_MMM_MA(132 誌 0/1): 雑誌ジャンル → 16 カテゴリの関連重みを手で与え、閲読誌の重み和を関与スコアにする。

カテゴリ番号: 1 不動産 2 保険 3 有料動画配信 4 求人情報 5 電子マネー 6 カードローン 7 航空会社 8 飲料 9 お菓子 10 健康食品
             11 外食チェーン 12 化粧品 13 ヘアケア 14 医薬品 15 自動車オプション 16 家電用品
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from category_map import BRAND_TO_SCALE, CAT_TO_SCALE, _parse
from data import load_main, load_table

SRC = {1: "official", 2: "sns", 3: "review", 4: "friend", 5: "sales"}

# 雑誌番号の範囲 → {カテゴリ: 重み}
_MAG_GROUPS: list[tuple[list[int], dict[int, float]]] = [
    ([1, 2, 5, 6, 7, 104], {14: 1.0, 2: 0.7, 1: 0.5, 10: 0.5}),                       # 総合週刊誌(中高年男性)
    ([4, 8, 9, 10], {11: 0.7, 8: 0.5, 3: 0.3}),                                      # 写真週刊誌・SPA・プレイボーイ
    (list(range(11, 23)), {12: 0.7, 13: 0.7, 15: 0.5, 11: 0.5, 7: 0.3}),             # 男性ファッション
    (list(range(23, 31)), {1: 1.0, 2: 0.7, 5: 0.5, 7: 0.5, 16: 0.3}),                # ビジネス・マネー
    ([31, 32, 34, 52], {14: 1.0, 10: 0.7, 2: 0.5, 9: 0.3}),                          # 女性週刊誌
    ([53, 63, 64, 65], {12: 1.5, 13: 1.0, 10: 0.5}),                                 # 美容専門誌
    ([37, 38, 45, 72, 39, 55, 78, 36, 35], {12: 1.0, 7: 0.7, 1: 0.5, 11: 0.5}),      # ハイエンド女性誌
    ([41], {4: 1.0, 5: 0.7, 2: 0.5, 12: 0.3}),                                       # 日経WOMAN
    ([33, 40, 42, 43, 44, 46, 47, 48, 49, 50, 51, 54, 56, 57, 58, 59, 60, 61, 62, 66, 67, 68, 69, 70, 71, 73, 74, 75, 76, 77, 79],
     {12: 1.0, 13: 0.7, 11: 0.5, 9: 0.3, 7: 0.3}),                                   # 女性ファッション・ライフスタイル
    (list(range(80, 86)), {2: 1.0, 14: 0.7, 16: 0.5, 1: 0.5, 9: 0.3}),               # 妊娠・育児
    ([86, 87, 88, 89], {8: 0.7, 9: 0.7, 11: 0.5, 16: 0.7, 5: 0.5, 14: 0.5}),         # 主婦・生活実用
    ([90, 91, 109], {16: 1.0, 5: 0.5, 3: 0.3}),                                      # PC・IT
    ([92], {3: 0.7, 9: 0.7, 8: 0.5}),                                                # ゲーム
    ([93, 94], {7: 1.5, 11: 0.5}),                                                   # 機内誌
    ([95, 96, 97, 98, 99, 102, 103, 106, 107, 110, 111], {16: 1.0, 15: 0.5, 5: 0.5, 3: 0.5, 8: 0.3}),  # モノ・トレンド
    ([100, 105, 108], {11: 1.5, 8: 0.7}),                                            # グルメ
    ([101], {14: 0.7, 10: 0.7, 7: 0.5}),                                             # サライ
    (list(range(112, 118)), {3: 1.0, 9: 0.5, 8: 0.5}),                               # TV 情報誌
    ([118, 120], {10: 1.5, 8: 0.7, 14: 0.5}),                                        # 健康・フィットネス
    ([119, 121], {8: 0.5, 15: 0.5, 2: 0.3}),                                         # スポーツ・ゴルフ
    ([122, 123, 124], {15: 1.5, 2: 0.5}),                                            # 自動車
    (list(range(125, 133)), {3: 0.7, 9: 0.5, 8: 0.5, 4: 0.3}),                       # 漫画誌
]


@lru_cache(maxsize=None)
def cat_info_matrix() -> dict[str, pd.DataFrame]:
    """各指標ごとに 回答者 × カテゴリ(1〜16) の行列。n: 情報源の数/6、any: 検索する(1-特にしない)、official/sns/review/friend/sales: 各 0/1"""
    web = load_table("web").set_index("SampleID")
    out: dict[str, dict[int, pd.Series]] = {k: {} for k in ["n", "any"] + list(SRC.values())}
    for c in range(1, 17):
        cols = {s: pd.to_numeric(web[f"CAT_INFO_{c:02d}_{s:02d}_MX"], errors="coerce") for s in range(1, 8)}
        out["n"][c] = sum(cols[s] for s in range(1, 7)) / 6.0
        out["any"][c] = 1.0 - cols[7]
        for s, name in SRC.items():
            out[name][c] = cols[s]
    return {k: pd.DataFrame(v) for k, v in out.items()}


@lru_cache(maxsize=None)
def mag_matrix() -> pd.DataFrame:
    """回答者 × カテゴリ(1〜16): 閲読誌のカテゴリ重み和。列 0 は閲読誌数"""
    mag = load_table("mag").set_index("SampleID").apply(pd.to_numeric, errors="coerce").fillna(0.0)
    W = np.zeros((132, 17))
    for ids, ws in _MAG_GROUPS:
        for i in ids:
            for c, w in ws.items():
                W[i - 1, c] = max(W[i - 1, c], w)
    cols = [f"W01_Q030B001_{i:03d}_MA" for i in range(1, 133)]
    M = pd.DataFrame(mag[cols].values @ W, index=mag.index, columns=list(range(17)))
    M[0] = mag[cols].sum(1)
    return M


def _scale_of(m, has_sc: bool) -> list[int]:
    sc = _parse(m.scale) if has_sc else None
    if sc is None:
        sc = BRAND_TO_SCALE.get(m.brand_name, CAT_TO_SCALE.get(m.category, []))
    return sc


def webmag_features(meta: pd.DataFrame, cinfo: bool = True, mag: bool = True) -> pd.DataFrame:
    """meta: qid, brand_name, category [, scale]。返り値: ロング (SampleID, qid, x_cinfo_*, x_mag, x_mag_any)。
    対応カテゴリが無い設問は NaN(回答者平均で埋めるのは呼び出し側)。"""
    has_sc = "scale" in meta.columns
    CI = cat_info_matrix() if cinfo else None
    MG = mag_matrix() if mag else None
    idx = (CI["n"] if cinfo else MG).index
    rows = []
    for m in meta.itertuples():
        sc = _scale_of(m, has_sc)
        f = pd.DataFrame(index=idx); f["qid"] = m.qid
        if cinfo:
            for k, D in CI.items():
                f[f"x_cinfo_{k}"] = D[sc].mean(1).values if sc else np.nan
        if mag:
            f["x_mag"] = np.log1p(MG[sc].mean(1).values) if sc else np.nan
            f["x_mag_any"] = (MG[sc].sum(1) > 0).astype(float).values if sc else np.nan
        rows.append(f.reset_index())
    out = pd.concat(rows, ignore_index=True)
    for c in out.columns:
        if c.startswith("x_"):
            out[c] = out[c].astype("float32")
    return out


def user_webmag() -> pd.DataFrame:
    """回答者レベル: 情報検索するカテゴリ数、閲読誌数"""
    CI = cat_info_matrix()
    return pd.DataFrame({"u_cinfo_cats": CI["any"].sum(1), "u_cinfo_n": CI["n"].mean(1), "u_mag_n": mag_matrix()[0]})


if __name__ == "__main__":
    from data import question_meta
    F = webmag_features(question_meta().head(3))
    print(F.describe().T.round(3))
    print(user_webmag().describe().T.round(3))
