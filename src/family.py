"""同一ブランド系列・同一企業の「親族」ブランドへの回答を転移する特徴。

属性 kNN は近傍 k 個の平均で薄まるので、系列が明確に同じ(例: 午後の紅茶シリーズ ↔ 午後の紅茶 ミルクティー、
フィット ↔ ホンダ / N BOX)場合はその回答を直接使う。学習側同士の系列も定義し、学習行でも同じ特徴が立つようにする。

  FAMILY: ブランド名 → 親族の学習ブランド名リスト(自分自身は含めない)
  family_features(pairs, qinfo, train_q, exclude_same_cat): x_fam(順序スコア平均), x_fam_bin, q_fam_n
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data import target_matrices

_PANASONIC = ["Panasonic 冷蔵庫", "Panasonic タテ型洗濯機", "Panasonic ドラム式洗濯機"]
_TOSHIBA = ["東芝 冷蔵庫", "東芝 タテ型洗濯機", "東芝 ドラム式洗濯機"]
_IRIS = ["アイリスオーヤマ タテ型洗濯機", "アイリスオーヤマ ドラム式洗濯機"]
_DOCOMO = ["NTTドコモ", "ahamo", "d払い"]
_SOFTBANK = ["SoftBank", "ワイモバイル", "LINEMO", "PayPay"]
_AU = ["au", "UQ mobile", "povo", "au PAY"]
_RAKUTEN = ["楽天モバイル", "楽天銀行"]
_SHISEIDO = ["資生堂 ザ・コラーゲン", "プリオール 薬用うるおい美リフトゲル", "HAKU メラノフォーカスIV", "SHISEIDO アルティミューン パワライジング セラム"]
_KOSE = ["デコルテ リポソーム アドバンスト リペアセラム", "ONE BY KOSE メラノショット W / メラノショット P",
         "ホワイトロジスト ネオジェネシス ブライトニング コンセントレイト/クロノジェネシス ブライトニング コンセントレイト"]
_TRANSINO = ["トランシーノ ホワイトCプレミアム", "トランシーノ 薬用メラノシグナルエッセンス"]
_ASAHI = ["十六茶", "アサヒ おいしい水"]


def _group(members: list[str]) -> dict[str, list[str]]:
    return {m: [x for x in members if x != m] for m in members}


FAMILY: dict[str, list[str]] = {}
for g in (_PANASONIC, _TOSHIBA, _IRIS, _DOCOMO, _SOFTBANK, _AU, _RAKUTEN, _SHISEIDO, _KOSE, _TRANSINO, _ASAHI,
          ["ホンダ", "N BOX"], ["ハスラー", "スペーシア"], ["タント", "タフト"]):
    FAMILY.update(_group(g))
FAMILY.update({
    # ---- テストブランド → 学習ブランド
    "午後の紅茶シリーズ": ["午後の紅茶 ミルクティー"],
    "三井不動産": ["三井不動産_企業認知"],
    "三井のリハウス": ["三井不動産_企業認知"],
    "プラウド": ["野村不動産_企業認知"],
    "トヨタ自動車": ["トヨタ"],
    "フィット": ["ホンダ", "N BOX"],
    "リーフ": ["日産"], "セレナ": ["日産"],
    "プリオール薬用リンクル美コルセットゲルn": ["プリオール 薬用うるおい美リフトゲル"],
    "トランシーノEX": _TRANSINO, "トランシーノ薬用ブライトニングフェイシャルマスク": _TRANSINO,
    "ONEBYKOSEメラノショットWマスク": ["ONE BY KOSE メラノショット W / メラノショット P"],
    "エリクシールホワイトクリアエフェクトマスク": _SHISEIDO,
    "ハイチオールCプラス2": ["ハイチオール ホワイティア プレミアム"],
    "クリアターンごめんね素肌マスク": _KOSE,
    "三ツ矢シリーズ": _ASAHI, "三ツ矢サイダー": _ASAHI, "ウィルキンソンタンサン": _ASAHI,
    "カルピスシリーズ": _ASAHI, "カルピスウォーター": _ASAHI, "CALPIS濃いめ": _ASAHI,
    "PLUSカルピスシリーズ": _ASAHI, "PLUSカルピス睡眠・腸活ケア": _ASAHI, "PLUSカルピス免疫サポート": _ASAHI,
    "ワンダ（クリアブラック/ロイヤルラテ）": _ASAHI,
    "生茶": ["午後の紅茶 ミルクティー"], "キリンプラズマ乳酸菌シリーズ": ["午後の紅茶 ミルクティー"], "キリンおいしい免疫ケア": ["午後の紅茶 ミルクティー"],
    "FIREONEDAY": ["午後の紅茶 ミルクティー"],
    "明治プロビオヨーグルトR-1": ["明治　アミノコラーゲン"],
    "スタディサプリENGLISH": ["SUUMO", "インディード", "タウンワーク"],
    "みずほ銀行": ["りそな銀行", "三井住友銀行", "三菱UFJ銀行"],
})


def family_features(pairs: pd.DataFrame, qinfo: pd.DataFrame, train_q: pd.DataFrame, exclude_same_cat: bool = False
                    ) -> pd.DataFrame:
    """qinfo: index=qid に brand_name, category。train_q: index=qid(学習側)に brand_name, category。
    各設問の親族のうち学習側に存在するブランド(自ブランド除く)の全設問について回答者の回答を平均する。
    exclude_same_cat=True は同カテゴリの親族を外す(xcat 複製行用)。親族が無ければ欠損、q_fam_n=0。"""
    _, ybin, yord = target_matrices()
    tq = train_q.copy()
    tq["brand_code"] = [q.split("_")[-1] for q in tq.index]
    by_name = tq.groupby("brand_name")
    X = pairs[["SampleID", "qid"]].copy()
    idx = pd.MultiIndex.from_frame(X[["SampleID", "qid"]])
    cols_o, cols_b, n_fam = {}, {}, {}
    for qid, row in qinfo.iterrows():
        own = qid.split("_")[-1]
        fam = FAMILY.get(row["brand_name"], [])
        qs = []
        for name in fam:
            if name not in by_name.groups:
                continue
            g = tq.loc[by_name.groups[name]]
            g = g[g["brand_code"] != own]
            if exclude_same_cat and pd.notna(row.get("category")):
                g = g[g["category"] != row["category"]]
            qs += list(g.index)
        n_fam[qid] = len({q.split("_")[-1] for q in qs})
        if qs:
            cols_o[qid] = yord[qs].mean(1)
            cols_b[qid] = ybin[qs].mean(1)
    if cols_o:
        X["x_fam"] = pd.DataFrame(cols_o).stack(future_stack=True).reindex(idx).values.astype("float32")
        X["x_fam_bin"] = pd.DataFrame(cols_b).stack(future_stack=True).reindex(idx).values.astype("float32")
    else:
        X["x_fam"] = np.nan; X["x_fam_bin"] = np.nan
    X["q_fam_n"] = X["qid"].map(n_fam).astype("float32")
    return X


if __name__ == "__main__":
    from data import ROOT
    b = pd.read_csv(ROOT / "config" / "brand_attributes.csv")
    names = set(b.brand_name)
    bad = {k: [v for v in vs if v not in names] for k, vs in FAMILY.items() if any(v not in names for v in vs)}
    bad_keys = [k for k in FAMILY if k not in names]
    print("名前不一致(値):", bad); print("名前不一致(キー):", bad_keys)
    print("定義ブランド数:", len(FAMILY), " うちテスト:", sum(1 for k in FAMILY if k in set(b[b.is_test == 1].brand_name)))
