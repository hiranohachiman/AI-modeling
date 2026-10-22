"""config/brands.csv と config/folds.csv を生成する。

- brands.csv : brand_code, brand_name, category, l3_holdout
- folds.csv  : brand_code, fold_l1 (ランダムブランドKFold), fold_l2 (カテゴリGroupKFold)

fold 定義はファイルで固定し、全実験で共有する(再生成したら LB の数値は比較不能になるので注意)。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data import CFG, question_meta

N_FOLDS = 5
SEED = 2026

# ブランド名 → カテゴリ(手作業)。L2 はこのカテゴリ単位で抜く。
CATEGORY: dict[str, str] = {
    # 飲料
    "十六茶": "beverage", "午後の紅茶 ミルクティー": "beverage", "アサヒ おいしい水": "beverage",
    # 生保(好感)
    "アフラック": "life_insurance", "住友生命": "life_insurance", "第一生命": "life_insurance",
    "日本生命": "life_insurance", "明治安田生命": "life_insurance",
    # 決済
    "PayPay": "payment", "d払い": "payment", "au PAY": "payment",
    # 銀行(口座)
    "りそな銀行": "bank", "三井住友銀行": "bank", "三菱UFJ銀行": "bank", "楽天銀行": "bank",
    # 住宅情報
    "SUUMO": "housing_info", "LIFULL HOME'S": "housing_info", "いい部屋ネット": "housing_info",
    # 自動車保険
    "アクサのダイレクト自動車保険": "car_insurance", "ソニー損保の自動車保険": "car_insurance",
    "ＳＯＭＰＯダイレクト損害保険の自動車保険": "car_insurance",
    # 動画配信
    "スカパー！": "video", "Hulu": "video", "Lemino": "video", "TVer": "video", "ABEMA": "video",
    "Netflix": "video", "Amazonプライム・ビデオ": "video", "NHK ONE": "video",
    # 軽自動車(車種)
    "N BOX": "car_model", "ハスラー": "car_model", "タント": "car_model", "タフト": "car_model", "スペーシア": "car_model",
    # 自動車メーカー
    "三菱自動車": "car_maker", "トヨタ": "car_maker", "日産": "car_maker", "ホンダ": "car_maker",
    "マツダ": "car_maker", "スバル": "car_maker",
    # 求人
    "インディード": "job", "タウンワーク": "job", "マイナビバイト": "job",
    # 通信
    "NTTドコモ": "telecom", "SoftBank": "telecom", "au": "telecom", "楽天モバイル": "telecom",
    "UQ mobile": "telecom", "ワイモバイル": "telecom", "ahamo": "telecom", "povo": "telecom", "LINEMO": "telecom",
    # ビジネスツール
    "Zoom": "biz_tool", "Google Meet": "biz_tool", "Microsoft Teams": "biz_tool", "Slack": "biz_tool",
    "Chatwork": "biz_tool", "LINE WORKS": "biz_tool", "Mattermost": "biz_tool", "Webex": "biz_tool",
    # 家電
    "Panasonic 冷蔵庫": "appliance", "三菱電機 冷蔵庫": "appliance", "東芝 冷蔵庫": "appliance", "日立 冷蔵庫": "appliance",
    "Panasonic タテ型洗濯機": "appliance", "東芝 タテ型洗濯機": "appliance", "アイリスオーヤマ タテ型洗濯機": "appliance",
    "Panasonic ドラム式洗濯機": "appliance", "東芝 ドラム式洗濯機": "appliance", "アイリスオーヤマ ドラム式洗濯機": "appliance",
    # フードデリバリー
    "Uber Eats": "delivery", "出前館": "delivery", "menu": "delivery",
    # 美容・健康(スキンケア/美白/サプリ)
    "ドクターシーラボ アクアコラーゲンゲル エンリッチリフトEX": "beauty", "資生堂 ザ・コラーゲン": "beauty",
    "パーフェクトワン 薬用リンクルストレッチジェル": "beauty", "デコルテ リポソーム アドバンスト リペアセラム": "beauty",
    "トランシーノ ホワイトCプレミアム": "beauty", "トランシーノ 薬用メラノシグナルエッセンス": "beauty",
    "大正製薬 アルフェ": "beauty", "ハイチオール ホワイティア プレミアム": "beauty",
    "プリオール 薬用うるおい美リフトゲル": "beauty", "ランコム ジェニフィック アルティメ セラム": "beauty",
    "HAKU メラノフォーカスIV": "beauty", "明治　アミノコラーゲン": "beauty",
    "SHISEIDO アルティミューン パワライジング セラム": "beauty",
    "ONE BY KOSE メラノショット W / メラノショット P": "beauty",
    "ホワイトロジスト ネオジェネシス ブライトニング コンセントレイト/クロノジェネシス ブライトニング コンセントレイト": "beauty",
    # 不動産(企業認知)
    "三井不動産_企業認知": "real_estate", "三菱地所_企業認知": "real_estate", "住友不動産_企業認知": "real_estate",
    "森ビル_企業認知": "real_estate", "野村不動産_企業認知": "real_estate", "東急不動産_企業認知": "real_estate",
}

# L3 固定ホールドアウト: テストの構成(飲料・美容・車・不動産・好感/利用系)を模倣
L3_HOLDOUT = [
    "十六茶", "午後の紅茶 ミルクティー", "アサヒ おいしい水",          # 飲料(テストの約1/3)
    "トランシーノ ホワイトCプレミアム", "ONE BY KOSE メラノショット W / メラノショット P",  # 美容(テストに同系ブランド)
    "日産", "N BOX",                                                   # 車メーカー興味 / 車種候補
    "三井不動産_企業認知",                                             # 不動産(テストは好感)
    "アフラック",                                                       # 好感
    "PayPay", "Uber Eats",                                              # 利用意向
]


def main() -> None:
    meta = question_meta()
    b = meta.drop_duplicates("brand_code")[["brand_code", "brand_name"]].copy()
    b["category"] = b["brand_name"].map(CATEGORY)
    missing = b[b["category"].isna()]
    if len(missing):
        raise ValueError(f"カテゴリ未定義: {missing.brand_name.tolist()}")
    b["l3_holdout"] = b["brand_name"].isin(L3_HOLDOUT).astype(int)
    assert b["l3_holdout"].sum() == len(L3_HOLDOUT), "L3 のブランド名が一致しない"
    b.to_csv(CFG / "brands.csv", index=False)

    # L1: ランダムブランド KFold
    rng = np.random.RandomState(SEED)
    codes = b["brand_code"].tolist()
    perm = rng.permutation(len(codes))
    fold_l1 = {codes[i]: k % N_FOLDS for k, i in enumerate(perm)}

    # L2: カテゴリ単位。設問数(=ブランド数×2)が均等になるように貪欲に割り当て
    cat_sizes = b.groupby("category").size().sort_values(ascending=False)
    loads = np.zeros(N_FOLDS)
    cat_fold: dict[str, int] = {}
    for cat, n in cat_sizes.items():
        k = int(np.argmin(loads))
        cat_fold[cat] = k
        loads[k] += n
    fold_l2 = {r.brand_code: cat_fold[r.category] for r in b.itertuples()}

    f = pd.DataFrame({"brand_code": codes})
    f["fold_l1"] = f["brand_code"].map(fold_l1)
    f["fold_l2"] = f["brand_code"].map(fold_l2)
    f.to_csv(CFG / "folds.csv", index=False)

    print(b.groupby("category").size().to_string())
    print("\nL2 fold ごとのブランド数:", f.groupby("fold_l2").size().to_dict())
    print("L2 fold ごとのカテゴリ:", {k: sorted(set(b.set_index('brand_code').loc[g.brand_code, 'category'])) for k, g in f.groupby('fold_l2')})
    print("L1 fold ごとのブランド数:", f.groupby("fold_l1").size().to_dict())


if __name__ == "__main__":
    main()
