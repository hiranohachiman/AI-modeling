"""テスト138設問のメタ情報(ブランド→カテゴリ、学習側カテゴリへの対応、PI_CAT/PI_Scale 対応)。

  python test_config.py   → config/test_questions.csv を生成

test_category : テスト側の細かいカテゴリ(将来のブランド属性・ベース率推定の単位)
train_category: 学習94ブランドの16カテゴリ語彙への対応(モデルの q_category / ベース率推定に使う。該当なしは空)
picat / scale : category_map.py の番号体系(PI_CAT 1〜56, PI_Scale 1〜16)
"""
from __future__ import annotations

import pandas as pd

from data import CFG, FILES, POSITIVE_RULES

# test_category → (train_category or None, picat list, scale list)
TEST_CATEGORY: dict[str, tuple[str | None, list[int], list[int]]] = {
    "topical_analgesic": (None, [51, 50], [14]),          # 湿布・外用鎮痛消炎薬
    "antifungal": (None, [], [14]),                        # 水虫薬
    "laundry": (None, [8], []),                            # 洗濯洗剤
    "fabric_softener": (None, [8], []),                    # 柔軟剤
    "deodorizer": (None, [8], []),                         # 消臭芳香剤
    "oral_care": (None, [], [14]),                         # 入れ歯洗浄・歯磨き
    "blood_donation": (None, [], []),
    "beauty": ("beauty", [10, 12, 6, 52], [12, 10]),       # スキンケア・美白
    "beauty_supplement": ("beauty", [53, 52, 10], [14, 12]),  # 美白サプリ(医薬品)
    "green_tea": ("beverage", [35], [8]),
    "barley_tea": ("beverage", [35], [8]),
    "coffee": ("beverage", [32, 34], [8]),
    "black_tea": ("beverage", [33, 36], [8]),
    "carbonated": ("beverage", [31], [8]),
    "water": ("beverage", [37], [8]),
    "sparkling_water": ("beverage", [37, 31], [8]),
    "juice": ("beverage", [39, 37], [8]),
    "lactic": ("beverage", [43, 4, 2], [10, 8]),           # 乳酸菌飲料・機能性ヨーグルト
    "calpis": ("beverage", [4, 38, 31], [8]),
    "otc_vitamin": (None, [53, 47], [14]),                 # アリナミン・チョコラBB
    "moving": (None, [14], [1]),
    "beer": ("beverage", [44, 45], [8]),
    "liquor": ("beverage", [46], [8]),
    "car_model": ("car_model", [13], [15]),
    "car_maker": ("car_maker", [13], [15]),
    "travel": (None, [19, 20], [7]),
    "loan": (None, [17], [6]),
    "haircare": (None, [9], [13]),
    "fast_food": (None, [5], [11]),
    "restaurant": (None, [], [11]),
    "housing": ("housing_info", [14], [1]),
    "real_estate": ("real_estate", [14], [1]),
    "apparel": (None, [18], []),
    "bank": ("bank", [16], [5]),
    "education": (None, [23], []),
    "railway": (None, [20], [7]),
}

BRAND_CATEGORY: dict[str, str] = {
    **{b: "topical_analgesic" for b in [
        "サロンパス", "トクホン", "ロイヒつぼ膏", "のびのびサロンシップ", "パテックス", "ハリックス", "第3類パップ剤（プライベートブランド）",
        "フェイタス5.0", "フェイタスZαジクサス", "バンテリンコーワパットEX", "ボルタレンEX/ACαテープ", "ロキソニンSテープ", "ロキソニンEXテープ",
        "ロキソプロフェン系のテープ剤（プライベートブランド）", "エアーサロンパス", "バンテリンコーワエアロゲルEX", "トクホンダッシュエアロ",
        "サロメチール・ゾル", "ボルタレンEXスプレー"]},
    **{b: "antifungal" for b in ["ブテナロックＶα", "ダマリンL", "エクシブ", "ピロエースW"]},
    **{b: "laundry" for b in ["アリエール", "アタック", "トップ"]},
    "献血": "blood_donation",
    "プリオール薬用リンクル美コルセットゲルn": "beauty",
    **{b: "green_tea" for b in ["颯", "お～いお茶", "伊右衛門", "綾鷹", "生茶", "綾鷹濃い抹茶ラテ"]},
    **{b: "coffee" for b in ["ワンダ（クリアブラック/ロイヤルラテ）", "ジョージアジャパンクラフトマン", "クラフトボス", "FIREONEDAY", "COSTA",
                           "クラフトボスシリーズ", "ジョージアカフェラテ"]},
    "午後の紅茶シリーズ": "black_tea",
    **{b: "carbonated" for b in ["三ツ矢シリーズ", "三ツ矢サイダー", "コカ・コーラ", "C.C.レモン", "ファンタ"]},
    **{b: "water" for b in ["い・ろ・は・す天然水", "サントリー天然水", "クリスタルガイザー"]},
    "サントリー天然水きりっと果実": "juice",
    **{b: "lactic" for b in ["ヤクルト1000、Y1000", "PLUSカルピスシリーズ", "明治プロビオヨーグルトR-1", "キリンプラズマ乳酸菌シリーズ",
                           "キリンおいしい免疫ケア", "ピルクルミラクルケア", "PLUSカルピス睡眠・腸活ケア", "PLUSカルピス免疫サポート"]},
    **{b: "calpis" for b in ["カルピスシリーズ", "CALPIS濃いめ", "カルピスウォーター"]},
    **{b: "barley_tea" for b in ["爽健美茶", "やかんの麦茶", "グリーンダカラやさしい麦茶"]},
    **{b: "sparkling_water" for b in ["ウィルキンソンタンサン", "伊賀の天然水強炭酸水", "サントリー天然水SPARKLING／レモン", "セブンプレミアム強炭酸水", "CRYSTALSPARK"]},
    **{b: "otc_vitamin" for b in ["アリナミンEXプラス", "チョコラBB"]},
    **{b: "moving" for b in ["サカイ引越センター", "アート引越センター", "アリさんマークの引越社", "日本通運（日通）の引越サービス"]},
    **{b: "beer" for b in ["スーパードライ", "本麒麟", "金麦", "一番搾り"]},
    **{b: "car_model" for b in ["フィット", "リーフ", "セレナ"]},
    **{b: "travel" for b in ["トラベルコ", "エクスペディア", "ホテルズドットコム", "トリバゴ"]},
    **{b: "loan" for b in ["プロミス", "アコム", "アイフル"]},
    **{b: "haircare" for b in ["＋ｔｍｒ（プラストゥモロー）のインバスシリーズ", "プリュスオーのインバスシリーズ", "THEANSWERのインバスシリーズ"]},
    **{b: "deodorizer" for b in ["ファブリーズ", "リセッシュ", "消臭力", "消臭元"]},
    **{b: "oral_care" for b in ["ポリデント", "シュミテクト"]},
    **{b: "fast_food" for b in ["マクドナルド", "ケンタッキーフライドチキン", "ドミノ・ピザ"]},
    **{b: "housing" for b in ["プラウド", "ヘーベルハウス", "UR賃貸住宅", "三井のリハウス"]},
    **{b: "apparel" for b in ["ユニクロ", "洋服の青山", "AOKI"]},
    "みずほ銀行": "bank",
    **{b: "restaurant" for b in ["丸亀製麺", "ガスト", "サイゼリヤ"]},
    **{b: "fabric_softener" for b in ["レノア", "フレアフレグランス", "ソフラン"]},
    **{b: "education" for b in ["進研ゼミ", "家庭教師のトライ", "こどもちゃれんじ", "ユーキャン", "スタディサプリENGLISH", "DMM英会話"]},
    "三井不動産": "real_estate", "トヨタ自動車": "car_maker",
    **{b: "railway" for b in ["東海旅客鉄道", "京浜急行電鉄", "東日本旅客鉄道"]},
    **{b: "liquor" for b in ["TheCHOYA", "サントリージャパニーズジン翠（SUI）"]},
    **{b: "beauty_supplement" for b in ["トランシーノEX", "ハイチオールCプラス2", "シナールLホワイトエクシアプレミアム2000",
                                      "アサヒパーフェクトアスタコラーゲン", "エーザイチョコラBBリッチセラミド"]},
    **{b: "beauty" for b in ["トランシーノ薬用ブライトニングフェイシャルマスク", "ONEBYKOSEメラノショットWマスク",
                           "エリクシールホワイトクリアエフェクトマスク", "クリアターンごめんね素肌マスク"]},
}

# テスト側の選択肢体系 → 学習側の qtype 語彙(該当なしは新タイプ名)
TEST_QTYPE: dict[str, str] = {
    "ぜひ買いたい/買いたい/わからない/買いたくない": "buy",
    "ぜひ利用したい/利用したい/どちらでもない/あまり利用したくない/まったく利用したくない": "use",
    "ぜひ利用したい/利用したい/どちらでもない/利用したくない": "use",
    "ぜひ利用したい/利用したい/どちらともいえない/利用したくない": "use",
    "ぜひ利用したい/利用したい/わからない/利用したくない": "use",
    "利用してみたい/どちらかといえば利用してみたい/わからない/利用してみたいとは思わない": "use",
    "ぜひ行いたい/行いたい/どちらでもない/行いたくない": "do",
    "ぜひ行きたい/行きたい/どちらともいえない/行きたいとは思わない": "visit",
    "たいへん興味がある/興味がある/わからない/興味がない": "interest",
    "とても好感がもてる/好感がもてる/どちらでもない/好感はもてない": "favor",
    "好感をもっている/やや好感をもっている/どちらともいえない/あまり好感をもっていない/好感をもっていない": "favor",
    "利用したい/検討する第一候補である/検討する候補の１つである/利用を検討してもよい/キャッシングやカードローンは利用するが、この会社やサービスは利用したくない/キャッシングやカードローンを利用したくない/この会社やサービスを知らない": "loan",
    "既に口座を持っている/開設したい/どちらかといえば開設したい/どちらともいえない/開設したいとは思わない": "account",
    "購入を検討する第一候補である/購入を検討する候補の１台である/興味はある/わからない/興味がない": "car_model",
}


def build() -> pd.DataFrame:
    tq = pd.read_csv(FILES["test_q"])
    tqa = pd.read_csv(FILES["test_qa"])
    g = tqa.groupby("QuestionID").agg(choices=("選択肢", "/".join), n_choices=("選択肢", "size"))
    m = tq.merge(g, left_on="QuestionID", right_index=True)
    m = m.rename(columns={"QuestionID": "qid", "聴取対象": "brand_name", "設問文": "label"})
    m["brand_code"] = m["qid"].str.split("_").str[-1]
    m["wave"] = m["qid"].str[3:5].astype(int)
    m["survey_date"] = m["label"].str.extract(r"（(\d\d/\d\d)）")[0]
    m["qtype"] = m["choices"].map(TEST_QTYPE)
    m["test_category"] = m["brand_name"].map(BRAND_CATEGORY)
    missing = m[m["qtype"].isna() | m["test_category"].isna()]
    if len(missing):
        raise ValueError(f"未定義: {missing[['brand_name', 'choices']].to_dict('records')}")
    m["train_category"] = m["test_category"].map(lambda c: TEST_CATEGORY[c][0])
    m["picat"] = m["test_category"].map(lambda c: ",".join(map(str, TEST_CATEGORY[c][1])))
    m["scale"] = m["test_category"].map(lambda c: ",".join(map(str, TEST_CATEGORY[c][2])))
    cols = ["qid", "brand_code", "wave", "brand_name", "survey_date", "choices", "n_choices", "qtype",
            "test_category", "train_category", "picat", "scale"]
    out = m[cols]
    out.to_csv(CFG / "test_questions.csv", index=False)
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    t = build()
    print(t.groupby(["test_category", "train_category"], dropna=False).size().to_string())
    print("\nqtype:", t.qtype.value_counts().to_dict())
    print("学習側に無い qtype:", sorted(set(t.qtype) - {v[1] for v in POSITIVE_RULES.values()}))
