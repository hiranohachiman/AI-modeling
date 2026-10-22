"""テレビCM出稿データ × 番組別視聴状況 → 回答者×ブランドの「CM接触量」特徴。

  CM_PATTERN: ブランド名 → 正規表現("会社名/商品名" にマッチ)。学習・テスト両方のブランドを手作業で対応付け。
  exposure_matrix(): 回答者×ブランド の接触回数(視聴した番組内で流れた該当CMの本数)
  cm_features(pairs, qinfo): x_cm(log1p 接触回数), x_cm_any, x_cm_share(回答者の総視聴番組数に対する比), q_cm_airings
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import pandas as pd

from data import ART, ROOT

CM_PATTERN: dict[str, str] = {
    # ---- 学習ブランド
    "十六茶": r"アサヒ飲料/十六茶", "午後の紅茶 ミルクティー": r"キリンビバレッジ/午後の紅茶", "アサヒ おいしい水": r"アサヒ飲料/おいしい水",
    "アフラック": r"^アフラック生命保険/", "住友生命": r"^住友生命保険/", "第一生命": r"^第一生命保険/", "日本生命": r"^日本生命保険/",
    "明治安田生命": r"^明治安田生命保険/", "PayPay": r"^PayPayカード/",
    "りそな銀行": r"^りそなホールディングス/", "三井住友銀行": r"^三井住友銀行/", "三菱UFJ銀行": r"^三菱UFJ銀行/", "楽天銀行": r"^楽天銀行/",
    "SUUMO": r"リクルート/スーモ", "LIFULL HOME'S": r"^LIFULL/", "いい部屋ネット": r"大東建託/いい部屋ネット",
    "アクサのダイレクト自動車保険": r"^アクサ損害保険/", "ソニー損保の自動車保険": r"ソニー損害保険/自動車保険",
    "ＳＯＭＰＯダイレクト損害保険の自動車保険": r"^SOMPOダイレクト損害保険/",
    "スカパー！": r"^スカパーJSAT", "Hulu": r"HJホールディングス/Hulu", "TVer": r"^TVer/TVer", "ABEMA": r"^AbemaTV/", "Netflix": r"^Netflix/",
    "Amazonプライム・ビデオ": r"Amazon/アマゾンプライム",
    "N BOX": r"本田技研工業/N BOX", "タント": r"ダイハツ工業/タント", "タフト": r"ダイハツ工業/タフト", "スペーシア": r"スズキ/スペーシア",
    "三菱自動車": r"^三菱自動車工業/", "トヨタ": r"^トヨタ自動車/", "日産": r"^日産自動車/", "ホンダ": r"^本田技研工業/", "マツダ": r"^マツダ/", "スバル": r"^スバル/",
    "インディード": r"リクルート/インディード|^インディードリクルートパートナーズ/", "タウンワーク": r"リクルート/タウンワーク", "マイナビバイト": r"マイナビ/マイナビバイト",
    "NTTドコモ": r"^NTTドコモ/(?!ahamo)", "SoftBank": r"^ソフトバンク/(?!Y!mobile)", "楽天モバイル": r"^楽天モバイル/",
    "UQ mobile": r"KDDI/UQ mobile|UQコミュニケーションズ/UQモバイル", "ワイモバイル": r"ソフトバンク/Y!mobile", "ahamo": r"NTTドコモ/ahamo", "povo": r"KDDI/povo",
    "Panasonic 冷蔵庫": r"パナソニック/冷蔵庫", "三菱電機 冷蔵庫": r"三菱電機/三菱冷蔵庫", "東芝 冷蔵庫": r"東芝ライフスタイル/ベジータ",
    "日立 冷蔵庫": r"^日立グローバルライフソリューションズ/", "Panasonic タテ型洗濯機": r"パナソニック/(ななめドラム|企業$)",
    "Panasonic ドラム式洗濯機": r"パナソニック/ななめドラム", "東芝 タテ型洗濯機": r"東芝ライフスタイル/ザブーン", "東芝 ドラム式洗濯機": r"東芝ライフスタイル/ザブーン",
    "アイリスオーヤマ タテ型洗濯機": r"^アイリスオーヤマ/", "アイリスオーヤマ ドラム式洗濯機": r"^アイリスオーヤマ/",
    "Uber Eats": r"Uber Eats",
    "パーフェクトワン 薬用リンクルストレッチジェル": r"新日本製薬/パーフェクトワン", "デコルテ リポソーム アドバンスト リペアセラム": r"コーセー/コスメデコルテ リポソーム",
    "トランシーノ ホワイトCプレミアム": r"トランシーノ ホワイトC", "トランシーノ 薬用メラノシグナルエッセンス": r"トランシーノ 薬用メラノシグナル",
    "プリオール 薬用うるおい美リフトゲル": r"プリオール 薬用 うるおい", "HAKU メラノフォーカスIV": r"資生堂/HAKU",
    "SHISEIDO アルティミューン パワライジング セラム": r"アルティミューン", "ONE BY KOSE メラノショット W / メラノショット P": r"ONE BY KOSE メラノショット",
    "三井不動産_企業認知": r"^三井不動産/企業", "三菱地所_企業認知": r"^三菱地所/企業", "住友不動産_企業認知": r"^住友不動産/",
    "野村不動産_企業認知": r"^野村不動産/", "東急不動産_企業認知": r"^東急不動産/",
    # ---- テストブランド
    "サロンパス": r"久光製薬/サロンパス$", "のびのびサロンシップ": r"久光製薬/のびのびサロンシップ", "フェイタス5.0": r"久光製薬/フェイタス",
    "フェイタスZαジクサス": r"久光製薬/フェイタスZ", "バンテリンコーワパットEX": r"興和/バンテリンコーワ パットEX",
    "ロキソニンSテープ": r"第一三共ヘルスケア/ロキソニン(EXテープ|S 温感テープ|PROフィジカル)",
    "ロキソニンEXテープ": r"第一三共ヘルスケア/ロキソニン(EXテープ|S 温感テープ|PROフィジカル)",
    "エアーサロンパス": r"久光製薬/エアーサロンパス", "バンテリンコーワエアロゲルEX": r"興和/バンテリンコーワαシリーズ",
    "アリエール": r"P&G/アリエール", "アタック": r"花王/アタック", "献血": r"^日本赤十字社/",
    "プリオール薬用リンクル美コルセットゲルn": r"プリオール 薬用 リンクル",
    "お～いお茶": r"伊藤園/おーいお茶", "伊右衛門": r"サントリーフーズ/伊右衛門$", "綾鷹": r"日本コカ・コーラ/綾鷹$", "生茶": r"キリンビバレッジ/生茶",
    "ジョージアジャパンクラフトマン": r"日本コカ・コーラ/ジョージア", "クラフトボス": r"サントリーフーズ/クラフトボス", "クラフトボスシリーズ": r"サントリーフーズ/クラフトボス",
    "午後の紅茶シリーズ": r"キリンビバレッジ/午後の紅茶", "三ツ矢シリーズ": r"アサヒ飲料/三ツ矢", "三ツ矢サイダー": r"アサヒ飲料/三ツ矢",
    "ヤクルト1000、Y1000": r"ヤクルト本社/ヤクルト(1000|Y1000)",
    "PLUSカルピスシリーズ": r"アサヒ飲料/カルピス", "PLUSカルピス睡眠・腸活ケア": r"アサヒ飲料/カルピス", "PLUSカルピス免疫サポート": r"アサヒ飲料/カルピス",
    "カルピスシリーズ": r"アサヒ飲料/カルピス", "カルピスウォーター": r"アサヒ飲料/カルピス", "CALPIS濃いめ": r"アサヒ飲料/カルピス",
    "明治プロビオヨーグルトR-1": r"^明治/R-1", "キリンプラズマ乳酸菌シリーズ": r"キリンビバレッジ/(イミューズ|キリン おいしい免疫ケア)",
    "キリンおいしい免疫ケア": r"キリンビバレッジ/キリン おいしい免疫ケア", "ピルクルミラクルケア": r"日清ヨーク/ピルクル",
    "爽健美茶": r"爽健美茶", "やかんの麦茶": r"やかんの麦茶", "ウィルキンソンタンサン": r"ウィルキンソン",
    "コカ・コーラ": r"日本コカ・コーラ/コカコーラ", "ジョージアカフェラテ": r"日本コカ・コーラ/ジョージア", "綾鷹濃い抹茶ラテ": r"日本コカ・コーラ/綾鷹",
    "アリナミンEXプラス": r"アリナミン製薬/アリナミン EX プラスα", "チョコラBB": r"エーザイ/チョコラBB",
    "サカイ引越センター": r"^サカイ引越センター/", "アート引越センター": r"^アートコーポレーション/", "アリさんマークの引越社": r"^引越社/",
    "スーパードライ": r"アサヒビール/スーパードライ", "本麒麟": r"キリンビール/本麒麟", "金麦": r"サントリーホールディングス/金麦", "一番搾り": r"キリンビール/一番搾り",
    "フィット": r"^本田技研工業/", "リーフ": r"日産自動車/リーフ", "セレナ": r"日産自動車/セレナ",
    "エクスペディア": r"^エクスペディア・ジャパン/", "トリバゴ": r"^トリバゴ/",
    "プロミス": r"SMBCコンシューマーファイナンス/プロミス", "アコム": r"^アコム/", "アイフル": r"^アイフル/",
    "ファブリーズ": r"P&G/e?ファブリーズ", "消臭力": r"エステー/消臭力", "ポリデント": r"Haleonジャパン/ポリデント", "シュミテクト": r"Haleonジャパン/シュミテクト",
    "マクドナルド": r"^日本マクドナルド/", "ケンタッキーフライドチキン": r"^日本ケンタッキー", "ドミノ・ピザ": r"^ドミノ・ピザ",
    "プラウド": r"野村不動産/プラウド", "ヘーベルハウス": r"旭化成ホームズ/ヘーベルハウス", "UR賃貸住宅": r"都市再生機構/UR賃貸住宅", "三井のリハウス": r"三井不動産リアルティ/リハウス",
    "ユニクロ": r"^ユニクロ/", "洋服の青山": r"^青山商事/", "AOKI": r"^AOKI/", "みずほ銀行": r"^みずほ銀行/|^みずほフィナンシャルグループ/",
    "丸亀製麺": r"丸亀製麺", "レノア": r"P&G/レノア", "フレアフレグランス": r"花王/ハミングフレア", "ソフラン": r"ライオン/ソフラン",
    "進研ゼミ": r"ベネッセコーポレーション/進研ゼミ", "家庭教師のトライ": r"^家庭教師のトライ/", "こどもちゃれんじ": r"ベネッセコーポレーション/こどもちゃれんじ",
    "三井不動産": r"^三井不動産/企業", "ユーキャン": r"^ユーキャン/", "トヨタ自動車": r"^トヨタ自動車/", "東海旅客鉄道": r"^東海旅客鉄道/", "東日本旅客鉄道": r"^東日本旅客鉄道/",
    "TheCHOYA": r"^チョーヤ梅酒/", "スタディサプリENGLISH": r"リクルート/スタディサプリ",
    "トランシーノEX": r"トランシーノ", "シナールLホワイトエクシアプレミアム2000": r"シオノギヘルスケア/シナール",
    "エーザイチョコラBBリッチセラミド": r"エーザイ/チョコラBB", "トランシーノ薬用ブライトニングフェイシャルマスク": r"トランシーノ",
    "ONEBYKOSEメラノショットWマスク": r"ONE BY KOSE メラノショット", "エリクシールホワイトクリアエフェクトマスク": r"資生堂/エリクシール ブライトニング",
}


@lru_cache(maxsize=None)
def _cm_table() -> pd.DataFrame:
    p = ART / "cm.parquet"
    if p.exists():
        cm = pd.read_parquet(p)
    else:
        cm = pd.read_csv(ROOT / "テレビCM出稿データ_2026.csv")
        cm.to_parquet(p)
    cm = cm[["title_code_variable", "company_name", "item_name"]].copy()
    cm["key"] = cm["company_name"].astype(str) + "/" + cm["item_name"].astype(str)
    return cm


@lru_cache(maxsize=None)
def _tv_table() -> pd.DataFrame:
    p = ART / "tv.parquet"
    if p.exists():
        tv = pd.read_parquet(p)
    else:
        tv = pd.read_csv(ROOT / "テレビ番組別視聴状況__2026.csv")
        tv.to_parquet(p)
    return tv.set_index("SampleID").astype("float32")


@lru_cache(maxsize=None)
def exposure_matrix() -> tuple[pd.DataFrame, pd.Series]:
    """(回答者×ブランド の接触回数, ブランド別の総出稿本数)。CM_PATTERN に無いブランドは列が無い(→特徴は欠損)。"""
    cm, tv = _cm_table(), _tv_table()
    keys = cm["key"].unique()
    cols, airings = {}, {}
    for brand, pat in CM_PATTERN.items():
        rx = re.compile(pat)
        hit = {k for k in keys if rx.search(k)}
        sub = cm[cm["key"].isin(hit)]
        cnt = sub.groupby("title_code_variable").size()         # 番組ごとの該当CM本数
        cnt = cnt[cnt.index.isin(tv.columns)]
        airings[brand] = int(len(sub))
        cols[brand] = tv[cnt.index].values @ cnt.values.astype("float32") if len(cnt) else np.zeros(len(tv), dtype="float32")
    E = pd.DataFrame(cols, index=tv.index)
    return E, pd.Series(airings)


def cm_features(pairs: pd.DataFrame, qinfo: pd.DataFrame) -> pd.DataFrame:
    """pairs (SampleID, qid) に x_cm, x_cm_any, x_cm_share, q_cm_airings, q_cm_reach を付けて返す。qinfo: index=qid, brand_name 列。"""
    E, airings = exposure_matrix()
    tv_total = _tv_table().sum(1)
    X = pairs[["SampleID", "qid"]].copy()
    brand = X["qid"].map(qinfo["brand_name"])
    known = brand.isin(E.columns)
    exp = np.full(len(X), np.nan, dtype="float32")
    if known.any():
        ii = E.index.get_indexer(X.loc[known, "SampleID"])
        jj = E.columns.get_indexer(brand[known])
        exp[known.values] = E.values[ii, jj]
    X["x_cm"] = np.log1p(exp)
    X["x_cm_any"] = np.where(np.isnan(exp), np.nan, (exp > 0).astype("float32"))
    X["x_cm_share"] = exp / (X["SampleID"].map(tv_total).values + 1.0)
    X["q_cm_airings"] = np.log1p(brand.map(airings).astype(float)).astype("float32")
    reach = (E > 0).mean()
    X["q_cm_reach"] = brand.map(reach).astype("float32")
    return X


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    E, a = exposure_matrix()
    s = pd.DataFrame({"airings": a, "reach": (E > 0).mean(), "mean_exp": E.mean()}).sort_values("airings", ascending=False)
    print(s.round(3).to_string())
    b = pd.read_csv(ROOT / "config" / "brand_attributes.csv")
    print("\n未対応ブランド:", [x for x in b.brand_name if x not in CM_PATTERN])
