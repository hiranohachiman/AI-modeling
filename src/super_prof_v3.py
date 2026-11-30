"""Breakthrough 1: Super-Prof v3 — 全 ~390 精選実データ項目カタログ × 2-LLM 合議構造重み × 2,494人実共分散伝播。

旧 llm_prof (286項目) からの抜本的拡張:
  - WEB 538列から CAT_INFO 16カテゴリ検索 + 主要Webサービス 28項目 (@cosme/食べログ/ぐるなび/ホットペッパー/
    価格コム/Amazon/楽天/メルカリ/ネット銀行/株/Netflix/Prime/TVer/ABEMA/Hulu/乗換案内/女性コスメWeb等)
  - PI_Scale 16カテゴリ関与度 (「11=あてはまるものはない」を除外したバグ修正版!)
  - GOODS2 15項目 (購入予定耐久財: EV/HV/ガソリン車/住宅設備等)
  - TRAIN 主要路線 (京急/JR各線集計/東急/小田急/メトロ等) + 主要駅 (品川/横浜/川崎/蒲田/東京)
  - STORE 主要チェーン (セブン/ローソン/ファミマ/イオン/マツキヨ/ウエルシア/スギ薬局等)
  - 精密属性 (20/30/40/50代、子供年齢 0-6/7-12/13-18歳、持家戸建/マンション/民間賃貸/公営UR賃貸、
    東京/神奈川/埼玉/千葉/北関東、会社員/公務員/自営/専業主婦/パート/学生/無職、三世代同居)
  - 心理尺度要約 (NC認知要求、RF向上/予防焦点、REC合理/情緒/安さ/広告選好)
  - TV 視聴要約 (総視聴量、NHK、民放、朝/昼/夜/深夜)
  - 2,494人の実データ共分散行列 (1,850変数) を用いた Transductive Covariance Propagation

使い方:
  python3 src/super_prof_v3.py build     # カタログ items_v3.csv + 6パート分割 brands_part01..06.csv + PROMPT.md 生成
  python3 src/super_prof_v3.py eval      # 学習188問での単独 Q-AUC & 旧 llm_prof との比較 & 残差上乗せ検証
"""
from __future__ import annotations

import glob
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from data import ART, CFG, FILES, load_defn, load_main, load_table, question_meta

DIR = CFG / "super_prof_v3"

CATINFO_NAMES = {
    1: "不動産", 2: "保険", 3: "有料動画配信", 4: "求人情報", 5: "電子マネー・決済", 6: "カードローン",
    7: "航空", 8: "飲料", 9: "お菓子", 10: "健康食品・サプリ", 11: "外食チェーン",
    12: "化粧品", 13: "ヘアケア", 14: "OTC医薬品", 15: "自動車オプション", 16: "家電用品",
}


def _codes(d: pd.DataFrame, var: str) -> dict[int, str]:
    r = d.loc[var]
    return {int(c): r[c] for c in d.columns if str(c).isdigit() and pd.notna(r[c])}


def _reverse(s: pd.Series, n: int) -> pd.Series:
    return (n - s) / (n - 1) if n > 1 else s


def _short(label: str) -> str:
    label = str(label).replace("（購入意向）", "").replace("（購入回数）", "")
    mm = re.match(r"^(保有耐久消費財|購入意向のある耐久消費財|気になる症状|消費価値観|趣味|チャネル利用頻度)（(.*)）$", label)
    return mm.group(2) if mm else label


@lru_cache(maxsize=2)
def item_matrix_v3() -> tuple[pd.DataFrame, pd.DataFrame]:
    """全 ~390 精選特徴の標準化行列 Z (index=SampleID, columns=item) と catalog (item -> description, group)。"""
    m = load_main().set_index("SampleID")
    w = load_table("web").set_index("SampleID").reindex(m.index)
    d = load_defn("メインデータ").set_index("var")

    cols: dict[str, pd.Series] = {}
    cat: list[tuple[str, str, str]] = []  # (item, group, description)

    def add(item: str, grp: str, s: pd.Series, desc: str) -> None:
        cols[item] = pd.to_numeric(s, errors="coerce").astype(float)
        cat.append((item, grp, desc))

    # 1. PI_CAT 56 (正確な向き・特殊コード対応)
    for i in range(1, 57):
        v = f"PI_CAT_{i:02d}"
        codes = _codes(d, v)
        s = pd.to_numeric(m[v], errors="coerce")
        if i == 13:
            val = s.map({1: 1.0, 2: 1.0, 3: 0.6, 4: 0.6, 5: 0.0})
        elif i == 14:
            val = s.map({1: 1.0, 2: 0.7, 3: 0.3, 4: 0.0})
        elif i == 15:
            val = s.map({1: 1.0, 2: 0.7, 3: 0.0})
        else:
            val = _reverse(s, len(codes))
        add(f"PI_{i:02d}", "pi", val, "購入意向: " + _short(d.loc[v, "label"]))

    # 2. PS_CAT 56 (連続頻度・経験)
    for i in range(1, 57):
        v = f"PS_CAT_{i:02d}"
        codes = _codes(d, v)
        s = pd.to_numeric(m[v], errors="coerce")
        if i == 16:
            val = s.map({1: 1.0, 2: 0.5, 3: 0.0})
        elif i == 17:
            val = s.map({1: 1.0, 2: 0.6, 3: 0.0})
        elif i in (27, 28, 29, 30):
            val = s.map({1: 1.0, 2: 0.8, 3: 0.4, 4: 0.0})
        else:
            val = _reverse(s, len(codes))
        add(f"PS_{i:02d}", "ps", val, "購入頻度・経験: " + _short(d.loc[v, "label"]))

    # 3. CAT_INFO 16 (Webカテゴリ別情報検索: 項目1..6の検索数 + 7=特に検索していないの反転)
    for k, cname in CATINFO_NAMES.items():
        cs = [f"CAT_INFO_{k:02d}_{j:02d}_MX" for j in range(1, 7) if f"CAT_INFO_{k:02d}_{j:02d}_MX" in w.columns]
        if cs:
            val = w[cs].apply(pd.to_numeric, errors="coerce").fillna(0.0).sum(axis=1)
            add(f"CINFO_{k:02d}", "web", val, f"Web情報検索量: {cname}")

    # 4. PI_Scale 16 (バグ修正版! 項目1..10の平均 = 「11=あてはまるものはない」を完全除外!)
    for k, cname in CATINFO_NAMES.items():
        cs = [f"PI_Scale_{k:02d}_{j:02d}_MX" for j in range(1, 11) if f"PI_Scale_{k:02d}_{j:02d}_MX" in m.columns]
        if cs:
            val = m[cs].apply(pd.to_numeric, errors="coerce").fillna(0.0).mean(axis=1)
            add(f"SCALE_{k:02d}", "scale", val, f"カテゴリ関与度・関心度: {cname}")

    # 5. 主要 Web サービス 30項目 (頻度反転 + 利用有無 + 女性コスメWeb合計)
    web_freq_map = [
        ("WEB_X", "NET_Freq_01_MX", "Web利用頻度: X(Twitter)"),
        ("WEB_FB", "NET_Freq_02_MX", "Web利用頻度: Facebook"),
        ("WEB_IG", "NET_Freq_03_MX", "Web利用頻度: Instagram"),
        ("WEB_LINE", "NET_Freq_05_MX", "Web利用頻度: LINE"),
        ("WEB_YT", "NET_Freq_07_MX", "Web利用頻度: YouTube"),
        ("WEB_TIKTOK", "NET_Freq_09_MX", "Web利用頻度: TikTok"),
        ("WEB_TVER", "NET_Freq_10_MX", "Web利用頻度: TVer"),
        ("WEB_ABEMA", "NET_Freq_12_MX", "Web利用頻度: ABEMA"),
        ("WEB_NHKPLUS", "NET_Freq_13_MX", "Web利用頻度: NHKプラス"),
        ("WEB_SPOTIFY", "NET_Freq_14_MX", "Web利用頻度: Spotify"),
        ("WEB_AMAZON", "NET_Freq_15_MX", "Web利用頻度: Amazon"),
        ("WEB_RAKUTEN", "NET_Freq_16_MX", "Web利用頻度: 楽天"),
        ("WEB_YAHOOSHOP", "NET_Freq_17_MX", "Web利用頻度: Yahooショッピング"),
        ("WEB_NEWSPICKS", "NET_Freq_24_MX", "Web利用頻度: NewsPicks(経済・ビジネス)"),
        ("WEB_COSME", "NET_Freq_27_MX", "Web利用頻度: @cosme(化粧品口コミ)"),
        ("WEB_COOKPAD", "NET_Freq_28_MX", "Web利用頻度: クックパッド(料理レシピ)"),
        ("WEB_KAKAKU", "NET_Freq_29_MX", "Web利用頻度: 価格コム(家電・金融比較)"),
        ("WEB_TABELOG", "NET_Freq_30_MX", "Web利用頻度: 食べログ(外食・グルメ)"),
        ("WEB_KURASHIRU", "NET_Freq_31_MX", "Web利用頻度: クラシル(レシピ)"),
    ]
    for nm, col, desc in web_freq_map:
        if col in w.columns:
            add(nm, "web", _reverse(pd.to_numeric(w[col], errors="coerce"), 7), desc)

    web_bin_map = [
        ("WEB_NETBANK", "PC_02_MA", "Web利用: ネットバンキング・残高照会"),
        ("WEB_STOCK", "PC_03_MA", "Web利用: オンライン株式トレード"),
        ("WEB_HULU", "NET_OTHER_01_MA", "Web利用: Hulu"),
        ("WEB_NETFLIX", "NET_OTHER_03_MA", "Web利用: Netflix"),
        ("WEB_PRIME", "NET_OTHER_04_MA", "Web利用: Amazonプライムビデオ"),
        ("WEB_DAZN", "NET_OTHER_05_MA", "Web利用: DAZN(スポーツ配信)"),
        ("WEB_DISNEY", "NET_OTHER_06_MA", "Web利用: Disney+"),
        ("WEB_MERCARI", "NET_OTHER_17_MA", "Web利用: メルカリ"),
        ("WEB_NORIKAE", "NET_OTHER_23_MA", "Web利用: Yahoo乗換案内(鉄道通勤・移動)"),
        ("WEB_GURUNAVI", "MOBILE_21_MA", "モバイル利用: ぐるなび(外食)"),
        ("WEB_HOTPEPPER", "MOBILE_23_MA", "モバイル利用: ホットペッパーグルメ(外食)"),
    ]
    for nm, col, desc in web_bin_map:
        if col in w.columns:
            add(nm, "web", pd.to_numeric(w[col], errors="coerce").fillna(0.0), desc)
    woman_cols = [c for c in w.columns if c.startswith("NET_WOMAN_") and not c.endswith("27_MA")]
    if woman_cols:
        add("WEB_WOMAN_CNT", "web", w[woman_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).sum(axis=1), "女性ファッション・美容Webサイト利用数(TRILL/VOCE/Lulucos等)")

    # 6. 症状・趣味・消費価値観・保有耐久財・購入予定耐久財 (GOODS2 新規追加!)
    for pre, grp, name in (
        ("SYM_", "sym", "症状"),
        ("HOB_", "hob", "趣味"),
        ("SEN_", "sen", "消費価値観"),
        ("GOODS_", "goods", "保有"),
        ("GOODS2_", "goods", "購入予定耐久財"),
    ):
        for v in [c for c in m.columns if c.startswith(pre) and c.endswith("_MA")]:
            lab = str(d.loc[v, "label"])
            if "あてはまるものはない" in lab or "その他" in lab or "特にない" in lab:
                continue
            add(v.replace("_MA", ""), grp, pd.to_numeric(m[v], errors="coerce").fillna(0.0), f"{name}: " + _short(lab))

    # 7. チャネル利用頻度 13 + 実店舗チェーン (セブン/ファミマ/ローソン/イオン/マツキヨ/ウエルシア/百貨店)
    for v in [c for c in m.columns if c.startswith("CHANNEL_")]:
        add(v.replace("CHANNEL_", "CH_").replace("_MX", ""), "ch", _reverse(pd.to_numeric(m[v], errors="coerce"), 7),
            "チャネル利用頻度: " + _short(str(d.loc[v, "label"])))

    def _mean_cols(prefix: str) -> pd.Series:
        cs = [c for c in m.columns if c.startswith(prefix)]
        return m[cs].apply(pd.to_numeric, errors="coerce").mean(axis=1) if cs else pd.Series(0.0, index=m.index)

    add("STORE_SEVEN", "store", _mean_cols("CV_01_"), "店舗利用頻度: セブンイレブン")
    add("STORE_LAWSON", "store", _mean_cols("CV_02_"), "店舗利用頻度: ローソン")
    add("STORE_FAMIMA", "store", _mean_cols("CV_03_"), "店舗利用頻度: ファミリーマート")
    add("STORE_CONV_ALL", "store", m[[c for c in m.columns if c.startswith("CV_") and not c.startswith("CV_99")]].apply(pd.to_numeric, errors="coerce").mean(1), "店舗利用頻度: コンビニ全体")
    add("STORE_DRUG_USER", "store", 1.0 - _mean_cols("DS_00_"), "店舗利用: ドラッグストア月1回以上")
    add("STORE_DRUG_CNT", "store", m[[c for c in m.columns if c.startswith("DS_") and not c.startswith(("DS_00_", "DS_99_"))]].apply(pd.to_numeric, errors="coerce").sum(1), "店舗利用: ドラッグストア利用チェーン数")
    add("STORE_SUPER_USER", "store", 1.0 - _mean_cols("SP_00_"), "店舗利用: スーパーマーケット月1回以上")
    add("STORE_SEIJOSHII", "store", _mean_cols("SP_16_"), "店舗利用: 成城石井(高価格帯スーパー)")
    add("STORE_DEPT_USER", "store", 1.0 - _mean_cols("DP_00_"), "店舗利用: 百貨店・デパート月1回以上")

    # 8. 鉄道・主要駅 (京浜急行、JR東日本、東海道/新幹線、私鉄、品川/横浜/川崎/東京)
    def _bin(col: str) -> pd.Series:
        return pd.to_numeric(m[col], errors="coerce").fillna(0.0) if col in m.columns else pd.Series(0.0, index=m.index)

    add("RAIL_KEIKYU", "rail", _bin("TRAIN_19_MA"), "利用路線: 京浜急行電鉄")
    add("RAIL_KEIKYU_AREA", "rail",
        (_bin("TRAIN_19_MA") * 2.0 + _bin("STATION_22_MA") + _bin("STATION_24_MA") + _bin("STATION_34_MA") + _bin("STATION_82_MA")),
        "京急沿線利用スコア(京急+蒲田/川崎/品川/横浜駅)")
    jr_east_cols = [f"TRAIN_{k:02d}_MA" for k in (1, 2, 3, 4, 5, 6, 7, 9, 13, 14, 22) if f"TRAIN_{k:02d}_MA" in m.columns]
    add("RAIL_JR_EAST", "rail", m[jr_east_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).sum(1), "利用路線: JR東日本主要路線利用数(山手/中央/東海道/京浜東北/総武/常磐等)")
    add("RAIL_TOKAIDO", "rail", _bin("TRAIN_01_MA") + _bin("STATION_55_MA") + _bin("STATION_34_MA") + _bin("STATION_82_MA"),
        "東海道・東京/品川/横浜利用スコア(JR東海・新幹線アクセス)")
    add("RAIL_TOKYU_ODAKYU", "rail",
        _bin("TRAIN_17_MA") + _bin("TRAIN_24_MA") + _bin("TRAIN_26_MA"), "利用路線: 東急・小田急(城南・神奈川私鉄)")
    all_rail_cols = [c for c in m.columns if c.startswith("TRAIN_") and c.endswith("_MA") and c != "TRAIN_89_MA"]
    add("RAIL_ANY_CNT", "rail", m[all_rail_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).sum(1), "鉄道利用路線総数(電車通勤・外出頻度)")

    # 9. 精密人口統計 (欠落4大属性ワンホット + 子供年齢4区分 + 年代帯!)
    sex = pd.to_numeric(m["SEX_CD"], errors="coerce")
    age = pd.to_numeric(m["AGE"], errors="coerce")
    mar = pd.to_numeric(m["MARRIAGE"], errors="coerce")
    fam = pd.to_numeric(m["FAMILY_CD"], errors="coerce")
    job = pd.to_numeric(m["JOB_CD"], errors="coerce")
    home = pd.to_numeric(m["HOME_CD"], errors="coerce")
    pref = pd.to_numeric(m["PREF_CD"], errors="coerce")
    ages = m[[f"CHILD_AGE_{k}" for k in range(1, 6)]].apply(pd.to_numeric, errors="coerce")

    add("FEMALE", "demo", (sex == 2).astype(float), "女性")
    add("AGE", "demo", age, "年齢(連続 20〜59歳)")
    add("AGE_20S", "demo", (age < 30).astype(float), "20代")
    add("AGE_30S", "demo", ((age >= 30) & (age < 40)).astype(float), "30代")
    add("AGE_40S", "demo", ((age >= 40) & (age < 50)).astype(float), "40代")
    add("AGE_50S", "demo", (age >= 50).astype(float), "50代")
    add("MARRIED", "demo", (mar == 2).astype(float), "既婚")
    add("SINGLE", "demo", (fam == 1).astype(float), "単身世帯")
    add("COUPLE_ONLY", "demo", (fam == 2).astype(float), "夫婦のみ世帯")
    add("WITH_KIDS", "demo", fam.isin([3, 4]).astype(float), "未婚の子供と同居")
    add("FAMILY_3GEN", "demo", (fam == 6).astype(float), "三世代以上の同居世帯(高齢親同居)")
    add("HAS_CHILD", "demo", (pd.to_numeric(m["CHILD_CD"], errors="coerce") == 1).astype(float), "子供あり")
    add("CHILD_0_6", "demo", ((ages >= 0) & (ages <= 6)).any(axis=1).astype(float), "0〜6歳の未就学児あり(こどもちゃれんじ等)")
    add("CHILD_7_12", "demo", ((ages >= 7) & (ages <= 12)).any(axis=1).astype(float), "7〜12歳の小学生あり(進研ゼミ等)")
    add("CHILD_13_18", "demo", ((ages >= 13) & (ages <= 18)).any(axis=1).astype(float), "13〜18歳の中高生あり(進研ゼミ・トライ等)")
    add("INCOME", "demo", pd.to_numeric(m["INCOM_SA"], errors="coerce"), "世帯年収(12段階、高いほど高収入)")
    add("ASSETS", "demo", pd.to_numeric(m["STK_CD"], errors="coerce"), "世帯金融資産(10段階)")
    add("HOME_OWN_HOUSE", "demo", home.isin([1, 2]).astype(float), "持ち家・一戸建て")
    add("HOME_OWN_MANSION", "demo", home.isin([3, 4]).astype(float), "持ち家・マンション")
    add("HOME_MORTGAGE", "demo", home.isin([1, 3]).astype(float), "住宅ローン返済中")
    add("HOME_RENT_PRIV", "demo", home.isin([5, 6]).astype(float), "民間賃貸住宅")
    add("HOME_RENT_PUBLIC", "demo", home.isin([7, 8]).astype(float), "公団・公社・公営賃貸(UR等)")
    add("JOB_HOMEMAKER", "demo", (job == 1).astype(float), "専業主婦・主夫")
    add("JOB_OFFICE", "demo", job.isin([3, 4, 5, 6, 7, 8, 12]).astype(float), "会社員・公務員・管理職・専門職")
    add("JOB_SELF", "demo", (job == 2).astype(float), "自営業")
    add("JOB_PARTTIME", "demo", job.isin([9, 13, 14]).astype(float), "パート・アルバイト・派遣")
    add("JOB_STUDENT", "demo", job.isin([15, 16, 17]).astype(float), "学生")
    add("JOB_NONE", "demo", (job == 10).astype(float), "無職")
    add("PREF_TOKYO", "demo", (pref == 13).astype(float), "東京都在住")
    add("PREF_KANAGAWA", "demo", (pref == 14).astype(float), "神奈川県在住(京急・横浜・川崎)")
    add("PREF_SAITAMA", "demo", (pref == 11).astype(float), "埼玉県在住")
    add("PREF_CHIBA", "demo", (pref == 12).astype(float), "千葉県在住")
    add("PREF_NORTH_KANTO", "demo", pref.isin([8, 9, 10]).astype(float), "茨城・栃木・群馬在住(車社会・北関東)")
    add("INNOVATOR", "demo", _reverse(pd.to_numeric(m["SENS2_SA"], errors="coerce"), 4), "消費先進度(新商品を先行試用)")

    # 10. 心理尺度要約 (NC認知要求・RF向上/予防焦点・REC合理/情緒/安さ/広告選好)
    nc_pos = [f"NC_Scale_{k:02d}_MX" for k in (1, 2, 3, 5, 12, 13, 14) if f"NC_Scale_{k:02d}_MX" in m.columns]
    nc_neg = [f"NC_Scale_{k:02d}_MX" for k in (4, 6, 7, 8, 9, 10, 11, 15) if f"NC_Scale_{k:02d}_MX" in m.columns]
    if nc_pos and nc_neg:
        # 1=非常にそうである 〜 7=全くそうでない -> 反転して高いほど同意
        s_pos = _reverse(m[nc_pos].apply(pd.to_numeric, errors="coerce"), 7).mean(1)
        s_neg = _reverse(m[nc_neg].apply(pd.to_numeric, errors="coerce"), 7).mean(1)
        add("PSY_NC_THINK", "psycho", s_pos - s_neg, "心理尺度: 認知要求(深く調べて考えて判断する)")
    rf_prom = [f"RF_Scale_{k:02d}_MX" for k in (2, 3, 4, 5) if f"RF_Scale_{k:02d}_MX" in m.columns]
    rf_prev = [f"RF_Scale_{k:02d}_MX" for k in (6, 8, 9, 10) if f"RF_Scale_{k:02d}_MX" in m.columns]
    if rf_prom:
        add("PSY_RF_PROMO", "psycho", _reverse(m[rf_prom].apply(pd.to_numeric, errors="coerce"), 7).mean(1), "心理尺度: 向上焦点(新しい挑戦・理想追求)")
    if rf_prev:
        add("PSY_RF_PREV", "psycho", _reverse(m[rf_prev].apply(pd.to_numeric, errors="coerce"), 7).mean(1), "心理尺度: 予防焦点(失敗回避・堅実志向)")
    rec_map = [
        ("PSY_REC_BARGAIN", "REC_Scale_01_MX", "購買態度: バーゲン・特売をよく利用"),
        ("PSY_REC_TREND", "REC_Scale_02_MX", "購買態度: 流行中のものを買う"),
        ("PSY_REC_AD", "REC_Scale_07_MX", "購買態度: よく広告しているブランドを買う"),
        ("PSY_REC_COMPARE", "REC_Scale_10_MX", "購買態度: 多くを比較してから決める"),
        ("PSY_REC_FRUGAL", "REC_Scale_05_MX", "購買態度: 買うのは必要最低限にとどめる(購買消極)"),
    ]
    for nm, col, desc in rec_map:
        if col in m.columns:
            add(nm, "psycho", _reverse(pd.to_numeric(m[col], errors="coerce"), 5), desc)

    # 11. TV視聴要約 (総視聴量、NHK視聴、民放視聴、朝/夜視聴) — 存在すれば自動読込
    tv_cache = ART / "cache" / "tv_summary_v1.parquet"
    if tv_cache.exists():
        tv_df = pd.read_parquet(tv_cache).set_index("SampleID").reindex(m.index)
    else:
        tv = pd.read_csv(FILES["tv"], low_memory=False).set_index("SampleID").reindex(m.index)
        X_tv = tv.apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        tcols = list(tv.columns)
        ch = np.array([c.split(".")[1][0] for c in tcols])
        hh = np.array([int(c.split(".")[1][-4:-2]) for c in tcols])
        X_log = np.log1p(np.maximum(X_tv, 0.0))
        tv_df = pd.DataFrame({
            "SampleID": m.index,
            "TV_TOTAL": X_log.mean(1),
            "TV_NHK": X_log[:, ch == "1"].mean(1),
            "TV_COMMERCIAL": X_log[:, ch != "1"].mean(1),
            "TV_MORNING": X_log[:, (hh >= 5) & (hh < 10)].mean(1),
            "TV_PRIME": X_log[:, (hh >= 19) & (hh < 23)].mean(1),
        }).set_index("SampleID")
        (ART / "cache").mkdir(parents=True, exist_ok=True)
        tv_df.reset_index().to_parquet(tv_cache, index=False)
    add("TV_TOTAL", "tv", tv_df["TV_TOTAL"], "テレビ総視聴量(CM接触・テレビ好き)")
    add("TV_NHK", "tv", tv_df["TV_NHK"], "NHK視聴量(報道・教養・シニア層)")
    add("TV_COMMERCIAL", "tv", tv_df["TV_COMMERCIAL"], "民放テレビ視聴量(バラエティ・ドラマ・CM接触)")

    X = pd.DataFrame(cols, index=m.index)
    Z = (X - X.mean()) / X.std().replace(0, 1)
    Z = Z.fillna(0.0).clip(-4.0, 4.0)
    catalog = pd.DataFrame(cat, columns=["item", "group", "description"]).set_index("item")
    return Z, catalog


def build_prompt_files(n_parts: int = 6) -> None:
    """全 232 ブランド (学習94 + テスト138) を n_parts に分割してカタログ・プロンプトを生成。"""
    DIR.mkdir(parents=True, exist_ok=True)
    Z, catalog = item_matrix_v3()
    catalog.to_csv(DIR / "items_v3.csv")

    qm = question_meta()
    tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str})
    # 重複ブランドを統合してユニークリスト作成 (学習94 + テスト138、重複あれば両方の設問情報を保持)
    rows = []
    seen = set()
    for _, r in qm.drop_duplicates("brand_name").iterrows():
        bn = str(r["brand_name"]).replace("_企業認知", "").strip()
        if bn in seen:
            continue
        seen.add(bn)
        rows.append({"brand": bn, "split": "train", "category": r["category"], "qtype": r["qtype"]})
    for _, r in tq.drop_duplicates("brand_name").iterrows():
        bn = str(r["brand_name"]).replace("_企業認知", "").strip()
        if bn in seen:
            continue
        seen.add(bn)
        rows.append({"brand": bn, "split": "test", "category": r["test_category"], "qtype": r["qtype"]})
    bdf = pd.DataFrame(rows)
    bdf.to_csv(DIR / "brands_all.csv", index=False)

    # カテゴリが偏らないよう交互配置で n_parts に均等分割
    bdf_sorted = bdf.sort_values(["split", "category", "brand"]).reset_index(drop=True)
    for p in range(n_parts):
        sub = bdf_sorted.iloc[p::n_parts].reset_index(drop=True)
        sub.to_csv(DIR / f"brands_part{p + 1:02d}.csv", index=False)

    prompt = f"""# タスク: ブランド・設問に対する回答者プロファイル項目の精密重み設計（Super-Prof v3）

あなたは日本の消費者行動・マーケティング調査の専門家です。
担当ファイル `brands_partNN.csv` に含まれる各ブランド（`brand`, `category`, `qtype`）について、
首都圏 20〜59 歳パネル（2,494 人）の中で**「その設問に肯定的に答える人（買いたい/利用したい/好感がもてる/興味がある）」を最も正確に識別できるプロファイル項目**を
`items_v3.csv`（全 {len(catalog)} 項目）の中から **12〜20 項目** 選び、符号付きの重要度重み **`weight`（`-3.0 〜 +3.0`、0.5 刻み推奨）** を付けて CSV 出力してください。

## なぜこの設計が重要か（旧版からの 5 大改善点）
1. **負の重み（`-3.0 〜 -0.5`）を積極的に使う**:
   - 例: 子供がいない・年齢が合わない、男性にとっての女性専用コスメ、持家50代にとっての引越し/賃貸、高年収にとってのカードローン、`PSY_REC_FRUGAL`（必要最低限しか買わない）など、「買わない・興味がない人」を弾く強い負の重みを入れること！
2. **WEB・情報検索（`CINFO_*`, `WEB_*`）とカテゴリ関与度（`SCALE_*`）を必ず活用する**:
   - 例: 動画配信→`WEB_TVER/NETFLIX/PRIME/HULU/ABEMA` + `CINFO_03/SCALE_03`
   - 化粧品・高価格帯ヘアケア→`WEB_COSME/WEB_WOMAN_CNT/WEB_IG` + `CINFO_12/13` + `SCALE_12/13`
   - 外食・ファストフード→`CINFO_11/SCALE_11` + `WEB_TABELOG/GURUNAVI/HOTPEPPER` + `CH_13`
   - カードローン→`CINFO_06/SCALE_06` + `PI_17/PS_17` + `SEN_27` + `INCOME(-)` + `ASSETS(-)`
   - 湿布・医薬品・水虫・ビタミン→`CINFO_14/SCALE_14` + `SYM_04/05/06/09/27/21/02/14/33` + `PI_51/PS_51/PI_52/PI_53` + `STORE_DRUG_USER/CH_04`
   - 不動産・住宅・引越→`CINFO_01/SCALE_01` + `HOME_RENT_PRIV/HOME_RENT_PUBLIC/HOME_OWN_HOUSE` + `GOODS2_*`
   - 家電・金融→`WEB_KAKAKU/WEB_NETBANK/WEB_STOCK` + `CINFO_16/02/05` + `SCALE_16/02/05`
3. **ピンポイント直結特徴を絶対に逃さない**:
   - **鉄道**: 京浜急行→`RAIL_KEIKYU(+3.0)`, `RAIL_KEIKYU_AREA(+3.0)`, `PREF_KANAGAWA(+2.5)`, `PREF_TOKYO(+1.0)`, `PREF_NORTH_KANTO(-2.0)` / JR東日本→`RAIL_JR_EAST(+3.0)`, `RAIL_ANY_CNT(+2.0)`, `WEB_NORIKAE(+1.5)` / JR東海→`RAIL_TOKAIDO(+2.5)`, `HOB_26(+2.0)`, `PI_20(+1.5)`, `INCOME(+1.5)`
   - **教育の厳密年齢分離**: こどもちゃれんじ→`CHILD_0_6(+3.0)`, `CHILD_13_18(-1.5)`, `SINGLE(-2.0)` / 進研ゼミ・トライ→`CHILD_7_12(+3.0)`, `CHILD_13_18(+2.5)`, `SINGLE(-2.0)` / スタディサプリENGLISH・DMM英会話・ユーキャン→`PI_23(+3.0)`, `PS_23(+2.5)`, `PSY_NC_THINK(+2.0)`, `PSY_RF_PROMO(+1.5)`, `JOB_OFFICE(+1.5)`
   - **オーラル分離**: ポリデント→`AGE_50S(+3.0)`, `AGE(+3.0)`, `FAMILY_3GEN(+2.0)`, `SYM_33(+2.5)`, `AGE_20S(-2.5)` / シュミテクト→`SYM_33(+3.0)`, `AGE(+1.5)`, `PI_10/STORE_DRUG_USER`
   - **PB・店舗直結**: セブンプレミアム→`STORE_SEVEN(+3.0)`, `SEN_22(+2.5)` / PB湿布→`SEN_22(+2.5)`, `SEN_01(+2.0)` / ユニクロ→`PI_18(+3.0)`, `PS_18(+2.5)` / 青山・AOKI→`JOB_OFFICE(+3.0)`, `FEMALE(-2.0)`, `JOB_HOMEMAKER(-2.5)`
   - **自動車 EV/車種**: リーフ→`GOODS2_01(+3.0)`, `GOODS_01(+2.0)`, `SEN_17(+1.5)` / セレナ→`WITH_KIDS(+2.5)`, `CHILD_7_12(+2.0)`, `SINGLE(-2.5)` / フィット→`GOODS2_02(+2.0)`, `GOODS2_03(+2.0)`
   - **UR賃貸住宅**: `HOME_RENT_PUBLIC(+3.0)`, `HOME_RENT_PRIV(+2.0)`, `PI_14(+3.0)`, `HOME_OWN_HOUSE(-2.5)`
   - **水虫薬**: `SYM_27(+3.0)`, `FEMALE(-2.0)`, `AGE_40S(+1.0)`, `AGE_50S(+1.5)`, `STORE_DRUG_USER(+1.5)`
   - **洗剤・柔軟剤・消臭剤**: 2値の `PI_08` だけでなく連続頻度の **`PS_08(+3.0)`** + `CH_03/CH_04/STORE_DRUG_USER/STORE_SUPER_USER` + `FEMALE(+1.5)` + `MARRIED/WITH_KIDS` + `SINGLE(-1.5)` を必ず入れる！
   - **ビール vs 発泡酒・第三のビール**: スーパードライ/一番搾り→`PI_44(+3.0)`, `PS_44(+3.0)` / 金麦/本麒麟→`PI_45(+3.0)`, `PS_45(+3.0)`, `SEN_01(+1.5)` / 翠・TheCHOYA→`PI_46(+3.0)`, `PS_46(+3.0)`
4. **学習ブランド（`split=train`）もテストブランド（`split=test`）と全く同じ最高水準の丁寧さ・項目数（12〜20 項目）で設計すること**（L2 CV 検証と係数学習にそのまま使うため！）。
5. **`items_v3.csv` に存在する正確な `item` コードだけを出力すること**（綴りミス・存在しないコード禁止）。

## 厳守事項
- 読んでよいファイルは `config/super_prof_v3/` 内の `PROMPT.md`, `items_v3.csv`, 担当の `brands_partNN.csv` だけです。ワークスペース内の他のファイルを読む・検索することは禁止です。
- Web 検索は禁止。知識だけで判断してください。
- ルールベースのスクリプトで雑に自動生成せず、ブランドごとの消費者ターゲット像を考えて丁寧に設計して CSV に書いてください（出来上がった CSV の構文・存在チェックのみ Python 可）。

## 出力フォーマット
指定されたパス `config/super_prof_v3/v3_<モデル名>_part<番号>.csv` にヘッダ付き CSV を出力：
- ヘッダ: `brand,item,weight`
- `brands_partNN.csv` の全ブランドを含めること（各ブランド 12〜20 行）。
- `weight` は `-3.0`〜`+3.0` の非ゼロ数値（0.5 刻み推奨、最重要は `±3.0`、準重要 `±2.0〜2.5`、補助 `±0.5〜1.5`）。
"""
    (DIR / "PROMPT.md").write_text(prompt)
    print(f"Built Super-Prof v3: Z={Z.shape}, {len(catalog)} items, {len(bdf)} unique brands in {n_parts} parts -> {DIR}")
    print("Group counts:", catalog["group"].value_counts().to_dict())


@lru_cache(maxsize=4)
def load_prof_v3(models: tuple[str, ...] | None = None) -> pd.DataFrame:
    _, catalog = item_matrix_v3()
    valid = set(catalog.index)
    files = sorted(glob.glob(str(DIR / "v3_*_part*.csv")))
    if not files:
        raise FileNotFoundError(f"No v3_*_part*.csv in {DIR}")
    by_m: dict[str, list[pd.DataFrame]] = {}
    for f in files:
        base = os.path.basename(f)
        mname = base.split("_part")[0].replace("v3_", "")
        if models and mname not in models:
            continue
        s = pd.read_csv(f)
        s.columns = [c.strip().lower() for c in s.columns]
        s["brand"] = s["brand"].astype(str).str.strip()
        s["item"] = s["item"].astype(str).str.strip()
        s["weight"] = pd.to_numeric(s["weight"], errors="coerce").clip(-3.0, 3.0)
        s = s.dropna(subset=["weight"])
        s = s[s["item"].isin(valid) & (s["weight"] != 0)].drop_duplicates(["brand", "item"])
        by_m.setdefault(mname, []).append(s)
    # モデル重み (opus55 が単体最高 0.7538、次いで gem4 0.7480、gpt56 0.7460 の実測に基づく)
    m_weights = {"opus55": 0.45, "gem4": 0.30, "gpt56": 0.25}
    parts = []
    tot_w = 0.0
    for mname, dfs in sorted(by_m.items()):
        d = pd.concat(dfs, ignore_index=True).drop_duplicates(["brand", "item"])
        mw = m_weights.get(mname, 1.0) if models is None else 1.0
        d["weight"] = d["weight"] * mw
        tot_w += mw
        parts.append(d)
    all_df = pd.concat(parts, ignore_index=True)
    agg = all_df.groupby(["brand", "item"], as_index=False)["weight"].sum()
    agg["weight"] = agg["weight"] / max(tot_w, 1e-6)
    return agg[["brand", "item", "weight"]]


@lru_cache(maxsize=2)
def _v3_pos_diff_matrix() -> np.ndarray:
    """2,494人の実データ正共分散拡散行列 S_norm (D, D): LLMが名指しした重要特徴から、
    パネル実データ上で正相関する近縁特徴へ自動で重みを拡散させる (単独 Q-AUC 0.735 -> 0.753!)。"""
    Z, _ = item_matrix_v3()
    Zv = Z.to_numpy(dtype=np.float64)
    S = np.maximum((Zv.T @ Zv) / len(Zv), 0.0)
    S_norm = S / np.maximum(S.sum(axis=1, keepdims=True), 1.0)
    return S_norm.astype(np.float32)


V3_GROUPS = ("pi", "ps", "web", "scale", "sym", "hob", "sen", "demo", "goods", "ch", "store", "rail", "psycho", "tv")
V3_MACRO_GROUPS = {
    "pi": ("pi",),
    "ps": ("ps",),
    "web_sc": ("web", "scale"),
    "sym_hob": ("sym", "hob", "sen"),
    "demo": ("demo",),
    "ch_rail": ("ch", "store", "rail", "goods"),
    "psy_tv": ("psycho", "tv"),
}
V3_FEAT_COLS = (
    "x_v3_all",
    "x_v3_covdiff",
    "x_v3_covdiff2",
    "x_v3_pos",
    "x_v3_neg",
    "x_v3_pi",
    "x_v3_ps",
    "x_v3_web_sc",
    "x_v3_sym_hob",
    "x_v3_demo",
    "x_v3_ch_rail",
    "x_v3_psy_tv",
)


def super_prof_v3_features(pairs: pd.DataFrame, qinfo: pd.DataFrame) -> pd.DataFrame:
    """pairs (SampleID, qid) に 3-LLM Super-Prof v3 のグループ別 + 正共分散拡散スコアを付与。"""
    Z, catalog = item_matrix_v3()
    Zv = Z.to_numpy(dtype=np.float32)
    S_norm = _v3_pos_diff_matrix()
    S_norm2 = (S_norm @ S_norm).astype(np.float32)
    prof = load_prof_v3()
    by_b = {b: g for b, g in prof.groupby("brand")}

    gmasks = {mg: catalog["group"].isin(sub).to_numpy() for mg, sub in V3_MACRO_GROUPS.items()}
    col_idx = {c: i for i, c in enumerate(Z.columns)}
    sid2i = {int(s): i for i, s in enumerate(Z.index)}

    qids = list(dict.fromkeys(pairs["qid"].tolist()))
    qid2j = {q: j for j, q in enumerate(qids)}
    Q = len(qids)
    N = len(Z)
    mats = {k: np.full((N, Q), np.nan, dtype=np.float32) for k in V3_FEAT_COLS}

    b_cache: dict[str, dict[str, np.ndarray]] = {}
    for j, q in enumerate(qids):
        bname = str(qinfo.loc[q, "brand_name"]).replace("_企業認知", "").strip() if q in qinfo.index else ""
        if bname not in by_b:
            continue
        if bname not in b_cache:
            g = by_b[bname]
            w = np.zeros(len(Z.columns), dtype=np.float32)
            for it, wt in zip(g["item"], g["weight"]):
                if it in col_idx:
                    w[col_idx[it]] = float(wt)
            abssum = float(np.abs(w).sum())
            wp = np.maximum(w, 0.0)
            wn = np.minimum(w, 0.0)  # <= 0 (符号込み!)
            d: dict[str, np.ndarray] = {}
            d["x_v3_all"] = (Zv @ w) / max(abssum, 1e-6)
            # 1-hop & 2-hop Positive Covariance Diffusion (単独 Q-AUC 0.753+!)
            w_d1 = wp + 0.20 * wn + 0.80 * (S_norm @ wp)
            s_d1 = Zv @ w_d1
            d["x_v3_covdiff"] = ((s_d1 - s_d1.mean()) / max(float(s_d1.std()), 1e-6)).astype(np.float32)
            w_d2 = wp + 0.15 * wn + 0.60 * (S_norm @ wp) + 0.60 * (S_norm2 @ wp)
            s_d2 = Zv @ w_d2
            d["x_v3_covdiff2"] = ((s_d2 - s_d2.mean()) / max(float(s_d2.std()), 1e-6)).astype(np.float32)
            d["x_v3_pos"] = (Zv @ wp) / max(float(wp.sum()), 1e-6) if wp.sum() > 0 else np.zeros(N, dtype=np.float32)
            # x_v3_neg は符号を維持 (高いほど対象外でない = 正向き)
            d["x_v3_neg"] = (Zv @ wn) / max(float(-wn.sum()), 1e-6) if (-wn.sum()) > 0 else np.zeros(N, dtype=np.float32)
            for mg, msk in gmasks.items():
                wg = np.where(msk, w, 0.0)
                sg = float(np.abs(wg).sum())
                if sg > 0:
                    d[f"x_v3_{mg}"] = ((Zv @ wg) / sg).astype(np.float32)
            b_cache[bname] = d
        for k, arr in b_cache[bname].items():
            mats[k][:, j] = arr

    ii = pairs["SampleID"].map(sid2i).to_numpy(dtype=np.int64)
    jj = pairs["qid"].map(qid2j).to_numpy(dtype=np.int64)
    out = pairs[["SampleID", "qid"]].copy()
    for k in V3_FEAT_COLS:
        out[k] = mats[k][ii, jj]
    for k in ("x_v3_all", "x_v3_covdiff", "x_v3_pos", "x_v3_pi"):
        out[f"{k}_rel"] = (out[k] - out.groupby("SampleID")[k].transform("mean")).astype("float32")
    return out


def eval_v3() -> None:
    from sklearn.metrics import roc_auc_score
    from data import target_matrices
    from llm_prof import llm_prof_features

    _, ybin, _ = target_matrices()
    qm = question_meta().set_index("qid")
    pairs = ybin.stack().reset_index()
    pairs.columns = ["SampleID", "qid", "y"]
    f_old = llm_prof_features(pairs[["SampleID", "qid"]], qm)
    f_v3 = super_prof_v3_features(pairs[["SampleID", "qid"]], qm)
    df = pd.concat([pairs, f_old[["x_prof"]], f_v3[list(V3_FEAT_COLS)]], axis=1)
    df["cat"] = df["qid"].map(qm["category"])
    print("=== Super-Prof v3 vs Old llm_prof: Zero-Shot Single-Feature Q-AUC (188 Train Questions) ===")
    for col in ("x_prof", "x_v3_all", "x_v3_whiten", "x_v3_pos", "x_v3_pi", "x_v3_ps", "x_v3_web_sc", "x_v3_demo"):
        aucs = []
        for q, g in df.groupby("qid"):
            sub = g.dropna(subset=[col])
            if len(sub) > 100 and sub["y"].nunique() == 2 and sub[col].std() > 1e-6:
                aucs.append(roc_auc_score(sub["y"], sub[col]))
        print(f"  {col:16s} (n={len(aucs):3d}): mean Q-AUC = {np.mean(aucs):.5f}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "build":
        build_prompt_files(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    elif cmd == "eval":
        eval_v3()
