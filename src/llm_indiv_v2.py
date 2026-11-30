"""Phase 4: バグ完全修正 + WEB/CAT_INFO/路線/EV/店舗収録 + 精密 41 カテゴリ版 LLM 個票補完 (config/llm_indiv_v2/)。

旧 llm_indiv.py からの 3 大改善:
1. SENS2_SA の向き反転バグ (1=イノベーター <-> 4=無関心) と PS_CAT 2値項目 (07..12) の
   「買わないが週1回以上買うに化けるバグ」を full_profile_v1 の厳密定義で完全修正。
2. 旧カードに無かった WEB 538 列 (CAT_INFO 16カテゴリ検索, Amazon/楽天/@cosme/食べログ/LIPS/ネットバンク等),
   TRAIN 利用路線 (京急/JR東日本等), GOODS2 購入予定耐久財 (EV/HV等), 実店舗 (セブン/マツキヨ等) を凝縮追加。
3. 異質ブランドが混在していた 5 カテゴリ (education / oral_care / railway / beverage / housing) を
   サブカテゴリ分離して 41 列化 (学習 16 + テスト精密 25)。

使い方:
  python3 src/llm_indiv_v2.py build 60   # 60人×42パート (全2,494人) の respondents_partNN.csv, targets.csv, PROMPT.md 生成
  python3 src/llm_indiv_v2.py eval       # 学習16カテゴリでの Q-AUC / L2 相関検証
"""
from __future__ import annotations

import glob
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

from data import CFG, load_defn, load_main, load_table, question_meta
from full_profile import load_full_profile

DIR = CFG / "llm_indiv_v2"

TARGETS_V2 = [
    # --- テスト未知カテゴリ精密分離 (25) ---
    ("antifungal", "水虫薬(市販)", "今後買いたいと思うか", "ブテナロック、ダマリン、エクシブ、ピロエース", None),
    ("apparel_casual", "ファストファッション", "今後行きたいと思うか", "ユニクロ", None),
    ("apparel_suit", "スーツ・紳士服量販店", "今後行きたいと思うか", "洋服の青山、AOKI", None),
    ("blood_donation", "献血", "今後してみたいと思うか", "献血(日本赤十字社)", None),
    ("deodorizer", "消臭芳香剤", "今後買いたいと思うか", "ファブリーズ、リセッシュ、消臭力、消臭元", None),
    ("edu_kids06", "幼児向け通信教育(0-6歳)", "今後利用したいと思うか", "こどもちゃれんじ", None),
    ("edu_school", "小中高向け通信教育・家庭教師", "今後利用したいと思うか", "進研ゼミ、家庭教師のトライ", None),
    ("edu_adult", "成人向け英語・資格学習", "今後利用したいと思うか", "スタディサプリENGLISH、DMM英会話、ユーキャン", None),
    ("fabric_softener", "衣料用柔軟剤", "今後買いたいと思うか", "レノア、ハミング、ソフラン", None),
    ("fast_food", "ファストフード", "今後利用したいと思うか", "マクドナルド、モスバーガー、ケンタッキー", None),
    ("haircare", "高価格帯ヘアケア・シャンプー", "今後買いたいと思うか", "＋tmr、プリュスオー、THE ANSWER", None),
    ("housing_builder", "注文住宅ハウスメーカー", "興味があるか", "積水ハウス、ダイワハウス、住友林業、一条工務店", None),
    ("laundry", "洗濯用洗剤", "今後買いたいと思うか", "アタック、アリエール、トップ、ボールド", None),
    ("loan", "カードローン・消費者金融", "お金不足時に借入利用したいか", "アコム、プロミス、レイク、SMBCモビット", None),
    ("moving", "引越しサービス", "今後利用したいと思うか", "サカイ、アート、アリさんマーク、日通", None),
    ("denture_care", "入れ歯洗浄剤", "今後買いたいと思うか", "ポリデント", None),
    ("sensitive_teeth", "知覚過敏・歯周病ケア歯磨き", "今後買いたいと思うか", "シュミテクト", None),
    ("otc_vitamin", "市販ビタミン剤・しみ内服薬", "今後買いたいと思うか", "アリナミンEXプラス、ハイチオールC、トランシーノEX、チョコラBB", None),
    ("rail_keikyu", "京浜急行電鉄(私鉄・神奈川/品川)", "好感がもてるか", "京浜急行電鉄", None),
    ("rail_jr", "JR東日本・JR東海", "好感がもてるか", "東日本旅客鉄道、東海旅客鉄道", None),
    ("restaurant", "ファミレス・チェーン外食", "今後利用したいと思うか", "ガスト、サイゼリヤ、丸亀製麺", None),
    ("topical_analgesic", "湿布薬・鎮痛消炎テープ", "今後買いたいと思うか", "サロンパス、フェイタス、ボルタレンEX、ロイヒつぼ膏", None),
    ("travel", "旅行・ホテル予約サイト", "今後利用したいと思うか", "トラベルコ、エクスペディア、ホテルズドットコム、トリバゴ", None),
    ("beer_liquor", "ビール・チューハイ・酒類", "今後買いたいと思うか", "スーパードライ、一番搾り、翠ジン、TheCHOYA", None),
    ("coffee_bev", "缶・ペットボトルコーヒー", "今後買いたいと思うか", "ボス、ジョージア、ワンダ、FIRE、COSTA", None),
    # --- 学習側カテゴリ (16、L2検証用 + テスト既知カテゴリ対応) ---
    ("appliance", "家電メーカー・洗濯機等", "好感がもてる/買いたいか", "パナソニック、日立、アイリスオーヤマ、シャープ", "appliance"),
    ("bank", "銀行口座・金融機関", "利用したい/好感がもてるか", "三菱UFJ、三井住友、みずほ、りそな、楽天銀行", "bank"),
    ("beauty", "化粧品・スキンケア・美白マスク", "今後買いたいと思うか", "資生堂、コーセー、エリクシール、クリアターン、美容サプリ", "beauty"),
    ("beverage", "清涼飲料(お茶・水・炭酸・乳酸菌)", "今後買いたいと思うか", "十六茶、天然水、炭酸水、午後の紅茶、ヤクルト、カルピス", "beverage"),
    ("biz_tool", "ビジネス向けITツール", "利用したい/好感がもてるか", "Microsoft Teams、LINE WORKS、Webex、クラウド会計", "biz_tool"),
    ("car_insurance", "自動車保険", "加入したい/好感がもてるか", "ソニー損保、アクサダイレクト、SOMPOダイレクト", "car_insurance"),
    ("car_maker", "自動車メーカー", "車購入時に興味があるか", "トヨタ、ホンダ、日産、スズキ、スバル", "car_maker"),
    ("car_model", "特定の乗用車車種(軽/EV/ミニバン)", "次に買うときに興味があるか", "N-BOX、フィット、リーフ、セレナ、タント", "car_model"),
    ("delivery", "フードデリバリー・宅配サービス", "利用したいと思うか", "Uber Eats、出前館、menu", "delivery"),
    ("housing_info", "住宅・賃貸情報ポータル", "利用したいと思うか", "SUUMO、LIFULL HOME'S、いい部屋ネット", "housing_info"),
    ("job", "求人・アルバイト・転職サイト", "利用したいと思うか", "インディード、タウンワーク、マイナビバイト", "job"),
    ("life_insurance", "生命保険・医療保険", "好感がもてる/加入したいか", "アフラック、第一生命、日本生命、住友生命", "life_insurance"),
    ("payment", "キャッシュレス決済・電子マネー", "利用したいと思うか", "PayPay、d払い、au PAY", "payment"),
    ("real_estate", "不動産会社・分譲デベロッパー", "好感がもてるか", "三井不動産、住友不動産、野村不動産、東急不動産", "real_estate"),
    ("telecom", "携帯キャリア・格安スマホ", "契約・利用したいと思うか", "ahamo、UQモバイル、楽天モバイル、ワイモバイル", "telecom"),
    ("video", "動画配信サービス(VOD)", "利用したいと思うか", "Netflix、Amazonプライム、Hulu、ABEMA、U-NEXT", "video"),
]
KEYS_V2 = [t[0] for t in TARGETS_V2]

# テスト設問の (brand_name または test_category) -> V2 key 精密マッピング
BRAND_OVERRIDE_V2 = {
    "ユニクロ": "apparel_casual",
    "洋服の青山": "apparel_suit",
    "AOKI": "apparel_suit",
    "こどもちゃれんじ": "edu_kids06",
    "進研ゼミ": "edu_school",
    "家庭教師のトライ": "edu_school",
    "スタディサプリENGLISH": "edu_adult",
    "DMM英会話": "edu_adult",
    "ユーキャン": "edu_adult",
    "ポリデント": "denture_care",
    "シュミテクト": "sensitive_teeth",
    "京浜急行電鉄": "rail_keikyu",
    "東日本旅客鉄道": "rail_jr",
    "東海旅客鉄道": "rail_jr",
    "UR賃貸住宅": "housing_info",
    "三井のリハウス": "real_estate",
    "プラウド": "real_estate",
    "ヘーベルハウス": "housing_builder",
}
TEST_CAT_MAP_V2 = {
    "barley_tea": "beverage", "black_tea": "beverage", "calpis": "beverage",
    "carbonated": "beverage", "green_tea": "beverage", "juice": "beverage",
    "lactic": "beverage", "sparkling_water": "beverage", "water": "beverage",
    "beer": "beer_liquor", "liquor": "beer_liquor", "coffee": "coffee_bev",
    "beauty_supplement": "beauty", "housing": "housing_builder",
    "apparel": "apparel_suit", "education": "edu_school",
    "oral_care": "sensitive_teeth", "railway": "rail_jr",
}

CATINFO_NAMES = {
    1: "不動産", 2: "保険", 3: "動画配信", 4: "求人", 5: "電子マネー", 6: "カードローン",
    7: "航空", 8: "飲料", 9: "お菓子", 10: "健康食品", 11: "外食チェーン",
    12: "化粧品", 13: "ヘアケア", 14: "医薬品", 15: "車オプション", 16: "家電",
}
WEB_HI_COLS = [
    ("NET_Freq_03_MX", "Instagram"), ("NET_Freq_07_MX", "YouTube"), ("NET_Freq_09_MX", "TikTok"),
    ("NET_Freq_10_MX", "TVer"), ("NET_Freq_12_MX", "ABEMA"), ("NET_Freq_15_MX", "Amazon"),
    ("NET_Freq_16_MX", "楽天"), ("NET_Freq_17_MX", "Yahooショッピング"),
    ("NET_Freq_27_MX", "@cosme"), ("NET_Freq_29_MX", "価格コム"), ("NET_Freq_30_MX", "食べログ"),
]
WEB_BIN_COLS = [
    ("PC_02_MA", "ネット銀行"), ("PC_03_MA", "オンライン株"),
    ("NET_OTHER_01_MA", "Hulu"), ("NET_OTHER_03_MA", "Netflix"), ("NET_OTHER_04_MA", "Amazonプライムビデオ"),
    ("NET_OTHER_06_MA", "Disney+"), ("NET_OTHER_17_MA", "メルカリ"), ("NET_OTHER_23_MA", "乗換案内"),
    ("MOBILE_21_MA", "ぐるなび"), ("MOBILE_23_MA", "ホットペッパーグルメ"),
]


def _list(names: list[str], limit: int = 12) -> str:
    return "、".join(names[:limit]) if names else "なし"


def build_cards_v2() -> pd.DataFrame:
    """バグ完全修正＋WEB/CAT_INFO/路線/EV/店舗収録の回答者カードを生成。"""
    from llm_indiv import SHORT, _income, _label

    sids, X01, _, pmeta = load_full_profile()
    col2i = {c: i for i, c in enumerate(pmeta["col"])}
    m = load_main().set_index("SampleID").reindex(sids)
    w = load_table("web").set_index("SampleID").reindex(sids)
    d = load_defn("メインデータ").set_index("var")

    # ラベル辞書 (SYM/HOB/SEN/GOODS/GOODS2/TRAIN)
    lbl = dict(zip(pmeta["col"], pmeta["label"]))

    def short_lbl(c: str) -> str:
        s = lbl.get(c, c)
        if "（" in s and "）" in s:
            return s.split("（", 1)[1].rsplit("）", 1)[0]
        return s

    sym_cols = [c for c in pmeta["col"] if c.startswith("SYM_")]
    hob_cols = [c for c in pmeta["col"] if c.startswith("HOB_")]
    sen_cols = [c for c in pmeta["col"] if c.startswith("SEN_")]
    goods_cols = [c for c in pmeta["col"] if c.startswith("GOODS_")]
    goods2_cols = [c for c in pmeta["col"] if c.startswith("GOODS2_")]
    train_cols = [c for c in pmeta["col"] if c.startswith("TRAIN_")]
    woman_cols = [c for c in pmeta["col"] if c.startswith("NET_WOMAN_")]

    rows = []
    for row_i, sid in enumerate(sids):
        r = m.iloc[row_i]
        rw = w.iloc[row_i]
        sex = _label(d, "SEX_CD", r["SEX_CD"])
        age = int(r["AGE"])
        mar = _label(d, "MARRIAGE", r["MARRIAGE"])
        fam = _label(d, "FAMILY_CD", r["FAMILY_CD"])
        ages = sorted(int(a) for a in pd.to_numeric(r[[f"CHILD_AGE_{k}" for k in range(1, 6)]], errors="coerce").dropna())
        kids = f"子{len(ages)}人({'/'.join(str(a)+'歳' for a in ages)})" if ages else ("子あり" if r["CHILD_CD"] == 1 else "子なし")
        job = _label(d, "JOB_CD", r["JOB_CD"])
        home = _label(d, "HOME_CD", r["HOME_CD"]).replace("持ち家（", "持家(").replace("民間の賃貸住宅（", "賃貸(").replace("）", ")")
        pref = _label(d, "PREF_CD", r["PREF_CD"])
        inc = _income(r["INCOM_SA"])
        # SENS2_SA 正しい向き! (1=先行イノベーター 〜 4=無関心)
        innov = {1: "新商品を先行試用", 2: "様子見後試用", 3: "普及後利用", 4: "新商品無関心"}.get(
            int(r["SENS2_SA"]) if pd.notna(r["SENS2_SA"]) else 0, ""
        )

        # PI_CAT / PS_CAT: full_profile の正確な [0,1] (CAT_SCALE=sem) を使用! (2値/非5択バグゼロ!)
        pi_hi, pi_lo, ps_hi = [], [], []
        for k in range(1, 57):
            c_pi, c_ps = f"PI_CAT_{k:02d}", f"PS_CAT_{k:02d}"
            if c_pi in col2i:
                v = X01[row_i, col2i[c_pi]]
                if not np.isnan(v):
                    if v >= 0.66:
                        pi_hi.append(SHORT[k])
                    elif v <= 0.05:
                        pi_lo.append(SHORT[k])
            if c_ps in col2i:
                p = X01[row_i, col2i[c_ps]]
                if not np.isnan(p) and p >= 0.65:
                    ps_hi.append(SHORT[k])

        # WEB情報検索 (CAT_INFO 16カテゴリで 01..06 のいずれかを検索)
        cinfo_hit = []
        for k, cname in CATINFO_NAMES.items():
            if any(pd.notna(rw.get(f"CAT_INFO_{k:02d}_{j:02d}_MX")) and rw.get(f"CAT_INFO_{k:02d}_{j:02d}_MX") == 1 for j in range(1, 7)):
                cinfo_hit.append(cname)

        # WEB サービス高頻度・利用
        web_hit = []
        for c, nm in WEB_HI_COLS:
            v = rw.get(c)
            if pd.notna(v) and float(v) <= 4:  # 週1回以上
                web_hit.append(nm)
        for c, nm in WEB_BIN_COLS:
            if rw.get(c) == 1:
                web_hit.append(nm)
        w_cnt = sum(1 for c in woman_cols if X01[row_i, col2i[c]] == 1.0)
        if w_cnt >= 2:
            web_hit.append(f"女性コスメ系Web({w_cnt}サイト)")

        # 利用路線 (京急・JR等)
        rails = [short_lbl(c) for c in train_cols if X01[row_i, col2i[c]] == 1.0 and "あてはまる" not in short_lbl(c)]
        # 購入意向耐久財 (GOODS2: EV/HV/住宅/家電等)
        g2 = [short_lbl(c) for c in goods2_cols if X01[row_i, col2i[c]] == 1.0 and "あてはまる" not in short_lbl(c)]
        # 保有耐久財 (主要)
        g1 = [short_lbl(c) for c in goods_cols if X01[row_i, col2i[c]] == 1.0 and "あてはまる" not in short_lbl(c) and c not in ("GOODS_20_MA", "GOODS_22_MA", "GOODS_23_MA", "GOODS_25_MA", "GOODS_33_MA")]

        sym = [short_lbl(c) for c in sym_cols if X01[row_i, col2i[c]] == 1.0 and "あてはまる" not in short_lbl(c)]
        hob = [short_lbl(c) for c in hob_cols if X01[row_i, col2i[c]] == 1.0 and "あてはまる" not in short_lbl(c)]
        sen = [short_lbl(c) for c in sen_cols if X01[row_i, col2i[c]] == 1.0 and "あてはまる" not in short_lbl(c)]

        card = (
            f"{sex}{age}歳・{mar}・{fam}・{kids}・{job}・{home}({pref})・年収{inc}・{innov}。"
            f" ■買いたい:{_list(pi_hi, 16)}。"
            f" ■買いたくない:{_list(pi_lo, 10)}。"
            f" ■購入/利用あり:{_list(ps_hi, 14)}。"
            f" ■Web検索:{_list(cinfo_hit, 10)}。"
            f" ■Web利用:{_list(web_hit, 10)}。"
            f" ■路線:{_list(rails, 6)}。"
            f" ■購入予定財:{_list(g2, 5)}。"
            f" ■症状:{_list(sym, 8)}。"
            f" ■趣味:{_list(hob, 6)}。"
            f" ■価値観:{_list(sen, 5)}。"
            f" ■保有:{_list(g1, 6)}。"
        )
        rows.append({"SampleID": int(sid), "card": card})
    return pd.DataFrame(rows)


def build_prompt_files(batch: int = 60) -> None:
    from brand_features import brand_table
    from data import target_matrices

    DIR.mkdir(parents=True, exist_ok=True)
    df = build_cards_v2()
    parts = int(np.ceil(len(df) / batch))
    for i in range(parts):
        sub = df.iloc[i * batch:(i + 1) * batch]
        sub.to_csv(DIR / f"respondents_part{i + 1:02d}.csv", index=False)

    # targets.csv (パネル平均の目安率つき)
    m = question_meta()
    _, ybin, _ = target_matrices()
    b = brand_table()
    tq = pd.read_csv(CFG / "test_questions.csv")
    trows = []
    for key, title, q, brands, trc in TARGETS_V2:
        if trc is not None:
            pct = float(ybin[m.loc[m["category"] == trc, "qid"]].mean().mean()) * 100.0
            kind = "train"
        else:
            # テスト設問から対応ブランドの llm_rate 平均
            hit_b = [
                bn for bn, tc in zip(tq["brand_name"], tq["test_category"])
                if BRAND_OVERRIDE_V2.get(bn, TEST_CAT_MAP_V2.get(tc, tc)) == key
            ]
            rates = [b.loc[n, "llm_rate"] for n in set(hit_b) if n in b.index]
            pct = float(np.mean(rates)) * 100.0 if rates else 25.0
            kind = "test"
        trows.append({
            "key": key, "set": kind, "category": title,
            "question": q, "brands": brands, "panel_positive_pct": round(pct, 1),
        })
    pd.DataFrame(trows).to_csv(DIR / "targets.csv", index=False)
    print(f"Built llm_indiv_v2: {len(df)} respondents in {parts} parts ({batch}/part), {len(TARGETS_V2)} target cols -> {DIR}")
    print("Sample card[0]:\n ", df.iloc[0]["card"])


@lru_cache(maxsize=4)
def load_indiv_v2(models: tuple[str, ...] | None = None, weights_spec: str | None = None) -> pd.DataFrame:
    import os
    spec = weights_spec if weights_spec is not None else os.environ.get("INDIV2_WEIGHTS", "opus55:1.0")
    files = sorted(glob.glob(str(DIR / "indiv2_*_part*.csv"))) + sorted(glob.glob(str(DIR / "indiv_*_part*.csv")))
    by_m: dict[str, list[pd.DataFrame]] = {}
    for f in files:
        base = f.split("/")[-1]
        mname = base.split("_part")[0].replace("indiv2_", "").replace("indiv_", "")
        by_m.setdefault(mname, []).append(pd.read_csv(f))
    if not by_m:
        raise FileNotFoundError(f"indiv2_*_part*.csv が無い: {DIR}")

    # 全 2,494 人が欠損なく揃ったモデルのみ採用 (生成中モデルの誤ロード防止)
    complete: dict[str, pd.DataFrame] = {}
    for mname, dfs in sorted(by_m.items()):
        d = pd.concat(dfs, ignore_index=True).drop_duplicates("SampleID").set_index("SampleID")
        if len(d) >= 2494 and d[KEYS_V2].isna().sum().sum() == 0:
            complete[mname] = d[KEYS_V2].astype(float) / 100.0
    if not complete:
        raise FileNotFoundError(f"全2,494人揃った indiv2 モデルが無い: { {k: sum(len(x) for x in v) for k, v in by_m.items()} }")

    if models is not None:
        wmap = {m: 1.0 for m in models if m in complete}
    elif spec == "auto":
        wmap = {m: 1.0 for m in complete}
    else:
        wmap = {}
        for tok in spec.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if ":" in tok:
                m, w = tok.split(":", 1)
                if m.strip() in complete:
                    wmap[m.strip()] = float(w)
            elif tok in complete:
                wmap[tok] = 1.0
    if not wmap:
        first = sorted(complete.keys())[0]
        wmap = {first: 1.0}

    # モデルごとの std 差を解消するため列 z-score で加重平均し、主モデルの平均・標準偏差スケールへ戻す
    if len(wmap) == 1:
        only_m = next(iter(wmap))
        return complete[only_m]
    tot_w = sum(wmap.values())
    main_m = max(wmap.items(), key=lambda kv: kv[1])[0]
    ref = complete[main_m]
    ref_mu = ref.mean(axis=0)
    ref_sd = ref.std(axis=0).replace(0, 1.0)
    z_acc = None
    for m, w in wmap.items():
        df = complete[m].reindex(ref.index)
        z = (df - df.mean(axis=0)) / df.std(axis=0).replace(0, 1.0)
        z_acc = z * (w / tot_w) if z_acc is None else z_acc + z * (w / tot_w)
    out = (z_acc * ref_sd + ref_mu).clip(0.0, 0.99)
    return out


def indiv_v2_features(pairs: pd.DataFrame, qinfo: pd.DataFrame) -> pd.DataFrame:
    P = load_indiv_v2()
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
    vals = np.full(len(X), np.nan, dtype=float)
    zvals = np.full(len(X), np.nan, dtype=float)
    P_z = (P - P.mean(0)) / P.std(0).replace(0, 1.0)
    sid2r = {int(s): i for i, s in enumerate(P.index)}
    k2c = {k: j for j, k in enumerate(P.columns)}
    ok = kser.isin(k2c).to_numpy()
    if ok.any():
        ii = X.loc[ok, "SampleID"].map(sid2r).to_numpy(dtype=np.int64)
        jj = kser[ok].map(k2c).to_numpy(dtype=np.int64)
        vals[ok] = P.to_numpy()[ii, jj]
        zvals[ok] = P_z.to_numpy()[ii, jj]
    X["x_indiv2"] = vals.astype("float32")
    X["x_indiv2_rel"] = (X["x_indiv2"] - X["SampleID"].map(P.mean(axis=1))).astype("float32")
    X["x_indiv2_z"] = zvals.astype("float32")
    return X


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "build":
        build_prompt_files(int(sys.argv[2]) if len(sys.argv) > 2 else 60)
