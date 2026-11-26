"""LLM 個票補完: 回答者 1 人ずつのプロファイル・カードを LLM に渡し、「この人が各カテゴリの設問に肯定的に答える確率」を
生成させて、回答者 × 未知カテゴリ の個別シグナルを補う(config/llm_indiv/)。

ペルソナ法(persona.py, 60 クラスタ平均)との違い:
  - 個人単位(2,494 人)。クラスタ平均で潰れる個人差(症状・趣味・家族構成の組合せ)をそのまま LLM に見せる
  - 対象をブランドではなく「カテゴリ × 設問タイプ」にする(未知カテゴリの不足情報はブランド差ではなくカテゴリ関与)
  - 出力は確率(0〜100%)。カテゴリごとにパネル平均の肯定率を提示し、平均からの上下で答えさせる(校正と相対順位の両立)
  - 検証用に学習側 16 カテゴリも同じ基準で答えさせる(L2 で未知カテゴリ条件の効果を測る)

  python llm_indiv.py build [batch]    # respondents_partNN.csv(カード)・targets.csv・PROMPT.md を書き出す
  python llm_indiv.py eval             # 学習側カテゴリで LLM 確率と実回答の関係を確認
特徴: x_indiv(設問カテゴリに対応する LLM 確率、モデル平均)、x_indiv_rel(回答者内平均からの差)、x_indiv_z(カテゴリ内 z)
"""
from __future__ import annotations

import glob
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

from data import CFG, load_defn, load_main, question_meta
from profile_items import item_matrix

DIR = CFG / "llm_indiv"

# カテゴリ × 設問タイプ(key, 見出し, 設問文, 代表ブランド, 対応する学習カテゴリ or None)
TARGETS = [
    # --- テストの未知カテゴリ(17) ---
    ("antifungal", "水虫薬(市販)", "今後買いたいと思うか", "ブテナロック、ダマリン、エクシブ、ピロエース", None),
    ("apparel", "衣料品チェーン店", "今後行きたい(利用したい)と思うか", "ユニクロ、洋服の青山、AOKI", None),
    ("blood_donation", "献血", "今後してみたいと思うか", "献血", None),
    ("deodorizer", "消臭芳香剤", "今後買いたいと思うか", "ファブリーズ、リセッシュ、消臭力、消臭元", None),
    ("education", "通信教育・学習サービス", "今後利用したい/好感がもてるか", "進研ゼミ、こどもちゃれんじ、家庭教師のトライ、ユーキャン、スタディサプリ、DMM英会話", None),
    ("fabric_softener", "柔軟剤", "今後買いたいと思うか", "レノア、フレアフレグランス、ソフラン", None),
    ("fast_food", "ファストフード", "今後利用したいと思うか", "マクドナルド、ケンタッキー、ドミノ・ピザ", None),
    ("haircare", "インバス・ヘアケア(高価格帯シャンプー等)", "今後買いたいと思うか", "＋tmr、プリュスオー、THE ANSWER", None),
    ("laundry", "洗濯洗剤", "今後買いたいと思うか", "アリエール、アタック、トップ", None),
    ("loan", "消費者金融(カードローン)", "今後借り入れしたいと思うか", "プロミス、アコム、アイフル", None),
    ("moving", "引越しサービス", "今後利用したいと思うか", "サカイ、アート、アリさんマーク、日通", None),
    ("oral_care", "オーラルケア(入れ歯洗浄剤・知覚過敏用歯磨き)", "今後買いたいと思うか", "ポリデント、シュミテクト", None),
    ("otc_vitamin", "ビタミン剤(医薬品)", "今後買いたいと思うか", "アリナミンEXプラス、チョコラBB", None),
    ("railway", "鉄道会社", "好感がもてるか", "JR東日本、JR東海、京浜急行", None),
    ("restaurant", "ファミレス・チェーン飲食店", "今後利用したいと思うか", "丸亀製麺、ガスト、サイゼリヤ", None),
    ("topical_analgesic", "貼り薬(湿布・鎮痛消炎パップ/テープ)", "今後買いたいと思うか", "サロンパス、トクホン、ロイヒつぼ膏、フェイタス、パテックス、ハリックス", None),
    ("travel", "旅行予約サイト", "今後利用したいと思うか", "トラベルコ、エクスペディア、ホテルズドットコム、トリバゴ", None),
    # --- 学習側カテゴリ(16、検証用) ---
    ("appliance", "家電メーカー", "好感がもてる/製品を買いたいか", "パナソニック、日立、ダイソン など", "appliance"),
    ("bank", "銀行", "今後利用したい/好感がもてるか", "三菱UFJ、みずほ、りそな、ネット銀行 など", "bank"),
    ("beauty", "化粧品・スキンケア", "今後買いたいと思うか", "資生堂、花王、コーセー等の化粧品ブランド", "beauty"),
    ("beverage", "清涼飲料(お茶・水・コーヒー・炭酸・ビール等)", "今後買いたいと思うか", "十六茶、いろはす、ボス、コカ・コーラ、アサヒスーパードライ など", "beverage"),
    ("biz_tool", "ビジネス向けITツール・サービス", "好感がもてる/事業を知っているか", "クラウド会計・人事・営業支援ツール など", "biz_tool"),
    ("car_insurance", "自動車保険", "今後加入したい/好感がもてるか", "ソニー損保、損保ジャパン、イーデザイン損保 など", "car_insurance"),
    ("car_maker", "自動車メーカー", "好感がもてる/車を買いたいか", "トヨタ、ホンダ、日産、スバル、マツダ など", "car_maker"),
    ("car_model", "特定の車種", "今後買いたいと思うか", "プリウス、N-BOX、ノート、アルファード など", "car_model"),
    ("delivery", "宅配・物流サービス", "今後利用したい/好感がもてるか", "ヤマト運輸、佐川急便、日本郵便 など", "delivery"),
    ("housing_info", "住宅情報サイト・不動産ポータル", "今後利用したいと思うか", "SUUMO、HOME'S、at home など", "housing_info"),
    ("job", "求人・転職サービス", "今後利用したいと思うか", "リクナビ、doda、インディード、タウンワーク など", "job"),
    ("life_insurance", "生命保険", "好感がもてる/加入したいか", "アフラック、日本生命、第一生命、ライフネット など", "life_insurance"),
    ("payment", "キャッシュレス決済・クレジットカード", "今後利用したいと思うか", "PayPay、楽天カード、d払い、Suica など", "payment"),
    ("real_estate", "不動産会社(分譲・仲介)", "好感がもてる/事業を知っているか", "三井不動産、住友不動産、野村不動産 など", "real_estate"),
    ("telecom", "通信キャリア・格安スマホ", "今後利用したいと思うか", "ドコモ、au、ソフトバンク、楽天モバイル、UQ など", "telecom"),
    ("video", "動画配信サービス", "今後利用したいと思うか", "Netflix、Amazonプライム、Hulu、U-NEXT など", "video"),
]
KEYS = [t[0] for t in TARGETS]

# テスト設問の test_category → key(既知カテゴリは学習カテゴリへ)
TEST_MAP = {"barley_tea": "beverage", "beer": "beverage", "black_tea": "beverage", "calpis": "beverage", "carbonated": "beverage",
            "coffee": "beverage", "green_tea": "beverage", "juice": "beverage", "lactic": "beverage", "liquor": "beverage",
            "sparkling_water": "beverage", "water": "beverage", "beauty_supplement": "beauty", "housing": "housing_info"}


SHORT = {1: "ノンアル飲料", 2: "特保飲料", 3: "エナジードリンク", 4: "乳製品", 5: "インスタント食品", 6: "サプリメント", 7: "調味料・食用油",
         8: "家庭用洗剤", 9: "ヘアケア製品", 10: "スキンケア", 11: "ポイントメイク", 12: "アンチエイジング化粧品", 13: "自家用車", 14: "賃貸住宅",
         15: "生保・損保", 16: "資産運用", 17: "カードローン", 18: "ファストファッション店", 19: "海外旅行", 20: "国内旅行(宿泊)", 21: "映画",
         22: "ゲームソフト", 23: "通信教育", 24: "音楽CD/配信", 25: "宝くじ・toto", 26: "携帯キャリア見直し", 27: "美容整形・エステ", 28: "育毛・かつら",
         29: "食材宅配", 30: "食事宅配", 31: "炭酸飲料", 32: "缶コーヒー", 33: "紅茶系飲料", 34: "チルドカップコーヒー", 35: "茶系飲料(ペット)",
         36: "紅茶(ペット)", 37: "ミネラルウォーター", 38: "スポーツドリンク", 39: "果汁飲料", 40: "野菜飲料", 41: "チョコレート", 42: "ガム", 43: "ヨーグルト",
         44: "ビール", 45: "発泡酒・第3のビール", 46: "缶チューハイ", 47: "ドリンク剤", 48: "市販の胃腸薬", 49: "市販のカゼ薬", 50: "市販の頭痛薬",
         51: "市販の鎮痛剤", 52: "ビタミン剤(サプリ)", 53: "ビタミン剤(医薬品)", 54: "スマートフォン", 55: "LCC", 56: "スナック菓子"}


def _label(d: pd.DataFrame, var: str, code) -> str:
    try:
        return str(d.loc[var, str(int(code))])
    except Exception:
        return ""


def _list(names: list[str], limit: int = 12) -> str:
    return "、".join(names[:limit]) if names else "特になし"


def _income(code) -> str:
    try:
        c = int(code)
    except Exception:
        return "不明"
    return {1: "収入なし", 2: "100万未満", 3: "100-200万", 4: "200-300万", 5: "300-400万", 6: "400-500万", 7: "500-600万",
            8: "600-700万", 9: "700-1000万", 10: "1000-1500万", 11: "1500-2000万", 12: "2000万以上"}.get(c, "不明")


def cards() -> pd.DataFrame:
    """回答者ごとの日本語プロファイル・カード(1 行)。ブランド回答は一切含めない(検証のリーク防止)。"""
    m = load_main().set_index("SampleID")
    d = load_defn("メインデータ").set_index("var")
    Z, cat = item_matrix()
    desc = cat["description"].str.split(": ", n=1).str[-1]
    rows = []
    for sid, r in m.iterrows():
        z = Z.loc[sid]
        sex = _label(d, "SEX_CD", r["SEX_CD"]); age = int(r["AGE"])
        mar = _label(d, "MARRIAGE", r["MARRIAGE"]); fam = _label(d, "FAMILY_CD", r["FAMILY_CD"])
        ages = sorted(int(a) for a in pd.to_numeric(r[[f"CHILD_AGE_{k}" for k in range(1, 6)]], errors="coerce").dropna())
        kids = f"子供{len(ages)}人({'/'.join(str(a) + '歳' for a in ages)})" if ages else ("子供あり" if r["CHILD_CD"] == 1 else "子供なし")
        job = _label(d, "JOB_CD", r["JOB_CD"]); home = _label(d, "HOME_CD", r["HOME_CD"]).replace("持ち家（", "持ち家(").replace("）", ")").replace("（", "(")
        pref = _label(d, "PREF_CD", r["PREF_CD"]); inc = _income(r["INCOM_SA"])
        innov = {4: "新しいものはかなり早く試す", 3: "比較的早く試す", 2: "周りが使い始めてから", 1: "新しいものには慎重"}.get(int(r["SENS2_SA"]) if pd.notna(r["SENS2_SA"]) else 0, "")
        # PI/PS: 生コードで「買いたい(1,2)」「買いたくない(4〜)」、「よく買う(月1以上)」
        pi_hi, pi_lo, ps_hi = [], [], []
        for i in range(1, 57):
            name = SHORT[i]
            v = r[f"PI_CAT_{i:02d}"]; p = r[f"PS_CAT_{i:02d}"]
            if pd.notna(v):
                codes = sorted(int(c) for c in d.columns if str(c).isdigit() and pd.notna(d.loc[f"PI_CAT_{i:02d}", c]))
                if int(v) <= 2: pi_hi.append(name)
                elif int(v) == codes[-1] and len(codes) >= 4: pi_lo.append(name)
            # 購入頻度: 週 1 回以上(コード 1〜3)。頻度尺度でないカテゴリ(車・住宅・保険・旅行・教育など)は除く
            if pd.notna(p) and int(p) <= 3 and i not in (13, 14, 15, 16, 17, 19, 20, 23, 26, 27, 28, 29, 30, 54, 55):
                ps_hi.append(name)
        sym = [desc[c] for c in Z.columns if c.startswith("SYM_") and r.get(c + "_MA") == 1]
        hob = [desc[c] for c in Z.columns if c.startswith("HOB_") and r.get(c + "_MA") == 1]
        sen = [desc[c] for c in Z.columns if c.startswith("SEN_") and r.get(c + "_MA") == 1]
        goods = [desc[c] for c in Z.columns if c.startswith("GOODS_") and r.get(c + "_MA") == 1 and c not in ("GOODS_20", "GOODS_22", "GOODS_23", "GOODS_25", "GOODS_33")]
        chn = {"CH_01": "コンビニ", "CH_02": "総合スーパー", "CH_03": "食品スーパー", "CH_04": "ドラッグストア", "CH_05": "百貨店", "CH_06": "ショッピングモール",
               "CH_07": "本屋", "CH_08": "家電量販店", "CH_09": "カタログ通販", "CH_10": "テレビ通販", "CH_11": "ネット通販(PC)", "CH_12": "ネット通販(スマホ)", "CH_13": "ファストフード店"}
        ch = [chn[c] for c in chn if pd.notna(r.get(c.replace("CH_", "CHANNEL_") + "_MX")) and r.get(c.replace("CH_", "CHANNEL_") + "_MX") <= 2]
        card = (f"{sex}{age}歳、{mar}、{fam}、{kids}。職業:{job}。住まい:{home}({pref})。世帯年収:{inc}。{innov}。"
                f" ■買いたい:{_list(pi_hi, 16)}。 ■買いたくない:{_list(pi_lo, 10)}。 ■週1回以上買う:{_list(ps_hi, 14)}。"
                f" ■気になる症状:{_list(sym, 8)}。 ■趣味:{_list(hob, 8)}。 ■価値観:{_list(sen, 6)}。"
                f" ■週2回以上使う店:{_list(ch, 6)}。 ■保有:{_list(goods, 8)}。")
        rows.append({"SampleID": sid, "card": card})
    return pd.DataFrame(rows)


def base_rates() -> dict[str, float]:
    """カテゴリごとの肯定率の目安(学習側は実測、未知カテゴリは LLM 推定ベース率の平均)。"""
    from brand_features import brand_table
    from data import target_matrices
    m = question_meta(); _, ybin, _ = target_matrices(); out = {}
    for key, _, _, _, trc in TARGETS:
        if trc is not None:
            out[key] = float(ybin[m.loc[m["category"] == trc, "qid"]].mean().mean())
    b = brand_table(); tq = pd.read_csv(CFG / "test_questions.csv")
    for key, *_, trc in TARGETS:
        if trc is not None:
            continue
        names = tq.loc[tq["test_category"] == key, "brand_name"].unique()
        rates = [b.loc[n, "llm_rate"] for n in names if n in b.index]
        out[key] = float(np.mean(rates)) if rates else 0.25
    return out


def build(batch: int = 40) -> None:
    DIR.mkdir(exist_ok=True)
    C = cards()
    parts = int(np.ceil(len(C) / batch))
    for k in range(parts):
        C.iloc[k * batch:(k + 1) * batch].to_csv(DIR / f"respondents_part{k + 1:02d}.csv", index=False)
    br = base_rates()
    T = pd.DataFrame([{"key": k, "category": lab, "question": q, "brands": b, "panel_positive_pct": int(round(100 * br[k])),
                       "set": "test" if trc is None else "train"} for k, lab, q, b, trc in TARGETS])
    T.to_csv(DIR / "targets.csv", index=False)
    (DIR / "PROMPT.md").write_text(PROMPT.replace("{N_PARTS}", str(parts)).replace("{BATCH}", str(batch)), encoding="utf-8")
    print(f"{len(C)} 人 → {parts} パート(各 {batch} 人)、カード平均 {C['card'].str.len().mean():.0f} 字")
    print(T.to_string(index=False))


PROMPT = """# タスク: 回答者カードを読み、その人がカテゴリごとの設問に肯定的に答える確率(%)を見積もる

あなたは日本の消費者調査アナリストです。首都圏在住 20〜59 歳のインターネット調査パネル(2,494 人)の**一人ひとり**について、
プロファイル・カード(`respondents_partNN.csv` の `card` 列)だけを手がかりに、`targets.csv` の 33 のカテゴリ設問それぞれに
「この人は肯定的に答える(例: ぜひ買いたい/買いたい、利用したい、好感がもてる)か」の確率を 0〜100 の整数(%)で見積もってください。

## カードの読み方
- 性別・年齢・婚姻・家族構成・子供の年齢・職業・住まい・居住県・世帯年収・新製品への態度、の後に
  ■買いたい(カテゴリ別の購入意向で「買いたい」以上と答えたもの)、■買いたくない、■週1回以上買う、
  ■気になる症状、■趣味、■価値観(当てはまると答えた消費価値観)、■週2回以上使う店、■保有(耐久消費財)が並びます。
- 「特になし」は該当項目を選ばなかったという意味です(無回答ではありません)。書かれていないカテゴリは「どちらともいえない」程度と考えてください。

## targets.csv の読み方
- `key`: 出力列名。`category`/`question`/`brands`: 何を聞いた設問か(代表ブランド)。
- `panel_positive_pct`: **そのカテゴリ設問にパネル全体で肯定的に答えた人の割合の目安**。これを基準に、この人なら平均より高いか低いかを判断し、
  上下に振ってください(例: 目安 30% のカテゴリなら、強く当てはまる人は 60〜80、まったく縁のない人は 5〜10)。
- `set=train` の列は検証用です。test と同じ基準で答えてください。

## 見積もりの考え方(重要)
1. **直接の手がかりを最優先**: カードの ■買いたい/■月1回以上買う に近いカテゴリがあればそれを強く反映する
   (例: 「市販の鎮痛剤」「ビタミン剤（医薬品）」を買う人 → 貼り薬・OTC ビタミンは高め。「カードローン」を買いたくない → 消費者金融は 0〜5)。
2. **症状と年齢**: 腰痛・肩こり・関節痛 → 貼り薬↑。目の疲れ・だるさ → ビタミン剤↑。50 代 → 入れ歯洗浄剤・水虫薬↑、20 代 → ↓。
3. **家族構成と生活**: 12 歳以下の子供 → 通信教育(進研ゼミ等)・ファミレス・ファストフード・柔軟剤・洗濯洗剤↑。単身男性 → 洗濯洗剤・柔軟剤↓、ファストフード↑。
   賃貸・20〜30 代・未婚 → 引越し↑。持ち家ローン無し 50 代 → 引越し↓。
4. **行動・価値観**: ドラッグストアを週 2 回以上使う → 日用品・OTC 全般↑。海外旅行/国内旅行が趣味 → 旅行予約サイト↑。
   「とにかく安く」「プライベートブランドをよく買う」→ ユニクロ・サイゼリヤ・第3のビール↑、高価格帯ヘアケア↓。
   「多少高くても品質」「名の通ったブランド」→ 高価格帯ヘアケア・デパコス↑。ボランティア活動が趣味 → 献血↑。
5. **好感度系(鉄道・不動産・家電メーカー等)**: 利用機会(通勤者・都内在住・持ち家検討層)と年代で上下させる。
6. 同じ人の中でもカテゴリ間でメリハリを付け、同じカテゴリでも人によって差を付けてください。全員同じ値・全列同じ値は不可です。
7. 確率は **肯定的に答える人の割合**の見立てです。確信がなくても目安(panel_positive_pct)の ±20 以内で傾向を表現してください。

## 手順
担当パートの各回答者について、まずカードから生活像(年代・世帯・健康・消費スタイル)を頭の中で 1 行に要約し、それから 33 列を埋めてください。
(要約は出力しなくて構いません。)

## 出力
`config/llm_indiv/indiv_<モデル名>_part<番号>.csv` に、ヘッダ付きで書いてください:
`SampleID,antifungal,apparel,...,video`(targets.csv の key を順番通り 33 列)
- 担当パートの全回答者(各 {BATCH} 人前後)を 1 行ずつ。SampleID は respondents_partNN.csv のまま。
- 全セルに 0〜100 の整数(空欄不可)。最後に行数・列数(34 列)・値域・列ごとに値がばらついていることを確認してください。

## 厳守事項
- 読んでよいファイルは `config/llm_indiv/` 内の PROMPT.md, targets.csv, 担当の respondents_partNN.csv だけです。ワークスペース内の他のファイルを読む・検索する・一覧することは禁止です。
- Web 検索は行わず、あなたの知識で判断してください。CSV を書き出すためにツールを使うのは構いません。
"""


@lru_cache(maxsize=None)
def load_indiv(models: tuple[str, ...] | None = None) -> pd.DataFrame:
    """indiv_<model>_part*.csv を読み、回答者 × key の確率(0〜1)をモデル平均で返す。"""
    files = sorted(glob.glob(str(DIR / "indiv_*_part*.csv")))
    if models:
        files = [f for f in files if any(f"indiv_{m}_" in f for m in models)]
    per_model: dict[str, list[pd.DataFrame]] = {}
    for f in files:
        mname = f.split("indiv_")[1].split("_part")[0]
        d = pd.read_csv(f).set_index("SampleID")
        d = d.reindex(columns=KEYS).apply(pd.to_numeric, errors="coerce").clip(0, 100) / 100
        per_model.setdefault(mname, []).append(d)
    if not per_model:
        raise FileNotFoundError("indiv_*_part*.csv が無い")
    mats = []
    for mname, ds in per_model.items():
        M = pd.concat(ds); M = M[~M.index.duplicated()]
        mats.append(M)
    allidx = sorted(set().union(*[m.index for m in mats]))
    P = sum(m.reindex(allidx) for m in mats) / len(mats)
    return P


def indiv_features(pairs: pd.DataFrame, qinfo: pd.DataFrame) -> pd.DataFrame:
    """pairs(SampleID, qid) に x_indiv / x_indiv_rel / x_indiv_z を付ける。qinfo: index=qid, category(学習) or test_category。"""
    P = load_indiv()
    X = pairs[["SampleID", "qid"]].copy()
    # テスト側は test_category(未知カテゴリ名)を優先。学習側は category(16 語彙)がそのまま key
    cat = qinfo["test_category"] if "test_category" in qinfo else qinfo["category"]
    key = cat.map(lambda c: TEST_MAP.get(c, c))
    kq = X["qid"].map(key)
    ok = kq.isin(P.columns)
    vals = np.full(len(X), np.nan)
    sub = X[ok]
    vals[ok.values] = P.reindex(sub["SampleID"]).values[np.arange(len(sub)), [P.columns.get_loc(k) for k in kq[ok]]]
    X["x_indiv"] = vals.astype("float32")
    X["x_indiv_rel"] = (X["x_indiv"] - X["SampleID"].map(P.mean(axis=1))).astype("float32")
    z = (P - P.mean()) / P.std().replace(0, 1)
    zv = np.full(len(X), np.nan)
    zv[ok.values] = z.reindex(sub["SampleID"]).values[np.arange(len(sub)), [z.columns.get_loc(k) for k in kq[ok]]]
    X["x_indiv_z"] = zv.astype("float32")
    return X


def evaluate() -> None:
    """学習側カテゴリで LLM 確率と実回答の関係: 回答者 × カテゴリの実肯定率との相関・AUC、既存 picat 特徴との比較。"""
    from sklearn.metrics import roc_auc_score
    from data import target_matrices
    from category_map import affinity_features
    P = load_indiv(); m = question_meta()
    _, ybin, _ = target_matrices()
    print(f"LLM 確率あり: {len(P)} 人 × {P.shape[1]} 列 (欠損 {int(P.isna().sum().sum())})")
    # 比較用: 既存の PI_CAT 親和性(x_picat)を回答者×カテゴリに平均したもの
    A = affinity_features(m).merge(m[["qid", "category"]], on="qid")
    A = A.groupby(["SampleID", "category"])["x_picat"].mean().unstack()
    # 回答者の全体肯定率(LLM 確率が「yes と言いやすい人」以上の情報を持つかの比較用)
    urate = ybin.reindex(P.index).mean(axis=1)
    rows = []
    for key, lab, _, _, trc in TARGETS:
        if trc is None:
            continue
        qs = m.loc[m["category"] == trc, "qid"].tolist()
        y = ybin[qs].reindex(P.index).mean(axis=1)          # 回答者ごとの実肯定率(そのカテゴリ)
        ok = y.notna() & P[key].notna()
        if ok.sum() < 30:
            continue
        yb = (y[ok] > 0.5).astype(int)
        def _auc(s):
            s = s.reindex(y[ok].index)
            return roc_auc_score(yb[s.notna()], s[s.notna()]) if yb.nunique() == 2 and s.notna().sum() > 10 else np.nan
        # 回答者全体肯定率を除いた部分相関(LLM が「カテゴリ固有」の情報を持つか)
        yr = y[ok] - urate[ok]; pr = P.loc[ok, key] - P.loc[ok].mean(axis=1)
        pic = A[trc].reindex(y[ok].index) if trc in A.columns else pd.Series(np.nan, index=y[ok].index)
        rows.append({"category": trc, "n": int(ok.sum()), "corr": round(float(np.corrcoef(y[ok], P.loc[ok, key])[0, 1]), 3),
                     "corr_rel": round(float(np.corrcoef(yr, pr)[0, 1]), 3),
                     "corr_picat": round(float(pic.corr(y[ok])), 3) if pic.notna().sum() > 10 else np.nan,
                     "auc_llm": round(float(_auc(P[key])), 3), "auc_urate": round(float(_auc(urate)), 3), "auc_picat": round(float(_auc(pic)), 3),
                     "llm_mean": round(float(P.loc[ok, key].mean()), 2), "true_mean": round(float(y[ok].mean()), 2)})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print("平均:", df[["corr", "corr_rel", "corr_picat", "auc_llm", "auc_urate", "auc_picat"]].mean().round(3).to_dict())
    # 回答者内の順位: 16 学習カテゴリの実肯定率と LLM 確率の、回答者ごとの順位相関
    tr_keys = [k for k, *_, trc in TARGETS if trc is not None]
    Y = pd.DataFrame({k: ybin[m.loc[m["category"] == trc, "qid"]].reindex(P.index).mean(axis=1) for k, *_, trc in TARGETS if trc is not None})
    rho = [Y.loc[i].corr(P.loc[i, tr_keys], method="spearman") for i in P.index if Y.loc[i].notna().sum() >= 8]
    print(f"回答者内(16 カテゴリ間)の順位相関: 中央値 {np.nanmedian(rho):.3f}  平均 {np.nanmean(rho):.3f}  (n={len(rho)})")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(int(sys.argv[2]) if len(sys.argv) > 2 else 40)
    elif sys.argv[1] == "eval":
        evaluate()
