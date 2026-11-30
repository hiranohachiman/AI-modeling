"""ブランド/カテゴリ → 回答者の「カテゴリ別購入意向(PI_CAT)」「製品関与尺度(PI_Scale)」への対応表。

回答者×ブランドの交互作用特徴の源。テストブランドにも同じ要領で手作業で割り当てる。

PI_CAT_NN (1〜56, 値1〜4で1が最も前向き):
  1 ノンアル 2 特保飲料 3 エナジードリンク 4 乳製品 5 インスタント食品 6 サプリ 7 調味料 8 家庭用洗剤 9 ヘアケア
  10 スキンケア 11 ポイントメイク 12 アンチエイジング化粧品 13 自家用車 14 賃貸住宅 15 生保・損保 16 資産運用 17 カードローン
  18 ファストファッション店 19 海外旅行 20 国内旅行 21 映画 22 ゲームソフト 23 通信教育 24 音楽 25 宝くじ 26 携帯キャリア見直し
  27 美容整形・エステ 28 発毛・育毛 29 食材宅配 30 食事宅配 31 炭酸飲料 32 缶コーヒー 33 紅茶系飲料 34 チルドカップコーヒー
  35 茶系飲料(緑茶・烏龍・麦茶) 36 PET紅茶 37 ミネラルウォーター 38 スポーツドリンク 39 果汁 40 野菜飲料 41 チョコ 42 ガム
  43 ヨーグルト 44 ビール 45 発泡酒・第三 46 酎ハイ 47 ドリンク剤 48 胃腸薬 49 カゼ薬 50 頭痛薬 51 鎮痛剤
  52 ビタミン剤(サプリ) 53 ビタミン剤(医薬品) 54 スマホ 55 LCC 56 スナック菓子
PI_Scale_CC_II_MX (CC=1〜16, 各11項目, 0/1):
  1 不動産 2 保険 3 有料動画配信 4 求人情報 5 電子マネー 6 カードローン 7 航空会社 8 飲料 9 お菓子 10 健康食品
  11 外食チェーン 12 化粧品 13 ヘアケア 14 医薬品 15 自動車オプション 16 家電用品
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
import pandas as pd

from data import load_defn, load_main

# カテゴリ既定値
CAT_TO_PICAT: dict[str, list[int]] = {
    "beverage": [35, 33, 36, 37, 31, 32], "beauty": [10, 12, 6, 52], "car_model": [13], "car_maker": [13],
    "housing_info": [14], "life_insurance": [15], "car_insurance": [15], "bank": [16], "telecom": [26, 54],
    "delivery": [30, 29], "payment": [], "video": [21], "job": [], "biz_tool": [], "appliance": [], "real_estate": [14],
}
CAT_TO_SCALE: dict[str, list[int]] = {
    "beverage": [8], "beauty": [12, 10], "car_model": [15], "car_maker": [15], "housing_info": [1], "life_insurance": [2],
    "car_insurance": [2], "bank": [5], "telecom": [5], "delivery": [11], "payment": [5], "video": [3], "job": [4],
    "biz_tool": [], "appliance": [16], "real_estate": [1],
}
# ブランド名ごとの上書き(より具体的な対応がある場合)
BRAND_TO_PICAT: dict[str, list[int]] = {
    "十六茶": [35], "午後の紅茶 ミルクティー": [33, 36], "アサヒ おいしい水": [37],
    "大正製薬 アルフェ": [47, 53, 6], "明治　アミノコラーゲン": [6, 52, 12], "ハイチオール ホワイティア プレミアム": [53, 52, 10],
    "資生堂 ザ・コラーゲン": [6, 52, 12],
}
BRAND_TO_SCALE: dict[str, list[int]] = {
    "大正製薬 アルフェ": [14, 10], "明治　アミノコラーゲン": [10, 12], "ハイチオール ホワイティア プレミアム": [14, 12],
    "資生堂 ザ・コラーゲン": [10, 12],
}


def picat_tightness(qinfo: pd.DataFrame) -> pd.Series:
    """設問ごとの「PI_CAT 対応の密さ」(0〜1、config/picat_tightness.csv)。
    ブランド名の上書き > テスト設問の test_category > 学習カテゴリ の順に引く。対応表に無ければ 0。
    EDA: 対応が密なカテゴリ(美容・飲料)ほど x_picat の単独 AUC が高い(0.77〜0.82 vs 疎な金融・不動産 0.58〜0.61)ので、
    モデルに x_picat × 密さ の交互作用を学ばせるための設問側の係数。"""
    from data import CFG
    t = pd.read_csv(CFG / "picat_tightness.csv")
    by = {k: dict(zip(g["key"], g["tightness"])) for k, g in t.groupby("key_type")}
    tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str}).set_index("qid")["test_category"]
    out = {}
    for qid, row in qinfo.iterrows():
        bname = str(row["brand_name"]).replace("_企業認知", "")
        if bname in by.get("brand", {}):
            v = by["brand"][bname]
        elif bname in by.get("test_brand", {}):
            v = by["test_brand"][bname]
        elif qid in tq.index:
            v = by.get("test_category", {}).get(tq[qid], 0.0)
        else:
            v = by.get("category", {}).get(row.get("category"), 0.0) if pd.notna(row.get("category")) else 0.0
        out[qid] = float(v)
    return pd.Series(out, name="q_tight")


def scale_mode() -> str:
    """PI_CAT / PS_CAT の 0〜1 化の方式。既定("")は従来どおり一律 (4−v)/3・(5−v)/4。
    CAT_SCALE=sem: 項目ごとに選択肢の数へ合わせる(最上位 → 1、最下位 → 0 の等間隔)。
    PI_CAT は大半が 4 段階だが 07〜09 は 2 値(自分で買うと思う / 自分では買わない)、15 は 3 段階、13・26 は 5 択、
    PS_CAT は 5 段階のほか 2 値・3〜6 段階が混在していて、一律の式だと「買わない」が 0.667 や 0.75 になる。"""
    return os.environ.get("CAT_SCALE", "")


@lru_cache(maxsize=None)
def _n_codes(prefix: str) -> pd.Series:
    """コードブック上の選択肢の数(項目ごと)。"""
    d = load_defn("メインデータ").set_index("var")
    out = {}
    for i in range(1, 57):
        var = f"{prefix}{i:02d}"; r = d.loc[var]
        out[var] = sum(1 for c in d.columns if str(c).isdigit() and pd.notna(r[c]))
    return pd.Series(out, dtype=float)


def picat_values(v: pd.DataFrame) -> pd.DataFrame:
    """PI_CAT の生コード(列 = PI_CAT_NN、一部の列だけでもよい)→ 0〜1(1 が最も前向き)。
    sem: 順序尺度でない選択肢は意味でまとめる(13 自家用車: 軽/普通は区別せず「1年以内 / それ以降 / 予定なし」、
    26 キャリア見直し: 「契約していない」は最下位と同じ)。2 値項目の値は CAT_PIBIN="上,下" で変えられる(既定 1,0)。"""
    mode = scale_mode()
    if mode == "pibin":
        # 2 値項目(07 調味料 / 08 家庭用洗剤 / 09 ヘアケア: 1 = 自分で買うと思う, 2 = 自分では買わない)だけ 1 / 0 に直す。他は従来どおり。
        # 従来式だと「自分では買わない」が 0.667(4 段階の「買いたい」相当)になる。学習設問はこの 3 項目を使っていないので学習行列は変わらず、
        # 変わるのはテストの洗剤・柔軟剤・消臭・ヘアケア 13 問の特徴だけ。値 (1, 0) は、4 段階の項目を 2 値に潰す OOF の模擬で
        # (1, 0.667) / (1, 0) / (0.833, 0.167) を比べて最良だったもの(飲料 fold の設問 AUC: 潰す前 0.811 → 0.788 / 0.820 / 0.814)。
        out = (4 - v) / 3
        n = _n_codes("PI_CAT_")[list(v.columns)]
        for c in v.columns:
            if n[c] == 2:
                out[c] = v[c].map({1: 1.0, 2: 0.0})
        return out
    if mode != "sem":
        return (4 - v) / 3  # 1→1.0 (ぜひ), 4→0.0
    n = _n_codes("PI_CAT_")[list(v.columns)]
    out = (n - v) / (n - 1)
    if "PI_CAT_13" in v.columns:
        out["PI_CAT_13"] = v["PI_CAT_13"].map({1: 1.0, 2: 1.0, 3: 0.5, 4: 0.5, 5: 0.0})
    if "PI_CAT_26" in v.columns:
        out["PI_CAT_26"] = v["PI_CAT_26"].map({1: 1.0, 2: 2 / 3, 3: 1 / 3, 4: 0.0, 5: 0.0})
    pb = os.environ.get("CAT_PIBIN", "")
    if pb:
        hi, lo = (float(x) for x in pb.split(","))
        for c in v.columns:
            if n[c] == 2:
                out[c] = v[c].map({1: hi, 2: lo})
    return out


def pscat_values(v: pd.DataFrame) -> pd.DataFrame:
    """PS_CAT の生コード → 0〜1(1 が最も頻繁/経験あり)。sem: 項目ごとの選択肢数で等間隔。"""
    if scale_mode() != "sem":
        return (5 - v) / 4
    n = _n_codes("PS_CAT_")[list(v.columns)]
    out = (n - v) / (n - 1)
    if "PS_CAT_26" in v.columns:
        # 6=「携帯電話・PHS会社と契約していない」は 5=「当面、見直す予定はない」と同じ最下位 0.0
        out["PS_CAT_26"] = v["PS_CAT_26"].map({1: 1.0, 2: 0.75, 3: 0.5, 4: 0.25, 5: 0.0, 6: 0.0})
    return out


def _picat_matrix() -> pd.DataFrame:
    main = load_main().set_index("SampleID")
    cols = [f"PI_CAT_{i:02d}" for i in range(1, 57)]
    v = main[cols].apply(pd.to_numeric, errors="coerce")
    return picat_values(v)


def _scale_matrix() -> pd.DataFrame:
    main = load_main().set_index("SampleID")
    fix = os.environ.get("SCALE_FIX", "0") == "1"
    out = {}
    for c in range(1, 17):
        if fix:
            # 項目 11 は排他項目「あてはまるものはない」なので除外し、項目 1〜10 のみ平均
            cols = [f"PI_Scale_{c:02d}_{k:02d}_MX" for k in range(1, 11) if f"PI_Scale_{c:02d}_{k:02d}_MX" in main.columns]
        else:
            cols = [x for x in main.columns if x.startswith(f"PI_Scale_{c:02d}_")]
        out[c] = main[cols].apply(pd.to_numeric, errors="coerce").mean(1)
    return pd.DataFrame(out)


def scale_item_features(meta: pd.DataFrame) -> pd.DataFrame:
    """製品関与尺度(PI_Scale)の項目別特徴。meta: qid, brand_name, category [, scale]。
    PI_Scale は 16 カテゴリ共通の 11 項目(1 関心がある / 2 使うのが楽しい / 3 生活に役立つ / 4 情報を集めたい / 5 複数ブランドを知っている /
    6 広告に接した / 7 違いがわかる / 8 人に助言できる / 9 次に買いたい特定ブランドがある / 10 指名買いする / 11 あてはまるものはない)。
    既存の x_scale は 11 項目の単純平均で「あてはまるものはない」も 1/11 として足してしまうので、関与ゼロの人と 1 項目だけの人が同じ値になる。
    ここでは x_sc_inv(項目 1〜10 の平均)、x_sc_none(項目 11)、x_sc_01〜x_sc_10(項目別。項目の意味はカテゴリ共通)を返す。
    返り値: ロング形式 (SampleID, qid, x_sc_inv, x_sc_none, x_sc_01 … x_sc_10)。対応カテゴリが無い設問は欠損。"""
    main = load_main().set_index("SampleID")
    has_sc = "scale" in meta.columns
    items = {}
    for c in range(1, 17):
        for k in range(1, 12):
            items[(c, k)] = pd.to_numeric(main[f"PI_Scale_{c:02d}_{k:02d}_MX"], errors="coerce")
    names = ["x_sc_inv", "x_sc_none"] + [f"x_sc_{k:02d}" for k in range(1, 11)]
    rows = []
    for m in meta.itertuples():
        sc = _parse(m.scale) if has_sc else None
        if sc is None:
            sc = BRAND_TO_SCALE.get(m.brand_name, CAT_TO_SCALE.get(m.category, []))
        f = pd.DataFrame(index=main.index)
        f["qid"] = m.qid
        if sc:
            per = {k: pd.concat([items[(c, k)] for c in sc], axis=1).mean(1) for k in range(1, 12)}
            f["x_sc_inv"] = pd.concat([per[k] for k in range(1, 11)], axis=1).mean(1)
            f["x_sc_none"] = per[11]
            for k in range(1, 11):
                f[f"x_sc_{k:02d}"] = per[k]
        else:
            for n in names:
                f[n] = np.nan
        rows.append(f.reset_index())
    out = pd.concat(rows, ignore_index=True)
    out[names] = out[names].astype("float32")
    return out


def _parse(v) -> list[int] | None:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, str):
        return [int(x) for x in v.split(",") if x.strip()] if v.strip() else []
    return list(v)


def _pscat_matrix() -> pd.DataFrame:
    """PS_CAT_NN(カテゴリ購入回数: 1=ほとんど毎日 … 5=ここ1ヶ月では買っていない)→ 0〜1(1 が最頻)。"""
    main = load_main().set_index("SampleID")
    cols = [f"PS_CAT_{i:02d}" for i in range(1, 57)]
    v = main[cols].apply(pd.to_numeric, errors="coerce")
    return pscat_values(v)


def affinity_features(meta: pd.DataFrame, use_pscat: bool = False) -> pd.DataFrame:
    """meta: qid, brand_name, category を持つ DataFrame。picat / scale 列(カンマ区切り文字列 or list)が
    あればそれを優先し、無ければブランド名→カテゴリの順で対応表を引く。
    返り値: ロング形式 (SampleID, qid, x_picat, x_picat_max, x_picat_first, x_scale) 全回答者×全設問。"""
    P, S = _picat_matrix(), _scale_matrix()
    F = _pscat_matrix() if use_pscat else None
    has_pc, has_sc = "picat" in meta.columns, "scale" in meta.columns
    rows = []
    for m in meta.itertuples():
        pc = _parse(m.picat) if has_pc else None
        sc = _parse(m.scale) if has_sc else None
        if pc is None:
            pc = BRAND_TO_PICAT.get(m.brand_name, CAT_TO_PICAT.get(m.category, []))
        if sc is None:
            sc = BRAND_TO_SCALE.get(m.brand_name, CAT_TO_SCALE.get(m.category, []))
        f = pd.DataFrame(index=P.index)
        f["qid"] = m.qid
        if pc:
            sub = P[[f"PI_CAT_{i:02d}" for i in pc]]
            f["x_picat"] = sub.mean(1)
            f["x_picat_max"] = sub.max(1)
            f["x_picat_first"] = sub.iloc[:, 0]
            if use_pscat:   # 同じカテゴリの購入「回数」(PS_CAT)
                subf = F[[f"PS_CAT_{i:02d}" for i in pc]]
                f["x_pscat"] = subf.mean(1)
                f["x_pscat_max"] = subf.max(1)
                f["x_pscat_first"] = subf.iloc[:, 0]
        else:
            f["x_picat"] = np.nan; f["x_picat_max"] = np.nan; f["x_picat_first"] = np.nan
            if use_pscat:
                f["x_pscat"] = np.nan; f["x_pscat_max"] = np.nan; f["x_pscat_first"] = np.nan
        f["x_scale"] = S[sc].mean(1) if sc else np.nan
        rows.append(f.reset_index())
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    from data import question_meta
    a = affinity_features(question_meta().head(4))
    print(a.describe())
