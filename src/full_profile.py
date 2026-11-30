"""全データ（MAIN非PI + WEB 538 + MAG 132 + TV_SVD64）の完全クリーン回答者プロファイル＆補助設問カタログ。

特徴:
1. データ定義_2026.xlsx から全項目の日本語ラベルと値の向きを正確に取得し、
   すべて「大きいほど肯定的 / 高頻度 / 所有あり」に揃えた [0, 1] 値 (`X01`) と
   欠損補完済み z-score (`Xz`) を構築する。
2. `CAT_SCALE=sem` 準拠で PI_CAT / PS_CAT の非5択（2/3/4/6択）を正確に変換する。
3. 各項目にリーク防止用の `mask_group` と `train_cat`（学習16カテゴリとの対応）を付与し、
   Zero-Shot メタ学習・拡張プロファイル特徴・他カテゴリ転移で厳密にリークを遮断できる。
"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from category_map import picat_values, pscat_values
from data import ART, ROOT, load_main, load_table, question_meta

CACHE_DIR = ART / "cache"
CACHE_NPZ = CACHE_DIR / "full_profile_v1.npz"
CACHE_META = CACHE_DIR / "full_profile_v1_meta.csv"

# 16 尺度カテゴリ (PI_Scale_CC / CAT_INFO_CC) と学習カテゴリの対応
SCALE16_TO_TRAIN_CAT = {
    1: "real_estate",
    2: "car_insurance",  # 保険全般（life_ins/car_insurance/pet_ins 全部をケアするため別タグも持つ）
    3: "video",
    4: "recruitment",
    5: "payment",
    6: "loan",
    7: "travel",
    8: "beverage",
    9: "snack",
    10: "health_food",
    11: "restaurant",
    12: "beauty",
    13: "haircare",
    14: "otc_drug",
    15: "car",
    16: "appliance",
}

# PI_CAT / PS_CAT 番号 -> 学習カテゴリ（L2 厳密マスク用）
PICAT_TO_TRAIN_CAT = {
    2: "beverage", 3: "beverage", 4: "beverage", 5: "beverage", 6: "beverage",
    14: "beauty", 15: "beauty", 16: "beauty", 17: "beauty", 18: "beauty",
    19: "beauty", 20: "beauty", 21: "beauty", 22: "beauty", 23: "beauty", 24: "beauty",
    25: "car_maker", 26: "car_maker",
    33: "appliance", 34: "appliance",
    44: "real_estate", 45: "real_estate",
    46: "car_insurance", 47: "life_ins", 48: "pet_ins",
    51: "payment",
    52: "telecom",
    54: "video",
    55: "travel",
}


def _read_excel_labels() -> dict[str, str]:
    """データ定義_2026.xlsx の全シートから 変数名 -> 日本語ラベル辞書を作成。"""
    labels: dict[str, str] = {}
    xlsx = ROOT / "データ定義_2026.xlsx"
    for sheet in ["メインデータ", "Web利用状況", "雑誌閲読状況"]:
        df = pd.read_excel(xlsx, sheet_name=sheet, header=1)
        vcol, lcol = df.columns[0], df.columns[1]
        for v, l in zip(df[vcol], df[lcol]):
            if pd.notna(v) and str(v) != "SampleID" and pd.notna(l):
                labels[str(v).strip()] = str(l).strip()
    return labels


def _brand_ps_train_cat() -> dict[str, str]:
    """ブランドID (B0000xxxx) -> 学習カテゴリ (ない場合は 'ps_only')。"""
    meta = question_meta()
    bids = meta["qid"].astype(str).str.split("_").str[2]
    return dict(zip(bids, meta["category"]))


def _convert_column(col: str, s: pd.Series, source: str) -> tuple[np.ndarray, bool]:
    """列を [0, 1]（大きいほど肯定的/高頻度/保有あり）へ変換。対象外は (None, False)。"""
    v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)

    # 除外: ターゲット PI_01 / PI_02、純粋ID、非数値・自由記述系
    if col.startswith("PI_01_") or col.startswith("PI_02_") or col == "SampleID":
        return np.empty(0), False
    # 排他「あてはまるものはない」系は特徴としては持つが、向き反転ではなくそのまま 0/1 で保持
    if col.startswith("PI_CAT_"):
        # category_map.picat_values で厳密処理するので呼び出し側で扱う
        return np.empty(0), False
    if col.startswith("PS_CAT_"):
        return np.empty(0), False
    if col.startswith("PS_01_") or col.startswith("PS_02_"):
        # PS: 1=認知+購入/利用 -> 1.0, 2=認知のみ -> 0.5, 3=知らない -> 0.0 (実際は 1..5 or 1..4 もある)
        # 値域を確認: 1=最高(利用/購入あり) 〜 max=知らない なので (mx - v)/(mx - 1)
        valid = v[~np.isnan(v)]
        if len(valid) == 0:
            return np.empty(0), False
        mx = float(np.max(valid))
        mn = float(np.min(valid))
        if mx <= mn:
            return np.empty(0), False
        out = (mx - v) / (mx - mn)
        return np.clip(out, 0.0, 1.0), True

    # デモグラ連続・順序系（名義カテゴリ PREF_CD / JOB_CD / HOME_CD / FAMILY_CD はワンホット展開）
    if col == "SEX_CD":
        # 2=女性 -> 1.0, 1=男性 -> 0.0
        return (v == 2).astype(np.float64), True
    if col == "AGE":
        return np.clip((v - 15.0) / 55.0, 0.0, 1.0), True
    if col == "MARRIAGE":
        # 2=既婚 -> 1.0 (名義なので別途ワンホットも出すがここは既婚フラグ)
        return np.where(np.isnan(v), np.nan, (v == 2).astype(np.float64)), True
    if col == "CHILD_CD":
        return np.where(np.isnan(v), np.nan, (v == 1).astype(np.float64)), True
    if col == "CHILD_CD2":
        # 1..4人, 5=いない -> 0..1
        out = np.where(v == 5, 0.0, v / 4.0)
        out = np.where(np.isnan(v), np.nan, out)
        return np.clip(out, 0.0, 1.0), True
    if col.startswith("CHILD_AGE_"):
        return np.clip(v / 30.0, 0.0, 1.0), True
    if col == "BS_CD":
        return np.where(np.isnan(v), np.nan, (v == 1).astype(np.float64)), True
    if col in ("STK_CD", "INCOM_SA"):
        valid = v[~np.isnan(v)]
        if len(valid) == 0:
            return np.empty(0), False
        # 最後のコード（わからない/答えたくない等）は 99 や 12 などの場合があるので実測確認
        # STK_CD: 1..10 が金額, 11=わからない; INCOM_SA: 1..11 が金額, 12=わからない
        cap = 10.0 if col == "STK_CD" else 11.0
        out = np.where(v > cap, np.nan, (v - 1.0) / (cap - 1.0))
        return np.clip(out, 0.0, 1.0), True
    if col in ("PREF_CD", "JOB_CD", "HOME_CD", "FAMILY_CD"):
        # 名義変数は別途ワンホット展開するため単一列変換からは除外
        return np.empty(0), False

    # 昇順スケール
    if col.startswith("CV_"):
        return np.clip((v - 1.0) / 4.0, 0.0, 1.0), True
    if col == "RADIO_TIME":
        return np.clip((v - 1.0) / 6.0, 0.0, 1.0), True

    # 降順スケール（1が最高・最大、maxが最小・非利用）
    if col.startswith("CHANNEL_"):
        return np.clip((7.0 - v) / 6.0, 0.0, 1.0), True
    if col.startswith("NC_Scale_") or col.startswith("RF_Scale_"):
        return np.clip((7.0 - v) / 6.0, 0.0, 1.0), True
    if col.startswith("REC_Scale_"):
        return np.clip((5.0 - v) / 4.0, 0.0, 1.0), True
    if col == "SENS2_SA":
        return np.clip((4.0 - v) / 3.0, 0.0, 1.0), True
    if col.startswith("NET_Freq_"):
        return np.clip((7.0 - v) / 6.0, 0.0, 1.0), True
    if col.startswith("NET_Hour_"):
        return np.clip((8.0 - v) / 7.0, 0.0, 1.0), True

    # 0/1 二値列（SP, DS, DP, TRAIN, STATION, GOODS, GOODS2, SYM, HOB, SEN,
    # PI_Scale, NP, RADIO_*, PC, MOBILE, NET_Device, NET_Time, NET_OTHER, NET_WOMAN, CAT_INFO, MAG）
    valid = v[~np.isnan(v)]
    if len(valid) == 0:
        return np.empty(0), False
    uniq = set(np.unique(valid).tolist())
    if uniq.issubset({0.0, 1.0}):
        if len(uniq) < 2:
            return np.empty(0), False
        return v, True
    # まれな 1/2 二値 (1=はい, 2=いいえ)
    if uniq == {1.0, 2.0}:
        return np.where(np.isnan(v), np.nan, (v == 1.0).astype(np.float64)), True
    # その他の順序スケールは安全に [0, 1] 正規化
    mn, mx = float(np.min(valid)), float(np.max(valid))
    if mx > mn:
        return (v - mn) / (mx - mn), True
    return np.empty(0), False


def _assign_group_and_cat(col: str, source: str, b2cat: dict[str, str]) -> tuple[str, str, str]:
    """(kind, mask_group, train_cat) を返す。"""
    if col.startswith("PI_CAT_"):
        num = int(col.split("_")[2])
        return "pi_cat", f"cat_{num:02d}", PICAT_TO_TRAIN_CAT.get(num, "")
    if col.startswith("PS_CAT_"):
        num = int(col.split("_")[2])
        return "ps_cat", f"cat_{num:02d}", PICAT_TO_TRAIN_CAT.get(num, "")
    if col.startswith("PS_01_") or col.startswith("PS_02_"):
        bid = col.split("_", 2)[2]
        return "brand_ps", f"brand_{bid}", b2cat.get(bid, "ps_only")
    if col.startswith("PI_Scale_"):
        num = int(col.split("_")[2])
        return "pi_scale", f"scale16_{num:02d}", SCALE16_TO_TRAIN_CAT.get(num, "")
    if col.startswith("CAT_INFO_"):
        num = int(col.split("_")[2])
        return "cat_info", f"scale16_{num:02d}", SCALE16_TO_TRAIN_CAT.get(num, "")
    if col.startswith(("CV_", "SP_", "DS_", "DP_")):
        p = col.split("_")
        return "store", f"{p[0].lower()}_{p[1]}", ""
    if col.startswith("TRAIN_"):
        return "rail", col, ""
    if col.startswith("STATION_"):
        return "station", col, ""
    if col.startswith("GOODS2_") or col.startswith("GOODS_"):
        num = col.split("_")[1]
        return "goods", f"goods_{num}", ""
    if col.startswith(("SYM_", "HOB_", "SEN_")):
        return col.split("_")[0].lower(), col, ""
    if col.startswith(("NC_Scale_", "REC_Scale_", "RF_Scale_", "CHANNEL_")):
        return col.split("_")[0].lower(), col.split("_")[0].lower(), ""
    if col.startswith("NP_"):
        return "news", "news", ""
    if col.startswith("RADIO"):
        return "radio", "radio", ""
    if col.startswith("NET_Freq_") or col.startswith("NET_Hour_"):
        # NET_Freq と NET_Hour は同じサービスの別指標なので同じサービス番号でまとめるか個別
        return "web_net", col, ""
    if col.startswith("NET_Device_") or col.startswith("NET_Time_"):
        p = col.split("_")
        return "web_net_dt", f"netdt_{p[2]}", ""
    if col.startswith(("NET_OTHER_", "NET_WOMAN_", "MOBILE_", "PC_")):
        return "web_svc", col, ""
    if source == "mag":
        return "mag", col, ""
    return "demo", col, ""


def build_full_profile(force: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """全プロファイル行列を構築/ロードする。

    Returns:
        sids: (N,) SampleID 配列
        X01:  (N, M) float32 [0, 1]（欠損は NaN）
        Xz:   (N, M) float32 欠損 0 埋め標準化行列
        meta: DataFrame(col, source, kind, mask_group, train_cat, label, mean, std, non_na_rate, is_binary, is_aux_task)
    """
    if not force and CACHE_NPZ.exists() and CACHE_META.exists():
        z = np.load(CACHE_NPZ, allow_pickle=True)
        meta = pd.read_csv(CACHE_META, keep_default_na=False)
        return z["sids"], z["X01"], z["Xz"], meta

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    old_scale = os.environ.get("CAT_SCALE")
    os.environ["CAT_SCALE"] = "sem"
    try:
        labels = _read_excel_labels()
        b2cat = _brand_ps_train_cat()
        main = load_main().set_index("SampleID")
        web = load_table("web").set_index("SampleID").reindex(main.index)
        mag = load_table("mag").set_index("SampleID").reindex(main.index)
        sids = main.index.to_numpy()
        N = len(sids)

        cols_data: list[np.ndarray] = []
        meta_rows: list[dict] = []

        def add_col(name: str, arr: np.ndarray, source: str, label: str, kind: str,
                    mgrp: str, tcat: str, is_aux: bool = True) -> None:
            valid = arr[~np.isnan(arr)]
            if len(valid) < 50:
                return
            std = float(np.std(valid))
            if std < 1e-4:
                return
            mean = float(np.mean(valid))
            uniq = set(np.unique(np.round(valid, 4)).tolist())
            is_bin = uniq.issubset({0.0, 1.0})
            cols_data.append(arr.astype(np.float32))
            meta_rows.append({
                "col": name,
                "source": source,
                "kind": kind,
                "mask_group": mgrp,
                "train_cat": tcat,
                "label": label,
                "mean": mean,
                "std": std,
                "non_na_rate": float(len(valid) / N),
                "is_binary": int(is_bin),
                "is_aux_task": int(is_aux),
            })

        # 1. PI_CAT / PS_CAT (CAT_SCALE=sem で厳密変換!)
        pi_cat_cols = [c for c in main.columns if c.startswith("PI_CAT_")]
        pic = picat_values(main[pi_cat_cols].apply(pd.to_numeric, errors="coerce"))
        for c in pic.columns:
            arr = pic[c].to_numpy(dtype=np.float64)
            kind, mgrp, tcat = _assign_group_and_cat(c, "main", b2cat)
            add_col(c, arr, "main", labels.get(c, c), kind, mgrp, tcat, is_aux=True)

        ps_cat_cols = [c for c in main.columns if c.startswith("PS_CAT_")]
        psc = pscat_values(main[ps_cat_cols].apply(pd.to_numeric, errors="coerce"))
        for c in psc.columns:
            arr = psc[c].to_numpy(dtype=np.float64)
            kind, mgrp, tcat = _assign_group_and_cat(c, "main", b2cat)
            add_col(c, arr, "main", labels.get(c, c), kind, mgrp, tcat, is_aux=True)

        # 2. MAIN のその他全列
        for c in main.columns:
            if c.startswith(("PI_01_", "PI_02_", "PI_CAT_", "PS_CAT_")):
                continue
            arr, ok = _convert_column(c, main[c], "main")
            if not ok:
                continue
            kind, mgrp, tcat = _assign_group_and_cat(c, "main", b2cat)
            # デモグラは予測ターゲット(aux_task)にはせず入力専用にする
            # 排他項目 (_11_MX, _07_MX の「あてはまるものはない」) も aux_task 除外
            is_aux = kind not in ("demo", "news", "radio") and not c.endswith("_11_MX")
            add_col(c, arr, "main", labels.get(c, c), kind, mgrp, tcat, is_aux=is_aux)

        # 2b. 名義デモグラの主要ワンホット（都道府県・職業・住居・家族構成）
        pref_names = {
            8: "茨城県", 9: "栃木県", 10: "群馬県", 11: "埼玉県", 12: "千葉県",
            13: "東京都", 14: "神奈川県",
        }
        pv = pd.to_numeric(main["PREF_CD"], errors="coerce").to_numpy()
        for code, pname in pref_names.items():
            add_col(f"PREF_{code}", (pv == code).astype(np.float64), "main",
                    f"居住地（{pname}）", "demo", "demo_pref", "", is_aux=False)
        job_names = {
            1: "専業主婦・主夫", 2: "自営業", 3: "公務員", 4: "教職員", 5: "医師・医療",
            6: "会社経営", 7: "会社役員", 8: "会社員", 9: "フリーター", 10: "学生",
            11: "無職", 12: "その他職業",
        }
        jv = pd.to_numeric(main["JOB_CD"], errors="coerce").to_numpy()
        for code, jname in job_names.items():
            if np.sum(jv == code) >= 20:
                add_col(f"JOB_{code}", (jv == code).astype(np.float64), "main",
                        f"職業（{jname}）", "demo", "demo_job", "", is_aux=False)
        home_names = {
            1: "持ち家一戸建ローン有", 2: "持ち家一戸建ローン無",
            3: "持ち家マンションローン有", 4: "持ち家マンションローン無",
            5: "賃貸一戸建", 6: "賃貸マンション",
        }
        hv = pd.to_numeric(main["HOME_CD"], errors="coerce").to_numpy()
        for code, hname in home_names.items():
            if np.sum(hv == code) >= 20:
                add_col(f"HOME_{code}", (hv == code).astype(np.float64), "main",
                        f"住居形態（{hname}）", "demo", "demo_home", "", is_aux=False)
        fam_names = {
            1: "単身世帯", 2: "夫婦のみ世帯", 3: "夫婦と未婚の子",
            4: "ひとり親と子", 5: "夫婦と既婚の子", 6: "三世代同居",
        }
        fv = pd.to_numeric(main["FAMILY_CD"], errors="coerce").to_numpy()
        for code, fname in fam_names.items():
            if np.sum(fv == code) >= 20:
                add_col(f"FAM_{code}", (fv == code).astype(np.float64), "main",
                        f"家族構成（{fname}）", "demo", "demo_fam", "", is_aux=False)
        # 子供年齢帯フラグ（こどもちゃれんじ 0-6歳 vs 進研ゼミ 7-18歳 の決定的特徴!）
        c_ages = np.column_stack([
            pd.to_numeric(main[f"CHILD_AGE_{k}"], errors="coerce").to_numpy()
            for k in range(1, 6) if f"CHILD_AGE_{k}" in main.columns
        ])
        has_c06 = np.any((c_ages >= 0) & (c_ages <= 6), axis=1).astype(np.float64)
        has_c712 = np.any((c_ages >= 7) & (c_ages <= 12), axis=1).astype(np.float64)
        has_c1318 = np.any((c_ages >= 13) & (c_ages <= 18), axis=1).astype(np.float64)
        add_col("CHILD_0_6", has_c06, "main", "0〜6歳の未就学児がいる", "demo", "demo_child", "", is_aux=False)
        add_col("CHILD_7_12", has_c712, "main", "7〜12歳の小学生がいる", "demo", "demo_child", "", is_aux=False)
        add_col("CHILD_13_18", has_c1318, "main", "13〜18歳の中高生がいる", "demo", "demo_child", "", is_aux=False)

        # 3. WEB 全 538 列
        for c in web.columns:
            arr, ok = _convert_column(c, web[c], "web")
            if not ok:
                continue
            kind, mgrp, tcat = _assign_group_and_cat(c, "web", b2cat)
            # 細かすぎる Device/Time (273列) は入力特徴として保持、主要サービス・CAT_INFO・Freq/Hour は aux_task に採用!
            is_aux = (
                kind in ("cat_info", "web_net", "web_svc")
                and not c.endswith("_07_MX")
                and c not in ("PC_14_MA", "MOBILE_28_MA")
            )
            add_col(c, arr, "web", labels.get(c, c), kind, mgrp, tcat, is_aux=is_aux)

        # 4. 雑誌全 132 列
        for c in mag.columns:
            arr, ok = _convert_column(c, mag[c], "mag")
            if not ok:
                continue
            kind, mgrp, tcat = _assign_group_and_cat(c, "mag", b2cat)
            add_col(c, arr, "mag", f"雑誌閲読（{labels.get(c, c)}）", kind, mgrp, tcat, is_aux=True)

        X01 = np.column_stack(cols_data).astype(np.float32)
        meta = pd.DataFrame(meta_rows)
        means = meta["mean"].to_numpy(dtype=np.float32)[None, :]
        stds = np.maximum(meta["std"].to_numpy(dtype=np.float32), 1e-4)[None, :]
        Xz = np.where(np.isnan(X01), 0.0, (X01 - means) / stds).astype(np.float32)
        Xz = np.clip(Xz, -5.0, 5.0)

        np.savez_compressed(CACHE_NPZ, sids=sids, X01=X01, Xz=Xz)
        meta.to_csv(CACHE_META, index=False)
        return sids, X01, Xz, meta
    finally:
        if old_scale is None:
            os.environ.pop("CAT_SCALE", None)
        else:
            os.environ["CAT_SCALE"] = old_scale


@lru_cache(maxsize=1)
def load_full_profile() -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    return build_full_profile(force=False)


if __name__ == "__main__":
    sids, X01, Xz, meta = build_full_profile(force=True)
    print(f"Built full_profile_v1: X01={X01.shape}, Xz={Xz.shape}, aux_tasks={meta['is_aux_task'].sum()}")
    print(meta.groupby(["source", "kind"]).agg(
        n=("col", "count"), aux=("is_aux_task", "sum"), mean_na=("non_na_rate", "mean")
    ).to_string())
