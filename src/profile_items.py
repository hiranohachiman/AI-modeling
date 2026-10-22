"""回答者プロファイルを「向きを揃えた項目行列」にする(LLM によるブランド→項目の関連付け用)。

  item_matrix()  → (Z: index=SampleID, columns=item、値は z スコア(高いほどその性質が強い), catalog: item→説明)
  python profile_items.py → config/llm_prof/items.csv(カタログ)を書き出す

項目:
  PI_xx  カテゴリ購入意向(PI_CAT_xx を反転: 高いほど買いたい)
  PS_xx  カテゴリ購入頻度・経験(PS_CAT_xx を反転: 高いほど頻繁/経験あり)
  SYM/HOB/SEN/GOODS  複数回答(1=あてはまる)
  CH_xx  チャネル利用頻度(反転)
  人口統計: FEMALE, AGE, MARRIED, HAS_CHILD, CHILD_U12, CHILD_TEEN, INCOME, ASSETS, HOME_OWNER, MORTGAGE, RENTER,
           JOB_HOMEMAKER, JOB_OFFICE, JOB_PARTTIME, JOB_STUDENT, JOB_NONE, SINGLE, COUPLE_ONLY, WITH_KIDS, INNOVATOR,
           DRUGSTORE_USER, CONVENIENCE_FREQ, DEPT_USER, PREF_TOKYO, PREF_OUTER
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from data import CFG, load_defn, load_main

DIR = CFG / "llm_prof"


def _codes(d: pd.DataFrame, var: str) -> dict[int, str]:
    r = d.loc[var]
    return {int(c): r[c] for c in d.columns if str(c).isdigit() and pd.notna(r[c])}


def _reverse(s: pd.Series, n: int) -> pd.Series:
    """1..n(1 が最も肯定/頻繁) → 0..1(高いほど肯定)。欠損はそのまま。"""
    return (n - s) / (n - 1) if n > 1 else s


@lru_cache(maxsize=None)
def item_matrix() -> tuple[pd.DataFrame, pd.DataFrame]:
    m = load_main().set_index("SampleID")
    d = load_defn("メインデータ").set_index("var")
    cols: dict[str, pd.Series] = {}
    cat: list[tuple[str, str]] = []

    def add(item: str, s: pd.Series, desc: str) -> None:
        cols[item] = pd.to_numeric(s, errors="coerce").astype(float)
        cat.append((item, desc))

    def short(label: str) -> str:
        import re
        label = label.replace("（購入意向）", "").replace("（購入回数）", "")
        mm = re.match(r"^(保有耐久消費財|気になる症状|消費価値観|趣味|チャネル利用頻度)（(.*)）$", label)
        return mm.group(2) if mm else label

    # PI_CAT: 反転(特殊コーディングは個別)
    for i in range(1, 57):
        v = f"PI_CAT_{i:02d}"; codes = _codes(d, v); s = m[v]
        if i == 13:
            val = s.map({1: 1.0, 2: 1.0, 3: 0.6, 4: 0.6, 5: 0.0})
        elif i == 14:
            val = s.map({1: 1.0, 2: 0.7, 3: 0.3, 4: 0.0})
        elif i == 15:
            val = s.map({1: 1.0, 2: 0.7, 3: 0.0})
        else:
            val = _reverse(s, len(codes))
        add(f"PI_{i:02d}", val, "購入意向: " + short(d.loc[v, "label"]))
    # PS_CAT: 反転(1 が最も頻繁/経験あり)
    for i in range(1, 57):
        v = f"PS_CAT_{i:02d}"; codes = _codes(d, v); s = m[v]
        if i == 16:
            val = s.map({1: 1.0, 2: 0.5, 3: 0.0})
        elif i == 17:
            val = s.map({1: 1.0, 2: 0.6, 3: 0.0})
        elif i in (27, 28, 29, 30):
            val = s.map({1: 1.0, 2: 0.8, 3: 0.4, 4: 0.0})
        else:
            val = _reverse(s, len(codes))
        add(f"PS_{i:02d}", val, "購入頻度・経験: " + short(d.loc[v, "label"]))
    # 複数回答ブロック
    for pre, name in (("SYM_", "症状"), ("HOB_", "趣味"), ("SEN_", "消費価値観"), ("GOODS_", "保有")):
        for v in [c for c in m.columns if c.startswith(pre) and c.endswith("_MA")]:
            lab = str(d.loc[v, "label"])
            if "あてはまるものはない" in lab or "その他" in lab or "特にない" in lab:
                continue
            add(v.replace("_MA", ""), m[v].fillna(0), f"{name}: " + short(lab))
    for v in [c for c in m.columns if c.startswith("CHANNEL_")]:
        add(v.replace("CHANNEL_", "CH_").replace("_MX", ""), _reverse(m[v], 7), "チャネル利用頻度: " + short(str(d.loc[v, "label"])))
    # 人口統計・派生
    add("FEMALE", (m["SEX_CD"] == 2).astype(float), "女性")
    add("AGE", m["AGE"], "年齢(高いほど高年齢、20〜59)")
    add("MARRIED", (m["MARRIAGE"] == 2).astype(float), "既婚")
    add("HAS_CHILD", (m["CHILD_CD"] == 1).astype(float), "子供あり")
    ages = m[[f"CHILD_AGE_{k}" for k in range(1, 6)]].apply(pd.to_numeric, errors="coerce")
    add("CHILD_U12", (ages.min(1) <= 12).astype(float), "12歳以下の子供あり")
    add("CHILD_TEEN", ((ages >= 13) & (ages <= 18)).any(axis=1).astype(float), "13〜18歳の子供あり")
    add("INCOME", m["INCOM_SA"], "世帯年収(高いほど高収入、12段階)")
    add("ASSETS", m["STK_CD"], "世帯金融資産(高いほど多い、10段階)")
    add("HOME_OWNER", m["HOME_CD"].isin([1, 2, 3, 4]).astype(float), "持ち家")
    add("MORTGAGE", m["HOME_CD"].isin([1, 3]).astype(float), "住宅ローン返済中")
    add("RENTER", m["HOME_CD"].isin([5, 6, 7, 8]).astype(float), "賃貸住宅")
    add("JOB_HOMEMAKER", (m["JOB_CD"] == 1).astype(float), "専業主婦・主夫")
    add("JOB_OFFICE", m["JOB_CD"].isin([3, 4, 5, 6, 7, 8, 12]).astype(float), "会社員・公務員・専門職")
    add("JOB_PARTTIME", m["JOB_CD"].isin([9, 13, 14]).astype(float), "パート・アルバイト・派遣")
    add("JOB_STUDENT", m["JOB_CD"].isin([15, 16, 17]).astype(float), "学生")
    add("JOB_NONE", (m["JOB_CD"] == 10).astype(float), "無職")
    add("SINGLE", (m["FAMILY_CD"] == 1).astype(float), "単身世帯")
    add("COUPLE_ONLY", (m["FAMILY_CD"] == 2).astype(float), "夫婦のみ世帯")
    add("WITH_KIDS", m["FAMILY_CD"].isin([3, 4]).astype(float), "未婚の子供と同居")
    add("INNOVATOR", _reverse(m["SENS2_SA"], 4), "消費先進度(高いほど新しいものを早く試す)")
    ds0 = [c for c in m.columns if c.startswith("DS_00_")]
    add("DRUGSTORE_USER", 1 - m[ds0].mean(1), "ドラッグストアを月1回以上利用")
    cv = [c for c in m.columns if c.startswith("CV_") and not c.startswith("CV_99")]
    add("CONVENIENCE_FREQ", m[cv].mean(1), "コンビニ利用頻度(高いほど頻繁)")
    dp0 = [c for c in m.columns if c.startswith("DP_00_")]
    add("DEPT_USER", 1 - m[dp0].mean(1), "百貨店を月1回以上利用")
    add("PREF_TOKYO", (m["PREF_CD"] == 13).astype(float), "東京都在住")
    add("PREF_OUTER", m["PREF_CD"].isin([8, 9, 10]).astype(float), "茨城・栃木・群馬在住")
    X = pd.DataFrame(cols)
    Z = (X - X.mean()) / X.std().replace(0, 1)
    Z = Z.fillna(0.0)
    catalog = pd.DataFrame(cat, columns=["item", "description"]).set_index("item")
    return Z, catalog


if __name__ == "__main__":
    DIR.mkdir(exist_ok=True)
    Z, catalog = item_matrix()
    catalog.to_csv(DIR / "items.csv")
    print(Z.shape, "→", DIR / "items.csv")
    print(catalog.head(8).to_string()); print(catalog.tail(8).to_string())
