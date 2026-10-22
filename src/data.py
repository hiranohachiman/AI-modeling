"""データ読み込みと設問メタ情報・ターゲット行列の構築。

- メインデータの空欄 ' ' は NaN に統一する
- 学習用の設問(PI_01_B*/PI_02_B*)ごとに選択肢体系・設問タイプ・陽性集合を定義する
- Y_bin  : 回答者×設問 の二値ターゲット (test_question_answer.csv と同じ「上位選択肢=1」規則)
- Y_ord  : 回答者×設問 の順序スコア (大きいほど前向き)。学習ターゲット候補
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
CFG = ROOT / "config"
ART.mkdir(exist_ok=True)
CFG.mkdir(exist_ok=True)

FILES = {
    "main": ROOT / "メインデータ_2026.csv",
    "web": ROOT / "Web利用状況_2026.csv",
    "mag": ROOT / "雑誌閲読状況_2026.csv",
    "tv": ROOT / "テレビ番組別視聴状況__2026.csv",
    "cm": ROOT / "テレビCM出稿データ_2026.csv",
    "defn": ROOT / "データ定義_2026.xlsx",
    "test": ROOT / "test.csv",
    "test_q": ROOT / "test_question.csv",
    "test_qa": ROOT / "test_question_answer.csv",
    "sample": ROOT / "sample_submission.csv",
}

# 選択肢体系 → (陽性とする選択肢値の集合, 設問タイプ名)
# test_question_answer.csv の規則(上位2択=1)に合わせる。学習側にしかない体系は類推で定義。
POSITIVE_RULES: dict[str, tuple[set[int], str]] = {
    "ぜひ買いたい/買いたい/わからない/買いたくない": ({1, 2}, "buy"),
    "ぜひ利用したい/利用したい/どちらでもない/利用したくない": ({1, 2}, "use"),
    "ぜひ利用したい/利用したい/わからない/利用したくない": ({1, 2}, "use"),
    "ぜひ利用したい/利用したい/どちらでもない/利用したくない/まったく利用したくない": ({1, 2}, "use"),
    "好感をもっている/やや好感をもっている/どちらともいえない/あまり好感をもっていない/好感をもっていない": ({1, 2}, "favor"),
    "ぜひ契約したい（既に契約している）/やや契約したい/どちらともいえない/あまり契約したくない/まったく契約したくない": ({1, 2}, "contract"),
    "加入・継続したい/やや加入・継続したい/どちらともいえない/加入・継続したくない": ({1, 2}, "subscribe"),
    "既に口座を持っている/開設したい/どちらかといえば開設したい/どちらともいえない/開設したいとは思わない": ({1, 2}, "account"),
    "購入を検討する第一候補である/購入を検討する候補の１台である/興味はある/わからない/興味がない": ({1, 2}, "car_model"),
    # 学習側のみ。テストの車種設問(第一候補/候補の1台=1, 興味はある=0)に合わせ「候補にしてもよい」までを陽性とする(要検討)
    "このメーカーの車種を買いたいと思っている/お店に見に行きたい/試乗したい/購入検討の際に候補にしてもよい/このメーカーの車種の情報を集めてみたい/興味はある/興味はない": ({1, 2, 3, 4}, "car_maker"),
    # 学習側のみ。企業認知(意向ではない)。上位2択=「内容を知っている」
    "事業・取組内容を詳しく知っている/事業・取組内容の概要は知っている/名前だけ知っている/知らない": ({1, 2}, "corp_aware"),
}


def _na(df: pd.DataFrame) -> pd.DataFrame:
    """' ' や '' を NaN にし、数値化できる列は数値化する。"""
    obj = df.select_dtypes(include="object").columns
    for c in obj:
        s = df[c].astype(str).str.strip()
        s = s.where(s != "", np.nan).where(s != "nan", np.nan)
        num = pd.to_numeric(s, errors="coerce")
        df[c] = num if num.notna().sum() >= s.notna().sum() * 0.99 else s
    return df


@lru_cache(maxsize=None)
def load_main() -> pd.DataFrame:
    cache = ART / "main.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    df = _na(pd.read_csv(FILES["main"], low_memory=False))
    df.to_parquet(cache)
    return df


@lru_cache(maxsize=None)
def load_table(name: str) -> pd.DataFrame:
    """web / mag / tv を NaN 統一して読み込む(キャッシュあり)。"""
    cache = ART / f"{name}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    df = _na(pd.read_csv(FILES[name], low_memory=False))
    df.to_parquet(cache)
    return df


@lru_cache(maxsize=None)
def load_defn(sheet: str = "メインデータ") -> pd.DataFrame:
    df = pd.read_excel(FILES["defn"], sheet_name=sheet, header=None, skiprows=2)
    cols = ["var", "label", "note", "blank"] + [str(c) for c in list(range(0, 21)) + ["999"]]
    df.columns = cols[: df.shape[1]]
    return df


@lru_cache(maxsize=None)
def question_meta() -> pd.DataFrame:
    """学習用設問(PI_01_B*/PI_02_B*)のメタ情報。

    columns: qid, brand_code, wave, brand_name, survey_date, qtext, choices, n_choices,
             positive(set), qtype, category(config/brands.csv から), l3_holdout
    """
    d = load_defn()
    pi = d[d["var"].astype(str).str.match(r"PI_0[12]_B\d+")].copy()
    pi["qid"] = pi["var"]
    pi["brand_code"] = pi["qid"].str.split("_").str[-1]
    pi["wave"] = pi["qid"].str[3:5].astype(int)
    pi["brand_name"] = pi["label"].str.extract(r"^(.*?)（")[0].str.strip()
    pi["survey_date"] = pi["label"].str.extract(r"（(\d\d/\d\d)）")[0]
    pi["qtext"] = pi["label"].str.extract(r"：(.*)$")[0]
    pi["choices"] = pi[[str(i) for i in range(1, 8)]].apply(
        lambda r: "/".join([str(x) for x in r if pd.notna(x)]), axis=1
    )
    pi["n_choices"] = pi["choices"].str.count("/") + 1
    unknown = set(pi["choices"]) - set(POSITIVE_RULES)
    if unknown:
        raise ValueError(f"未定義の選択肢体系: {unknown}")
    pi["positive"] = pi["choices"].map(lambda c: POSITIVE_RULES[c][0])
    pi["qtype"] = pi["choices"].map(lambda c: POSITIVE_RULES[c][1])
    pi = pi[["qid", "brand_code", "wave", "brand_name", "survey_date", "qtext", "choices", "n_choices", "positive", "qtype"]]
    brands = CFG / "brands.csv"
    if brands.exists():
        b = pd.read_csv(brands, dtype={"brand_code": str})
        pi = pi.merge(b[["brand_code", "category", "l3_holdout"]], on="brand_code", how="left")
    return pi.reset_index(drop=True)


@lru_cache(maxsize=None)
def target_matrices() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(Y_raw, Y_bin, Y_ord) いずれも index=SampleID, columns=qid。未回答は NaN。

    Y_ord は n_choices - value + 1 (大きいほど前向き) を [0,1] に正規化。
    """
    main = load_main().set_index("SampleID")
    meta = question_meta()
    raw = main[meta["qid"].tolist()].apply(pd.to_numeric, errors="coerce")
    ybin = pd.DataFrame(index=raw.index, columns=raw.columns, dtype=float)
    yord = pd.DataFrame(index=raw.index, columns=raw.columns, dtype=float)
    for _, m in meta.iterrows():
        v = raw[m.qid]
        ybin[m.qid] = v.isin(list(m.positive)).astype(float).where(v.notna())
        yord[m.qid] = ((m.n_choices - v) / (m.n_choices - 1)).where(v.notna())
    return raw, ybin, yord


def to_long(Y: pd.DataFrame, value_name: str = "y") -> pd.DataFrame:
    s = Y.stack(future_stack=True).dropna()
    s.index.names = ["SampleID", "qid"]
    return s.rename(value_name).reset_index()


def ps_columns() -> dict[str, list[str]]:
    """brand_code → 対応する PS_ 列(認知・購入経験)。検証時に抜いたブランドの PS も除外するため。"""
    main = load_main()
    out: dict[str, list[str]] = {}
    for c in main.columns:
        m = re.match(r"PS_0[12]_(B\d+)$", c)
        if m:
            out.setdefault(m.group(1), []).append(c)
    return out


if __name__ == "__main__":
    meta = question_meta()
    raw, yb, yo = target_matrices()
    print(meta.head())
    print("設問数:", len(meta), " 回答者数:", len(yb), " 陽性率:", round(np.nanmean(yb.values), 4))
    print(meta.groupby("qtype").size())
