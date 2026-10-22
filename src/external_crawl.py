"""外部情報の収集(ブランド単位): 楽天市場の検索結果(件数・レビュー)と Wikipedia(日本語版)の閲覧数。

  python external_crawl.py            # config/external/rakuten.csv, wikipedia.csv を作る(既存行はスキップ)

楽天: 検索ページ HTML から 総ヒット件数(meta description の「N件」)、上位商品の ratingValue / reviewCount(JSON-LD)を取る。
Wikipedia: 検索 API で最上位記事を引き、直近 12 か月の閲覧数(Wikimedia REST)、記事サイズ、言語間リンク数を取る。
いずれも 1 リクエストごとに待ち時間を置く。取得できなければ欠損のまま。
"""
from __future__ import annotations

import re
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

from data import CFG

OUT = CFG / "external"
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"}
WIKI_UA = {"User-Agent": "BrandSurveyResearch/1.0 (local academic data analysis; contact: research@example.org) python-requests"}


def clean(name: str) -> str:
    return re.sub(r"\s+", " ", name.replace("_企業認知", "").replace("\u3000", " ")).strip()


def rakuten(q: str) -> dict:
    url = f"https://search.rakuten.co.jp/search/mall/{requests.utils.quote(q)}/"
    r = requests.get(url, headers=UA, timeout=25)
    if r.status_code != 200:
        return {"rk_status": r.status_code}
    t = r.text
    m = re.search(r"「[^」]*」([\d,]+)件", t)
    hits = int(m.group(1).replace(",", "")) if m else 0
    ratings = [float(x) for x in re.findall(r"ratingValue\\?\":\s*\\?\"?([\d.]+)", t)]
    counts = [int(x) for x in re.findall(r"reviewCount\\?\":\s*\\?\"?(\d+)", t)]
    n = min(len(ratings), len(counts))
    ratings, counts = np.array(ratings[:n]), np.array(counts[:n])
    out = {"rk_status": 200, "rk_hits": hits, "rk_n_rated": int(n), "rk_review_sum": int(counts.sum()) if n else 0}
    if n and counts.sum() > 0:
        out["rk_rating_w"] = float((ratings * counts).sum() / counts.sum())
        out["rk_rating_mean"] = float(ratings.mean())
        out["rk_review_max"] = int(counts.max())
    return out


AGE_MID = {"10代": 15, "20代": 25, "30代": 35, "40代": 45, "50代": 55, "60代": 65, "70代": 75, "80代": 85}


def rakuten_reviews(q: str, n_items: int = 3) -> dict:
    """楽天レビュー: 検索結果の上位商品(最大 n_items)のレビュー1ページ目から、投稿者の性別・年代、用途(自分用/プレゼント)、
    リピート有無を集計。投稿者属性は「|名前さん|女性|50代|」の並びで現れる。"""
    url = f"https://search.rakuten.co.jp/search/mall/{requests.utils.quote(q)}/"
    t = requests.get(url, headers=UA, timeout=25).text
    urls = []
    for u in re.findall(r"https://review\.rakuten\.co\.jp/item/1/[\w\-]+/[\d.]+/", t):
        if u not in urls:
            urls.append(u)
    sexes, ages, selfuse, gift, repeat, first, n = [], [], 0, 0, 0, 0, 0
    for u in urls[:n_items]:
        time.sleep(1.0)
        r = requests.get(u, headers=UA, timeout=25)
        if r.status_code != 200:
            continue
        txt = re.sub(r"\|+", "|", re.sub(r"<[^>]+>", "|", r.text))
        for sex, age in re.findall(r"さん\|(男性|女性)\|(\d0代)\|", txt):
            sexes.append(sex); ages.append(AGE_MID.get(age, np.nan))
        n += len(re.findall(r"不適切レビュー報告", txt))
        selfuse += txt.count("自分用｜"); gift += txt.count("プレゼント｜") + txt.count("家族用｜")
        repeat += txt.count("｜リピート"); first += txt.count("｜はじめて")
    out = {"rv_items": len(urls[:n_items]), "rv_n": n, "rv_n_attr": len(sexes)}
    if sexes:
        out["rv_fem"] = float(np.mean([s == "女性" for s in sexes]))
        out["rv_age"] = float(np.nanmean(ages))
        for a in (25, 35, 45, 55):
            out[f"rv_age{a}"] = float(np.mean([x == a for x in ages]))
        out["rv_age65"] = float(np.mean([x >= 65 for x in ages]))
    if selfuse + gift:
        out["rv_selfuse"] = selfuse / (selfuse + gift)
    if repeat + first:
        out["rv_repeat"] = repeat / (repeat + first)
    return out


_UNIT = re.compile(r"(\d+)\s*(本|枚|個|袋|包|錠|缶|パック|箱|回分|足|粒|セット|入)")
_MUL = re.compile(r"[×xX]\s*(\d+)")
_VOL = re.compile(r"(\d+(?:\.\d+)?)\s*(ml|mL|ML|L|ℓ|g|kg)")


def parse_qty(name: str) -> tuple[float, float | None]:
    """商品名から 個数(本・枚・個… と ×N の積) と 総容量 ml/g(あれば) を推定。例 '500ml×24本' → (24, 12000)。"""
    s = name.replace("，", ",").replace(",", "")
    cnt = 1.0
    units = [int(x) for x, _ in _UNIT.findall(s)]
    muls = [int(x) for x in _MUL.findall(s)]
    if units:
        cnt = max(units)            # '2ケース 48本' のような表記では大きい方(総数)を採る
    elif muls:
        cnt = muls[-1]
    if units and muls and max(units) < max(muls):
        cnt = max(muls)
    vol = None
    m = _VOL.search(s)
    if m:
        v = float(m.group(1)); u = m.group(2)
        v = v * 1000 if u in ("L", "ℓ", "kg") else v
        vol = v * (cnt if cnt > 1 else 1)
    return cnt, vol


def rakuten_prices(q: str) -> dict:
    """楽天検索結果(JSON-LD ItemList)の商品名と価格から、小売価格の中央値・最安値、単位価格(1 個・100ml あたり)の中央値。"""
    import json
    url = f"https://search.rakuten.co.jp/search/mall/{requests.utils.quote(q)}/"
    r = requests.get(url, headers=UA, timeout=25)
    if r.status_code != 200:
        return {"pr_status": r.status_code}
    items = []
    for s in re.findall(r'<script type="application/ld\+json">(.*?)</script>', r.text, re.S):
        try:
            j = json.loads(s)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(j, dict) and j.get("@type") == "ItemList":
            for e in j.get("itemListElement", []):
                it = e.get("item", {}); price = it.get("offers", {}).get("price")
                if price:
                    items.append((str(it.get("name", "")), float(price)))
    out = {"pr_status": 200, "pr_n": len(items)}
    if not items:
        return out
    prices = np.array([p for _, p in items])
    per_unit, per_100 = [], []
    for name, p in items:
        cnt, vol = parse_qty(name)
        per_unit.append(p / cnt)
        if vol and vol > 0:
            per_100.append(p / vol * 100)
    out.update(pr_median=float(np.median(prices)), pr_min=float(prices.min()), pr_q25=float(np.percentile(prices, 25)),
               pr_unit_median=float(np.median(per_unit)), pr_unit_min=float(np.min(per_unit)), pr_n_vol=len(per_100))
    if len(per_100) >= 3:
        out["pr_per100_median"] = float(np.median(per_100))
    return out


def yahoo(q: str) -> dict:
    """Yahoo!ショッピング検索: 総件数(「N件中」)、上位商品のレビュー数・平均(商品 JSON の review.count/average)。"""
    r = requests.get("https://shopping.yahoo.co.jp/search", params={"p": q}, headers=UA, timeout=25)
    if r.status_code != 200:
        return {"yh_status": r.status_code}
    t = r.text
    m = re.search(r"countTotal\">([\d,]+)<", t)
    hits = int(m.group(1).replace(",", "")) if m else 0
    revs = re.findall(r"\"review\":\{[^{}]*?\"count\":(\d+),[^{}]*?\"average\":([\d.]+)", t)
    counts = np.array([int(c) for c, _ in revs]); avgs = np.array([float(a) for _, a in revs])
    out = {"yh_status": 200, "yh_hits": hits, "yh_n_rated": len(revs), "yh_review_sum": int(counts.sum()) if len(revs) else 0}
    if len(revs) and counts.sum() > 0:
        out["yh_rating_w"] = float((avgs * counts).sum() / counts.sum()); out["yh_rating_mean"] = float(avgs.mean())
        out["yh_review_max"] = int(counts.max())
    return out


def get_json(url: str, **kw) -> dict:
    """429 等なら待って最大 4 回やり直す。"""
    for i in range(4):
        r = requests.get(url, headers=WIKI_UA, timeout=20, **kw)
        if r.status_code == 200 and "json" in r.headers.get("content-type", ""):
            return r.json()
        time.sleep(15 * (i + 1))
    raise RuntimeError(f"status {r.status_code}")


def wikipedia(q: str) -> dict:
    api = "https://ja.wikipedia.org/w/api.php"
    hits = get_json(api, params={"action": "query", "list": "search", "srsearch": q, "format": "json", "srlimit": 1}).get("query", {}).get("search", [])
    if not hits:
        return {"wp_found": 0}
    title = hits[0]["title"]
    out = {"wp_found": 1, "wp_title": title, "wp_title_match": int(q.lower().replace(" ", "") in title.lower().replace(" ", ""))}
    pages = get_json(api, params={"action": "query", "titles": title, "prop": "info|langlinks", "lllimit": 500, "format": "json"}).get("query", {}).get("pages", {})
    for p in pages.values():
        out["wp_length"] = p.get("length", np.nan)
        out["wp_langlinks"] = len(p.get("langlinks", []))
    end = date.today().replace(day=1) - timedelta(days=1)
    start = (end.replace(day=1) - timedelta(days=360)).replace(day=1)
    pv = requests.get(f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/ja.wikipedia/all-access/user/"
                      f"{requests.utils.quote(title.replace(' ', '_'), safe='')}/monthly/{start:%Y%m%d}/{end:%Y%m%d}", headers=WIKI_UA, timeout=20)
    if pv.status_code == 200:
        items = pv.json().get("items", [])
        out["wp_views_12m"] = int(sum(i["views"] for i in items)); out["wp_months"] = len(items)
    return out


def run(fn, fname: str, sleep: float) -> pd.DataFrame:
    OUT.mkdir(exist_ok=True)
    path = OUT / fname
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["brand_name"])
    if "error" in done.columns:          # 失敗した行はやり直す
        done = done[done["error"].isna()].drop(columns=["error"])
    names = pd.read_csv(CFG / "brand_attributes.csv")["brand_name"].tolist()
    rows = done.to_dict("records")
    have = set(done["brand_name"])
    for i, b in enumerate(names):
        if b in have:
            continue
        q = clean(b)
        try:
            d = fn(q)
        except Exception as e:  # noqa: BLE001
            d = {"error": str(e)[:80]}
        d["brand_name"] = b; d["query"] = q
        rows.append(d)
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"[{fname}] {i + 1}/{len(names)} {q}: {d}", flush=True)
        time.sleep(sleep)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["rakuten", "yahoo", "wikipedia"]
    if "rakuten" in which:
        run(rakuten, "rakuten.csv", 2.0)
    if "yahoo" in which:
        run(yahoo, "yahoo.csv", 2.0)
    if "reviews" in which:
        run(rakuten_reviews, "rakuten_reviews.csv", 2.0)
    if "prices" in which:
        run(rakuten_prices, "rakuten_prices.csv", 2.0)
    if "wikipedia" in which:
        run(wikipedia, "wikipedia.csv", 4.0)       # API は 429 を返しやすいので間隔を広めに
