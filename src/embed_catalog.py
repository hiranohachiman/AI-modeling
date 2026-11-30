"""全プロファイル項目(1,775) + 学習設問(188) + テスト設問(138) のリッチテキスト構築＆
ruri-v3-310m + multilingual-e5-large (MPS) による非対称(query/passage)埋め込みキャッシュ生成。

使い方:
  1. テキストカタログ生成 (3.10.0, pandas利用):
     python3 src/embed_catalog.py --build_texts
  2. MPS 埋め込み生成 (experiments, transformers利用, pandas不要):
     /Users/shinnosukehirano/.pyenv/versions/experiments/bin/python3 src/embed_catalog.py --encode
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
CFG = ROOT / "config"
CACHE_EMB = ART / "cache" / "item_q_embeds_v2.npz"
CACHE_TXT = ART / "cache" / "item_q_texts_v2.csv"

KIND_PREFIX = {
    "pi_cat": "購入・利用意向",
    "ps_cat": "購入・利用経験",
    "brand_ps": "ブランド認知・利用経験",
    "pi_scale": "製品関心・関与度",
    "cat_info": "Web情報検索",
    "store": "店舗利用",
    "rail": "利用鉄道路線",
    "station": "利用駅",
    "goods": "耐久財保有・購入意向",
    "sym": "健康・身体の症状",
    "hob": "趣味・レジャー",
    "sen": "消費価値観",
    "nc": "認知欲求",
    "rec": "購買行動・推奨傾向",
    "rf": "心理・制御焦点",
    "channel": "購買チャネル利用",
    "web_net": "Web・SNS・アプリ利用",
    "web_net_dt": "Web利用デバイス・時間帯",
    "web_svc": "オンラインサービス利用",
    "mag": "雑誌閲読",
    "news": "新聞購読",
    "radio": "ラジオ聴取",
    "demo": "回答者属性",
}

CAT_JA = {
    # 学習 16 カテゴリ
    "appliance": "白物家電・洗濯機・掃除機・生活家電",
    "bank": "銀行・金融機関・普通預金口座",
    "beauty": "化粧品・スキンケア・美容液・美白・フェイスマスク",
    "beverage": "清涼飲料・お茶・紅茶・水・ドリンク",
    "biz_tool": "ビジネスツール・Web会議・チャット・業務用IT",
    "car_insurance": "自動車保険・損害保険・ダイレクト保険",
    "car_maker": "自動車メーカー・乗用車",
    "car_model": "自動車車種・軽自動車・ミニバン・EV電気自動車",
    "delivery": "フードデリバリー・宅配・出前サービス",
    "housing_info": "住宅情報・賃貸物件検索サイト・不動産ポータル",
    "job": "求人・アルバイト・転職情報サイト",
    "life_insurance": "生命保険・医療保険・がん保険",
    "payment": "スマホ決済・QRコード決済・電子マネー・キャッシュレス",
    "real_estate": "不動産会社・マンション分譲・住宅デベロッパー",
    "telecom": "携帯電話・格安スマホ・通信キャリア",
    "video": "動画配信サービス・サブスク・VOD・テレビ配信",
    # テスト固有カテゴリ
    "antifungal": "水虫薬・皮膚薬・市販外用医薬品",
    "apparel": "スーツ・紳士服・アパレル・ビジネスウェア",
    "barley_tea": "麦茶・ペットボトル茶飲料",
    "beauty_supplement": "美容サプリメント・コラーゲン・美白内服薬・健康食品",
    "beer": "ビール・発泡酒・アルコール飲料",
    "black_tea": "紅茶飲料・ミルクティー・レモンティー",
    "blood_donation": "献血・日本赤十字社・社会貢献活動",
    "calpis": "乳酸菌飲料・カルピス・希釈飲料",
    "carbonated": "炭酸飲料・ソーダ・サイダー・コーラ",
    "coffee": "缶コーヒー・ペットボトルコーヒー・ブラック・ラテ",
    "deodorizer": "消臭剤・芳香剤・布用消臭スプレー・日用品",
    "education": "通信教育・学習教材・英会話・幼児教育・子ども向け学習",
    "fabric_softener": "柔軟剤・衣料用仕上げ剤・洗濯日用品",
    "fast_food": "ファストフード・ハンバーガー・外食チェーン",
    "green_tea": "緑茶飲料・ペットボトル日本茶",
    "haircare": "ヘアケア・シャンプー・トリートメント・インバス用品",
    "housing": "ハウスメーカー・注文住宅・戸建て住宅建築",
    "juice": "果汁飲料・フルーツジュース・ビタミン飲料",
    "lactic": "乳酸菌飲料・ヨーグルトドリンク・腸活・免疫ケア飲料",
    "laundry": "洗濯用洗剤・衣料用洗剤・漂白剤・家庭用洗剤",
    "liquor": "酒類・ジン・梅酒・チューハイ・アルコール飲料",
    "loan": "カードローン・消費者金融・キャッシング・借り入れ",
    "moving": "引越しサービス・運送・転居業者",
    "oral_care": "オーラルケア・入れ歯洗浄剤・歯磨き・デンタルケア",
    "otc_vitamin": "市販ビタミン剤・しみそばかす内服薬・第3類医薬品",
    "railway": "鉄道会社・電車・私鉄・JR・通勤通学路線",
    "restaurant": "ファミリーレストラン・ファミレス・外食チェーン店",
    "sparkling_water": "強炭酸水・無糖炭酸水・スパークリングウォーター",
    "topical_analgesic": "湿布薬・外用鎮痛消炎薬・肩こり腰痛貼り薬・市販医薬品",
    "travel": "旅行予約サイト・ホテル予約・国内旅行・ツアー",
    "water": "ミネラルウォーター・天然水・ペットボトル水",
}

QTYPE_JA = {
    "buy": "今後の購入意向",
    "use": "今後の利用意向",
    "account": "口座開設・契約意向",
    "buy_car": "自動車購入検討意向",
    "contract": "契約・加入意向",
    "favor": "企業・ブランドへの好感",
    "visit": "来店・利用意向",
    "do": "参加・利用意向",
    "interest": "興味・関心",
    "loan": "カードローン借入検討意向",
}


def _clean_qtext(s: str) -> str:
    s = str(s).strip()
    if "：" in s:
        s = s.split("：", 1)[1].strip()
    return s


def _attr_tags(row) -> str:
    import pandas as pd

    tags = []
    fem = float(row.get("fem", 0.0)) if pd.notna(row.get("fem")) else 0.0
    if fem >= 0.6:
        tags.append("女性向け")
    elif fem <= -0.4:
        tags.append("男性向け")
    age = float(row.get("age", 40.0)) if pd.notna(row.get("age")) else 40.0
    if age >= 50:
        tags.append("シニア・中高年向け")
    elif age <= 30:
        tags.append("若年層向け")
    if float(row.get("kids", 0.0) if pd.notna(row.get("kids")) else 0.0) >= 0.5:
        tags.append("子ども・子育て世帯向け")
    if float(row.get("health", 0.0) if pd.notna(row.get("health")) else 0.0) >= 0.5:
        tags.append("健康・ケア志向")
    return "、".join(tags)


def build_text_catalog() -> None:
    import pandas as pd
    from data import question_meta
    from full_profile import load_full_profile

    (ART / "cache").mkdir(parents=True, exist_ok=True)
    _, _, _, pmeta = load_full_profile()
    attr = pd.read_csv(CFG / "brand_attributes_v2.csv").set_index("brand_name")

    # テスト設問文を test_question.csv から読み込み
    tq_raw = pd.read_csv(ROOT / "test_question.csv", dtype=str)
    qtext_map = dict(zip(tq_raw["QuestionID"], tq_raw["設問文"].map(_clean_qtext)))

    rows = []
    for idx, r in pmeta.iterrows():
        kp = KIND_PREFIX.get(r["kind"], r["kind"])
        txt = f"{kp}：{r['label']}"
        rows.append({"id": r["col"], "role": "profile", "profile_idx": int(idx), "text": txt})

    # 学習設問 (188)
    tr = question_meta()
    for _, r in tr.iterrows():
        b = str(r["brand_name"])
        cat = str(r["category"])
        cat_ja = CAT_JA.get(cat, cat)
        qt = QTYPE_JA.get(str(r["qtype"]), str(r["qtype"]))
        qtext = _clean_qtext(r["qtext"])
        tags = _attr_tags(attr.loc[b]) if b in attr.index else ""
        tag_s = f"（{tags}）" if tags else ""
        txt = f"{cat_ja}の{qt}：{b}{tag_s}。{qtext}"
        rows.append({"id": str(r["qid"]), "role": "train_q", "profile_idx": -1, "text": txt})

    # テスト設問 (138)
    te = pd.read_csv(CFG / "test_questions.csv", dtype=str)
    for _, r in te.iterrows():
        qid = str(r["qid"])
        b = str(r["brand_name"])
        tcat = str(r["test_category"]) if pd.notna(r.get("test_category")) else ""
        cat_ja = CAT_JA.get(tcat, tcat)
        qt = QTYPE_JA.get(str(r.get("qtype", "")), str(r.get("qtype", "")))
        qtext = qtext_map.get(qid, "")
        tags = _attr_tags(attr.loc[b]) if b in attr.index else ""
        tag_s = f"（{tags}）" if tags else ""
        txt = f"{cat_ja}の{qt}：{b}{tag_s}。{qtext}"
        rows.append({"id": qid, "role": "test_q", "profile_idx": -1, "text": txt})

    pd.DataFrame(rows).to_csv(CACHE_TXT, index=False)
    print(f"Saved text catalog: {CACHE_TXT} ({len(rows)} rows)")


def _center_norm(X: np.ndarray, mu: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """異方性除去（全体平均を引いて再L2正規化）でコサイン類似度の識別力を大幅強化。"""
    if mu is None:
        mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    Xc = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-6)
    return Xc.astype(np.float32), mu.astype(np.float32)


def encode_all() -> None:
    import torch
    from transformers import AutoModel, AutoTokenizer

    rows = []
    with open(CACHE_TXT, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)

    ids = np.array([r["id"] for r in rows])
    roles = np.array([r["role"] for r in rows])
    texts = [r["text"] for r in rows]

    @torch.no_grad()
    def _encode_hf(model_name: str, prefix: str, batch_size: int = 64, max_len: int = 160) -> np.ndarray:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        mdl = AutoModel.from_pretrained(model_name, local_files_only=True, dtype=torch.float16).to(device)
        mdl.eval()
        pref_texts = [prefix + t for t in texts]
        out = []
        for i in range(0, len(pref_texts), batch_size):
            batch = pref_texts[i:i + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
            res = mdl(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (res.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            out.append(emb.cpu().numpy().astype(np.float32))
        del mdl
        if device.type == "mps":
            torch.mps.empty_cache()
        return np.vstack(out)

    print(f"Encoding {len(texts)} texts (v2 clean Japanese) with ruri-v3-310m and multilingual-e5-large on MPS...")
    ruri_q = _encode_hf("cl-nagoya/ruri-v3-310m", "検索クエリ: ")
    ruri_p = _encode_hf("cl-nagoya/ruri-v3-310m", "検索文書: ")
    e5_q = _encode_hf("intfloat/multilingual-e5-large", "query: ")
    e5_p = _encode_hf("intfloat/multilingual-e5-large", "passage: ")

    # 異方性除去 (All-but-the-Top centering)
    ruri_qc, _ = _center_norm(ruri_q)
    ruri_pc, _ = _center_norm(ruri_p)
    e5_qc, _ = _center_norm(e5_q)
    e5_pc, _ = _center_norm(e5_p)

    # ruri (日本語特化) と e5 を等重み結合して再正規化
    E_query = np.hstack([ruri_qc, e5_qc]).astype(np.float32)
    E_passage = np.hstack([ruri_pc, e5_pc]).astype(np.float32)
    E_query /= np.maximum(np.linalg.norm(E_query, axis=1, keepdims=True), 1e-6)
    E_passage /= np.maximum(np.linalg.norm(E_passage, axis=1, keepdims=True), 1e-6)

    np.savez_compressed(
        CACHE_EMB,
        ids=ids,
        roles=roles,
        ruri_q=ruri_qc,
        ruri_p=ruri_pc,
        e5_q=e5_qc,
        e5_p=e5_pc,
        E_query=E_query,
        E_passage=E_passage,
    )
    print(f"Saved {CACHE_EMB}: E_query={E_query.shape}, E_passage={E_passage.shape}")

    # ゼロショット検索健全性チェック (brand_ps 除くプロファイル項目から Top-5)
    prof_idx = [i for i, r in enumerate(rows) if r["role"] == "profile" and not r["id"].startswith(("PS_01_", "PS_02_"))]
    P = E_passage[prof_idx]
    Q_all = E_query

    check_kw = ["京浜急行", "アコム", "ポリデント", "こどもちゃれんじ", "進研ゼミ", "プラストゥモロー", "ガスト", "リーフ", "アタック"]
    print("\n=== Zero-shot Retrieval Sanity Check v2 (Non-brand Profile Top-5) ===")
    for kw in check_kw:
        hits = [i for i, r in enumerate(rows) if r["role"] == "test_q" and kw in r["text"]]
        if not hits:
            continue
        i = hits[0]
        sims = P @ Q_all[i]
        top = np.argsort(-sims)[:5]
        print(f"\n[{rows[i]['id']}] {rows[i]['text'][:76]}")
        for t in top:
            pr = rows[prof_idx[t]]
            print(f"   sim={sims[t]:+.3f} | {pr['id']:22s} | {pr['text'][:55]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build_texts", action="store_true")
    ap.add_argument("--encode", action="store_true")
    args = ap.parse_args()
    if args.build_texts:
        build_text_catalog()
    if args.encode:
        encode_all()


if __name__ == "__main__":
    main()
