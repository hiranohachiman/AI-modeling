"""v6 の S 役: 同じカテゴリ群のアンカーはあるが、同じ小分類(または同じ設問形)のアンカーが無い条件。
テストの飲料のうちビール・コーヒー・乳酸菌・炭酸などは、学習の飲料アンカー(茶 2 + 水 1)と小分類が違う。
既知役(K = ブランド抜き)の係数をそのまま使ってよいかを、学習データで確かめるための実行。
S_<name>: 対象 = そのカテゴリの中の 1 つの小分類の全ブランド、アンカー = それ以外の学習設問すべて(同じカテゴリの別の小分類を含む)。
category_group は実際のカテゴリ名のまま(テストの飲料と同じ見え方)。"""
import os, shutil
import pandas as pd
OUT = "/tmp/v6"
tr = pd.read_csv(f"{OUT}/train_table.csv")
ACOLS = ["qid", "wave", "survey_date", "brand", "category", "category_group", "question", "choices", "n_choices", "n_pos", "related_panel_categories", "panel_cat_intent_pct", "panel_cat_usage_pct", "actual_pct"]
TCOLS = [c for c in ACOLS if c != "actual_pct"]
def has(cat, *keys): return (tr.category == cat) & tr.brand.apply(lambda b: any(k in b for k in keys))
SUPP = ["資生堂 ザ・コラーゲン", "アミノコラーゲン", "ハイチオール", "アルフェ", "ホワイトCプレミアム"]
RUNS = {
    # 同じ設問形・小分類だけが違う
    "appliance_fridge": has("appliance", "冷蔵庫"),
    "appliance_washer": has("appliance", "洗濯機"),
    "beauty_suppl": has("beauty", *SUPP),
    "beauty_skin": (tr.category == "beauty") & ~has("beauty", *SUPP),
    "biz_chat": has("biz_tool", "Slack", "Chatwork", "LINE WORKS", "Mattermost"),
    "biz_meet": has("biz_tool", "Zoom", "Webex", "Google Meet", "Teams"),
    "bev_tea": has("beverage", "十六茶", "午後の紅茶"),
    # 同じカテゴリ群だが設問形が違う
    "telecom_use": (tr.category == "telecom") & tr.question.str.contains("利用したい"),
    "telecom_contract": (tr.category == "telecom") & tr.question.str.contains("契約したい"),
    "video_use": (tr.category == "video") & tr.question.str.contains("利用したい"),
    "video_subscribe": (tr.category == "video") & tr.question.str.contains("加入したい"),
}
rows = []
for name, m in RUNS.items():
    t = tr[m].copy(); a = tr[~m]; c = t.category.iloc[0]
    assert t.category.nunique() == 1 and not set(a.brand) & set(t.brand) and (a.category == c).any(), name
    p = f"{OUT}/runs_s/S_{name}"; os.makedirs(p, exist_ok=True)
    a.sort_values(["category", "brand", "wave"])[ACOLS].to_csv(f"{p}/anchors.csv", index=False)
    t.sort_values(["category", "brand", "wave"])[TCOLS].to_csv(f"{p}/targets.csv", index=False)
    for f in ("PROMPT_V6.md", "PANEL_PROFILE.md"): shutil.copy(f"{OUT}/{f}", f"{p}/{f}")
    print(f"S_{name}: 対象 {len(t)} 問 ({t.brand.nunique()} ブランド: {', '.join(sorted(t.brand.unique()))[:90]}) / アンカー {len(a)} 問 (同じカテゴリ {int((a.category == c).sum())} 問)")
    rows += [{"qid": q, "run": name} for q in t.qid]
pd.DataFrame(rows).to_csv(f"{OUT}/runs_s/s_assign.csv", index=False)
print("対象の合計:", len(rows))
