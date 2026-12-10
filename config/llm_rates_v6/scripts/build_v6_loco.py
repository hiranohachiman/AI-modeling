"""v6 の未知カテゴリ役をテストと同じ条件にそろえる: カテゴリを 1 つだけ抜く(LOCO)。
テストの未知カテゴリ設問は「学習 16 カテゴリすべてがアンカーにあり、自分のカテゴリだけが無い」。
5 分割のカテゴリ群抜き(U0..U4)は一度に 2〜4 カテゴリを抜くので、テストより厳しい条件になっている。
V_<category>: アンカー = そのカテゴリ以外の学習設問すべて、対象 = そのカテゴリの設問。"""
import os, shutil
import pandas as pd
OUT = "/tmp/v6"
tr = pd.read_csv(f"{OUT}/train_table.csv")
ACOLS = ["qid", "wave", "survey_date", "brand", "category", "category_group", "question", "choices", "n_choices", "n_pos", "related_panel_categories", "panel_cat_intent_pct", "panel_cat_usage_pct", "actual_pct"]
TCOLS = [c for c in ACOLS if c != "actual_pct"]
for c in sorted(tr.category.unique()):
    a = tr[tr.category != c]; t = tr[tr.category == c].copy(); t["category_group"] = "(アンカーに同じカテゴリ群なし)"
    assert not set(a.brand) & set(t.brand) and c not in set(a.category)
    p = f"{OUT}/runs_v/V_{c}"; os.makedirs(p, exist_ok=True)
    a.sort_values(["category", "brand", "wave"])[ACOLS].to_csv(f"{p}/anchors.csv", index=False)
    t.sort_values(["category", "brand", "wave"])[TCOLS].to_csv(f"{p}/targets.csv", index=False)
    for f in ("PROMPT_V6.md", "PANEL_PROFILE.md"): shutil.copy(f"{OUT}/{f}", f"{p}/{f}")
    print(f"V_{c}: アンカー {len(a)} / 対象 {len(t)}")
