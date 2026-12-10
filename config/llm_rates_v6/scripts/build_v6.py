"""水準のやり直し(v6): 学習データだけで検証できる形の LLM few-shot 推定の入力を作る。
  K0..K4 : 既知カテゴリ役(ブランド抜き、fold_l1)。アンカー = 他のブランド(同カテゴリを含む)
  U0..U4 : 未知カテゴリ役(カテゴリ群抜き、fold_l2)。アンカー = 他のカテゴリ群
  T1..T3 : テスト 138 問。アンカー = 学習 188 問すべて
プロンプトとパネル集計は全実行で同一。テスト側カテゴリだけを狙った記述は入れない。"""
import sys, os, shutil, warnings
sys.path.insert(0, "/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import category_map as cm
from data import CFG, question_meta, load_defn, load_main, target_matrices
from llm_indiv import SHORT
OUT = "/tmp/v6"
m = load_main(); d = load_defn("メインデータ").set_index("var")
CODES = [c for c in d.columns if str(c).isdigit()]
def labs(v): return {int(c): str(d.loc[v, c]) for c in CODES if pd.notna(d.loc[v, c]) and int(c) != 999}
def dist(v):
    s = pd.to_numeric(m[v], errors="coerce"); s = s[s.notna() & (s != 999)]
    return s.value_counts(normalize=True).sort_index() * 100, len(s)

# ---------------------------------------------------------------- パネル集計(機械的に全項目)
pi_pos, ps_any = {}, {}
L = []
L.append("# このパネル自身の集計(首都圏 1 都 6 県、20〜59 歳、インターネット調査、2,494 人)\n")
L.append("全項目を機械的に集計したもの。割合は各項目の有効回答者に対する %。ブランド個別の設問(anchors / targets)と同じ人たちが答えている。\n")
L.append("## 1. 属性")
def one(v, title, top=None):
    dd, n = dist(v); lb = labs(v)
    items = [(lb.get(int(k), str(int(k))), x) for k, x in dd.items()]
    if top: items = sorted(items, key=lambda t: -t[1])[:top]
    L.append(f"- {title}: " + "、".join(f"{a} {x:.1f}%" for a, x in items))
one("SEX_CD", "性別"); 
age = pd.to_numeric(m["AGE"], errors="coerce"); bins = pd.cut(age, [19, 24, 29, 34, 39, 44, 49, 54, 59]).value_counts(normalize=True).sort_index() * 100
L.append("- 年齢: " + "、".join(f"{int(i.left)+1}〜{int(i.right)}歳 {x:.1f}%" for i, x in bins.items()) + f"(平均 {age.mean():.1f} 歳)")
for v, t in (("MARRIAGE", "未既婚"), ("CHILD_CD", "子供の有無"), ("FAMILY_CD", "世帯構成"), ("PREF_CD", "居住地"), ("JOB_CD", "職業"), ("HOME_CD", "住居"), ("INCOM_SA", "世帯年収"), ("STK_CD", "世帯保有金融資産"), ("SENS2_SA", "新商品・新サービスへの態度")):
    if v in d.index: one(v, t)
ca = m[[f"CHILD_AGE_{k}" for k in range(1, 6)]].apply(pd.to_numeric, errors="coerce")
L.append(f"- 子供の年齢(同居の子供のうち 1 人でも該当する世帯の割合): 0〜6 歳 {((ca <= 6).any(axis=1)).mean()*100:.1f}%、7〜12 歳 {(((ca >= 7) & (ca <= 12)).any(axis=1)).mean()*100:.1f}%、13〜18 歳 {(((ca >= 13) & (ca <= 18)).any(axis=1)).mean()*100:.1f}%、19 歳以上 {((ca >= 19).any(axis=1)).mean()*100:.1f}%")
L.append("\n## 2. 56 カテゴリの購入・利用意向(PI_CAT)と購入・利用状況(PS_CAT)")
L.append("各行: 番号. カテゴリ名 / 意向 = 選択肢ごとの % / 状況 = 選択肢ごとの %。尺度はカテゴリごとに違うので選択肢の文言を確認すること。\n")
for k in range(1, 57):
    vi, vs = f"PI_CAT_{k:02d}", f"PS_CAT_{k:02d}"
    name = str(d.loc[vi, "label"]).replace("（購入意向）", "")
    di, _ = dist(vi); li = labs(vi); ds, _ = dist(vs); ls = labs(vs)
    ci = sorted(li); cs = sorted(ls)
    pi_pos[k] = float(di.reindex([1]).fillna(0).sum()) if len(ci) <= 2 else float(di.reindex([1, 2]).fillna(0).sum())
    ps_any[k] = float(100 - di.sum() * 0 - ds.reindex([cs[-1]]).fillna(0).sum())
    L.append(f"{k}. {name}")
    L.append("   - 意向: " + " / ".join(f"{li[c]} {di.get(c, 0.0):.1f}%" for c in ci))
    L.append("   - 状況: " + " / ".join(f"{ls[c]} {ds.get(c, 0.0):.1f}%" for c in cs))
def ma_block(prefix, title, suffix="_MA"):
    vs = [v for v in d.index if str(v).startswith(prefix) and str(v).endswith(suffix)]
    rows = []
    for v in vs:
        s = pd.to_numeric(m[v], errors="coerce"); s = s[s.notna() & (s != 999)]
        lab = str(d.loc[v, "label"]); lab = lab[lab.find("（") + 1: lab.rfind("）")] if "（" in lab else lab
        rows.append((lab, float((s == 1).mean() * 100)))
    L.append(f"\n## {title}"); L.append("、".join(f"{a} {x:.1f}%" for a, x in rows))
ma_block("SYM_", "3. 気になる症状(あてはまる人の %)")
ma_block("GOODS_", "4. 保有している耐久消費財(%)")
ma_block("GOODS2_", "5. 購入意向のある耐久消費財(%)")
ma_block("HOB_", "6. 趣味(%)")
ma_block("SEN_", "7. 消費価値観(あてはまる人の %)")
L.append("\n## 8. チャネルの利用頻度(選択肢ごとの %)")
for v in [x for x in d.index if str(x).startswith("CHANNEL_")]:
    dd, _ = dist(v); lb = labs(v); lab = str(d.loc[v, "label"]); lab = lab[lab.find("（") + 1: lab.rfind("）")]
    L.append(f"- {lab}: " + " / ".join(f"{lb[c]} {dd.get(c, 0.0):.1f}%" for c in sorted(lb)))
ma_block("TRAIN_", "9. 利用している鉄道路線(1〜2 月、%)")
for pre, title in (("CV_", "10. コンビニエンスストア"), ("SP_", "11. スーパー"), ("DS_", "12. ドラッグストア"), ("DP_", "13. 百貨店・商業施設")):
    vs = [v for v in d.index if str(v).startswith(pre)]
    if not vs: continue
    L.append(f"\n## {title}(項目ごとの選択肢の %)")
    for v in vs:
        dd, _ = dist(v); lb = labs(v); lab = str(d.loc[v, "label"])
        if len(lb) <= 2:
            L.append(f"- {lab}: {dd.get(1, 0.0):.1f}%")
        else:
            L.append(f"- {lab}: " + " / ".join(f"{lb[c]} {dd.get(c, 0.0):.1f}%" for c in sorted(lb)))
open(f"{OUT}/PANEL_PROFILE.md", "w").write("\n".join(L) + "\n")
print("PANEL_PROFILE.md 行数:", len(L), " 文字数:", sum(len(x) for x in L))

# ---------------------------------------------------------------- 設問表
qm = question_meta().copy()
_, ybin, _ = target_matrices()
qm["actual_pct"] = [round(float(ybin[q].mean()) * 100, 1) for q in qm.qid]
fo = pd.read_csv(CFG / "folds.csv", dtype={"brand_code": str})
qm = qm.merge(fo, on="brand_code", how="left")
def rel_train(r): return cm.BRAND_TO_PICAT.get(r.brand_name, cm.CAT_TO_PICAT.get(str(r.category), []))
def rel_fmt(ks): return " / ".join(f"{k}.{SHORT[k]}" for k in ks) if ks else ""
def rel_pi(ks): return round(float(np.mean([pi_pos[k] for k in ks])), 1) if ks else ""
def rel_ps(ks): return round(float(np.mean([ps_any[k] for k in ks])), 1) if ks else ""
def npos(p):
    try: return len(eval(str(p))) if not isinstance(p, (set, list, tuple)) else len(p)
    except Exception: return 2
tr = pd.DataFrame({"qid": qm.qid, "wave": qm.wave, "survey_date": qm.survey_date, "brand": qm.brand_name.str.replace("_企業認知", "", regex=False), "category": qm.category, "category_group": qm.category,
                   "question": qm.qtext, "choices": qm.choices, "n_choices": qm.n_choices, "n_pos": [npos(p) for p in qm.positive]})
ks = [rel_train(r) for r in qm.itertuples()]
tr["related_panel_categories"] = [rel_fmt(k) for k in ks]; tr["panel_cat_intent_pct"] = [rel_pi(k) for k in ks]; tr["panel_cat_usage_pct"] = [rel_ps(k) for k in ks]
tr["actual_pct"] = qm.actual_pct.values; tr["fold_l1"] = qm.fold_l1.values; tr["fold_l2"] = qm.fold_l2.values
v4 = pd.read_csv(CFG / "llm_rates_v4" / "anchors_full.csv").set_index("qid")
chk = pd.DataFrame({"mine": tr.set_index("qid").n_pos, "v4": v4.n_pos}); print("n_pos が v4 のアンカー表と違う設問(v4 側の誤り。question_meta の定義を使う):", chk[chk.mine != chk.v4].index.tolist())
assert np.allclose(tr.set_index("qid").actual_pct.reindex(v4.index), v4.actual_pct, atol=0.06), "actual_pct が v4 の表と一致しない"
tq = pd.read_csv(CFG / "test_questions.csv", dtype={"brand_code": str})
qold = pd.read_csv(CFG / "llm_rates" / "questions.csv").set_index("qid")
v4t = pd.concat([pd.read_csv(CFG / "llm_rates_v4" / f"targets_test_p{i}.csv") for i in (1, 2)]).set_index("qid")
def ks_test(s): return [int(x) for x in str(s).split(",") if x.strip().isdigit()] if pd.notna(s) else []
kt = [ks_test(s) for s in tq.picat]
te = pd.DataFrame({"qid": tq.qid, "wave": tq.wave, "survey_date": tq.survey_date, "brand": tq.brand_name, "category": tq.test_category, "category_group": tq.train_category.fillna("(アンカーに同じカテゴリ群なし)"),
                   "question": qold.question.reindex(tq.qid).values, "choices": tq.choices, "n_choices": tq.n_choices, "n_pos": v4t.n_pos.reindex(tq.qid).values})
ta = pd.read_csv("/Users/shinnosukehirano/Downloads/AIモデリングコンテスト2026テーマ2/test_question_answer.csv")
ta.columns = ["qid", "choice", "val", "target"]
npos_off = ta.groupby("qid").target.sum(); first_ok = ta.sort_values(["qid", "val"]).groupby("qid").apply(lambda g: bool((g.target.values[: int(g.target.sum())] == 1).all()))
assert first_ok.reindex(tq.qid).all(), "肯定側が先頭から連続していないテスト設問がある"
te["n_pos"] = npos_off.reindex(tq.qid).values
print("テストの n_pos: v4 の表と違う設問:", te.qid[te.n_pos.values != v4t.n_pos.reindex(tq.qid).values].tolist())
print("テストの n_choices: 公式の選択肢表と違う設問:", te.qid[te.n_choices.values != ta.groupby("qid").size().reindex(tq.qid).values].tolist())
te["related_panel_categories"] = [rel_fmt(k) for k in kt]; te["panel_cat_intent_pct"] = [rel_pi(k) for k in kt]; te["panel_cat_usage_pct"] = [rel_ps(k) for k in kt]
assert te.question.notna().all() and te.n_pos.notna().all()
te["n_pos"] = te.n_pos.astype(int)
ACOLS = ["qid", "wave", "survey_date", "brand", "category", "category_group", "question", "choices", "n_choices", "n_pos", "related_panel_categories", "panel_cat_intent_pct", "panel_cat_usage_pct", "actual_pct"]
TCOLS = [c for c in ACOLS if c != "actual_pct"]
def write(run, anc, tgt):
    p = f"{OUT}/runs/{run}"; os.makedirs(p, exist_ok=True)
    anc.sort_values(["category", "brand", "wave"])[ACOLS].to_csv(f"{p}/anchors.csv", index=False)
    tgt.sort_values(["category", "brand", "wave"])[TCOLS].to_csv(f"{p}/targets.csv", index=False)
    for f in ("PROMPT_V6.md", "PANEL_PROFILE.md"):
        if os.path.exists(f"{OUT}/{f}"): shutil.copy(f"{OUT}/{f}", f"{p}/{f}")
    print(f"  {run}: アンカー {len(anc)} 問 / 対象 {len(tgt)} 問 / 対象カテゴリ {sorted(tgt.category.unique())[:20]}")
for f in range(5):
    write(f"K{f}", tr[tr.fold_l1 != f], tr[tr.fold_l1 == f])
    a = tr[tr.fold_l2 != f]; t = tr[tr.fold_l2 == f].copy()
    assert not set(a.category) & set(t.category)
    t["category_group"] = "(アンカーに同じカテゴリ群なし)"
    write(f"U{f}", a, t)
bev = te.category_group == "beverage"; unk = te.category_group.str.startswith("(")
goods = unk & te.category.isin(["topical_analgesic", "antifungal", "deodorizer", "fabric_softener", "haircare", "laundry", "oral_care", "otc_vitamin"])
write("T1", tr, te[bev]); write("T2", tr, te[goods]); write("T3", tr, te[~bev & ~goods])
assert bev.sum() + goods.sum() + (~bev & ~goods).sum() == 138
tr.to_csv(f"{OUT}/train_table.csv", index=False); te.to_csv(f"{OUT}/test_table.csv", index=False)
