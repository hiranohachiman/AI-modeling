"""v6 の 2 回目(tag b): プロンプト・パネル集計・設問の中身は 1 回目と同一。行の並びだけを変える(提示順による偏りを分散させる)。
  anchors: カテゴリ名の降順 → ブランド平均の実測値の降順 → 回
  targets: カテゴリ名の降順 → ブランド名の降順 → 回"""
import os, shutil, glob
import pandas as pd
SRC, DST = "/tmp/v6/runs", "/tmp/v6/runs_b"
for p in sorted(glob.glob(f"{SRC}/*")):
    run = os.path.basename(p); q = f"{DST}/{run}"; os.makedirs(q, exist_ok=True)
    a = pd.read_csv(f"{p}/anchors.csv"); t = pd.read_csv(f"{p}/targets.csv")
    a["_m"] = a.groupby(["category", "brand"]).actual_pct.transform("mean")
    a2 = a.sort_values(["category", "_m", "brand", "wave"], ascending=[False, False, True, True]).drop(columns="_m")
    t2 = t.sort_values(["category", "brand", "wave"], ascending=[False, False, True])
    assert sorted(a2.qid) == sorted(a.qid) and sorted(t2.qid) == sorted(t.qid) and list(a2.columns) == list(pd.read_csv(f"{p}/anchors.csv").columns)
    a2.to_csv(f"{q}/anchors.csv", index=False); t2.to_csv(f"{q}/targets.csv", index=False)
    for f in ("PROMPT_V6.md", "PANEL_PROFILE.md"): shutil.copy(f"{p}/{f}", f"{q}/{f}")
    print(run, len(a2), len(t2), sorted(os.listdir(q)))
