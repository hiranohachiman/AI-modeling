"""内部リーダーボード: 実験の実行・記録・OOF 保存。

使い方:
    from lb import run_experiment
    run_experiment("my_model", predict_fn, levels=("L1","L2","L3"), notes="...")

predict_fn(split) -> pd.DataFrame[SampleID, qid, pred]  (split.valid_qids の全回答済みペアを返す)

記録:
    artifacts/leaderboard.csv   1行 = 実験×レベル×集計法
        method "perfold": fold ごとに指標計算して平均(±std)。 ← 主指標
        method "pooled" : 全foldのOOFをプールして指標計算。診断用。
            注意: 回答者レベルの集計特徴(yes率など)は fold ごとに「その fold の設問を除いて」計算されるため、
            同じ回答者の fold 間で真値と逆相関する(その fold で yes が多いほど他 fold から計算した yes率は低い)。
            pooled の回答者別AUCはこの人工的な逆相関で大きく下振れする(user_rate 単体で 0.27〜0.35)。
            テストでは1つのモデルが全設問を予測し回答者特徴は定数なので、この現象は起きない。
            よって回答者別AUCは perfold で読む。設問別AUCは pooled と perfold でほぼ同じ。
    artifacts/oof/{name}__{level}.parquet  OOF 予測(ブレンド検証用)
    artifacts/diag/{name}__{level}_q.csv   設問別AUC(どのブランドで外しているか)
"""
from __future__ import annotations

import subprocess
import time
from collections.abc import Callable

import numpy as np
import pandas as pd

from data import ART, question_meta
from features import build_long
from folds import Split, splits
from metric import competition_score, per_group_tables

LB = ART / "leaderboard.csv"
(ART / "oof").mkdir(exist_ok=True)
(ART / "diag").mkdir(exist_ok=True)


def _git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return ""


def _append(rows: list[dict]) -> None:
    df = pd.DataFrame(rows)
    if LB.exists():
        df = pd.concat([pd.read_csv(LB), df], ignore_index=True)
    df.to_csv(LB, index=False)


def run_experiment(name: str, predict_fn: Callable[[Split], pd.DataFrame],
                   levels: tuple[str, ...] = ("L1", "L2", "L3"), notes: str = "",
                   undefined: str = "skip", verbose: bool = True) -> dict[str, dict]:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    gh = _git_hash()
    results: dict[str, dict] = {}
    rows: list[dict] = []
    for lv in levels:
        oofs, fold_scores = [], []
        t0 = time.time()
        for sp in splits(lv):
            pred = predict_fn(sp)
            truth = build_long(sp.valid_qids)
            d = truth.merge(pred[["SampleID", "qid", "pred"] + (["raw"] if "raw" in pred.columns else [])], on=["SampleID", "qid"], how="left")
            if d["pred"].isna().any():
                raise ValueError(f"{name} {lv} fold{sp.fold}: 予測が欠けているペアがあります ({d['pred'].isna().sum()}件)")
            d["fold"] = sp.fold
            sc = competition_score(d, undefined=undefined)
            fold_scores.append(sc)
            oofs.append(d)
            if verbose:
                print(f"  [{name}] {lv} fold{sp.fold}: {sc}")
        oof = pd.concat(oofs, ignore_index=True)
        pooled = competition_score(oof, undefined=undefined)
        g = np.array([s.gmean for s in fold_scores])
        u = np.array([s.auc_user for s in fold_scores])
        q = np.array([s.auc_question for s in fold_scores])
        elapsed = time.time() - t0
        base = {"timestamp": ts, "name": name, "level": lv, "git": gh, "notes": notes, "sec": round(elapsed, 1)}
        rows.append({**base, "method": "pooled", **pooled.as_dict(), "gmean_std": np.nan})
        rows.append({**base, "method": "perfold", "auc_user": round(u.mean(), 5), "auc_question": round(q.mean(), 5),
                     "gmean": round(g.mean(), 5), "gmean_std": round(g.std(), 5),
                     "n_user": np.nan, "n_question": np.nan, "n_user_undef": np.nan, "n_q_undef": np.nan})
        oof.to_parquet(ART / "oof" / f"{name}__{lv}.parquet", index=False)
        _, aq = per_group_tables(oof)
        meta = question_meta().set_index("qid")
        diag = aq.rename("auc").to_frame().join(meta[["brand_name", "qtype", "category", "wave"]])
        diag["pos_rate"] = oof.groupby("qid")["y"].mean()
        diag.sort_values("auc").to_csv(ART / "diag" / f"{name}__{lv}_q.csv")
        results[lv] = {"pooled": pooled, "perfold_gmean": g.mean(), "perfold_std": g.std()}
        if verbose:
            print(f"[{name}] {lv}  pooled: {pooled}   |  perfold gmean={g.mean():.4f}±{g.std():.4f}  ({elapsed:.0f}s)")
    _append(rows)
    return results


def show(level: str | None = None, method: str = "perfold", top: int = 40) -> pd.DataFrame:
    df = pd.read_csv(LB)
    df = df[df.method == method]
    if level:
        df = df[df.level == level]
    cols = ["timestamp", "name", "level", "auc_user", "auc_question", "gmean", "gmean_std", "notes"]
    return df.sort_values(["level", "gmean"], ascending=[True, False])[cols].head(top)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 60)
    for m in ("perfold", "pooled"):
        print(f"\n===== {m} {'(主指標)' if m == 'perfold' else '(診断用)'} =====")
        print(show(method=m).to_string(index=False))
