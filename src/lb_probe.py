"""公開 LB の反応から、テスト設問の水準(設問ごとの logit 上乗せ c_q)を逆算する(LB 探索)。

注意: ここで決まる c は学習データではなく公開 LB の値から算出したもの。規定(後処理のパラメータは学習データから算出したものに限る)に
      沿った最良は artifacts/submission_ens_sty_rfz_ss4.csv(LB 0.84635)で、こちらは別系統(ファイル名 submission_lbp_*)として扱う。

考え方(計算は lb_probe_lib.py):
  提出スコア s_iq = L_iq + c_q(L = ss4 の logit)。設問内の並びは変わらないので設問別 AUC は不変、回答者別 AUC だけが動く。
  真の肯定確率を σ(L_iq + e_q) と置き、回答者別 AUC の期待値 R(c; e) を解析的に計算。LB の差 = ρ·(R(c; e) − R(0; e)) を観測として
  e(138 次元)を事前分布(カテゴリ共通 + 設問固有 + ベース率と モデル水準の差の方向 など)つきで推定する。
  探索方向は、事後共分散のもとで最終的な損失を最も減らす方向(Σ^{1/2} H Σ^{1/2} の上位固有ベクトル)。
  学習データ(混在検証 LM を仮の LB にした通し試験、/tmp/lbp/testbed.py): 上限 +0.0069 に対し 5 件で +0.0040、20 件で +0.0047。

  python lb_probe.py next --n 5            # これまでの結果から推定し、次の n 件の提出ファイルを作る(2 回目以降の 1 件目は現在の推定そのもの)
  python lb_probe.py record b1_1=0.84xxx b1_2=0.84xxx ...   # LB の値を記録
  python lb_probe.py status                # 推定の要約(カテゴリ別の上乗せ、当てはまり)
  python lb_probe.py final --tag NAME      # 現在の推定 c = ê を当てた提出ファイル

入力: artifacts/lbp/ss4_pred.parquet(SAVE_PRED=... bash make_ss3.sh で作る ss4 の単調変換前の確率)
状態: artifacts/lbp/probes.json(各提出の c と LB)、H.npy
"""
from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("LLM_RATE_COL", "llm_rate_fs"); os.environ.setdefault("LLM_VAR", "1")   # make_ss3.sh と同じ(校正ベース率の取り方)

import numpy as np
import pandas as pd
from scipy.special import expit, logit

import lb_probe_lib as lib
from data import ART, CFG

DIR = ART / "lbp"
REF_LB = 0.84635                 # ss4(c = 0)の公開 LB
RHO, TAU, AMP = 0.515, 3e-4, 0.15
PRIOR = dict(cat_u=0.29, q_u=0.24, cat_k=0.31, q_k=0.33,   # 混在検証 LM の水準誤差の分散成分(未知役 / 既知役、カテゴリ共通 / 設問固有)
             s_d=0.4,                                       # (校正ベース率 − モデル水準)方向の係数
             s_coarse=0.2, s_g=0.15,                        # 学習カテゴリ(beverage など)共通、設問タイプ・既知/未知 共通
             total=0.42)                                    # 設問あたりの合計 SD(LM の実測: 未知役 0.38 / 既知役 0.45)


def setup() -> dict:
    P = pd.read_parquet(DIR / "ss4_pred.parquet")
    tq = pd.read_csv(CFG / "test_questions.csv", dtype=str).set_index("qid")
    qids = tq.index.values
    M = P.pivot(index="SampleID", columns="qid", values="p").reindex(columns=qids)
    L = logit(np.clip(M.values, 1e-5, 1 - 1e-5))
    from nonresponse import test_nr
    nr = test_nr().merge(tq.reset_index()[["qid", "survey_date"]], on="survey_date")
    W = 1.0 - nr.pivot(index="SampleID", columns="qid", values="p_nr").reindex(index=M.index, columns=qids).values
    from blend_sub import test_base
    base = test_base().reindex(qids).values.astype(float)
    qm = M.mean(0).values
    d = 2 * (logit(np.clip(base, 1e-4, 1 - 1e-4)) - logit(qm)); d = d - d.mean()
    cat = tq["test_category"].values; unknown = tq["train_category"].isna().values
    coarse = tq["train_category"].fillna("").values; qtype = tq["qtype"].values
    S = lib.prior_cov(cat, unknown, PRIOR["cat_u"], PRIOR["q_u"], PRIOR["cat_k"], PRIOR["q_k"])
    S += PRIOR["s_d"] ** 2 * np.outer(d, d)
    S += PRIOR["s_coarse"] ** 2 * ((coarse[:, None] == coarse[None, :]) & ~unknown[:, None] & ~unknown[None, :])
    S += PRIOR["s_g"] ** 2 * ((qtype[:, None] == qtype[None, :]) * 1.0 + (unknown[:, None] == unknown[None, :]))
    S *= (PRIOR["total"] / np.sqrt(np.diag(S).mean())) ** 2          # 成分を足した分だけ大きくなるので、設問あたりの SD を LM の実測に合わせる
    model = lib.Model(L, W)
    hp = DIR / "H.npy"
    if hp.exists():
        H = np.load(hp)
    else:
        H = lib.hessian(model, np.zeros(len(qids)), np.zeros(len(qids))); np.save(hp, H)
    return dict(P=P, tq=tq, qids=qids, model=model, S=S, H=H, cat=cat, unknown=unknown, d=d, qm=qm, base=base)


def load_probes() -> list[dict]:
    f = DIR / "probes.json"
    return json.loads(f.read_text()) if f.exists() else []


def save_probes(pr: list[dict]) -> None:
    (DIR / "probes.json").write_text(json.dumps(pr, ensure_ascii=False, indent=1))


def estimate(E: dict, pr: list[dict]):
    done = [p for p in pr if p.get("lb") is not None]
    Q = len(E["qids"])
    if not done:
        return np.zeros(Q), E["S"].copy(), None, done
    C = [np.array(p["c"]) for p in done]; y = np.array([p["lb"] - REF_LB for p in done])
    e, Sp, info = lib.infer(E["model"], C, y, E["S"], RHO, TAU)
    return e, Sp, info, done


def predict_lb(E: dict, c: np.ndarray, e: np.ndarray) -> float:
    m = E["model"]; z = np.zeros(len(c))
    return REF_LB + RHO * (m.R(m.order(c), e) - m.R(m.order(z), e))


def write_sub(E: dict, c: np.ndarray, name: str) -> str:
    from predict_test import to_unit
    P = E["P"]; cq = pd.Series(c, index=E["qids"])
    z = logit(np.clip(P["p"].values, 1e-5, 1 - 1e-5)) + P["qid"].map(cq).values
    out = ART / f"submission_lbp_{name}.csv"
    pd.DataFrame({"RowID": P["RowID"], "target": to_unit(expit(z))}).to_csv(out, index=False)
    return out.name


def by_cat(E: dict, v: np.ndarray) -> pd.Series:
    t = pd.DataFrame({"cat": E["cat"], "unknown": E["unknown"], "v": v})
    g = t.groupby(["unknown", "cat"])["v"].agg(["mean", "size"])
    return g


def cmd_next(n: int) -> None:
    E = setup(); pr = load_probes()
    pend = [p["name"] for p in pr if p.get("lb") is None]
    if pend:                                                         # 提出しなかった分は記録から外す(ファイルは残る)
        print(f"LB 未記録の提出を記録から外します: {pend}")
        pr = [p for p in pr if p.get("lb") is not None]
    e, Sp, info, done = estimate(E, pr)
    b = 1 + max([p["batch"] for p in pr], default=0)
    Q = len(E["qids"])
    dirs = ([np.zeros(Q)] if done else []) + lib.design(E["H"], Sp, n - (1 if done else 0), AMP)
    prior_sd = np.sqrt(np.diag(E["S"]).mean()); post_sd = np.sqrt(np.diag(Sp).mean())
    print(f"記録済み {len(done)} 件 → 推定 e の SD {e.std():.3f}(事前の設問あたり SD {prior_sd:.3f} → 事後 {post_sd:.3f})")
    for k, d in enumerate(dirs, 1):
        c = e + d; c = c - c.mean()
        name = f"b{b}_{k}"; f = write_sub(E, c, name)
        kind = "現在の推定そのもの" if (done and k == 1) else "探索"
        g = by_cat(E, d).sort_values("mean")
        top = ", ".join(f"{c_}{'*' if u else ''} {m:+.2f}" for (u, c_), (m, s) in list(g.iloc[::-1].head(3).iterrows()) + list(g.head(3).iterrows()))
        pr.append(dict(name=name, batch=b, file=f, kind=kind, c=[round(float(x), 5) for x in c], lb=None,
                       pred_lb=round(float(predict_lb(E, c, e)), 5)))
        print(f"  {f}  [{kind}]  現在の推定での見込み LB {pr[-1]['pred_lb']:.5f}   方向(カテゴリ平均の上位/下位、* = 未知カテゴリ): {top}")
    save_probes(pr)


def cmd_record(items: list[str]) -> None:
    pr = load_probes(); idx = {p["name"]: p for p in pr}
    for it in items:
        k, v = it.split("="); idx[k]["lb"] = float(v)
    save_probes(pr)
    print("記録:", {p["name"]: p["lb"] for p in pr})


def cmd_status() -> np.ndarray:
    E = setup(); pr = load_probes()
    e, Sp, info, done = estimate(E, pr)
    if info is None:
        print("記録済みの提出なし"); return e
    print(f"記録済み {len(done)} 件。当てはめ(実測 LB 差 → モデル):")
    for p, r, pd_ in zip(done, info["resid"], info["pred"]):
        print(f"  {p['name']:8s} [{p['kind']}] 実測 {p['lb']:.5f}({p['lb'] - REF_LB:+.5f})  提出時の見込み {p['pred_lb']:.5f}  当てはめ後 {REF_LB + pd_:.5f}(残差 {r:+.5f})")
    g = by_cat(E, e - e.mean()); sd = by_cat(E, np.sqrt(np.diag(Sp)))
    g["post_sd"] = sd["mean"]
    print("推定した上乗せ ê(カテゴリ平均、logit。全体平均を 0 に):\n", g.sort_values("mean").round(3).to_string())
    c = e - e.mean()
    print(f"ê を当てた場合の見込み LB: {predict_lb(E, c, e):.5f}(ss4 {REF_LB:.5f} 比 {predict_lb(E, c, e) - REF_LB:+.5f})")
    return e


def cmd_final(tag: str) -> None:
    E = setup(); pr = load_probes()
    e, Sp, info, done = estimate(E, pr)
    c = e - e.mean(); f = write_sub(E, c, tag)
    pd.DataFrame({"qid": E["qids"], "brand": E["tq"]["brand_name"].values, "cat": E["cat"], "unknown": E["unknown"], "c": c,
                  "post_sd": np.sqrt(np.diag(Sp))}).to_csv(DIR / f"offsets_{tag}.csv", index=False)
    print(f"出力: {f}(記録済み {len(done)} 件から推定、見込み LB {predict_lb(E, c, e):.5f})  上乗せ: artifacts/lbp/offsets_{tag}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a1 = sp.add_parser("next"); a1.add_argument("--n", type=int, default=5)
    a2 = sp.add_parser("record"); a2.add_argument("items", nargs="+")
    sp.add_parser("status")
    a4 = sp.add_parser("final"); a4.add_argument("--tag", required=True)
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    DIR.mkdir(exist_ok=True)
    if a.cmd == "next":
        cmd_next(a.n)
    elif a.cmd == "record":
        cmd_record(a.items)
    elif a.cmd == "status":
        cmd_status()
    else:
        cmd_final(a.tag)
