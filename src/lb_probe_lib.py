"""LB 探索(設問水準の逆算)用の計算部品。

モデル: 提出スコア s_iq = L_iq + c_q(L = 現行ブレンドの logit、c = 設問ごとの上乗せ)、
        真の肯定確率 π_iq = σ(L_iq + e_q)(e = 設問水準の誤差、未知)。
回答者別 AUC の期待値 R(c; e) を「期待値の比」で解析的に計算し、e についての勾配も返す。
LB の差 y_k = ρ·(R(c_k; e) − R(0; e)) を観測として e を事後推定する。
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


class Model:
    def __init__(self, L: np.ndarray, W: np.ndarray):
        """L: 回答者×設問の logit(欠測は 0 を入れて W=0)。W: 採点対象の重み(0〜1)。"""
        self.L = np.where(W > 0, L, 0.0).astype(np.float64)
        self.W = W.astype(np.float64)
        self.n, self.Q = L.shape
        pi = expit(self.L)
        with np.errstate(divide="ignore"):
            all0 = np.exp((self.W * np.log1p(-pi)).sum(1)); all1 = np.exp((self.W * np.log(pi)).sum(1))
        self.v = np.clip(1.0 - all0 - all1, 0.0, 1.0)          # 回答者の AUC が定義される確率(e=0 で固定)
        self.vs = self.v.sum()

    def order(self, c: np.ndarray) -> np.ndarray:
        return np.argsort(self.L + c[None, :], axis=1, kind="stable").astype(np.int16)

    def R(self, order: np.ndarray, e: np.ndarray, grad: bool = False):
        """期待回答者 AUC と、e についての勾配。"""
        pi = expit(self.L + e[None, :])
        a = self.W * (1 - pi); b = self.W * pi
        a_s = np.take_along_axis(a, order, 1); b_s = np.take_along_axis(b, order, 1)
        ca = np.cumsum(a_s, 1); below = ca - a_s
        num = (b_s * below).sum(1)
        A0 = a.sum(1); A1 = b.sum(1)
        den = A1 * A0 - (a * b).sum(1)
        ok = den > 1e-9
        A = np.where(ok, num / np.where(ok, den, 1.0), 0.5)
        v = self.v * ok
        R = float((v * A).sum() / v.sum())
        if not grad:
            return R
        cb = np.cumsum(b_s, 1); above = cb[:, -1:] - cb
        W_s = np.take_along_axis(self.W, order, 1)
        dnum_s = W_s * below - W_s * above
        dnum = np.empty_like(dnum_s); np.put_along_axis(dnum, order, dnum_s, 1)
        dden = self.W * (A0 - A1)[:, None] - self.W ** 2 * (1 - 2 * pi)
        dA = (dnum - A[:, None] * dden) / np.where(ok, den, 1.0)[:, None]
        g = ((v[:, None] * dA) * pi * (1 - pi)).sum(0) / v.sum()
        return R, g

    def actual_R(self, c: np.ndarray, Y: np.ndarray) -> float:
        """実ラベル Y(0/1、W>0 の所だけ有効)での回答者別 AUC 平均(未定義は除外、同順位は無視)。"""
        o = np.argsort(self.L + c[None, :] + np.where(self.W > 0, 0, -1e9), axis=1, kind="stable")
        m = (self.W > 0).astype(float)
        a = m * (1 - Y); b = m * Y
        a_s = np.take_along_axis(a, o, 1); b_s = np.take_along_axis(b, o, 1)
        below = np.cumsum(a_s, 1) - a_s
        num = (b_s * below).sum(1); den = a.sum(1) * b.sum(1)
        ok = den > 0
        return float((num[ok] / den[ok]).mean())


def level_error(L: np.ndarray, W: np.ndarray, Y: np.ndarray, iters: int = 40) -> np.ndarray:
    """設問ごとに mean σ(L+e) = mean y となる e(二分法)。"""
    Q = L.shape[1]; lo = np.full(Q, -6.0); hi = np.full(Q, 6.0)
    m = W > 0; tgt = (Y * m).sum(0) / m.sum(0)
    for _ in range(iters):
        mid = (lo + hi) / 2
        f = (expit(L + mid[None, :]) * m).sum(0) / m.sum(0)
        lo = np.where(f < tgt, mid, lo); hi = np.where(f < tgt, hi, mid)
    return (lo + hi) / 2


def prior_cov(cat: np.ndarray, unknown: np.ndarray, s_cat_u: float, s_q_u: float, s_cat_k: float, s_q_k: float, s_all: float = 0.0) -> np.ndarray:
    """e の事前共分散: カテゴリ共通成分 + 設問固有成分(未知カテゴリ / 既知カテゴリで別の大きさ)+ 全体共通成分。"""
    Q = len(cat); S = np.zeros((Q, Q))
    same = cat[:, None] == cat[None, :]
    sc = np.where(unknown, s_cat_u, s_cat_k); sq = np.where(unknown, s_q_u, s_q_k)
    S += same * (sc[:, None] * sc[None, :])
    S += np.diag(sq ** 2)
    S += s_all ** 2
    return S


def hessian(model: Model, c0: np.ndarray, e0: np.ndarray, h: float = 0.1) -> np.ndarray:
    """H ≈ −∂²R/∂c∂c(c を動かしたときの ∂R/∂e の変化から)。対称化して返す。"""
    Q = model.Q; H = np.zeros((Q, Q))
    for q in range(Q):
        d = np.zeros(Q); d[q] = h
        _, gp = model.R(model.order(c0 + d), e0, grad=True)
        _, gm = model.R(model.order(c0 - d), e0, grad=True)
        H[:, q] = (gp - gm) / (2 * h)
    return (H + H.T) / 2


def design(H: np.ndarray, S: np.ndarray, k: int, amp: float) -> list[np.ndarray]:
    """事後共分散 S のもとで、最終的な損失 ½tr(H·S_post) を最も減らす k 方向(c の動かし方)。各方向は RMS が amp(logit)になるよう拡大。"""
    w, U = np.linalg.eigh(S); w = np.clip(w, 0, None); Sh = (U * np.sqrt(w)) @ U.T
    B = Sh @ H @ Sh; lam, V = np.linalg.eigh((B + B.T) / 2)
    idx = np.argsort(-lam)[:k]
    out = []
    for j in idx:
        d = Sh @ V[:, j]
        d = d / np.sqrt((d ** 2).mean()) * amp
        if d[np.argmax(np.abs(d))] < 0:
            d = -d
        out.append(d)
    return out


def infer(model: Model, probes: list[np.ndarray], y: np.ndarray, S: np.ndarray, rho: float, tau: float,
          c_ref: np.ndarray | None = None, fit_rho: bool = False, rho_sd: float = 0.15, iters: int = 12):
    """観測 y_k = LB(c_k) − LB(c_ref) から e の事後最頻値と(ラプラス近似の)事後共分散を返す。"""
    Q = model.Q; c_ref = np.zeros(Q) if c_ref is None else c_ref
    o_ref = model.order(c_ref); orders = [model.order(c) for c in probes]
    Si = np.linalg.inv(S + 1e-8 * np.eye(Q)); y = np.asarray(y, float)

    def parts(e):
        R0, g0 = model.R(o_ref, e, grad=True)
        d = np.zeros(len(probes)); J = np.zeros((len(probes), Q))
        for k, o in enumerate(orders):
            Rk, gk = model.R(o, e, grad=True); d[k] = Rk - R0; J[k] = gk - g0
        return d, J

    def obj(e, t):
        d, J = parts(e); r = rho * np.exp(t); res = r * d - y
        return 0.5 * (res ** 2).sum() / tau ** 2 + 0.5 * e @ Si @ e + 0.5 * (t / rho_sd) ** 2, d, J

    # ガウス・ニュートン(線形化して閉形式で解き、目的関数が下がる歩幅を選ぶ)。t = log(rho の倍率)
    e = np.zeros(Q); t = 0.0; val, d, J = obj(e, t)
    for _ in range(iters):
        r = rho * np.exp(t)
        if fit_rho:
            Jx = np.hstack([r * J, (r * d)[:, None]]); P = np.zeros((Q + 1, Q + 1)); P[:Q, :Q] = Si; P[Q, Q] = 1 / rho_sd ** 2
            x = np.append(e, t)
        else:
            Jx = r * J; P = Si; x = e
        res = r * d - y
        step = -np.linalg.solve(Jx.T @ Jx / tau ** 2 + P, Jx.T @ res / tau ** 2 + P @ x)
        for a in (1.0, 0.5, 0.25, 0.1, 0.03):
            x2 = x + a * step; e2 = x2[:Q]; t2 = x2[Q] if fit_rho else 0.0
            v2, d2, J2 = obj(e2, t2)
            if v2 < val:
                break
        else:
            break
        conv = np.abs(a * step).max() < 1e-4
        e, t, val, d, J = e2, t2, v2, d2, J2
        if conv:
            break
    rr = rho * np.exp(t)
    Sp = np.linalg.inv(Si + (rr * J).T @ (rr * J) / tau ** 2)
    return e, Sp, {"rho": rr, "resid": rr * d - y, "pred": rr * d}
