"""量测工具:久期漂移斜率与收敛阶。

两件事分开做,因为它们诊断的是不同故障:

* **收敛阶**是**阳性**证据。辛积分器的能量误差是有界振荡且振幅 `O(Δt²)`;
  测到 2 阶,等于同时验证了「力确实是某个 `H` 的梯度」和「分裂是二阶的」。
  一个 detach 掉的 `w` 会让误差退化为随步数累积,阶数拟合立刻不是 2。

* **漂移斜率**是**阴性**证据(接受零假设),单独用很弱,故永远与阶数测试并用,
  且斜率的显著性必须用 HAC 标准误 —— 能量振荡是强自相关序列,朴素 OLS 标准误
  会把它当成独立样本,严重低估,于是任何微小斜率都「显著」,测试沦为噪声报警器。

  §10 T5 的「必须检斜率,不是瞬时偏离量」用的是同一套逻辑:静态破缺与持续注入型
  bug 的单步偏离同量级,只有斜率能区分。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["SlopeFit", "hac_slope", "convergence_order", "oscillation_amplitude",
           "drift_fraction"]


@dataclass(frozen=True)
class SlopeFit:
    slope: float
    stderr: float
    z: float          # slope / stderr,HAC 修正后
    intercept: float
    n_lags: int

    @property
    def significant(self) -> bool:
        return abs(self.z) > 3.0

    def __repr__(self) -> str:  # 失败讯息里要一眼看得到量级
        return (
            f"SlopeFit(slope={self.slope:.6g}, stderr={self.stderr:.3g}, "
            f"z={self.z:.2f}, lags={self.n_lags})"
        )


def _andrews_bandwidth(resid: np.ndarray) -> int:
    """Andrews(1991)的资料驱动带宽,Bartlett 核 + AR(1) 近似。

    **不用 `⌊4(n/100)^{2/9}⌋` 那条常见经验规则**:它只看样本数,不看相关时间。
    辛积分器的能量序列相关时间可以很长(振荡周期以百步计),经验规则给出的十几阶
    滞后完全盖不住,HAC 变异数被严重低估,于是纯振荡也被判成显著漂移 ——
    本模组的校准测试第一次跑就是死在这里(ρ=0.97 的 AR(1) 被误报为有趋势)。

        α(1) = 4ρ² / ((1-ρ)²(1+ρ)²),   L = 1.1447 · (α(1) · n)^{1/3}
    """
    n = resid.size
    r0 = float(resid @ resid)
    if r0 <= 0.0:
        return 1
    rho = float(resid[:-1] @ resid[1:]) / r0
    rho = float(np.clip(rho, -0.99, 0.99))
    alpha = 4.0 * rho * rho / ((1.0 - rho) ** 2 * (1.0 + rho) ** 2)
    lag = int(np.ceil(1.1447 * (alpha * n) ** (1.0 / 3.0))) if alpha > 0 else 1
    return int(np.clip(lag, 1, max(1, n // 4)))


def hac_slope(t, y, n_lags: int | None = None) -> SlopeFit:
    """对 `y ~ a + b t` 做 OLS,标准误用 Newey–West(Bartlett 核)。

    回传的 `z` 才是可以拿去和阈值比的量;`slope` 本身带量纲,不同系统之间不可比。
    """
    t = np.asarray(t, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if t.size != y.size:
        raise ValueError(f"长度不符:{t.size} vs {y.size}")
    n = t.size
    if n < 16:
        raise ValueError(f"样本过少({n}),斜率显著性不可信")

    X = np.column_stack([np.ones(n), t])
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta

    if n_lags is None:
        n_lags = _andrews_bandwidth(resid)
    n_lags = min(n_lags, n - 2)

    u = X * resid[:, None]                       # (n, 2)
    S = u.T @ u
    for lag in range(1, n_lags + 1):
        w = 1.0 - lag / (n_lags + 1.0)           # Bartlett
        G = u[lag:].T @ u[:-lag]
        S += w * (G + G.T)

    cov = XtX_inv @ S @ XtX_inv
    var_b = float(cov[1, 1])
    # HAC 的 S 只保证渐近半正定;有限样本下截断可能给出微负方差,此时退回 OLS 方差。
    if not np.isfinite(var_b) or var_b <= 0.0:
        sigma2 = float(resid @ resid) / max(n - 2, 1)
        var_b = sigma2 * float(XtX_inv[1, 1])
    stderr = float(np.sqrt(var_b))
    slope = float(beta[1])
    z = slope / stderr if stderr > 0 else np.inf * np.sign(slope)
    return SlopeFit(slope=slope, stderr=stderr, z=float(z),
                    intercept=float(beta[0]), n_lags=int(n_lags))


def convergence_order(dts, errors) -> float:
    """`log err = order · log dt + c` 的最小二乘斜率。"""
    dts = np.asarray(dts, dtype=np.float64).ravel()
    errors = np.asarray(errors, dtype=np.float64).ravel()
    if dts.size < 3:
        raise ValueError("至少要三个步长才谈得上拟合阶数")
    if not np.all(errors > 0):
        raise ValueError(f"误差含非正值,无法取对数:{errors}")
    order, _ = np.polyfit(np.log(dts), np.log(errors), 1)
    return float(order)


def oscillation_amplitude(values) -> float:
    """`max |x - x₀|` —— 辛积分器的能量误差是有界振荡,量的是振幅不是终点偏差。"""
    v = np.asarray(values, dtype=np.float64).ravel()
    return float(np.max(np.abs(v - v[0])))


def drift_fraction(fit: SlopeFit, t, scale: float) -> float:
    """整段轨迹上由拟合斜率累积出的漂移量,除以能标。

    与 `z` 并用,两者补足对方的盲区:`z` 是相对量,轨迹够长时连物理上无关紧要的
    斜率都会显著;`drift_fraction` 是绝对量,但对指数型发散会低估(校准层里
    显式 Euler 的 `z` 随轨迹拉长反而下降,正是这个效应)。
    T1/T2 两者都要求过关。
    """
    t = np.asarray(t, dtype=np.float64).ravel()
    return float(abs(fit.slope) * (t[-1] - t[0]) / scale)
