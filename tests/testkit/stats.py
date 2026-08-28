"""量測工具:久期漂移斜率與收斂階。

兩件事分開做,因為它們診斷的是不同故障:

* **收斂階**是**陽性**證據。辛積分器的能量誤差是有界振盪且振幅 `O(Δt²)`;
  測到 2 階,等於同時驗證了「力確實是某個 `H` 的梯度」和「分裂是二階的」。
  一個 detach 掉的 `w` 會讓誤差退化為隨步數累積,階數擬合立刻不是 2。

* **漂移斜率**是**陰性**證據(接受零假設),單獨用很弱,故永遠與階數測試並用,
  且斜率的顯著性必須用 HAC 標準誤 —— 能量振盪是強自相關序列,樸素 OLS 標準誤
  會把它當成獨立樣本,嚴重低估,於是任何微小斜率都「顯著」,測試淪為噪聲報警器。

  §10 T5 的「必須檢斜率,不是瞬時偏離量」用的是同一套邏輯:靜態破缺與持續注入型
  bug 的單步偏離同量級,只有斜率能區分。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["SlopeFit", "hac_slope", "convergence_order", "oscillation_amplitude",
           "rms_deviation", "drift_fraction", "equipartition_ratio",
           "whitened_covariance_deviation"]


@dataclass(frozen=True)
class SlopeFit:
    slope: float
    stderr: float
    z: float          # slope / stderr,HAC 修正後
    intercept: float
    n_lags: int

    @property
    def significant(self) -> bool:
        return abs(self.z) > 3.0

    def __repr__(self) -> str:  # 失敗訊息裡要一眼看得到量級
        return (
            f"SlopeFit(slope={self.slope:.6g}, stderr={self.stderr:.3g}, "
            f"z={self.z:.2f}, lags={self.n_lags})"
        )


def _andrews_bandwidth(resid: np.ndarray) -> int:
    """Andrews(1991)的資料驅動帶寬,Bartlett 核 + AR(1) 近似。

    **不用 `⌊4(n/100)^{2/9}⌋` 那條常見經驗規則**:它只看樣本數,不看相關時間。
    辛積分器的能量序列相關時間可以很長(振盪週期以百步計),經驗規則給出的十幾階
    滯後完全蓋不住,HAC 變異數被嚴重低估,於是純振盪也被判成顯著漂移 ——
    本模組的校準測試第一次跑就是死在這裡(ρ=0.97 的 AR(1) 被誤報為有趨勢)。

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
    """對 `y ~ a + b t` 做 OLS,標準誤用 Newey–West(Bartlett 核)。

    回傳的 `z` 才是可以拿去和閾值比的量;`slope` 本身帶量綱,不同系統之間不可比。
    """
    t = np.asarray(t, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if t.size != y.size:
        raise ValueError(f"長度不符:{t.size} vs {y.size}")
    n = t.size
    if n < 16:
        raise ValueError(f"樣本過少({n}),斜率顯著性不可信")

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
    # HAC 的 S 只保證漸近半正定;有限樣本下截斷可能給出微負方差,此時退回 OLS 方差。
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
        raise ValueError("至少要三個步長才談得上擬合階數")
    if not np.all(errors > 0):
        raise ValueError(f"誤差含非正值,無法取對數:{errors}")
    order, _ = np.polyfit(np.log(dts), np.log(errors), 1)
    return float(order)


def oscillation_amplitude(values) -> float:
    """`max |x - x₀|` —— 辛積分器的能量誤差是有界振盪,量的是振幅不是終點偏差。

    **收斂階不要用這個量。** 它是單點極值,對「振盪的哪一相位落在窗口裡」極度敏感,
    在混沌體系上散佈很大:同一個實作、四個不同體系,擬合出的階橫跨 [1.911, 2.117];
    運氣差的抽樣可以低到 1.664。用 `rms_deviation`,理由見它的 docstring。
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    return float(np.max(np.abs(v - v[0])))


def rms_deviation(values) -> float:
    """`sqrt(mean((x - x₀)²))` —— 收斂階的指標用這個。

    與 `oscillation_amplitude` 同樣正比於振幅(故同樣是 `O(Δt²)`),但它在整個窗口上
    平均,不被單一極值主導。實測散佈:四個體系的擬合階,`max` 橫跨 0.206,
    `rms` 橫跨 0.047,窄了四倍。

    這是同一個教訓的第四次:**指標要挑有分辨力的那個,並且用實測散佈證明**,
    不要挑第一個想到的然後調容差。前三次見 §15.5。
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    return float(np.sqrt(np.mean((v - v[0]) ** 2)))


def drift_fraction(fit: SlopeFit, t, scale: float) -> float:
    """整段軌跡上由擬合斜率累積出的漂移量,除以能標。

    與 `z` 並用,兩者補足對方的盲區:`z` 是相對量,軌跡夠長時連物理上無關緊要的
    斜率都會顯著;`drift_fraction` 是絕對量,但對指數型發散會低估(校準層裡
    顯式 Euler 的 `z` 隨軌跡拉長反而下降,正是這個效應)。
    T1/T2 兩者都要求過關。
    """
    t = np.asarray(t, dtype=np.float64).ravel()
    return float(abs(fit.slope) * (t[-1] - t[0]) / scale)


# ---------------------------------------------------------------- 溫度判準
# T3 起 `g > 0`,能量守恆不再是驗收標準(INV-6 的整個理由),第一條驗收改成定態溫度。
# 溫度是本專案第一個**沒有精確守恆量可背書**的指標,故與 `rms_deviation` 那次一樣:
# 換指標之前先驗指標。分辨力對照見 `tests/test_calibration.py`。
#
# 兩個量必須並用,理由不是保險,是**純量判準有一整個盲子空間**:
# `equipartition_ratio` 只看 `tr(Ĉ C⁻¹)`,任何 `tr(ΔP) = 0` 的結構誤差它一律看不見,
# 而且**與軌跡長度無關** —— 期望值就是 1。實測見校準層。


def equipartition_ratio(samples, cov) -> float:
    """`⟨xᵀC⁻¹x⟩ / d` —— 正確時為 1,協方差整體縮放 `(1+δ)` 時為 `1+δ`。

    對 `x = p`、`C = k_BT·diag(m)` 這就是通常的溫度比 `⟨p²/m⟩/k_BT`;寫成一般形式是
    為了同一支工具能量 `Cov(s) = P` 與 `Cov(u) = k_BT·G`(§10 T3 的三條驗收)。

    **判準寫在量級與歸因上**:比的是 `|θ̂ - 1|` 對上校準層量出的分辨下限,不是 `z` 值。
    顯著性判準在這裡會重蹈 §15.5 那三次 —— 樣本夠多時任何偏差都顯著。
    """
    X = np.asarray(samples, dtype=np.float64)
    C = np.asarray(cov, dtype=np.float64)
    d = C.shape[0]
    return float(np.mean(np.einsum("ti,ij,tj->t", X, np.linalg.inv(C), X)) / d)


def whitened_covariance_deviation(samples, cov) -> float:
    """`‖C^{-1/2} Ĉ C^{-1/2} - I‖_F / √d` —— 純量溫度比看不見的那些方向。

    量的是**結構**而非幅值:白化後的協方差偏離單位陣多少。`equipartition_ratio`
    是它的跡的部分,故兩者不獨立,但**互不涵蓋** —— 前者對無跡的結構誤差完全失明。
    """
    X = np.asarray(samples, dtype=np.float64)
    C = np.asarray(cov, dtype=np.float64)
    d = C.shape[0]
    w, V = np.linalg.eigh((C + C.T) / 2.0)
    W = V @ np.diag(1.0 / np.sqrt(w)) @ V.T
    dev = W @ (X.T @ X / X.shape[0]) @ W - np.eye(d)
    return float(np.linalg.norm(dev) / np.sqrt(d))
