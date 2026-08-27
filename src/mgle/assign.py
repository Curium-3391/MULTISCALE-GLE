"""軟分配層(§4)。

INV-2 要求「`w` 是否為 `q` 的函數」是**顯式開關**,不得靠退火漸變。所以模式判斷是
一個在追蹤期就決定的 Python 分支,不是 `lax.cond` —— 兩種模式編出來的計算圖不同,
固定模式下 `∂w/∂q ≡ 0` 是圖上真的沒有那條邊,而不是一個算出來剛好是零的張量。
差別在反傳:前者不可能漏,後者只要有人在上游插一個 `stop_gradient` 就變成同一個東西。

動態模式是熵正則 OT(Sinkhorn),`ε > 0` **固定不退火**(§4.1)。`ε` 不是數值技巧:
它保證傳輸計劃對 cost(因而對 `q`)光滑,是 `H` 可微、能量可守恆的前提。它同時使
計劃**結構性稠密** —— 任何 `w_iI` 只指數衰減、不精確為零,`m_I` 因而是連續變化量,
§2.1 那套「非活躍只是計算優化」的論證整個建立在這件事上。
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

__all__ = ["weights", "sinkhorn_potentials"]


def _residual(z, cost, epsilon, log_a, log_b):
    """Sinkhorn 不動點的殘差 `z - T(z)`,`z = concat(f, g)`(對數域)。

    對數域而非 `u, v` 縮放向量:`exp(-C/ε)` 在 `ε` 小或 cost 對比度大時直接下溢成零,
    那會憑空製造出精確的零元素,違反 §2.1 的結構性稠密,而症狀是 `m_I` 出現階梯。
    """
    n = cost.shape[0]
    f, g = z[:n], z[n:]
    f_new = epsilon * log_a - epsilon * logsumexp((g[None, :] - cost) / epsilon, axis=1)
    g_new = epsilon * log_b - epsilon * logsumexp((f[:, None] - cost) / epsilon, axis=0)
    return jnp.concatenate([f - f_new, g - g_new])


def _iterate(cost, epsilon, log_a, log_b, max_iter, tol):
    """Gauss–Seidel Sinkhorn 迭代。純求解,不參與微分(見 `sinkhorn_potentials`)。"""
    n, m = cost.shape

    def step(carry):
        i, f, g, _ = carry
        g_new = epsilon * log_b - epsilon * logsumexp((f[:, None] - cost) / epsilon, axis=0)
        f_new = epsilon * log_a - epsilon * logsumexp((g_new[None, :] - cost) / epsilon, axis=1)
        err = jnp.max(jnp.abs(jnp.concatenate([f_new - f, g_new - g])))
        return i + 1, f_new, g_new, err

    def cond(carry):
        i, _, _, err = carry
        return (i < max_iter) & (err > tol)

    init = (0, jnp.zeros(n, cost.dtype), jnp.zeros(m, cost.dtype),
            jnp.array(jnp.inf, cost.dtype))
    _, f, g, _ = jax.lax.while_loop(cond, step, init)
    return jnp.concatenate([f, g])


def sinkhorn_potentials(cost, epsilon: float, max_iter: int, tol: float):
    """收斂後的對偶位能 `concat(f, g)`,梯度走**隱式微分**(§4.3)。

    **不 unroll 迭代。** 理由有二,缺一不可:數值穩定性;以及顯存 —— unroll 需保留
    每步計算圖,反傳顯存隨迭代步數線性成長,隱式微分則使兩者解耦。

    也**不是**「收斂後再多走一步」那個近似:從不動點多走一步只給得到 `∂T/∂C`,
    少了 `(I - ∂T/∂z)^{-1}` 這個因子,而那正是不動點對參數的真實敏感度。
    前向的 `w` 一模一樣,錯的只有梯度 —— 於是力不再是任何 `H` 的梯度(INV-2),
    能量單調漂移。`test_plan_jacobian_matches_finite_difference` 專門擋這個。

    線性求解用 `pinv`:不動點有規範自由度(`f + c`, `g - c` 給出同一個計劃),
    故 `I - ∂T/∂z` 恆奇異,秩虧恰為 1。真實切向量存在(計劃本身對 cost 光滑),
    所以右端項落在值域內,`pinv` 取的最小範數解與其他解只差一個規範分量,
    而計劃對規範不變 —— 取哪一個都給出同一個 `∂w/∂C`。
    """
    n, m = cost.shape
    log_a = jnp.full((n,), -jnp.log(n), dtype=cost.dtype)
    log_b = jnp.full((m,), -jnp.log(m), dtype=cost.dtype)

    def residual(z):
        return _residual(z, cost, epsilon, log_a, log_b)

    def solve(_residual_fn, _z0):
        return _iterate(cost, epsilon, log_a, log_b, max_iter, tol)

    def tangent_solve(linearized, y):
        # linearized 是殘差在不動點的 JVP,對 y 為線性;在零點取 jacfwd 即得其矩陣。
        # 用 y.shape 而非 y 本身建零點,免得反向模式把這裡誤判成對 y 的非線性依賴。
        jac = jax.jacfwd(linearized)(jnp.zeros(y.shape, y.dtype))
        return jnp.linalg.pinv(jac) @ y

    z0 = jnp.zeros((n + m,), cost.dtype)
    return jax.lax.custom_root(residual, z0, solve, tangent_solve)


def weights(assignment, q: jax.Array) -> jax.Array:
    """`w`(N, M_max),行和為 1。

    固定模式:直接回傳常數張量。**不做行歸一化** —— 那會把呼叫端給錯的 `w` 默默修好,
    而 `Σ_I w_iI = 1`(§2.2)是分配算子的輸出性質,不是本層該補的結構不變量。

    動態模式:邊際取 `a = 1/N · 1_N`、`b = 1/M_max · 1_{M_max}`,回傳 `w = N · π`,
    故行和為 1、列和為 `N/M_max`。
    """
    if not getattr(assignment, "is_dynamic", False):
        return assignment.w

    cost = assignment.cost_fn(q)
    n, m = cost.shape
    eps = assignment.epsilon
    z = sinkhorn_potentials(cost, eps, assignment.max_iter, assignment.tol)
    f, g = z[:n], z[n:]
    return n * jnp.exp((f[:, None] + g[None, :] - cost) / eps)
