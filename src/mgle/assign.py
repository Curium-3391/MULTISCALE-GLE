"""軟分配層(§4)。

INV-2 要求「`w` 是否為 `q` 的函數」是**顯式開關**,不得靠退火漸變。所以模式判斷是
一個在追蹤期就決定的 Python 分支,不是 `lax.cond` —— 兩種模式編出來的計算圖不同,
固定模式下 `∂w/∂q ≡ 0` 是圖上真的沒有那條邊,而不是一個算出來剛好是零的張量。

動態模式:**行硬約束 + 列 KL 軟錨定**(不平衡 OT)。

    min_w  ⟨C, w⟩ + ε·KL(w‖1) + τ_b·KL(m(w)‖b)     s.t.  Σ_I w_iI = 1

最優性條件給出單一對偶向量 `α ∈ R^{M_max}`:

    w = row_softmax(-C/ε + α)          ← 行約束由 softmax 閉式滿足
    m = Σ_i w_iI
    α* = -τ_b · log(m*/b)              ← 不動點,`τ_b` 必須進入此式

**為何不是平衡 OT。** 平衡 OT 把列和硬釘為 `b`,於是 `m_I ≡ b_I`、`∂m/∂q ≡ 0`,
佔據度閘門 `h(m_I)` 退化成常數乘子,INV-8 整套機制空轉。這已數值複現:把**全部**
粒子堆到同一個中心,`m_I` 紋風不動、`max|∂m/∂q| = 1.9e-14`。列 KL 把 `m` 拉向 `b`
但拉不死,粒子遷徙改變 cost ⟹ `m` 隨 `q` 連續變。

**`τ_b` 是有窗口的參數,不是單調旋鈕。** `τ_b → 0` 退回純行 softmax(閉式,沒有
不動點,§4.3 的隱式微分沒有對象);`τ_b → ∞` 退回平衡 OT(`m ≡ b`,閘門再度空轉)。
兩端都是被禁止的分支,故它必須是**顯式旗標**,數值預設未定。

**無自曝的失敗模式(務必讀)**:列更新若寫成 `α ← α - θ·log(m/b)`,不動點是 `m = b`
—— 那是平衡 OT,`τ_b` 只影響收斂速率。未收斂的迭代看起來只像「比較軟的錨點」,
前向的 `w` 毫無異狀。故本模組在收斂後對不動點殘差
`‖α + τ_b·log(m/b)‖_∞` 做斷言,超標即以 NaN 毒化輸出(見 `weights`)。
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

__all__ = [
    "weights",
    "logit_tau",
    "column_potential",
    "fixed_point_residual",
    "log_cell_mass",
]


def _log_plan(cost, epsilon, alpha):
    """`log w`,(N, M)。全程在對數域。

    不在 `m` 上加 `1e-12` 之類的護欄:那會**移動不動點**,而 `α* = -τ_b log(m*/b)`
    的正確性是 P0 斷言的對象。對數域的 `logsumexp` 使 `log m` 對下溢天然免疫,
    不需要那個護欄。
    """
    logits = -cost / epsilon + alpha[None, :]
    return logits - logsumexp(logits, axis=1, keepdims=True)


def log_cell_mass(cost, epsilon, alpha):
    """`log m_I`,(M,)。"""
    return logsumexp(_log_plan(cost, epsilon, alpha), axis=0)


def _residual(alpha, cost, epsilon, tau_b, log_b):
    """不動點殘差 `α + τ_b·(log m - log b)`。

    這是 `custom_root` 的**唯一**不動點定義。改動列邊際時,本函數、`_iterate`
    (求解器)、`tangent_solve`(隱式 Jacobian)三者必須同步 —— 只改求解器不會
    報錯:前向的 `w` 完全正確,而隱式微分會對舊的殘差線性化,於是只有梯度是錯的,
    力不再是任何 `H` 的梯度(INV-2),症狀是能量單調漂移。
    """
    return alpha + tau_b * (log_cell_mass(cost, epsilon, alpha) - log_b)


def logit_tau(assignment) -> float:
    """`τ_b = τ_KL / ε` —— 加在 logits 上的對偶尺度。內部量,不對外暴露。"""
    return assignment.tau_kl / assignment.epsilon


def _iterate(cost, epsilon, tau_b, log_b, max_iter, tol):
    """阻尼不動點迭代。純求解,不參與微分。

    迭代式是 `α ← α + θ·(target - α)`,`target = -τ_b·(log m - log b)` ——
    **不是** `α ← α - θ·log(m/b)`。後者的不動點是 `m = b`(平衡 OT),`τ_b` 只進
    阻尼係數,秘密退化成被禁止的分支。
    """
    theta = min(0.5, epsilon / (epsilon + tau_b))

    def step(carry):
        i, alpha = carry
        target = -tau_b * (log_cell_mass(cost, epsilon, alpha) - log_b)
        return i + 1, alpha + theta * (target - alpha)

    def cond(carry):
        i, alpha = carry
        resid = jnp.max(jnp.abs(_residual(alpha, cost, epsilon, tau_b, log_b)))
        return (i < max_iter) & (resid > tol)

    init = (0, jnp.zeros(cost.shape[1], cost.dtype))
    _, alpha = jax.lax.while_loop(cond, step, init)
    return alpha


def column_potential(cost, epsilon: float, tau_b: float, log_b, max_iter: int, tol: float):
    """收斂後的列位能 `α`,梯度走**隱式微分**(§4.3)。

    **秩結構(已確認,勿隨手改回 `pinv`)**:平衡 OT 的不動點有 `(f+c, g-c)` 的規範
    自由度,`I - ∂T/∂z` 秩虧 1,故當時必須用 `pinv`。分支 3 沒有這個自由度:

        ∂R/∂α = I + τ_b · diag(1/m) · S,   S = diag(m) - WᵀW

    每個 `i` 的 `diag(w_i) - w_i w_iᵀ` 是類別分佈的共變異數,半正定;求和後 `S ⪰ 0`,
    且 `S·1 = m - Wᵀ(W·1) = 0`。`diag(1/m)·S` 相似於 `D^{1/2} S D^{1/2} ⪰ 0`,
    故其特徵值非負 ⟹ **`∂R/∂α` 的特徵值全 `≥ 1`,非奇異且下界良好**。
    `α → α + c·1` 時 softmax 不變、`m` 不變,故 `R` 平移 `c` 而非不變 ——
    規範方向不再落在零空間。因此改用 `solve`,並且矩陣從 `(N+M)²` 縮成 `M²`。

    > `τ_b → ∞` 時特徵值發散,線性系統病態 —— 這是 `τ_b` 窗口上緣的數值表徵,
    > 與「`m` 被釘死」是同一件事的兩個面向。
    """
    def residual(alpha):
        return _residual(alpha, cost, epsilon, tau_b, log_b)

    def solve(_residual_fn, _alpha0):
        return _iterate(cost, epsilon, tau_b, log_b, max_iter, tol)

    def tangent_solve(linearized, y):
        jac = jax.jacfwd(linearized)(jnp.zeros(y.shape, y.dtype))
        return jnp.linalg.solve(jac, y)

    alpha0 = jnp.zeros((cost.shape[1],), cost.dtype)
    return jax.lax.custom_root(residual, alpha0, solve, tangent_solve)


def fixed_point_residual(assignment, q) -> jax.Array:
    """`‖α + τ_b·(log m - log b)‖_∞`。P0 規定的診斷量,供測試與運行時斷言使用。

    公開它而不只在內部斷言:未收斂的分支 3 沒有自曝形式,它看起來就只是一個
    「比較軟的錨點」,前向 `w` 正常、能量帳正常,只有梯度悄悄變成別的分支的。
    """
    cost = assignment.cost_fn(q)
    if assignment.tau_kl == 0.0:
        return jnp.zeros((), cost.dtype)      # 分支 1 沒有不動點,殘差恆為 0
    tau_b = logit_tau(assignment)
    log_b = jnp.log(assignment.b)
    alpha = column_potential(cost, assignment.epsilon, tau_b, log_b,
                             assignment.max_iter, assignment.tol)
    return jnp.max(jnp.abs(_residual(alpha, cost, assignment.epsilon, tau_b, log_b)))


def weights(assignment, q: jax.Array) -> jax.Array:
    """`w`(N, M_max),行和為 1。列和**不**被釘死,見模組 docstring。

    固定模式:直接回傳常數張量。**不做行重歸一化** —— 那會把呼叫端給錯的 `w`
    默默修好,而 `Σ_I w_iI = 1`(§2.2)是分配算子的輸出性質。動態模式的行和則由
    softmax 閉式保證,同樣不需要事後除法(事後除法會讓 `H` 在支撐重建時跳變)。
    """
    if not getattr(assignment, "is_dynamic", False):
        return assignment.w

    cost = assignment.cost_fn(q)
    eps = assignment.epsilon

    # 分支 1:`τ_KL = 0` 是追蹤期的靜態分支,不是 lax.cond —— 它編出來的圖裡根本沒有
    # 不動點求解,對外的語意也不同(閉式 vs 隱式微分)。與 INV-2 的顯式開關同一原則。
    if assignment.tau_kl == 0.0:
        return jax.nn.softmax(-cost / eps, axis=1)

    tau_b = logit_tau(assignment)
    log_b = jnp.log(assignment.b)
    alpha = column_potential(cost, eps, tau_b, log_b, assignment.max_iter, assignment.tol)

    # P0 的硬錯誤。jit 之下沒有 Python 例外可拋,故以 NaN 毒化:它會沿著整條計算圖
    # 傳播,不可能被忽略。與 §2.2 那個 `0/0` 的 NaN 區分方式是呼叫
    # `fixed_point_residual` —— 那裡直接給出數值。
    resid = jnp.max(jnp.abs(_residual(alpha, cost, eps, tau_b, log_b)))
    alpha = alpha + jnp.where(resid > assignment.delta_fp, jnp.nan, 0.0)

    return jnp.exp(_log_plan(cost, eps, alpha))
