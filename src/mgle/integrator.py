"""BAOAB 分裂積分器(§6)。

```
B  p ← p + (Δt/2) F(q)
A  q ← q + (Δt/2) p/m
O  s ← e^{AΔt} s + η,   η ~ N(0, Σ_Δ)
A  q ← q + (Δt/2) p/m
B  p ← p + (Δt/2) F(q)
```

`g = 0` 時兩個半步 A 共用同一個 `p`,合起來就是一次完整漂移,整體逐字等同於
Velocity Verlet —— 辛、二階、能量有界振盪。O 步此時只動 `s`,對 `(q,p)` 是**嚴格的**
恆等映射,不是近似:`√g` 對稱耦合的兩條腿同時歸零,`p` 的更新式裡根本沒有 `s`。
T1 的逐位比對測試驗的就是這件事。

**O 步不是 S4 的 ZOH 離散化**(§6.2)。兩者的漂移部分 `e^{AΔt}` 確實是同一個對象,
但 S4 的 `(Ā, B̄)` 是純確定性 LTI 離散化,沒有噪聲協方差的對應物。FDT 正是掛在
`Σ_Δ` 這一項上 —— 補錯則定態溫度錯,而症狀是緩慢的溫度偏差,難查。
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl

from mgle import gle as _gle
from mgle.coarse import forces

__all__ = ["o_step_operator", "baoab_step"]


def _coupling_is_off(g) -> bool:
    """`g` 是否在**追蹤期**就確定為零。

    刻意要求靜態零而非執行期比較:`g > 0` 的耦合 O 步是 T3 的內容,尚未實作。
    若這裡寫成 `lax.cond`,一個非零的 `g` 會靜默走進未實作的分支;寫成靜態檢查,
    則 T1/T2 之外的用法會在追蹤期就撞上明確的 NotImplementedError。
    """
    return isinstance(g, (int, float)) and float(g) == 0.0


def o_step_operator(gle, kT: float, dt: float):
    """回傳 `(e^{AΔt}, chol(Σ_Δ))`。

    `Σ_Δ = P - e^{AΔt} P e^{AᵀΔt}`(§6.2 的 Lyapunov 形式)。`P` 取自
    `mgle.gle.stationary_covariance`,與 `sample_s` 同源 —— 兩邊必須是同一個 `P`,
    否則初態與傳播子各自偏一點、互相抵消,§10 T3 的協方差判據就驗不出東西。

    小 `dt` 下 `Σ_Δ ≈ 2 kT S Δt`,由 `λ_floor` 保證正定,故 Cholesky 恆可解;
    相減的相消誤差在 f64 下相對量級約 `eps/(2λ_floor Δt)`,可忽略。
    """
    A = _gle.drift_matrix(gle)
    P = _gle.stationary_covariance(gle, kT)
    expA = jsl.expm(A * dt)
    Sigma_delta = P - expA @ P @ expA.T
    Sigma_delta = 0.5 * (Sigma_delta + Sigma_delta.T)
    return expA, jnp.linalg.cholesky(Sigma_delta)


def baoab_step(state, model, dt: float, key):
    """BAOAB 一步。目前只實作 `g ≡ 0`(T1/T2);`g > 0` 的耦合 O 步屬 T3。

    力在一步內算兩次(B 步各一次)。可以把上一步的末端力帶進 carry 省一半,
    但那要讓 `State` 多帶一個與物理無關的欄位,在 T1/T2 綠燈之前不值得 ——
    快取的力一旦與當前 `q` 不同步,症狀正是能量緩慢漂移。
    """
    from mgle.api import State

    if not _coupling_is_off(model.g):
        raise NotImplementedError(
            "√g 對稱耦合的 O 步(§5.3、§6.1)屬 T3;T1/T2 一律 g ≡ 0"
        )

    inv_m = 1.0 / model.masses[:, None]
    q, p, s = state.q, state.p, state.s

    p = p + 0.5 * dt * forces(State(q=q, p=p, s=s), model)      # B
    q = q + 0.5 * dt * p * inv_m                                 # A

    expA, chol = o_step_operator(model.gle, model.cg.kT, dt)     # O
    noise = jax.random.normal(key, s.shape, dtype=s.dtype)
    s = s @ expA.T + noise @ chol.T

    q = q + 0.5 * dt * p * inv_m                                 # A
    p = p + 0.5 * dt * forces(State(q=q, p=p, s=s), model)      # B

    return State(q=q, p=p, s=s)
