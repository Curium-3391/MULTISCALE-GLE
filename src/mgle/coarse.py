"""粗粒派生量、總能量與力(§2.2)。

本模組的中心約束是 INV-2:力必須是 `total_energy` 那個 `H` 的梯度,整條鏈完整。
實作上就是**真的對同一個函數取 `jax.grad`** —— 不手寫解析力。

手寫解析力在效能上偶爾有理由,但那會建立第二條程式碼路徑,而 T1/T2 的有限差分
測試正是為了抓這種分歧;更糟的是,`Γ ≠ 0` 之後那個測試手段就永久失效,分歧會以
「物理耗散」的面目留在系統裡。要走那條路,得先有 T1/T2 綠燈,並且把兩條路徑的
一致性做成常態測試。
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from mgle.assign import weights

__all__ = [
    "cell_mass",
    "cell_coordinate",
    "occupancy_gate",
    "coarse_potential",
    "potential_energy",
    "kinetic_energy",
    "total_energy",
    "forces",
    "total_momentum",
]


def cell_mass(w: jax.Array) -> jax.Array:
    """`m_I = Σ_i w_iI`,(M_max,)。"""
    return jnp.sum(w, axis=0)


def cell_coordinate(w: jax.Array, q: jax.Array, cg) -> jax.Array:
    """`Q_I = μ_I / (m_I + ε_reg)`,(M_max, dim)。

    `ε_reg` 在分母裡是必要條件而非修飾:`m_I = 0` 時 `μ_I/m_I` 在 IEEE754 下得
    `0/0 = NaN`,而 `NaN × h(0) = NaN` 不是零 —— 門控消不掉浮點奇異點,只會把它
    散佈到整條反傳路徑上。
    """
    mu = w.T @ q
    m = cell_mass(w)
    return mu / (m + cg.eps_reg)[:, None]


def occupancy_gate(m: jax.Array, m_c: float) -> jax.Array:
    """`h(m) = tanh²(m / m_c)`(§2.2)。

    平方是**必要**的,理由是 `√h` 的可微性:若 `h ~ m`,`d√h/dm = h'/(2√h)` 在
    `m → 0` 處發散,而 `ε > 0` 使 OT 恆稠密 ⟹ 任意小的 `m` 一定存在 ⟹ 反傳必然
    踩到。`k = 2` 使 `√h ~ m/m_c`,導數有界。
    """
    return jnp.tanh(m / m_c) ** 2


def coarse_potential(q: jax.Array, model) -> jax.Array:
    """`Σ_I h(m_I) · V_eff(Q_I)`,純量。

    對**全部** `M_max` 個 slot 一律計算(INV-8)。保守力層完全透明,「非活躍」只對
    GLE 耦合層有意義;若連 `V_eff` 一併跳過,殘餘質量對應的粒子懸空、力不完整,
    那比溫度漂移更基礎。

    `v_eff` 必須只依賴粗粒單元之間的相對位置(§2.2「`V_eff` 的硬性要求」)——
    本函數無從檢查這點,由 T1/T2 的平移不變性測試把關。
    """
    w = weights(model.assignment, q)
    m = cell_mass(w)
    Q = cell_coordinate(w, q, model.cg)
    return jnp.sum(occupancy_gate(m, model.cg.m_c) * model.v_eff(Q))


def potential_energy(q: jax.Array, model) -> jax.Array:
    """`V_fine(q) + Σ_I h(m_I) V_eff(Q_I)`。力就是這個函數的梯度。"""
    return model.v_fine(q) + coarse_potential(q, model)


def kinetic_energy(state, model) -> jax.Array:
    """`Σ_i |p_i|² / (2 m_i)`。"""
    return 0.5 * jnp.sum(state.p * state.p / model.masses[:, None])


def total_energy(state, model) -> jax.Array:
    """`H = T(p) + V_fine(q) + Σ_I h(m_I) V_eff(Q_I)`。

    `s` 不進入本式:`g = 0` 時 `s` 與 `(q,p)` 完全解耦,而 `g > 0` 時 `H` 本來就
    不再是守恆量(§5.2 的 GLE 不是哈密頓系統),此時本函數量的是保守部分,
    §9 的帳本負責其餘收支。
    """
    return kinetic_energy(state, model) + potential_energy(state.q, model)


def forces(state, model) -> jax.Array:
    """`-∂H/∂q`,(N, dim)。

    動能不含 `q`,故對 `potential_energy` 取梯度與對 `total_energy` 取梯度等價;
    取前者只是省掉一次無用的 `p` 追蹤。

    動態模式下 `(∂w/∂q)ᵀ ∂V/∂w` 由 `jax.grad` 自動帶上,不需要也**不應該**手寫
    —— 手寫即建立第二條路徑,鏈上少一項不會報錯(INV-2)。
    """
    return -jax.grad(potential_energy)(state.q, model)


def total_momentum(state) -> jax.Array:
    """`Σ_i p_i`,(dim,)。**近似**守恆量,破缺 `O(ε_reg/m_c)`(§9.1)。"""
    return jnp.sum(state.p, axis=0)
