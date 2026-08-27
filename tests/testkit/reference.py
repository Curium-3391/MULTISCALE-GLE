"""校准用的参照系统 —— 只有 numpy,不碰 mgle。

用途:在 mgle 还没有实作、T1/T2 必然全红的阶段,先证明**量测工具本身是对的**。
一个测不出漂移的漂移测试,和一个通过的测试在 CI 面板上长得一模一样,而
INV-6 的整个立论就是「不可证伪的测试等于没有测试」。故:

* 谐振子 + Velocity Verlet —— 已知答案:有界振荡、2 阶、无久期漂移。工具若在这里
  报出漂移或非 2 阶,是工具坏了。
* 同一谐振子 + 显式 Euler —— 已知答案:能量指数发散。工具若在这里报不出显著斜率,
  说明它没有分辨力,拿去测 T1/T2 只会给出安慰性的绿。
"""

from __future__ import annotations

import numpy as np

__all__ = ["harmonic_verlet", "harmonic_euler", "ar1_series", "verlet_fine_only",
           "verlet_custom_force"]


def harmonic_verlet(dt: float, t_end: float, q0: float = 1.0, p0: float = 0.0):
    """1D 谐振子 `H = p²/2 + q²/2`,Velocity Verlet。回传 `(t, H)`。"""
    n = int(round(t_end / dt))
    q, p = float(q0), float(p0)
    ts = np.empty(n + 1)
    Hs = np.empty(n + 1)
    ts[0], Hs[0] = 0.0, 0.5 * (p * p + q * q)
    for k in range(n):
        p += -q * 0.5 * dt
        q += p * dt
        p += -q * 0.5 * dt
        ts[k + 1] = (k + 1) * dt
        Hs[k + 1] = 0.5 * (p * p + q * q)
    return ts, Hs


def harmonic_euler(dt: float, t_end: float, q0: float = 1.0, p0: float = 0.0):
    """同一系统,显式 Euler(非辛)。已知能量按 `(1+dt²)^{n/2}` 发散。"""
    n = int(round(t_end / dt))
    q, p = float(q0), float(p0)
    ts = np.empty(n + 1)
    Hs = np.empty(n + 1)
    ts[0], Hs[0] = 0.0, 0.5 * (p * p + q * q)
    for k in range(n):
        q, p = q + p * dt, p - q * dt      # 同时更新,真·显式 Euler
        ts[k + 1] = (k + 1) * dt
        Hs[k + 1] = 0.5 * (p * p + q * q)
    return ts, Hs


def ar1_series(n: int, rho: float, seed: int, slope: float = 0.0):
    """AR(1) 噪声 + 可选线性趋势。用来验 HAC 标准误没把自相关当独立样本。"""
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0] / np.sqrt(1.0 - rho * rho)
    for k in range(1, n):
        x[k] = rho * x[k - 1] + e[k]
    t = np.arange(n, dtype=np.float64)
    return t, x + slope * t


def verlet_fine_only(v_fine, q0, p0, masses, dt: float, t_end: float):
    """只含 `V_fine` 的 Velocity Verlet 参照积分器(JAX 自动微分求力)。

    用途**只有一个**:在 mgle 尚无实作、T1/T2 必然全红的阶段,先确认测试选定的
    `(dt, t_end)` 窗口对这个玩具体系确实落在「有界振荡、2 阶」的区间。否则 T1 一旦
    变红,分不清是实作错了还是步长选太大 —— 而后者是测试自己的 bug。

    刻意**不含**粗粒项:含了就等于在测试里写一份 `coarse_potential` 的实作,
    T1 会退化成「实作 vs 参照」的自洽比对。粗粒层的刚度另以幅值压制(见 systems.py
    的 `make_v_eff(amplitude=0.1)`),窗口留了余量。
    """
    import jax
    import jax.numpy as jnp

    grad_v = jax.jit(jax.grad(v_fine))
    inv_m = 1.0 / jnp.asarray(masses)[:, None]

    def energy(q, p):
        return float(0.5 * jnp.sum(p * p * inv_m) + v_fine(q))

    n = int(round(t_end / dt))
    q, p = jnp.asarray(q0), jnp.asarray(p0)
    ts = np.empty(n + 1)
    Hs = np.empty(n + 1)
    ts[0], Hs[0] = 0.0, energy(q, p)
    for k in range(n):
        p = p - 0.5 * dt * grad_v(q)
        q = q + dt * p * inv_m
        p = p - 0.5 * dt * grad_v(q)
        ts[k + 1] = (k + 1) * dt
        Hs[k + 1] = energy(q, p)
    return ts, Hs


def verlet_custom_force(force_fn, energy_fn, q0, p0, masses, dt: float, n_steps: int,
                        stride: int = 1):
    """给定力与能量函数的 Velocity Verlet(`g = 0` 时 BAOAB 就退化成它)。

    专供**阴性对照**使用:把一条已知违规的力(例如 `w` 被 stop_gradient 掉)喂进来,
    沿轨迹量**正确的** `H`,确认它真的会漂。少了这一步,T2 的「能量守恒」通过与否
    无从判断是实作对,还是这个体系根本对 INV-2 的违规不敏感。
    """
    import jax
    import jax.numpy as jnp

    inv_m = 1.0 / jnp.asarray(masses)[:, None]
    force = jax.jit(force_fn)
    energy = jax.jit(energy_fn)

    def step(carry, _):
        q, p = carry
        p = p + 0.5 * dt * force(q)
        q = q + dt * p * inv_m
        p = p + 0.5 * dt * force(q)
        return (q, p), energy(q, p)

    (qf, pf), Hs = jax.lax.scan(step, (jnp.asarray(q0), jnp.asarray(p0)),
                                None, length=n_steps)
    Hs = np.concatenate([[float(energy(jnp.asarray(q0), jnp.asarray(p0)))],
                         np.asarray(Hs)])
    idx = np.arange(0, n_steps + 1, stride)
    return idx * dt, Hs[idx], (qf, pf)
