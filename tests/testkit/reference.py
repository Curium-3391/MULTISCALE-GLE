"""校準用的參照系統 —— 只有 numpy,不碰 mgle。

用途:在 mgle 還沒有實作、T1/T2 必然全紅的階段,先證明**量測工具本身是對的**。
一個測不出漂移的漂移測試,和一個通過的測試在 CI 面板上長得一模一樣,而
INV-6 的整個立論就是「不可證偽的測試等於沒有測試」。故:

* 諧振子 + Velocity Verlet —— 已知答案:有界振盪、2 階、無久期漂移。工具若在這裡
  報出漂移或非 2 階,是工具壞了。
* 同一諧振子 + 顯式 Euler —— 已知答案:能量指數發散。工具若在這裡報不出顯著斜率,
  說明它沒有分辨力,拿去測 T1/T2 只會給出安慰性的綠。
"""

from __future__ import annotations

import numpy as np

__all__ = ["harmonic_verlet", "harmonic_euler", "ar1_series", "verlet_fine_only",
           "verlet_custom_force", "harmonic_symplectic_euler"]


def harmonic_verlet(dt: float, t_end: float, q0: float = 1.0, p0: float = 0.0):
    """1D 諧振子 `H = p²/2 + q²/2`,Velocity Verlet。回傳 `(t, H)`。"""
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


def harmonic_symplectic_euler(dt: float, t_end: float, q0: float = 1.0, p0: float = 0.0):
    """同一系統,辛 Euler(半隱式)。**一階**:能量誤差有界但 `O(Δt)`。

    校準 `rms_deviation` 用:它必須能把一階和二階分開。顯式 Euler 是發散的,
    分不出「階數」;辛 Euler 有界而一階,正是需要的對照。
    """
    n = int(round(t_end / dt))
    q, p = float(q0), float(p0)
    ts = np.empty(n + 1)
    Hs = np.empty(n + 1)
    ts[0], Hs[0] = 0.0, 0.5 * (p * p + q * q)
    for k in range(n):
        p = p - dt * q          # 先用舊 q 更新 p
        q = q + dt * p          # 再用新 p 更新 q
        ts[k + 1] = (k + 1) * dt
        Hs[k + 1] = 0.5 * (p * p + q * q)
    return ts, Hs


def harmonic_euler(dt: float, t_end: float, q0: float = 1.0, p0: float = 0.0):
    """同一系統,顯式 Euler(非辛)。已知能量按 `(1+dt²)^{n/2}` 發散。"""
    n = int(round(t_end / dt))
    q, p = float(q0), float(p0)
    ts = np.empty(n + 1)
    Hs = np.empty(n + 1)
    ts[0], Hs[0] = 0.0, 0.5 * (p * p + q * q)
    for k in range(n):
        q, p = q + p * dt, p - q * dt      # 同時更新,真·顯式 Euler
        ts[k + 1] = (k + 1) * dt
        Hs[k + 1] = 0.5 * (p * p + q * q)
    return ts, Hs


def ar1_series(n: int, rho: float, seed: int, slope: float = 0.0):
    """AR(1) 噪聲 + 可選線性趨勢。用來驗 HAC 標準誤沒把自相關當獨立樣本。"""
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0] / np.sqrt(1.0 - rho * rho)
    for k in range(1, n):
        x[k] = rho * x[k - 1] + e[k]
    t = np.arange(n, dtype=np.float64)
    return t, x + slope * t


def verlet_fine_only(v_fine, q0, p0, masses, dt: float, t_end: float):
    """只含 `V_fine` 的 Velocity Verlet 參照積分器(JAX 自動微分求力)。

    用途**只有一個**:在 mgle 尚無實作、T1/T2 必然全紅的階段,先確認測試選定的
    `(dt, t_end)` 窗口對這個玩具體系確實落在「有界振盪、2 階」的區間。否則 T1 一旦
    變紅,分不清是實作錯了還是步長選太大 —— 而後者是測試自己的 bug。

    刻意**不含**粗粒項:含了就等於在測試裡寫一份 `coarse_potential` 的實作,
    T1 會退化成「實作 vs 參照」的自洽比對。粗粒層的剛度另以幅值壓制(見 systems.py
    的 `make_v_eff(amplitude=0.1)`),窗口留了餘量。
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
    """給定力與能量函數的 Velocity Verlet(`g = 0` 時 BAOAB 就退化成它)。

    專供**陰性對照**使用:把一條已知違規的力(例如 `w` 被 stop_gradient 掉)喂進來,
    沿軌跡量**正確的** `H`,確認它真的會漂。少了這一步,T2 的「能量守恆」通過與否
    無從判斷是實作對,還是這個體系根本對 INV-2 的違規不敏感。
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


# ---------------------------------------------------------------- OU 精確採樣
# 以下三個函式**刻意走 scipy 而不走 mgle**。校準層驗的就是「溫度判準有沒有分辨力」,
# 若採樣器本身用被驗的那份 `stationary_covariance` / `coupled_o_step_operator`,
# 一個寫錯的 `Σ` 會在採樣與判準兩側同時出現、彼此抵消,判準看起來完美無誤。
# 這與 `test_van_loan_matches_stationary_formula` 那條刻意不經 scipy 是同一個原則的
# 兩個方向:**互相驗證的兩份實作必須獨立**。


def _psd_sqrt(M):
    """對稱半正定平方根。不能用 Cholesky —— `Σ_Δ` 在 `Δt → 0` 或無噪聲子空間上奇異。"""
    from scipy.linalg import eigh
    w, V = eigh((M + M.T) / 2.0)
    return V @ np.diag(np.sqrt(np.clip(w, 0.0, None))) @ V.T


def ou_stationary_covariance(A, Sigma):
    """解 `A P + P Aᵀ + Σ Σᵀ = 0`。

    `Σ` 由呼叫端自由給定,**不強制 `Σ = √(2kT)L`** —— A 節的結構負對照要的正是
    「`Σ` 獨立給定」這個 INV-3 逃逸口,採樣器不能替它把門關上。
    """
    from scipy.linalg import solve_continuous_lyapunov
    A = np.asarray(A, dtype=np.float64)
    Sigma = np.asarray(Sigma, dtype=np.float64)
    return solve_continuous_lyapunov(A, -(Sigma @ Sigma.T))


def ou_exact(A, Sigma, dt: float, n_steps: int, seed: int, burn: int = 200):
    """常係數 OU 的**精確**離散傳播,無離散化誤差。

    `x ← Φ x + R ξ`,`Φ = e^{AΔt}`,`R Rᵀ = ∫₀^Δt e^{Aτ}ΣΣᵀe^{Aᵀτ}dτ`(Van Loan)。

    精確是刻意的:A 節要量的是**判準的統計分辨力**,積分器誤差混進來會把「判準測不到」
    和「採樣器本身偏了」攪在一起 —— 那正是 T3 溫度判準最容易失效的方式。
    """
    from scipy.linalg import expm
    A = np.asarray(A, dtype=np.float64)
    Sigma = np.asarray(Sigma, dtype=np.float64)
    n = A.shape[0]
    Q = Sigma @ Sigma.T

    block = np.zeros((2 * n, 2 * n))
    block[:n, :n], block[:n, n:], block[n:, n:] = A, Q, -A.T
    E = expm(block * dt)
    Phi = E[:n, :n]
    R = _psd_sqrt(E[:n, n:] @ Phi.T)

    rng = np.random.default_rng(seed)
    x = _psd_sqrt(ou_stationary_covariance(A, Sigma)) @ rng.standard_normal(n)
    out = np.empty((n_steps, n))
    for i in range(n_steps + burn):
        x = Phi @ x + R @ rng.standard_normal(n)
        if i >= burn:
            out[i - burn] = x
    return out
