"""T0 —— 所有测试共用的前置条件(§10)。

`s` 必须从定态协方差**精确采样**。若从零或任意值起跑,自由 OU 需约 `1/λ_min(A)`
才弛豫到定态,此期间任何协方差自检都会看到偏离 —— 而「实测协方差偏离」同时也是
耦合项实作错误的症状,两者无法区分,且恰好落在 INV-7/INV-8 那个「无自暴露形式」
的类别里。精确采样把这个混淆源头掐掉。

`g = 0` 时 `s` 与 `(q,p)` 完全解耦,故 T1/T2 表面上用不到这一层。仍排在最前面,
因为 T1/T2 的共用 fixture 就是照 T0 的规矩建初态的 —— 采样器错了,后面每一层
的初态都错,而症状要到 T3 才显形。
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mgle import api

pytestmark = pytest.mark.t0


def test_stationary_covariance_solves_lyapunov(toy):
    """`A P + P Aᵀ = -Σ Σᵀ`。这是 `P` 的定义,不是它的性质。"""
    A = api.gle_drift_matrix(toy.gle)
    Sigma = api.gle_diffusion_matrix(toy.gle, toy.cg.kT)
    P = api.stationary_covariance(toy.gle, toy.cg.kT)
    residual = A @ P + P @ A.T + Sigma @ Sigma.T
    scale = float(jnp.linalg.norm(Sigma @ Sigma.T))
    assert float(jnp.linalg.norm(residual)) < 1e-10 * scale, residual


def test_stationary_covariance_is_kT_identity(toy):
    """`P = kT · I` —— INV-3 的参数化逼出来的,不是外加的。

    由 `A + Aᵀ = -2 L Lᵀ`(`K` 反对称,抵消)与 `Σ Σᵀ = 2 kT L Lᵀ`,Lyapunov 方程
    的解只能是 `kT · I`。这条一旦不成立,唯一可能是 `Σ` 被当成独立参数学了 ——
    INV-3 明列的**唯一逃逸口**。

    > **spec 记号不一致(已知,尚未回写 spec)**:§2.1 与 §10 T3 写 `s` 的协方差为
    > `k_BT P`,而 §5.3 同时钉死 `P = k_BT·I`;两者并存会得出 `⟨ssᵀ⟩ = (k_BT)²I`,
    > 与 §5.3 自己的 `⟨s(t)s(0)ᵀ⟩ = k_BT e^{At}` 及 §6.2 的
    > `Σ_Δ = P - e^{AΔt}P e^{AᵀΔt}` 都矛盾。自洽的读法是 `⟨ssᵀ⟩ = P = k_BT·I`,
    > 本测试按此写。测试断言的是 Lyapunov 一致性(FDT 真正挂着的那一项),
    > 故不论 spec 日后采哪种记号,这里的判据都不必改。
    """
    P = api.stationary_covariance(toy.gle, toy.cg.kT)
    d_s = toy.gle.L.shape[0]
    expected = toy.cg.kT * jnp.eye(d_s)
    assert float(jnp.max(jnp.abs(P - expected))) < 1e-10 * toy.cg.kT, P


def test_sample_s_matches_stationary_covariance(toy, key):
    """实测协方差 = `P`。样本量给到 2 万,容差按 `√(2/n)` 的抽样误差订。"""
    d_s = toy.gle.L.shape[0]
    n = 20_000
    s = api.sample_s(key, toy.gle, toy.cg, (n, d_s))
    assert s.shape == (n, d_s)

    emp = np.asarray(jnp.einsum("ni,nj->ij", s, s) / n)
    P = np.asarray(api.stationary_covariance(toy.gle, toy.cg.kT))
    tol = 6.0 * np.sqrt(2.0 / n) * float(np.max(np.abs(P)))   # ~6σ
    assert np.max(np.abs(emp - P)) < tol, f"emp=\n{emp}\nP=\n{P}"

    mean = np.asarray(jnp.mean(s, axis=0))
    assert np.max(np.abs(mean)) < 6.0 * np.sqrt(toy.cg.kT / n)


def test_sample_s_is_not_a_zero_start(toy, key):
    """把 T0 明文点名的失败模式钉成断言:采样器不得回传零或常数。"""
    d_s = toy.gle.L.shape[0]
    s = api.sample_s(key, toy.gle, toy.cg, (512, d_s))
    assert float(jnp.max(jnp.abs(s))) > 0.0, "s 全零 —— 正是 T0 禁止的起跑方式"
    assert float(jnp.min(jnp.std(s, axis=0))) > 0.1 * np.sqrt(toy.cg.kT)


def test_sample_s_is_deterministic_given_key(toy, key):
    """同 key 同结果 —— 否则失败的 T1/T2 无法逐位重现。"""
    d_s = toy.gle.L.shape[0]
    a = api.sample_s(key, toy.gle, toy.cg, (64, d_s))
    b = api.sample_s(key, toy.gle, toy.cg, (64, d_s))
    assert np.array_equal(np.asarray(a), np.asarray(b))
    c = api.sample_s(jax.random.split(key)[0], toy.gle, toy.cg, (64, d_s))
    assert not np.array_equal(np.asarray(a), np.asarray(c))
