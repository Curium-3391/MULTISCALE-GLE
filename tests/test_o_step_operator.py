"""O 步算子的單元測試 —— 不屬任何驗收層,不開啟 T3。

本檔只測算子本身,不把它接進 `baoab_step`;`g > 0` 的積分屬 T3,尚未放行。
所有積分測試仍走 `g ≡ 0` 的定態公式路徑。

存在的理由是**兩條路徑的一致性**:`g ≡ 0` 走定態公式(便宜,且 `expm` 只作用在
`d_s×d_s` 上),`g > 0` 必須走 Van Loan(聯合定態不存在)。少了下面這條收斂測試,
將來改動其中一條不會有任何東西變紅。
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np
import pytest

from mgle import api, gle as _gle, integrator
from testkit import systems


@pytest.fixture(scope="module")
def port(toy):
    model = systems.make_dynamic_model(toy)
    state = api.State(q=toy.q0, p=toy.p0,
                      s=jnp.zeros((toy.cg.M_max, toy.gle.L.shape[0])))
    _, metric = integrator.port_metric(state, model)
    return metric


def _stationary_sigma_delta(gle, kT, dt):
    A = _gle.drift_matrix(gle)
    P = _gle.stationary_covariance(gle, kT)
    expA = jsl.expm(A * dt)
    return P - expA @ P @ expA.T


def test_stationary_formula_is_the_exact_van_loan_integral(toy):
    """未耦合時,`Σ_Δ = P - e^{AΔt}Pe^{AᵀΔt}` 與 Van Loan 積分**恆等**。

    不是近似。`P` 存在時 `d/dτ[e^{Aτ}Pe^{Aᵀτ}] = e^{Aτ}(AP + PAᵀ)e^{Aᵀτ}
    = -e^{Aτ}ΣΣᵀe^{Aᵀτ}`,兩邊從 0 積到 `Δt` 即得
    `∫₀^Δt e^{Aτ}ΣΣᵀe^{Aᵀτ}dτ = P - e^{AΔt}Pe^{AᵀΔt}`。

    這條釘住的是 §6.2 兩個公式的關係:定態公式**不是另一種做法**,是 Van Loan 在
    「聯合定態存在」時的退化情形。耦合之後定態不存在,退化不再合法。
    """
    dt = 0.005
    A = _gle.drift_matrix(toy.gle)
    Sigma = _gle.diffusion_matrix(toy.gle, toy.cg.kT)
    n = A.shape[0]
    zero = jnp.zeros((n, n))
    expanded = jsl.expm(jnp.block([[A, Sigma @ Sigma.T], [zero, -A.T]]) * dt)
    van_loan = expanded[:n, n:] @ expanded[:n, :n].T

    reference = _stationary_sigma_delta(toy.gle, toy.cg.kT, dt)
    rel = float(jnp.max(jnp.abs(van_loan - reference))
                / jnp.max(jnp.abs(reference)))
    assert rel < 1e-12, f"相對差 {rel:.3e} —— 兩者應為恆等"


def test_coupled_operator_degenerates_to_the_stationary_formula(toy, port):
    """`γ → 0` 時耦合算子的 `s` 區塊收斂到 `kron(I, Σ_Δ)`,且收斂階為 `O(γ²)`。

    **這是兩條路徑一致性的唯一守衛。** `g ≡ 0` 走定態公式、`g > 0` 走 Van Loan,
    分派是追蹤期的靜態分支;少了這條,改動其中一條路徑不會有任何東西變紅。

    `O(γ²)` 而非 `O(γ)`:`γ` 在生成元裡只出現在兩個非對角塊上,對 `s` 區塊的噪聲
    協方差必須經過 `u` 繞一圈才有貢獻,故成對出現。實測每次 `γ` 減半,相對差降 4.00 倍。

    `γ = 0` 時降到機器精度(8.6e-14),那正是上一條的恆等式。

    **比值必須是 4,不是「大於 1」。** 這條測試守的東西比設計時想守的多一樣:
    若將來有人把耦合改成直接進 `s` 的對角塊(而非經由 `u` 繞一圈),`γ` 就成了一階,
    比值會掉到 2,本測試隨即變紅。容差 ±0.2 是為此留的,不要放寬成「單調下降」。
    """
    dt = 0.005
    m_max = toy.cg.M_max
    reference = jnp.kron(jnp.eye(m_max),
                         _stationary_sigma_delta(toy.gle, toy.cg.kT, dt))
    scale = float(jnp.max(jnp.abs(reference)))

    def s_block_error(gamma_value):
        gamma = jnp.full((m_max,), gamma_value)
        _, sqrt_q, n_u = integrator.coupled_o_step_operator(
            toy.gle, toy.cg.kT, dt, port, gamma)
        q = sqrt_q @ sqrt_q.T
        return float(jnp.max(jnp.abs(q[n_u:, n_u:] - reference))) / scale

    assert s_block_error(0.0) < 1e-12, "γ = 0 時未退化到定態公式"

    gammas = np.array([1.0, 0.5, 0.25, 0.125])
    errs = np.array([s_block_error(float(g)) for g in gammas])
    ratios = errs[:-1] / errs[1:]
    assert np.all(np.abs(ratios - 4.0) < 0.2), (
        f"γ 減半時相對差應降 4 倍(O(γ²)),實得 {ratios} —— errs={errs}"
    )


def test_coupled_generator_has_no_independent_B(toy, port):
    """兩個非對角塊必須由**同一個 `C`** 生成(INV-3)。

    `G = I`、`γ` 均勻時,`u→s` 塊是 `kron(I, C)`、`s→u` 塊是 `-kron(I, Cᵀ)`,
    兩者恰為負轉置 ⟹ 生成元的該部分**反對稱** ⟹ 不產生功率。這正是 §5.3
    `Q̇·(-√g Cᵀs) + s·(√g C Q̇) = 0` 的離散形式。

    **獨立的 `B` 會破壞這個負轉置關係。** `GLEParams.C` 先前在 `src/` 零使用,
    INV-3 那條「兩側同一個 `C`、禁止獨立的 `B`」既無程式碼也無測試在守
    (見 `INV_COVERAGE.md`)。本條是它的**第一個**守衛 —— 但只守到算子這一層;
    `Γ = C e^{At} Cᵀ` 本身仍未實作,`test_inv_coverage.py` 那條 xfail 因此保留。
    """
    m_max = toy.cg.M_max
    identity_metric = jnp.eye(m_max, dtype=toy.gle.C.dtype)
    gamma = jnp.ones((m_max,), dtype=toy.gle.C.dtype)
    big, n_u = integrator.coupled_generator(toy.gle, identity_metric, gamma)

    a_us = big[:n_u, n_u:]
    a_su = big[n_u:, :n_u]
    scale = float(jnp.max(jnp.abs(a_su)))
    assert scale > 0.0, "耦合塊全為零,這條測試沒有對象"
    asymmetry = float(jnp.max(jnp.abs(a_us + a_su.T))) / scale
    assert asymmetry < 1e-14, (
        f"u→s 與 s→u 不是負轉置(相對 {asymmetry:.3e})—— 兩側不是同一個 C,"
        "功率不再逐點抵消"
    )


def test_noise_covariance_stays_psd(toy, port):
    """`Q` 必須半正定,且在 `u` 區塊奇異 —— 故用特徵分解而非 Cholesky。

    `γ = 0` 時 `u` 完全沒有噪聲,`Q` 的該區塊恆為零。用 Cholesky 會直接失敗;
    這是選 `_psd_factor` 而非 `jnp.linalg.cholesky` 的理由,不是風格偏好。
    """
    dt = 0.005
    for gamma_value in (0.0, 0.5):
        gamma = jnp.full((toy.cg.M_max,), gamma_value)
        _, sqrt_q, n_u = integrator.coupled_o_step_operator(
            toy.gle, toy.cg.kT, dt, port, gamma)
        q = sqrt_q @ sqrt_q.T
        vals = jnp.linalg.eigvalsh(0.5 * (q + q.T))
        assert float(jnp.min(vals)) > -1e-14 * float(jnp.max(vals)), (
            f"γ={gamma_value}:最小特徵值 {float(jnp.min(vals)):.3e}"
        )
        if gamma_value == 0.0:
            assert float(jnp.max(jnp.abs(q[:n_u, :n_u]))) < 1e-30, (
                "γ = 0 時 u 區塊仍有噪聲 —— 耦合沒有真的關掉"
            )
            assert bool(jnp.any(jnp.isnan(jnp.linalg.cholesky(q)))), (
                "u 區塊奇異時 Cholesky 竟然成功 —— 那條「必須用特徵分解」的理由要重查"
            )
