"""O 步算子的單元測試 —— 不屬任何驗收層,不開啟 T3。

本檔只測算子本身,不把它接進 `baoab_step`;`g > 0` 的積分屬 T3,尚未放行。
所有積分測試仍走 `g ≡ 0` 的定態公式路徑。

存在的理由是**兩條路徑的一致性**:`g ≡ 0` 走定態公式(便宜,且 `expm` 只作用在
`d_s×d_s` 上),`g > 0` 必須走 Van Loan(聯合定態不存在)。少了下面這條收斂測試,
將來改動其中一條不會有任何東西變紅。
"""

from __future__ import annotations

import dataclasses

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


# ---------------------------------------------------------------- 端口度量

def _analytic_joint_covariance(gle, cg, metric, dim):
    """`S = blockdiag(kT·G ⊗ I_dim, I_M ⊗ P)` —— 聯合定態協方差的解析式。"""
    kT, m_max = cg.kT, cg.M_max
    p_mat = _gle.stationary_covariance(gle, kT)
    n_u = m_max * dim
    n = n_u + m_max * p_mat.shape[0]
    s = jnp.zeros((n, n), dtype=p_mat.dtype)
    s = s.at[:n_u, :n_u].set(kT * jnp.kron(metric, jnp.eye(dim, dtype=p_mat.dtype)))
    s = s.at[n_u:, n_u:].set(jnp.kron(jnp.eye(m_max, dtype=p_mat.dtype), p_mat))
    return s, n_u


def test_port_metric_is_the_coarse_inverse_mass_matrix(toy, port):
    """`Cov(Q̇) = kT·G` —— **端口度量目前唯一的直接守衛**。

    `G` 是 T3 耦合的核心構造,但 repo 裡驗它的只有 `test_coupled_generator_has_no_
    independent_B`,而那條守的是 INV-3 的 `B`(兩個非對角塊互為負轉置),**對 `G` 本身
    寫得對不對完全不敏感** —— `G` 換成任何對稱矩陣,負轉置關係照樣成立。

    這條走的是完全獨立的路徑:不碰生成元、不碰 Lyapunov、不碰 Van Loan。從
    `Q̇_I = Σ_i β_iI p_i/m_i` 與 Maxwell 分佈 `p_i ~ N(0, kT·m_i)` 直接算

        Cov(Q̇)_IJ = Σ_i β_iI β_iJ · kT·m_i / m_i² = kT · Σ_i β_iI β_iJ / m_i = kT·G_IJ

    亦即 **`G` 就是粗粒座標的逆質量矩陣**,而這條等式是它的等分定理。這個身分不是被
    設計出來的,是端口度量寫對時的必然後果 —— 所以它可以拿來驗「寫對了沒」。

    附三個寫錯的對照,確認判準不是恆真:漏掉 `1/m_i`、用 `m_I` 取代 `m_i`、整體縮放 5%,
    相對差分別為 5.2e-2、1.03、4.8e-2,都遠高於抽樣誤差。
    """
    kT = toy.cg.kT
    n_samples = 200_000
    n_particles, dim = toy.q0.shape
    model = systems.make_dynamic_model(toy)
    state = api.State(q=toy.q0, p=toy.p0,
                      s=jnp.zeros((toy.cg.M_max, toy.gle.L.shape[0])))
    beta, metric = integrator.port_metric(state, model)

    momenta = (jnp.sqrt(kT * toy.masses)[None, :, None]
               * jax.random.normal(jax.random.key(0), (n_samples, n_particles, dim)))
    qdot = jnp.einsum("iI,nid->nId", beta / toy.masses[:, None], momenta)
    empirical = jnp.einsum("nId,nJd->IJ", qdot, qdot) / (n_samples * dim)

    reference = kT * metric
    scale = float(jnp.max(jnp.abs(reference)))
    sampling_error = float(np.sqrt(2.0 / (n_samples * dim)))
    rel = float(jnp.max(jnp.abs(empirical - reference))) / scale
    assert rel < 4.0 * sampling_error, (
        f"Cov(Q̇) 與 kT·G 相差 {rel:.3e},抽樣誤差僅 {sampling_error:.1e} —— "
        "端口度量寫錯了。查 β = w/(m_I+ε_reg) 與 1/m_i 這兩個因子"
    )

    # 陰性對照:三種寫錯的 G 都必須被拒絕,否則本條是恆真測試
    cell = api.cell_mass(api.assignment_weights(model.assignment, toy.q0))
    wrong = {
        "漏掉 1/m_i": beta.T @ beta,
        "用 m_I 取代 m_i": (beta / cell[None, :]).T @ beta,
        "整體縮放 5%": metric * 1.05,
    }
    for label, bad in wrong.items():
        bad_rel = float(jnp.max(jnp.abs(empirical - kT * bad))
                        / jnp.max(jnp.abs(kT * bad)))
        assert bad_rel > 10.0 * sampling_error, (
            f"寫錯的 G({label})相對差只有 {bad_rel:.3e},本條測試分辨不出來"
        )


def test_coarse_velocity_covariance_is_kT_times_G(toy, port):
    """耦合 O 步的定態 `Cov(u) = kT·G`,對任意 `γ ≠ 0`。

    上一條驗 `G` 的**定義**寫對沒有;這條驗**耦合動力學保住它**。判準是解析式
    `S = blockdiag(kT·G⊗I, I⊗P)` 滿足離散 Lyapunov `Φ S Φᵀ + Q = S`,其中 `(Φ, Q)`
    來自本 repo 的 Van Loan 實作 —— 不經 scipy,兩條路徑因而是獨立的。

    `(u,s)` 那個交叉塊的相消正是 §5.3 逐點抵消恆等式在**協方差層**的形式:
    `-kT·G_IJ γ_J C` 與 `+kT·G_IJ γ_J C` 逐項對消。

    **`γ = 0` 不能列入。** 該情形下 `u` 完全脫耦、無阻尼,`S_uu` 不被 Lyapunov 決定
    (任何值都滿足),`u` 區塊的殘差恆為 0 —— 測試會通過但沒有內容。
    """
    dim = toy.q0.shape[1]
    for gamma_value in (1.0, 0.3, 0.01):
        gamma = jnp.full((toy.cg.M_max,), gamma_value)
        phi, sqrt_q, n_u = integrator.coupled_o_step_operator(
            toy.gle, toy.cg.kT, 0.005, port, gamma)
        joint, _ = _analytic_joint_covariance(toy.gle, toy.cg, port, dim)
        residual = phi @ joint @ phi.T + sqrt_q @ sqrt_q.T - joint
        rel = float(jnp.linalg.norm(residual[:n_u, :n_u])
                    / jnp.linalg.norm(joint[:n_u, :n_u]))
        assert rel < 1e-12, f"γ={gamma_value}:u 區塊殘差 {rel:.3e}"


def test_slot_covariance_stays_P_for_any_gamma(toy, port):
    """`Cov(s_I) = P` 對任意 `γ`,含 `0` 與 `1`。

    `(s,s)` 塊的 Lyapunov 化為 `I ⊗ (AP + PAᵀ + ΣΣᵀ) = 0`,**與 `γ` 無關**。所以
    每個 slot 的 `s` 定態恆為 `P`,與佔據度、與耦合強度都無關。

    這條的用途不只是驗實作:它是 §8.2 補噪在連續演化下**沒有對象**的理由。補噪存在的
    前提是「線性投影把二階矩壓到 `π²` 倍」,而那個壓縮只發生在離散事件裡;連續演化下
    二階矩從未離開 `P`,沒有「變冷」這回事可補。與 `γ = 0` 一起掃,是因為抽空的 slot
    正是最容易讓人以為需要補噪的情形。
    """
    dim = toy.q0.shape[1]
    for gamma_value in (0.0, 0.01, 0.3, 1.0):
        gamma = jnp.full((toy.cg.M_max,), gamma_value)
        phi, sqrt_q, n_u = integrator.coupled_o_step_operator(
            toy.gle, toy.cg.kT, 0.005, port, gamma)
        joint, _ = _analytic_joint_covariance(toy.gle, toy.cg, port, dim)
        residual = phi @ joint @ phi.T + sqrt_q @ sqrt_q.T - joint
        rel = float(jnp.linalg.norm(residual[n_u:, n_u:])
                    / jnp.linalg.norm(joint[n_u:, n_u:]))
        assert rel < 1e-12, f"γ={gamma_value}:s 區塊殘差 {rel:.3e}"


def test_port_metric_is_genuinely_singular_when_cells_coincide(toy):
    """`G` 在單元線性相關時**真的**奇異 —— 所以回投用 `pinv` 而不是 `solve`。

    這是 §15.10 **正型**的一條:把「為什麼不用 X」裡的那個「會壞」變成可執行的斷言。
    決策理由寫在 docstring 裡會腐爛,寫成斷言就會在前提改變的那天變紅。

    **與 `assign.tangent_solve` 那次的 `pinv → solve` 恰好相反,而且理由不同** ——
    兩處都用過 `pinv`,一處後來換掉了,一處不能換:

    | | 秩虧的來源 | 會不會消失 |
    |---|---|---|
    | `tangent_solve`(§4.3) | 平衡 OT 的 `(f+c, g-c)` **規範自由度** | **會** —— 分支 3 沒有這個自由度,故改用 `solve` |
    | `G` 的回投(§5.3b) | 投影本身的**零空間**:`β` 的零空間是細粒內部運動,不在粗粒座標的像裡 | **不會** —— 結構性的 |

    > 混淆兩者的代價是實質的:把這裡改成 `solve`,在單元重合的構型上會直接 NaN 或
    > 給出一個任意大的 `Δπ`,而那個 `Δπ` 會經 `β` 回到 `p` 上 —— 症狀是能量爆掉,
    > 不是溫度偏差。反過來把 `tangent_solve` 留在 `pinv`,只是白付一次 SVD。
    """
    n, M = toy.q0.shape[0], toy.cg.M_max
    w = np.array(api.assignment_weights(
        systems.make_frozen_model(toy).assignment, toy.q0), copy=True)
    w[:, 1] = w[:, 0]                       # 兩個 slot 完全重合
    w = w / w.sum(axis=1, keepdims=True)
    model = dataclasses.replace(
        systems.make_frozen_model(toy),
        assignment=api.FrozenAssignment(w=jnp.asarray(w)))

    _, G = integrator.port_metric(systems.initial_state(toy, jax.random.key(0)),
                                 model)
    sv = np.linalg.svd(np.asarray(G), compute_uv=False)
    assert sv[-1] / sv[0] < 1e-12, (
        f"單元重合時 `G` 仍是良態的(σ_min/σ_max = {sv[-1]/sv[0]:.3g})—— "
        "`pinv` 那個決定的前提已經不成立,回頭看 §5.3b 而不是放寬本測試")

    # pinv 在這個 G 上仍給出有界的回投;solve 不行
    du = np.ones((M, 3))
    assert np.all(np.isfinite(np.asarray(jnp.linalg.pinv(G)) @ du))
    with pytest.raises(Exception):
        np.linalg.solve(np.asarray(G), du)
