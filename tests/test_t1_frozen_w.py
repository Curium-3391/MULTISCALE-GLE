"""T1 —— `g ≡ 0`,`w` 凍結:能量守恆,驗證基礎積分器(§10)。

**這一層與 T2 合起來是整套驗收裡唯一還有精確守恆量可用的窗口。** `Γ ≠ 0` 之後
`H` 不再守恆,這個手段就永久失效了:屆時力的 bug 與真實的耗散在觀測上無法分辨,
只會表現為「物理看起來合理」的緩慢偏差。故 T1/T2 必須在開啟記憶之前通過 ——
這是 INV-6 的字面要求,不是流程偏好。

T1 只測保守力層與積分器,刻意不碰 Sinkhorn:`w` 用測試自備的常數張量。這樣
T1 能在 §4 整層還沒寫的時候就先綠,而 T2 紅時可以確定病灶在 `∂w/∂q`。
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mgle import api
from testkit import stats, systems

pytestmark = pytest.mark.t1

DT_SCAN = (0.02, 0.01, 0.005)      # calibration 層已確認此窗口對本體系是 2 階
T_SCAN = 20.0
DT_LONG = 0.005
T_LONG = 200.0
DRIFT_TOL = 1e-5                   # 相對能標;舍入累積約 1e-14,留了九個數量級


@pytest.fixture(scope="module")
def model(toy):
    return systems.make_frozen_model(toy, g=0.0)


@pytest.fixture(scope="module")
def state0(toy, key):
    return systems.initial_state(toy, key)


@pytest.fixture(scope="module")
def long_run(toy, model, state0, key):
    n = int(round(T_LONG / DT_LONG))
    return systems.run_trajectory(model, state0, DT_LONG, n, key, stride=10)


# ---------------------------------------------------------------- 結構

def test_frozen_weights_rows_sum_to_one(toy, model):
    """`Σ_I w_iI = 1`(§2.2)。"""
    w = api.assignment_weights(model.assignment, toy.q0)
    assert w.shape == (toy.q0.shape[0], toy.cg.M_max)
    assert float(jnp.max(jnp.abs(jnp.sum(w, axis=1) - 1.0))) < 1e-12


def test_frozen_weights_do_not_depend_on_q(toy, model):
    """固定模式下 `∂w/∂q ≡ 0` 是**真的**(§4.2),不是 detach 出來的。

    差別在於:真的常數張量不會讓 `H` 失去自洽性;detach 出來的零梯度會。
    兩者在前向輸出上無法區分,只能從這裡查。
    """
    q = toy.q0
    d = jax.random.normal(jax.random.key(7), q.shape)
    _, tangent = jax.jvp(lambda x: api.assignment_weights(model.assignment, x),
                         (q,), (d,))
    assert float(jnp.max(jnp.abs(tangent))) == 0.0


def test_coarse_potential_is_translation_invariant(toy, model):
    """全局平移下粗粒勢能的變化必須止於 `O(ε_reg/m_c)`(§2.2、§11-5)。

    這條釘的是 §2.2「`V_eff` 的硬性要求」—— 該節明列它為 §9.1、§11-5 兩處論證的
    **隱含前提**,並要求在實作中顯式測試。`V_eff` 若是絕對座標的逐點函數
    (神經網路參數化的預設情形),破缺是 `O(1)` 而非 `O(ε_reg/m_c)`,兩處論證一併
    落空,而且**不會有任何錯誤訊息**。

    此測試紅了要改的是 `V_eff` 的參數化(改成只吃相對位置),不是放寬容差。
    """
    c = jnp.array([0.37, -0.21, 0.64])
    v0 = api.coarse_potential(toy.q0, model)
    v1 = api.coarse_potential(toy.q0 + c, model)
    expected = toy.cg.eps_reg / toy.cg.m_c
    rel = float(jnp.abs(v1 - v0)) / max(float(jnp.abs(v0)), 1e-12)
    assert rel < 20.0 * expected, (
        f"平移破缺 {rel:.3g} 遠超 O(ε_reg/m_c)={expected:.3g} —— "
        "先查 V_eff 是不是絕對座標的逐點函數"
    )


# ---------------------------------------------------------------- 力

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_forces_are_the_gradient_of_total_energy(toy, model, state0, seed):
    """`F = -∂H/∂q`,與 `total_energy` 必須是**同一個** `H`。

    用中心差分沿隨機方向驗方向導數:`H` 與力若各走一條程式碼路徑(先寫實作再補測試
    時的典型結局),這裡立刻現形。x64 下 `h=1e-5` 的截斷與舍入都在 1e-10 量級。
    """
    d = jax.random.normal(jax.random.key(seed), toy.q0.shape)
    d = d / jnp.linalg.norm(d)
    h = 1e-5

    def energy_at(q):
        return api.total_energy(api.State(q=q, p=state0.p, s=state0.s), model)

    fd = float((energy_at(toy.q0 + h * d) - energy_at(toy.q0 - h * d)) / (2 * h))
    analytic = -float(jnp.sum(api.forces(state0, model) * d))
    scale = max(abs(fd), abs(analytic), 1e-8)
    assert abs(fd - analytic) / scale < 1e-6, f"fd={fd:.12g} analytic={analytic:.12g}"


# ---------------------------------------------------------------- 解耦

def test_qp_is_independent_of_s_and_noise_at_g_zero(toy, model, state0, key):
    """`g = 0` ⟹ `(q,p)` 與 `s`、與噪聲 key **逐位**無關(§6.2)。

    不是「近似無關」:`√g` 對稱耦合在 `g=0` 時兩條腿同時歸零,O 步對 `(q,p)` 是
    嚴格的恆等映射。任何一點滲漏(例如摩擦項沒走 `√g`、或噪聲被直接加在 `p` 上)
    都屬 INV-4 的違規,而其後果是緩慢的溫度偏移,不會報錯。逐位比對是最省事的
    偵測手段 —— 一旦通過,後面所有 `g=0` 的能量測試都可以不必擔心噪聲汙染。
    """
    d_s = toy.gle.L.shape[0]
    k1, k2, k3 = jax.random.split(key, 3)
    other_s = api.sample_s(k1, toy.gle, toy.cg, (toy.cg.M_max, d_s))
    alt = api.State(q=state0.q, p=state0.p, s=other_s)

    a = systems.run_trajectory(model, state0, DT_LONG, 200, k2)
    b = systems.run_trajectory(model, alt, DT_LONG, 200, k3)

    assert np.array_equal(np.asarray(a.final.q), np.asarray(b.final.q))
    assert np.array_equal(np.asarray(a.final.p), np.asarray(b.final.p))
    assert np.array_equal(a.energy, b.energy)


# ---------------------------------------------------------------- 能量

@pytest.mark.slow
def test_energy_error_is_second_order_in_dt(toy, model, state0, key):
    """能量誤差振幅 `O(Δt²)` —— 這是**陽性**證據。

    測到 2 階等於同時確認了兩件事:力確實是某個 `H` 的梯度,且分裂是二階的。
    非保守的力會讓誤差隨步數累積而非有界振盪,階數擬合立刻不是 2。
    「斜率不顯著」只是陰性證據,單獨用很弱,故兩者並列。
    """
    errs = []
    for dt in DT_SCAN:
        traj = systems.run_trajectory(model, state0, dt, int(round(T_SCAN / dt)), key)
        errs.append(stats.oscillation_amplitude(traj.energy))
    order = stats.convergence_order(DT_SCAN, errs)
    assert 1.8 < order < 2.2, f"order={order:.3f}, errs={errs}"


@pytest.mark.slow
def test_no_secular_energy_drift(toy, long_run):
    """久期漂移:斜率不顯著,且累積漂移遠低於能標。

    兩條並用是因為它們的盲區互補 —— 軌跡夠長時,連物理上無關緊要的斜率都會顯著;
    而指數型發散反而會把 `z` 壓低(見 calibration 層的顯式 Euler)。
    """
    fit = stats.hac_slope(long_run.t, long_run.energy)
    frac = stats.drift_fraction(fit, long_run.t, toy.energy_scale)
    assert frac < DRIFT_TOL, f"累積漂移 {frac:.3g} 超過 {DRIFT_TOL}: {fit}"
    assert not fit.significant, (
        f"{fit};累積漂移僅 {frac:.3g} —— 若確認是舍入累積而非力的 bug,"
        "該調的是取樣密度或軌跡長度,不是容差"
    )


@pytest.mark.slow
def test_total_momentum_has_no_significant_slope(toy, long_run):
    """§9.1 的免費診斷量:檢**斜率**,不是瞬時偏離量。

    `ε_reg` 造成的靜態破缺量級 `O(ε_reg/m_c)`,與持續注入型 bug 的單步偏離同量級,
    瞬時值分不出兩者;只有斜率能區分「靜態破缺」與「像恆定小外力那樣被逐步累積成
    久期漂移」的情形(§10 T5 的理由,此處提前當常開診斷用)。
    """
    for axis in range(long_run.momentum.shape[1]):
        fit = stats.hac_slope(long_run.t, long_run.momentum[:, axis])
        assert not fit.significant, f"軸 {axis} 動量斜率顯著:{fit}"
