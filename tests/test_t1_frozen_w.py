"""T1 —— `g ≡ 0`,`w` 凍結:能量守恆,驗證基礎積分器(§10)。

**這一層與 T2 合起來是整套驗收裡唯一還有精確守恆量可用的窗口。** `Γ ≠ 0` 之後
`H` 不再守恆,這個手段就永久失效了:屆時力的 bug 與真實的耗散在觀測上無法分辨,
只會表現為「物理看起來合理」的緩慢偏差。故 T1/T2 必須在開啟記憶之前通過 ——
這是 INV-6 的字面要求,不是流程偏好。

T1 只測保守力層與積分器,刻意不碰 Sinkhorn:`w` 用測試自備的常數張量。這樣
T1 能在 §4 整層還沒寫的時候就先綠,而 T2 紅時可以確定病灶在 `∂w/∂q`。
"""

from __future__ import annotations

import dataclasses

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

    收斂階的指標是 `rms ΔH` 而非 `max|ΔH|`。後者是單點極值,對「振盪的哪一相位落在
    窗口裡」極度敏感:同一個實作、四個體系,`max` 擬合出的階橫跨 [1.911, 2.117],
    運氣差的抽樣低到 1.664;`rms` 橫跨 [1.909, 2.044]。校準層另有一條證明 `rms`
    沒有把訊號一起平均掉(辛 Euler 仍被判為一階)。
    """
    errs = []
    for dt in DT_SCAN:
        traj = systems.run_trajectory(model, state0, dt, int(round(T_SCAN / dt)), key)
        errs.append(stats.rms_deviation(traj.energy))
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

# ---------------------------------------------------------------- 動量

EPS_SCAN = (2.0, 1.0, 0.5)


def _model_with_eps(toy, scale: float):
    """同一個體系,只把 `ε_reg` 乘上 `scale`。"""
    # ε_reg 已是推導量,無此欄位;掃描要走 gamma_reg —— 兩者嚴格成正比
    # (ε_reg = max(γ·m(δ_c), ε_floor)),故 scale 的語意不變。
    cg = dataclasses.replace(toy.cg, gamma_reg=toy.cg.gamma_reg * scale)
    return dataclasses.replace(systems.make_frozen_model(toy, g=0.0), cg=cg)


def test_residual_total_force_is_exactly_the_eps_reg_breaking(toy, state0):
    """殘餘總力在 `ε_reg → 0` 時消失,且對 `ε_reg` 嚴格線性。

    **這條取代了原本的「動量斜率統計上不顯著」。** 那個判據來自 §9.1 與 §10 T5,
    但它不可能成立,理由是結構性的:`ε_reg` 破缺產生的殘餘力**期望值真的不是零**
    (見下面的推導),而顯著性檢定沒有尺度 —— `z` 隨 `√T` 成長,軌跡夠長時任何
    非零斜率都會越過任何門檻。於是那個判據測到的是軌跡長度,不是實作品質。

    正確的判據是**歸因**:漂移必須完全由 `ε_reg` 解釋。推導(`w` 凍結,`h` 為常數):

        ∂U/∂q_i = Σ_J G_J · w_iJ/(m_J+ε_reg),   G_J = Σ_I h_I ∂V_I/∂Q_J
        Σ_i ∂U/∂q_i = Σ_J G_J · m_J/(m_J+ε_reg) = Σ_J G_J - ε_reg Σ_J G_J/(m_J+ε_reg)

    而 `V_eff` 只依賴相對位置(§2.2 的硬性要求)⟹ `Σ_J G_J = 0`,故殘餘總力
    **恰好**是 `ε_reg Σ_J G_J/(m_J+ε_reg)`,一階正比於 `ε_reg`,不含其他來源。

    一個「持續注入型 bug」—— 力層不對稱、`w` 縮並寫錯、積分器動量洩漏 —— 不會隨
    `ε_reg → 0` 一起消失。這才是 §10 T5 真正想分辨的那件事。

    > `ε_reg = 0` 只在**這個測試體系**裡安全:`w` 凍結且稠密,每個 `m_I ≈ 4`,
    > 碰不到 §2.2 那個 `0/0`。正式運行一律不得如此。
    """
    F0 = api.forces(state0, _model_with_eps(toy, 0.0))
    residual0 = float(jnp.linalg.norm(jnp.sum(F0, axis=0)))
    scale0 = float(jnp.linalg.norm(F0))
    assert residual0 / scale0 < 1e-13, (
        f"ε_reg=0 時殘餘總力仍有 {residual0:.3e}(力的量級 {scale0:.3e})—— "
        "有一個與 ε_reg 無關的動量來源,那是真的 bug"
    )

    ratios = []
    for s in EPS_SCAN:
        model = _model_with_eps(toy, s)
        F = api.forces(state0, model)
        ratios.append(float(jnp.linalg.norm(jnp.sum(F, axis=0))) / model.cg.eps_reg)
    ratios = np.array(ratios)
    spread = float(np.ptp(ratios) / ratios.mean())
    assert spread < 0.05, f"|ΣF|/ε_reg 不是常數(離散度 {spread:.3f}):{ratios}"


@pytest.mark.slow
def test_momentum_drift_scales_linearly_with_eps_reg(toy, state0, key):
    """軌跡層的同一條歸因:動量斜率也必須一階正比於 `ε_reg`。

    上一條只看單一構型的力;這條看的是積分之後真正累積出來的東西。兩者都需要 ——
    力對了但積分器自己漏動量(例如 B 步寫得不對稱),只有這條看得到。
    """
    n = int(round(40.0 / DT_LONG))
    ratios = []
    for s in EPS_SCAN:
        model = _model_with_eps(toy, s)
        traj = systems.run_trajectory(model, state0, DT_LONG, n, key, stride=5)
        slope = np.array([stats.hac_slope(traj.t, traj.momentum[:, a]).slope
                          for a in range(traj.momentum.shape[1])])
        ratios.append(float(np.linalg.norm(slope)) / model.cg.eps_reg)
    ratios = np.array(ratios)
    spread = float(np.ptp(ratios) / ratios.mean())
    assert spread < 0.10, f"|斜率|/ε_reg 不是常數(離散度 {spread:.3f}):{ratios}"
