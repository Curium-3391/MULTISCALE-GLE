"""T1 —— `g ≡ 0`,`w` 冻结:能量守恒,验证基础积分器(§10)。

**这一层与 T2 合起来是整套验收里唯一还有精确守恒量可用的窗口。** `Γ ≠ 0` 之后
`H` 不再守恒,这个手段就永久失效了:届时力的 bug 与真实的耗散在观测上无法分辨,
只会表现为「物理看起来合理」的缓慢偏差。故 T1/T2 必须在开启记忆之前通过 ——
这是 INV-6 的字面要求,不是流程偏好。

T1 只测保守力层与积分器,刻意不碰 Sinkhorn:`w` 用测试自备的常数张量。这样
T1 能在 §4 整层还没写的时候就先绿,而 T2 红时可以确定病灶在 `∂w/∂q`。
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mgle import api
from testkit import stats, systems

pytestmark = pytest.mark.t1

DT_SCAN = (0.02, 0.01, 0.005)      # calibration 层已确认此窗口对本体系是 2 阶
T_SCAN = 20.0
DT_LONG = 0.005
T_LONG = 200.0
DRIFT_TOL = 1e-5                   # 相对能标;舍入累积约 1e-14,留了九个数量级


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


# ---------------------------------------------------------------- 结构

def test_frozen_weights_rows_sum_to_one(toy, model):
    """`Σ_I w_iI = 1`(§2.2)。"""
    w = api.assignment_weights(model.assignment, toy.q0)
    assert w.shape == (toy.q0.shape[0], toy.cg.M_max)
    assert float(jnp.max(jnp.abs(jnp.sum(w, axis=1) - 1.0))) < 1e-12


def test_frozen_weights_do_not_depend_on_q(toy, model):
    """固定模式下 `∂w/∂q ≡ 0` 是**真的**(§4.2),不是 detach 出来的。

    差别在于:真的常数张量不会让 `H` 失去自洽性;detach 出来的零梯度会。
    两者在前向输出上无法区分,只能从这里查。
    """
    q = toy.q0
    d = jax.random.normal(jax.random.key(7), q.shape)
    _, tangent = jax.jvp(lambda x: api.assignment_weights(model.assignment, x),
                         (q,), (d,))
    assert float(jnp.max(jnp.abs(tangent))) == 0.0


def test_coarse_potential_is_translation_invariant(toy, model):
    """全局平移下粗粒势能的变化必须止于 `O(ε_reg/m_c)`(§2.2、§11-5)。

    **本条同时是对 `V_eff` 的一项要求,spec 未明写。** §2.2 论证不变性时只处理到
    `Q_I → Q_I + c`,便宣称破缺是 `O(ε_reg/m_c)`;那一步默认了
    `Σ_I h(m_I) V_eff(Q_I + c) = Σ_I h(m_I) V_eff(Q_I)`。若 `V_eff` 是绝对坐标的
    逐点函数 —— 神经网路参数化的预设情形 —— 此式不成立,破缺是 `O(1)`,
    §9.1 的动量斜率诊断与 §11-5 的量级链一并落空,而且**不会有任何错误讯息**。

    此测试红了要改的是 `V_eff` 的参数化(改成只吃相对位置),不是放宽容差。
    """
    c = jnp.array([0.37, -0.21, 0.64])
    v0 = api.coarse_potential(toy.q0, model)
    v1 = api.coarse_potential(toy.q0 + c, model)
    expected = toy.cg.eps_reg / toy.cg.m_c
    rel = float(jnp.abs(v1 - v0)) / max(float(jnp.abs(v0)), 1e-12)
    assert rel < 20.0 * expected, (
        f"平移破缺 {rel:.3g} 远超 O(ε_reg/m_c)={expected:.3g} —— "
        "先查 V_eff 是不是绝对坐标的逐点函数"
    )


# ---------------------------------------------------------------- 力

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_forces_are_the_gradient_of_total_energy(toy, model, state0, seed):
    """`F = -∂H/∂q`,与 `total_energy` 必须是**同一个** `H`。

    用中心差分沿随机方向验方向导数:`H` 与力若各走一条代码路径(先写实作再补测试
    时的典型结局),这里立刻现形。x64 下 `h=1e-5` 的截断与舍入都在 1e-10 量级。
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
    """`g = 0` ⟹ `(q,p)` 与 `s`、与噪声 key **逐位**无关(§6.2)。

    不是「近似无关」:`√g` 对称耦合在 `g=0` 时两条腿同时归零,O 步对 `(q,p)` 是
    严格的恒等映射。任何一点渗漏(例如摩擦项没走 `√g`、或噪声被直接加在 `p` 上)
    都属 INV-4 的违规,而其后果是缓慢的温度偏移,不会报错。逐位比对是最省事的
    侦测手段 —— 一旦通过,后面所有 `g=0` 的能量测试都可以不必担心噪声污染。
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
    """能量误差振幅 `O(Δt²)` —— 这是**阳性**证据。

    测到 2 阶等于同时确认了两件事:力确实是某个 `H` 的梯度,且分裂是二阶的。
    非保守的力会让误差随步数累积而非有界振荡,阶数拟合立刻不是 2。
    「斜率不显著」只是阴性证据,单独用很弱,故两者并列。
    """
    errs = []
    for dt in DT_SCAN:
        traj = systems.run_trajectory(model, state0, dt, int(round(T_SCAN / dt)), key)
        errs.append(stats.oscillation_amplitude(traj.energy))
    order = stats.convergence_order(DT_SCAN, errs)
    assert 1.8 < order < 2.2, f"order={order:.3f}, errs={errs}"


@pytest.mark.slow
def test_no_secular_energy_drift(toy, long_run):
    """久期漂移:斜率不显著,且累积漂移远低于能标。

    两条并用是因为它们的盲区互补 —— 轨迹够长时,连物理上无关紧要的斜率都会显著;
    而指数型发散反而会把 `z` 压低(见 calibration 层的显式 Euler)。
    """
    fit = stats.hac_slope(long_run.t, long_run.energy)
    frac = stats.drift_fraction(fit, long_run.t, toy.energy_scale)
    assert frac < DRIFT_TOL, f"累积漂移 {frac:.3g} 超过 {DRIFT_TOL}: {fit}"
    assert not fit.significant, (
        f"{fit};累积漂移仅 {frac:.3g} —— 若确认是舍入累积而非力的 bug,"
        "该调的是取样密度或轨迹长度,不是容差"
    )


@pytest.mark.slow
def test_total_momentum_has_no_significant_slope(toy, long_run):
    """§9.1 的免费诊断量:检**斜率**,不是瞬时偏离量。

    `ε_reg` 造成的静态破缺量级 `O(ε_reg/m_c)`,与持续注入型 bug 的单步偏离同量级,
    瞬时值分不出两者;只有斜率能区分「静态破缺」与「像恒定小外力那样被逐步累积成
    久期漂移」的情形(§10 T5 的理由,此处提前当常开诊断用)。
    """
    for axis in range(long_run.momentum.shape[1]):
        fit = stats.hac_slope(long_run.t, long_run.momentum[:, axis])
        assert not fit.significant, f"轴 {axis} 动量斜率显著:{fit}"
