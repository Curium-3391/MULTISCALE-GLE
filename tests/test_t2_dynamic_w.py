"""T2 —— `g ≡ 0`,`w = w(q)`:能量守恒,验证 `∂w/∂q` 与隐式微分的力一致性(§10)。

**这是 `∂w/∂q` 唯一一次能被精确验证的机会。** 一旦 `Γ ≠ 0`,能量不再守恒,
一个 detach 掉的 `w` 造成的单调能量漂移就与真实耗散混在一起,从观测上不可分辨
(INV-2 的后果栏写的正是这个)。所以 T2 必须在开启记忆之前通过。

本档案里的测试分三组,缺任何一组这层都不算数:

1. **一致性** —— 力是不是 `total_energy` 那个 `H` 的梯度(有限差分直接验)。
2. **分辨力** —— `w` 对 `q` 的依赖够不够强,弱到一定程度时 (1) 会自动通过而测不出东西。
3. **阴性对照** —— 刻意 detach 一次,确认这套量测真的会尖叫。
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mgle import api
from testkit import reference, stats, systems

pytestmark = pytest.mark.t2

DT_SCAN = (0.02, 0.01, 0.005)
T_SCAN = 20.0
DT_LONG = 0.005
T_LONG = 200.0
DRIFT_TOL = 1e-5
T_CONTROL = 50.0


@pytest.fixture(scope="module")
def model(toy):
    return systems.make_dynamic_model(toy, g=0.0)


@pytest.fixture(scope="module")
def state0(toy, key):
    return systems.initial_state(toy, key)


@pytest.fixture(scope="module")
def long_run(toy, model, state0, key):
    n = int(round(T_LONG / DT_LONG))
    return systems.run_trajectory(model, state0, DT_LONG, n, key, stride=10)


# ---------------------------------------------------------------- 传输计划

def test_plan_marginals(toy, model):
    """行和为 1(§2.2);列和为 `N/M_max`,即 `w = N·π` 下的第二个边际。"""
    N = toy.q0.shape[0]
    w = api.assignment_weights(model.assignment, toy.q0)
    assert w.shape == (N, toy.cg.M_max)
    assert float(jnp.max(jnp.abs(jnp.sum(w, axis=1) - 1.0))) < 1e-9
    assert float(jnp.max(jnp.abs(jnp.sum(w, axis=0) - N / toy.cg.M_max))) < 1e-6


def test_plan_is_structurally_dense(toy, model):
    """`ε > 0` ⟹ 计划**结构性稠密**,任何 `w_iI` 只指数衰减、不精确为零(§2.1)。

    这不是数值细节:`m_I` 的连续性、`h(m_I)` 的平滑门控、以及 §2.1 判定
    「非活跃只是计算优化」的整条论证,全部建立在没有精确零上。出现精确零通常意味着
    `ε` 被退火掉了(§4.1 明禁)或支撑集截断把值也一起丢了(§4.4 明禁)。
    """
    w = np.asarray(api.assignment_weights(model.assignment, toy.q0))
    assert np.all(w > 0.0), f"出现精确零:{int((w == 0).sum())} 个"


def test_w_dependence_on_q_is_strong_enough_to_matter(toy, model):
    """**分辨力前提**:`w` 对 `q` 的依赖必须实质非零。

    若 `ε` 大到让 `w` 近乎均匀,`(∂w/∂q)ᵀ ∂V/∂w` 便近乎为零,于是「detach 掉也照样
    守恒」—— 本层所有测试会一致通过而什么都没测到。这个体系是测试自己挑的,
    所以这条前提必须由测试自己钉住,不能寄望实作。

    此阈值实际上是 §4.1「`ε` 固定不退火」的下游后果:§4.1 只规定了 `ε` 的**下界**侧
    (`ε → 0` 时可微性消失),而这里从测试那头反推出**上界**侧 —— `ε` 大到 `∂w/∂q`
    消失时,软分配实质退化成均匀分配。1e-3 是照本玩具体系订的经验代理,不是可移植的
    物理量;§4.5 已把它列为待实测回填项,与 `δ_w`、漂移阈值并列。
    """
    q = toy.q0
    d = jax.random.normal(jax.random.key(3), q.shape)
    d = d / jnp.linalg.norm(d)
    w, tangent = jax.jvp(lambda x: api.assignment_weights(model.assignment, x), (q,), (d,))
    rel = float(jnp.linalg.norm(tangent)) / float(jnp.linalg.norm(w))
    assert rel > 1e-3, (
        f"∂w/∂q 的相对量级只有 {rel:.3g} —— T2 会退化成恒真测试。"
        "调小 SinkhornAssignment 的 epsilon 或加大 cost 的空间对比度,别放行"
    )


@pytest.mark.parametrize("seed", [0, 1])
def test_plan_jacobian_matches_finite_difference(toy, model, seed):
    """隐式微分求得的 `∂w/∂q` 必须等于不动点的真实导数(§4.3)。

    与力的测试分开做:这里只验分配层本身。力那条链更长,红了以后要有办法定位是
    `∂w/∂q` 错、还是 `∂V/∂w` 错。有限差分的对象是**收敛后的** `w`,故它验的正是
    「隐式函数定理用对了没有」,不需要另写一份 unroll 的 Sinkhorn 来对照。
    """
    q = toy.q0
    d = jax.random.normal(jax.random.key(seed), q.shape)
    d = d / jnp.linalg.norm(d)
    h = 1e-6

    def w_of(x):
        return api.assignment_weights(model.assignment, x)

    _, jvp = jax.jvp(w_of, (q,), (d,))
    fd = (w_of(q + h * d) - w_of(q - h * d)) / (2 * h)
    err = float(jnp.max(jnp.abs(jvp - fd)))
    scale = max(float(jnp.max(jnp.abs(fd))), 1e-10)
    assert err / scale < 1e-5, f"max|jvp-fd|={err:.3g}, scale={scale:.3g}"


# ---------------------------------------------------------------- 力

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_forces_are_the_gradient_of_total_energy(toy, model, state0, seed):
    """`F = -∂H/∂q`,**含 `(∂w/∂q)ᵀ ∂V/∂w` 整条链**(INV-2)。

    链上任一环被 detach,力即不再保守。这条有限差分是最直接的侦测:它比较的是
    同一个 `total_energy` 的方向导数与实作给出的力,detach 掉的那一项会整块缺席。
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


def test_coarse_potential_is_translation_invariant(toy, model):
    """动态模式下同样只许 `O(ε_reg/m_c)` 的破缺。

    比 T1 多一层要求:cost 也必须只依赖相对位置(§2.2 对 `w` 的明文约束)。
    若 cost 用了固定锚点,`w` 会随整体平移而变,破缺是 `O(1)` 而非 `O(ε_reg/m_c)`,
    §9.1 的动量诊断随之失去意义 —— 而这一样不会报错。
    """
    c = jnp.array([0.37, -0.21, 0.64])
    v0 = api.coarse_potential(toy.q0, model)
    v1 = api.coarse_potential(toy.q0 + c, model)
    expected = toy.cg.eps_reg / toy.cg.m_c
    rel = float(jnp.abs(v1 - v0)) / max(float(jnp.abs(v0)), 1e-12)
    assert rel < 20.0 * expected, f"平移破缺 {rel:.3g} ≫ O(ε_reg/m_c)={expected:.3g}"


# ---------------------------------------------------------------- 能量

@pytest.mark.slow
def test_energy_error_is_second_order_in_dt(toy, model, state0, key):
    """能量误差振幅 `O(Δt²)`。阳性证据,与下面的斜率检定互补。"""
    errs = []
    for dt in DT_SCAN:
        traj = systems.run_trajectory(model, state0, dt, int(round(T_SCAN / dt)), key)
        errs.append(stats.oscillation_amplitude(traj.energy))
    order = stats.convergence_order(DT_SCAN, errs)
    assert 1.8 < order < 2.2, f"order={order:.3f}, errs={errs}"


@pytest.mark.slow
def test_no_secular_energy_drift(toy, long_run):
    """久期漂移 —— INV-2 违规的招牌症状就是能量**单调**漂移。"""
    fit = stats.hac_slope(long_run.t, long_run.energy)
    frac = stats.drift_fraction(fit, long_run.t, toy.energy_scale)
    assert frac < DRIFT_TOL, f"累积漂移 {frac:.3g} 超过 {DRIFT_TOL}: {fit}"
    assert not fit.significant, f"{fit};累积漂移 {frac:.3g}"


@pytest.mark.slow
def test_total_momentum_has_no_significant_slope(toy, long_run):
    """§9.1:检斜率,不是瞬时偏离量。"""
    for axis in range(long_run.momentum.shape[1]):
        fit = stats.hac_slope(long_run.t, long_run.momentum[:, axis])
        assert not fit.significant, f"轴 {axis} 动量斜率显著:{fit}"


# ---------------------------------------------------------------- 阴性对照

@pytest.mark.slow
def test_detached_w_produces_detectable_drift(toy, model, state0):
    """**阴性对照:刻意违反 INV-2,确认这套量测真的会尖叫。**

    做法是把 `w` 在计算图上 stop_gradient 掉,其余一切照旧 —— 这正是 INV-2 描述的
    那种违规:前向的 `H` 一字未改,只有力少了 `(∂w/∂q)ᵀ ∂V/∂w` 一项。注意
    `Q_I = μ_I/(m_I+ε_reg)` 经由 `μ_I = Σ_i w_iI q_i` 仍带着对 `q` 的直接依赖,
    所以这条坏掉的力看起来完全正常,量级也对,只是不再是任何 `H` 的梯度。

    然后沿这条坏轨迹量**正确的** `H`,要求它漂,且远比正确力那条漂得多。

    这一条若失败,读法有两种,都必须处理,不可放行:
    - 正确力那条也在漂 ⟹ 实作本来就漏了 `∂w/∂q`,两条力其实是同一条;
    - 两条都不漂 ⟹ 这个玩具体系对 INV-2 的违规不敏感,T2 的绿是安慰性的,
      要回去加大 `w` 对 `q` 的依赖(见 `test_w_dependence_on_q_is_strong_enough_to_matter`)。
    """
    cg, s0 = model.cg, state0.s
    inv_m = 1.0 / toy.masses[:, None]

    def energy_of(q, p):
        return api.total_energy(api.State(q=q, p=p, s=s0), model)

    def detached_potential(q):
        w = jax.lax.stop_gradient(api.assignment_weights(model.assignment, q))
        m = api.cell_mass(w)
        Q = api.cell_coordinate(w, q, cg)
        return model.v_fine(q) + jnp.sum(api.occupancy_gate(m, cg.m_c) * model.v_eff(Q))

    bad_force = jax.grad(lambda q: -detached_potential(q))
    good_force = lambda q: api.forces(api.State(q=q, p=state0.p, s=s0), model)

    n = int(round(T_CONTROL / DT_LONG))
    t_bad, H_bad, _ = reference.verlet_custom_force(
        bad_force, energy_of, toy.q0, toy.p0, toy.masses, DT_LONG, n, stride=5)
    t_good, H_good, _ = reference.verlet_custom_force(
        good_force, energy_of, toy.q0, toy.p0, toy.masses, DT_LONG, n, stride=5)

    fit_bad = stats.hac_slope(t_bad, H_bad)
    fit_good = stats.hac_slope(t_good, H_good)
    frac_bad = stats.drift_fraction(fit_bad, t_bad, toy.energy_scale)
    frac_good = stats.drift_fraction(fit_good, t_good, toy.energy_scale)

    assert frac_good < DRIFT_TOL, (
        f"正确力也在漂({frac_good:.3g},{fit_good})—— 实作本身就漏了 ∂w/∂q,"
        "这条对照失去比较基准"
    )
    assert fit_bad.significant, f"detach 掉 w 之后仍测不出漂移:{fit_bad}"
    assert frac_bad > 100.0 * max(frac_good, 1e-12), (
        f"detach 的漂移 {frac_bad:.3g} 没有明显高于正确力的 {frac_good:.3g} —— "
        "本体系对 INV-2 的违规不够敏感,T2 的绿不可信"
    )
