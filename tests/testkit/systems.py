"""T1/T2 用的玩具体系 —— 由测试定义,不由实作定义。

设计上每一条都是为了让守恒量真的守恒,任何一条被换掉,T1/T2 测到的就不再是
它们该测的东西:

* **`V_fine` 只含相对位置**(弹簧网络 + 全对高斯排斥),无外场。有外场则总动量
  本来就不守恒,§9.1 的动量诊断当场失效。
* **`V_fine` 处处 C^∞,无截断**。任何 cutoff 都会在能量里留下与积分器无关的跳变,
  把 T1 的失败原因搅浑(§4.4 讲的是 `w` 的截断,不是势能的)。
* **`V_eff` 只依赖粗粒单元之间的相对位置**。这是 spec 没写、但 §2.2 的
  「破缺只有 `O(ε_reg/m_c)`」在推导时默认了的条件 —— 见 `make_v_eff` 的说明。
* **cost 只依赖相对位置**(§2.2 对 `w` 的明文约束),故动态模式下 `w` 平移不变。
* `V_eff` 的幅值刻意压到 `V_fine` 的十分之一量级:步长窗口是照细粒层的刚度选的
  (见 calibration 层),粗粒层不该反过来主导稳定性。
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from mgle import api

__all__ = [
    "ToySystem",
    "build_toy_system",
    "make_frozen_model",
    "make_dynamic_model",
    "initial_state",
    "run_trajectory",
    "Trajectory",
]


# ---------------------------------------------------------------- 势能

def make_v_fine(edges, *, k_bond: float, r0: float, eps_rep: float, sigma: float):
    """弹簧网络 + 全对高斯排斥。平移不变、旋转不变、C^∞、无截断。"""
    i_idx = jnp.asarray(edges[:, 0])
    j_idx = jnp.asarray(edges[:, 1])
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)

    def v_fine(q):
        d = q[i_idx] - q[j_idx]
        r = jnp.sqrt(jnp.sum(d * d, axis=-1) + 1e-30)   # 键长恒在 r0 附近,不碰 0
        bond = 0.5 * k_bond * jnp.sum((r - r0) ** 2)

        diff = q[:, None, :] - q[None, :, :]
        r2 = jnp.sum(diff * diff, axis=-1)
        rep = eps_rep * jnp.exp(-r2 * inv_2s2)
        n = q.shape[0]
        rep = jnp.sum(jnp.triu(rep, k=1))               # i<j,不含自项
        return bond + rep

    return v_fine


def make_v_eff(seed: int, *, n_basis: int = 3, amplitude: float = 1.0):
    """逐单元能量 `V_I`,只依赖 `Q_I - Q_J`。

    形式是一组固定随机权重的高斯基:`V_I = Σ_{J≠I} Σ_a c_a exp(-|Q_I-Q_J|²/2ρ_a²)`,
    代表一个「已经学好的」粗粒对势 —— 光滑、有界、含吸引与排斥两种符号。

    **为什么必须写成相对位置的函数(spec 缺的一条约束)**:§2.2 论证平移不变性时
    只处理到 `Q_I → Q_I + c`,便宣称破缺止于 `O(ε_reg/m_c)`。但那一步默认了
    `Σ_I h(m_I) V_eff(Q_I + c) = Σ_I h(m_I) V_eff(Q_I)`。若 `V_eff` 是绝对坐标的
    逐点函数(神经网路参数化的预设情形),此式不成立,平移不变性破缺是 `O(1)` 而非
    `O(ε_reg/m_c)`,§9.1 的动量斜率诊断与 §11-5 的量级全部落空。
    逐单元输出与平移不变性并不冲突 —— 只要每个单元的能量由它的**环境**决定,
    如同 per-atom 神经网路势 —— 但这是对 `V_eff` 的硬性要求,不是自动成立的。
    `test_t1_frozen_w.py::test_coarse_potential_is_translation_invariant` 就是把这条
    要求钉成断言的地方。
    """
    rng = np.random.default_rng(seed)
    c = jnp.asarray(amplitude * rng.normal(size=n_basis) * jnp.array([1.0, -0.6, 0.3])[:n_basis])
    rho = jnp.asarray(0.8 + 0.6 * np.arange(n_basis, dtype=np.float64))

    def v_eff(Q):
        diff = Q[:, None, :] - Q[None, :, :]
        r2 = jnp.sum(diff * diff, axis=-1)                     # (M, M)
        basis = jnp.exp(-r2[None, :, :] / (2.0 * rho[:, None, None] ** 2))
        pair = jnp.sum(c[:, None, None] * basis, axis=0)       # (M, M)
        pair = pair - jnp.diag(jnp.diag(pair))                 # 去掉自作用
        return jnp.sum(pair, axis=1)                           # (M,) 逐单元能量

    return v_eff


def make_relative_cost(offsets):
    """cost_{iI} = |(q_i - q̄) - d_I|²。

    减去质心使 cost **只依赖相对位置**(§2.2 对 `w` 的明文约束)。若改用固定锚点,
    `w` 随整体平移而变,动量破缺立刻是 `O(1)`,§9.1 的诊断量失去意义。
    """
    d = jnp.asarray(offsets)

    def cost_fn(q):
        rel = q - jnp.mean(q, axis=0, keepdims=True)
        diff = rel[:, None, :] - d[None, :, :]
        return jnp.sum(diff * diff, axis=-1)

    return cost_fn


# ---------------------------------------------------------------- 体系

@dataclass(frozen=True)
class ToySystem:
    q0: jax.Array
    p0: jax.Array
    masses: jax.Array
    v_fine: object
    v_eff: object
    cost_fn: object
    frozen_w: jax.Array
    cg: api.CGParams
    gle: api.GLEParams
    energy_scale: float

    def __repr__(self) -> str:
        # 失败讯息里印的是可读的规格,不是几百个浮点数
        N, dim = self.q0.shape
        return (f"ToySystem(N={N}, dim={dim}, M_max={self.cg.M_max}, "
                f"d_s={self.gle.L.shape[0]}, kT={self.cg.kT}, "
                f"m_c={self.cg.m_c:.4g}, eps_reg={self.cg.eps_reg:.4g}, "
                f"energy_scale={self.energy_scale:.4g})")


def build_toy_system(seed: int = 20260827, *, shape=(2, 3, 4), M_max: int = 6,
                     d_s: int = 3, kT: float = 1.0) -> ToySystem:
    """`N = prod(shape)` 个粒子的 3D 小簇。参数全部由 `seed` 决定,逐位可重现。"""
    rng = np.random.default_rng(seed)
    dim = 3
    grid = np.stack(np.meshgrid(*[np.arange(s, dtype=np.float64) for s in shape],
                                indexing="ij"), axis=-1).reshape(-1, dim)
    N = grid.shape[0]

    # 最近邻成键(晶格距离恰为 1),边表固定不随构型变化
    d2 = ((grid[:, None, :] - grid[None, :, :]) ** 2).sum(-1)
    edges = np.array([(i, j) for i in range(N) for j in range(i + 1, N)
                      if abs(d2[i, j] - 1.0) < 1e-9], dtype=np.int64)

    q0 = jnp.asarray(grid + 0.05 * rng.normal(size=grid.shape))
    masses = jnp.asarray(0.8 + 0.45 * rng.random(N))
    # 初速度取 Maxwell 分布再扣掉整体动量,使总动量初值恰为 0 —— 斜率检定才有意义
    p_raw = np.sqrt(kT * np.asarray(masses))[:, None] * rng.normal(size=(N, dim))
    p0 = jnp.asarray(p_raw - p_raw.mean(axis=0, keepdims=True))

    v_fine = make_v_fine(edges, k_bond=8.0, r0=1.0, eps_rep=2.0, sigma=0.7)
    v_eff = make_v_eff(seed + 1, amplitude=0.1)      # 刻意压到细粒层的 1/10
    offsets = jnp.asarray(rng.normal(size=(M_max, dim)) * 0.9)
    cost_fn = make_relative_cost(offsets)

    logits = rng.normal(size=(N, M_max)) * 0.8
    frozen_w = jnp.asarray(np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True))

    m_bar = N / M_max
    cg = api.CGParams(
        M_max=M_max,
        m_c=m_bar / 5.0,                 # §2.2 默认值建议
        eps_reg=1e-3 * m_bar,
        delta_c=1e-6,
        kT=kT,
    )

    # INV-3 的结构性参数化:L 下三角且对角有下限,K 反对称,C 单一
    L_raw = rng.normal(size=(d_s, d_s)) * 0.4
    L = np.tril(L_raw)
    lambda_floor = 0.2
    np.fill_diagonal(L, np.abs(np.diag(L)) + lambda_floor)
    K_raw = rng.normal(size=(d_s, d_s)) * 0.5
    gle = api.GLEParams(
        L=jnp.asarray(L),
        K=jnp.asarray(K_raw - K_raw.T),
        C=jnp.asarray(rng.normal(size=(d_s, dim)) * 0.5),
        lambda_floor=lambda_floor,
    )

    return ToySystem(q0=q0, p0=p0, masses=masses, v_fine=v_fine, v_eff=v_eff,
                     cost_fn=cost_fn, frozen_w=frozen_w, cg=cg, gle=gle,
                     energy_scale=float(N) * kT)


def make_frozen_model(sys: ToySystem, *, g: float = 0.0) -> api.Model:
    """T1:固定模式。`∂w/∂q ≡ 0` 是**真的**,不是 detach 出来的(§4.2)。"""
    return api.Model(masses=sys.masses, v_fine=sys.v_fine, v_eff=sys.v_eff,
                     assignment=api.FrozenAssignment(w=sys.frozen_w),
                     cg=sys.cg, gle=sys.gle, g=g)


def make_dynamic_model(sys: ToySystem, *, g: float = 0.0, epsilon: float = 0.5,
                       max_iter: int = 1000, tol: float = 1e-12) -> api.Model:
    """T2:动态模式。`epsilon` 固定不退火(§4.1)。"""
    return api.Model(masses=sys.masses, v_fine=sys.v_fine, v_eff=sys.v_eff,
                     assignment=api.SinkhornAssignment(cost_fn=sys.cost_fn,
                                                       epsilon=epsilon,
                                                       max_iter=max_iter, tol=tol),
                     cg=sys.cg, gle=sys.gle, g=g)


def initial_state(sys: ToySystem, key) -> api.State:
    """T0 前置条件:`s` 从定态协方差**精确采样**,不从零起跑(§10 T0)。"""
    s = api.sample_s(key, sys.gle, sys.cg, (sys.cg.M_max, sys.gle.L.shape[0]))
    return api.State(q=sys.q0, p=sys.p0, s=s)


# ---------------------------------------------------------------- 轨迹

@dataclass(frozen=True)
class Trajectory:
    t: np.ndarray          # (n_rec,)
    energy: np.ndarray     # (n_rec,)
    momentum: np.ndarray   # (n_rec, dim)
    final: api.State


def run_trajectory(model: api.Model, state: api.State, dt: float, n_steps: int,
                   key, stride: int = 1) -> Trajectory:
    """跑 `n_steps` 步,每 `stride` 步记一次 `H` 与总动量。

    用 `lax.scan` 而非 Python 回圈:§2.1 的形状恒定本来就是为了「JIT 只编译一次」,
    实作若无法在 scan 下走完一步,那本身就是一个该被测出来的违规。
    """
    def one_step(carry, _):
        st, k = carry
        k, sub = jax.random.split(k)
        st = api.baoab_step(st, model, dt, sub)
        return (st, k), (api.total_energy(st, model), api.total_momentum(st))

    (final, _), (energies, momenta) = jax.lax.scan(
        one_step, (state, key), None, length=n_steps
    )
    e0 = api.total_energy(state, model)
    p0 = api.total_momentum(state)
    energies = jnp.concatenate([e0[None], energies])
    momenta = jnp.concatenate([p0[None], momenta])

    idx = np.arange(0, n_steps + 1, stride)
    return Trajectory(
        t=idx * dt,
        energy=np.asarray(energies)[idx],
        momentum=np.asarray(momenta)[idx],
        final=final,
    )
