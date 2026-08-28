"""T1/T2 用的玩具體系 —— 由測試定義,不由實作定義。

設計上每一條都是為了讓守恆量真的守恆,任何一條被換掉,T1/T2 測到的就不再是
它們該測的東西:

* **`V_fine` 只含相對位置**(彈簧網絡 + 全對高斯排斥),無外場。有外場則總動量
  本來就不守恆,§9.1 的動量診斷當場失效。
* **`V_fine` 處處 C^∞,無截斷**。任何 cutoff 都會在能量裡留下與積分器無關的跳變,
  把 T1 的失敗原因攪渾(§4.4 講的是 `w` 的截斷,不是勢能的)。
* **`V_eff` 只依賴粗粒單元之間的相對位置**(§2.2「`V_eff` 的硬性要求」)。
* **cost 只依賴相對位置**(§2.2 對 `w` 的明文約束),故動態模式下 `w` 平移不變。
* `V_eff` 的幅值刻意壓到 `V_fine` 的十分之一量級:步長窗口是照細粒層的剛度選的
  (見 calibration 層),粗粒層不該反過來主導穩定性。
"""

from __future__ import annotations

import dataclasses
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
    "make_t2b_model",
    "make_abandoned_anchor_cost",
    "occupancy_force_terms",
    "transition_band",
    "initial_state",
    "run_trajectory",
    "Trajectory",
]


# ---------------------------------------------------------------- 勢能

def make_v_fine(edges, *, k_bond: float, r0: float, eps_rep: float, sigma: float):
    """彈簧網絡 + 全對高斯排斥。平移不變、旋轉不變、C^∞、無截斷。"""
    i_idx = jnp.asarray(edges[:, 0])
    j_idx = jnp.asarray(edges[:, 1])
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)

    def v_fine(q):
        d = q[i_idx] - q[j_idx]
        r = jnp.sqrt(jnp.sum(d * d, axis=-1) + 1e-30)   # 鍵長恆在 r0 附近,不碰 0
        bond = 0.5 * k_bond * jnp.sum((r - r0) ** 2)

        diff = q[:, None, :] - q[None, :, :]
        r2 = jnp.sum(diff * diff, axis=-1)
        rep = eps_rep * jnp.exp(-r2 * inv_2s2)
        n = q.shape[0]
        rep = jnp.sum(jnp.triu(rep, k=1))               # i<j,不含自項
        return bond + rep

    return v_fine


def make_v_eff(seed: int, *, n_basis: int = 3, amplitude: float = 1.0):
    """逐單元能量 `V_I`,只依賴 `Q_I - Q_J`。

    形式是一組固定隨機權重的高斯基:`V_I = Σ_{J≠I} Σ_a c_a exp(-|Q_I-Q_J|²/2ρ_a²)`,
    代表一個「已經學好的」粗粒對勢 —— 光滑、有界、含吸引與排斥兩種符號。

    **為什麼必須寫成相對位置的函數**:§2.2「`V_eff` 的硬性要求」。該式
    `Σ_I h(m_I) V_eff(Q_I + c) = Σ_I h(m_I) V_eff(Q_I)` 是 `O(ε_reg/m_c)` 那條結論、
    §9.1 動量診斷、§11-5 量級斷言共同的隱含前提,並非自動成立;
    `V_eff` 若是絕對座標的逐點函數,破缺是 `O(1)` 且不會報錯。
    `test_t1_frozen_w.py::test_coarse_potential_is_translation_invariant` 是把這條
    要求釘成斷言的地方。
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
        return jnp.sum(pair, axis=1)                           # (M,) 逐單元能量

    return v_eff


def make_relative_cost(offsets):
    """cost_{iI} = |(q_i - q̄) - d_I|²。

    減去質心使 cost **只依賴相對位置**(§2.2 對 `w` 的明文約束)。若改用固定錨點,
    `w` 隨整體平移而變,動量破缺立刻是 `O(1)`,§9.1 的診斷量失去意義。
    """
    d = jnp.asarray(offsets)

    def cost_fn(q):
        rel = q - jnp.mean(q, axis=0, keepdims=True)
        diff = rel[:, None, :] - d[None, :, :]
        return jnp.sum(diff * diff, axis=-1)

    return cost_fn


# ---------------------------------------------------------------- 體系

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
        # 失敗訊息裡印的是可讀的規格,不是幾百個浮點數
        N, dim = self.q0.shape
        return (f"ToySystem(N={N}, dim={dim}, M_max={self.cg.M_max}, "
                f"d_s={self.gle.L.shape[0]}, kT={self.cg.kT}, "
                f"m_c={self.cg.m_c:.4g}, eps_reg={self.cg.eps_reg:.4g}, "
                f"energy_scale={self.energy_scale:.4g})")


def build_toy_system(seed: int = 20260827, *, shape=(2, 3, 4), M_max: int = 6,
                     d_s: int = 3, kT: float = 1.0) -> ToySystem:
    """`N = prod(shape)` 個粒子的 3D 小簇。參數全部由 `seed` 決定,逐位可重現。"""
    rng = np.random.default_rng(seed)
    dim = 3
    grid = np.stack(np.meshgrid(*[np.arange(s, dtype=np.float64) for s in shape],
                                indexing="ij"), axis=-1).reshape(-1, dim)
    N = grid.shape[0]

    # 最近鄰成鍵(晶格距離恰為 1),邊表固定不隨構型變化
    d2 = ((grid[:, None, :] - grid[None, :, :]) ** 2).sum(-1)
    edges = np.array([(i, j) for i in range(N) for j in range(i + 1, N)
                      if abs(d2[i, j] - 1.0) < 1e-9], dtype=np.int64)

    q0 = jnp.asarray(grid + 0.05 * rng.normal(size=grid.shape))
    masses = jnp.asarray(0.8 + 0.45 * rng.random(N))
    # 初速度取 Maxwell 分佈再扣掉整體動量,使總動量初值恰為 0 —— 斜率檢定才有意義
    p_raw = np.sqrt(kT * np.asarray(masses))[:, None] * rng.normal(size=(N, dim))
    p0 = jnp.asarray(p_raw - p_raw.mean(axis=0, keepdims=True))

    v_fine = make_v_fine(edges, k_bond=8.0, r0=1.0, eps_rep=2.0, sigma=0.7)
    v_eff = make_v_eff(seed + 1, amplitude=0.1)      # 刻意壓到細粒層的 1/10
    offsets = jnp.asarray(rng.normal(size=(M_max, dim)) * 0.9)
    cost_fn = make_relative_cost(offsets)

    logits = rng.normal(size=(N, M_max)) * 0.8
    frozen_w = jnp.asarray(np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True))

    m_bar = N / M_max
    cg = api.CGParams(
        M_max=M_max,
        m_c=m_bar / 5.0,                 # §2.2 默認值建議
        # eps_reg 不在此列 —— 它由 gamma_reg、m_c、delta_c 推導(§2.2)
        gamma_reg=0.01,
        delta_c=1e-6,
        kT=kT,
    )

    # INV-3 的結構性參數化:L 下三角且對角有下限,K 反對稱,C 單一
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
    """T1:固定模式。`∂w/∂q ≡ 0` 是**真的**,不是 detach 出來的(§4.2)。"""
    return api.Model(masses=sys.masses, v_fine=sys.v_fine, v_eff=sys.v_eff,
                     assignment=api.FrozenAssignment(w=sys.frozen_w),
                     cg=sys.cg, gle=sys.gle, g=g)


def make_dynamic_model(sys: ToySystem, *, g: float = 0.0, epsilon: float = 0.5,
                       tau_kl: float = 0.5, b=None,
                       max_iter: int = 4000, tol: float = 1e-12) -> api.Model:
    """T2:動態模式。`epsilon` 固定不退火(§4.1),列邊際走 KL 軟錨定。

    `tau_kl = 0.5`(能量單位)與均勻 `b = N/M_max` 都是**佔位值,不是預設建議**:
    窗口是 §4.6 的 [TBD]。`tau_kl = 0.0` 走分支 1(閉式 row softmax)。
    """
    n = sys.q0.shape[0]
    if b is None:
        b = jnp.full((sys.cg.M_max,), n / sys.cg.M_max)
    return api.Model(masses=sys.masses, v_fine=sys.v_fine, v_eff=sys.v_eff,
                     assignment=api.SinkhornAssignment(cost_fn=sys.cost_fn,
                                                       epsilon=epsilon, tau_kl=tau_kl,
                                                       b=jnp.asarray(b),
                                                       max_iter=max_iter, tol=tol),
                     cg=sys.cg, gle=sys.gle, g=g)


# T2b 用的錨點布局:五個貼著粒子雲,第六個推到雲外距離 `distance` 處。
# 這是讓單元穿過 `m_c` 的最乾淨方式 —— 幾何上被拋棄的 slot,不需要動 `b`。
# 補丁附的玩具腳本改的是列錨 `b` 本身,那等於外部宣告哪些 slot 是空的
# (§2.1 明令不得的離散判斷),而且它的活躍 slot 從未真正穿過 `m_c`。
T2B_BASE_ANCHORS = np.array([[0.9, 0.0, 0.0], [-0.9, 0.0, 0.0],
                             [0.0, 0.9, 0.0], [0.0, -0.9, 0.0],
                             [0.0, 0.0, 0.9]])


def make_abandoned_anchor_cost(distance: float):
    """把最後一個錨點推到粒子雲外 `distance` 處的 cost。其餘錨點不動。"""
    d = np.vstack([T2B_BASE_ANCHORS, [[0.0, 0.0, float(distance)]]])
    return make_relative_cost(jnp.asarray(d))


def make_t2b_model(sys: ToySystem, distance: float, **kw) -> api.Model:
    """T2b:與 `make_dynamic_model` 同參數,只換掉 cost 的錨點布局。"""
    model = make_dynamic_model(sys, **kw)
    return dataclasses.replace(
        model, assignment=dataclasses.replace(model.assignment,
                                              cost_fn=make_abandoned_anchor_cost(distance)))


def occupancy_force_terms(model: api.Model, q):
    """把 `∂U/∂q` 拆成 `F^(A)` 那一項與質心項(補丁 P1)。

        ∂U/∂q_j = Σ_I h'(m_I)·V_I·∂m_I/∂q_j  +  [質心項]

    `h'` 用 `jax.grad` 對**實作的** `occupancy_gate` 求,不在測試側另寫一份解析式
    —— 否則兩邊同時寫錯會一起通過。
    """
    w = api.assignment_weights(model.assignment, q)
    m = api.cell_mass(w)
    Q = api.cell_coordinate(w, q, model.cg)
    V = model.v_eff(Q)
    h_prime = jax.vmap(jax.grad(lambda mi: api.occupancy_gate(mi, model.cg.m_c)))(m)
    jac = jax.jacfwd(lambda x: api.cell_mass(api.assignment_weights(model.assignment, x)))(q)
    coeff = h_prime * V
    A = jnp.einsum("I,Ijk->jk", coeff, jac)
    grad_u = jax.grad(lambda x: model.v_fine(x) + api.coarse_potential(x, model))(q)
    return {"m": m, "V": V, "h_prime": h_prime, "coeff": coeff,
            "A": A, "centroid": grad_u - A, "jac": jac}


def transition_band(cg) -> tuple[float, float]:
    """`h(m) = δ_c` 到 `m_c` 的過渡帶。`h = tanh²(m/m_c)` ⟹ 下界 `m_c·atanh(√δ_c)`。"""
    return float(cg.m_c * np.arctanh(np.sqrt(cg.delta_c))), float(cg.m_c)


def initial_state(sys: ToySystem, key) -> api.State:
    """T0 前置條件:`s` 從定態協方差**精確採樣**,不從零起跑(§10 T0)。"""
    s = api.sample_s(key, sys.gle, sys.cg, (sys.cg.M_max, sys.gle.L.shape[0]))
    return api.State(q=sys.q0, p=sys.p0, s=s)


# ---------------------------------------------------------------- 軌跡

@dataclass(frozen=True)
class Trajectory:
    t: np.ndarray          # (n_rec,)
    energy: np.ndarray     # (n_rec,)
    momentum: np.ndarray   # (n_rec, dim)
    masses: np.ndarray     # (n_rec, M_max) 單元質量,T2b 的穿越統計要用
    final: api.State


def run_trajectory(model: api.Model, state: api.State, dt: float, n_steps: int,
                   key, stride: int = 1) -> Trajectory:
    """跑 `n_steps` 步,每 `stride` 步記一次 `H` 與總動量。

    用 `lax.scan` 而非 Python 迴圈:§2.1 的形狀恆定本來就是為了「JIT 只編譯一次」,
    實作若無法在 scan 下走完一步,那本身就是一個該被測出來的違規。
    """
    def one_step(carry, _):
        st, k = carry
        k, sub = jax.random.split(k)
        st = api.baoab_step(st, model, dt, sub)
        m = api.cell_mass(api.assignment_weights(model.assignment, st.q))
        return (st, k), (api.total_energy(st, model), api.total_momentum(st), m)

    (final, _), (energies, momenta, masses) = jax.lax.scan(
        one_step, (state, key), None, length=n_steps
    )
    e0 = api.total_energy(state, model)
    p0 = api.total_momentum(state)
    m0 = api.cell_mass(api.assignment_weights(model.assignment, state.q))
    energies = jnp.concatenate([e0[None], energies])
    momenta = jnp.concatenate([p0[None], momenta])
    masses = jnp.concatenate([m0[None], masses])

    idx = np.arange(0, n_steps + 1, stride)
    return Trajectory(
        t=idx * dt,
        energy=np.asarray(energies)[idx],
        momentum=np.asarray(momenta)[idx],
        masses=np.asarray(masses)[idx],
        final=final,
    )
