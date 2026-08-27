"""实作契约 —— 测试先行时唯一被测试引用的表面。

本模块**只声明接口,不含实作**。所有函数体一律 `raise NotImplementedError`,
每条都注明它必须满足的 spec 章节与 INV 编号。

之所以先冻结这层契约再写实作:§10 的 T1/T2 是整套验收里**唯一还存在精确守恒量**
的窗口(`Γ ≠ 0` 之后能量不再守恒,该手段即永久失效),而能否在那个窗口里
测到东西,取决于被测对象是否暴露出「同一个 `H`」与「由该 `H` 求得的力」这两个
可分别取用的量。若先写实作再补测试,`H` 与力极易分别以两条代码路径算出,
T2 便退化成自洽性检查,测不出 INV-2 的 detach —— 这正是 INV-6 要防的
「bug 被伪装成物理」。故契约先定。

数值精度:本套测试全程要求 float64。JAX 预设 float32 下,`O(Δt²)` 的能量振幅
会被舍入噪声淹没,收敛阶拟合直接失效。见 tests/conftest.py。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, Union

import jax

Array = jax.Array

__all__ = [
    "CGParams",
    "GLEParams",
    "State",
    "Assignment",
    "FrozenAssignment",
    "SinkhornAssignment",
    "Model",
    "assignment_weights",
    "cell_mass",
    "cell_coordinate",
    "occupancy_gate",
    "coarse_potential",
    "kinetic_energy",
    "total_energy",
    "forces",
    "total_momentum",
    "baoab_step",
    "gle_drift_matrix",
    "gle_diffusion_matrix",
    "stationary_covariance",
    "sample_s",
]


# ---------------------------------------------------------------- 参数容器


@dataclass(frozen=True)
class CGParams:
    """粗粒层参数(§2.1、§2.2)。

    三尺度排序(§2.2 设计规则 4)必须成立::

        eps_reg  ≪  (delta_c 对应的 m)  ≪  m_c

    `M_max` 为固定上限,张量形状恒定不随 `M` 变化(§2.1)。
    `M > M_max` 必须硬错误,不得静默丢弃单元。
    """

    M_max: int
    m_c: float
    eps_reg: float
    delta_c: float
    kT: float


@dataclass(frozen=True)
class GLEParams:
    """记忆核参数化(INV-3)。

    正实性由**结构**保证,不靠数值检查::

        A = -L Lᵀ + K      L 下三角、对角经 softplus 且 ≥ lambda_floor;K 反对称
        Σ = √(2 kT) · L    推导量,禁止进入优化器的参数列表
        Γ(t) = C e^{At} Cᵀ 两侧同一个 C,禁止独立的 B

    `L` 对角下限使 `τ_M` 获得构造性上界 `1/lambda_floor`(§5.3、§14.1)。
    """

    L: Array           # (d_s, d_s) 下三角
    K: Array           # (d_s, d_s) 反对称
    C: Array           # (d_s, dim) 单一 C,Γ 两侧共用
    lambda_floor: float


@dataclass(frozen=True)
class State:
    """被积分的自由度(INV-1)。

    `(Q, P)` 不在此处 —— 粗粒变量永远是 `(q, p)` 的函数,不独立积分。
    """

    q: Array           # (N, dim)
    p: Array           # (N, dim)
    s: Array           # (M_max, d_s) 辅助记忆变量


# ---------------------------------------------------------------- 软分配


class Assignment(Protocol):
    """§4.2 的两种模式。`is_dynamic` 是 INV-2 要求的**显式开关**,不得靠退火渐变。"""

    is_dynamic: bool


@dataclass(frozen=True)
class FrozenAssignment:
    """固定模式:`w` 冻结为常数张量,`∂w/∂q ≡ 0` 是**真的**,`H` 依然自洽。"""

    w: Array           # (N, M_max),行和为 1
    is_dynamic: bool = False


@dataclass(frozen=True)
class SinkhornAssignment:
    """动态模式:`w = w(q)`,力必须包含 `(∂w/∂q)ᵀ ∂V/∂w`(INV-2)。

    `epsilon` **固定,不退火**(§4.1)—— 它保证传输计划对 cost(因而对 `q`)光滑,
    是 `H` 可微、能量可守恒的前提,不是数值技巧。

    `cost_fn: q -> (N, M_max)`。cost 的来源(欧氏、双曲嵌入距离、……)由调用方给定;
    §12.1 已判明:只要它在 `w` 的计算图上游,就同受 INV-2 管辖,链上任一环 detach
    即破坏保守性。

    边际:`a = 1/N · 1_N`,`b = 1/M_max · 1_{M_max}`;返回的 `w = N · π`,
    故行和为 1(§2.2 的 `Σ_I w_iI = 1`)。

    梯度:**隐式微分,不 unroll**(§4.3)。理由有二,缺一不可 —— 数值稳定性,
    以及反传显存与迭代步数解耦。
    """

    cost_fn: Callable[[Array], Array]
    epsilon: float
    max_iter: int = 1000
    tol: float = 1e-12
    is_dynamic: bool = True


@dataclass(frozen=True)
class Model:
    """一次积分所需的全部静态信息。

    **对 `v_eff` 的一项要求,spec 未明写**:它必须只依赖粗粒单元之间的**相对**位置。
    §2.2 论证平移不变性时只处理到 `Q_I → Q_I + c`,便宣称破缺止于 `O(ε_reg/m_c)`;
    那一步默认了 `Σ_I h(m_I) V_eff(Q_I + c) = Σ_I h(m_I) V_eff(Q_I)`。若 `V_eff` 是
    绝对坐标的逐点函数(神经网路参数化的预设情形),此式不成立,平移不变性破缺是
    `O(1)` 而非 `O(ε_reg/m_c)`,§9.1 的动量斜率诊断与 §11-5 的量级一并落空 ——
    且不会有任何错误讯息。逐单元输出与平移不变性并不冲突(如同 per-atom 神经网路势),
    但这是硬性要求,不是自动成立的。
    """

    masses: Array                        # (N,)
    v_fine: Callable[[Array], Array]     # q -> 标量
    v_eff: Callable[[Array], Array]      # (M_max, dim) -> (M_max,) 逐单元能量
    assignment: Union[FrozenAssignment, SinkhornAssignment]
    cg: CGParams
    gle: GLEParams
    g: Union[float, Array]               # 标量或 (M_max,),∈[0,1];T1/T2 强制 0


# ---------------------------------------------------------------- 派生量


def assignment_weights(assignment, q: Array) -> Array:
    """`w`(N, M_max),行和为 1。§4.1–§4.3。

    动态模式下须对 `q` 可微且梯度完整(INV-2);`epsilon > 0` 使计划**结构性稠密**,
    任何 `w_iI` 只指数衰减、不精确为零(§2.1)。
    """
    raise NotImplementedError("§4.1–§4.3 软分配层")


def cell_mass(w: Array) -> Array:
    """`m_I = Σ_i w_iI`,形状 (M_max,)。§2.2。"""
    raise NotImplementedError("§2.2 单元质量")


def cell_coordinate(w: Array, q: Array, cg: CGParams) -> Array:
    """`Q_I = μ_I / (m_I + ε_reg)`,形状 (M_max, dim)。§2.2。

    **必须用归一化形式**:未归一化矩 `μ_I` 在全局平移下按质量加权地平移不同的量,
    `V_eff(μ_I)` 一般不再平移不变。

    **`ε_reg` 是必要条件而非修饰**:`m_I = 0` 时 `μ_I/m_I` 在 IEEE754 下得 `0/0 = NaN`,
    而 `NaN × h(0) = NaN`,不是零 —— 门控消不掉浮点奇异点。
    """
    raise NotImplementedError("§2.2 粗粒坐标")


def occupancy_gate(m: Array, m_c: float) -> Array:
    """`h(m) = tanh²(m / m_c)`。§2.2。

    `k = 2` 是**必要**的,理由是 `√h` 的可微性而非不变性破缺:若 `h ~ m`,
    `d√h/dm = h'/(2√h)` 在 `m → 0` 处发散,而 `ε > 0` 使任意小的 `m` 必然存在,
    反传时必然踩到。§11-5 另证阶数对 `ε_reg` 破缺量级无影响 —— 两条推理不冲突。
    """
    raise NotImplementedError("§2.2 占据度门控")


def coarse_potential(q: Array, model: Model) -> Array:
    """`Σ_I h(m_I) · V_eff(Q_I)`,标量。§2.2、INV-8。

    对**全部** `M_max` 个 slot 一律计算 —— 保守力层完全透明,「非活跃」只对 GLE
    耦合层有意义。若连 `V_eff` 一并跳过,残余质量对应的粒子悬空、力不完整,
    比温度漂移更基础的破坏(INV-8)。
    """
    raise NotImplementedError("§2.2 粗粒势能贡献")


def kinetic_energy(state: State, model: Model) -> Array:
    """`Σ_i |p_i|² / (2 m_i)`,标量。"""
    raise NotImplementedError("动能")


def total_energy(state: State, model: Model) -> Array:
    """`H = T(p) + V_fine(q) + Σ_I h(m_I) V_eff(Q_I)`,标量。

    `g = 0` 时这是**精确守恒量**;`g > 0` 后不再守恒 —— T1/T2 是唯一能用它的窗口。

    `s` 不进入本式:`g = 0` 时 `s` 与 `(q,p)` 完全解耦。
    """
    raise NotImplementedError("§2.2 + §5 总能量")


def forces(state: State, model: Model) -> Array:
    """`-∂H/∂q`,形状 (N, dim)。

    **必须与 `total_energy` 是同一个 `H`。** 动态模式下须含 `(∂w/∂q)ᵀ ∂V/∂w`
    整条链;链上任一环被 detach,力即不再保守,能量单调漂移(INV-2)。
    """
    raise NotImplementedError("§2.2 + INV-2 力")


def total_momentum(state: State) -> Array:
    """`Σ_i p_i`,形状 (dim,)。**近似**守恒量 —— 破缺 `O(ε_reg/m_c)`(§2.2、§9.1)。"""
    raise NotImplementedError("§9.1 总动量诊断")


def baoab_step(state: State, model: Model, dt: float, key: Array) -> State:
    """BAOAB 一步。§6.1。

    B/A 步为标准 Velocity Verlet;O 步是 `ṡ = A s + √g C Q̇` 的**精确**指数传播子,
    含噪声协方差 `Σ_Δ = P - e^{AΔt} P e^{AᵀΔt}`。

    **不可直接取 S4 kernel 当 O 步** —— S4 的 ZOH 离散化只对应漂移部分 `e^{AΔt}`,
    不含 `Σ_Δ`,而 FDT 正是挂在这一项上(§6.2)。

    `g = 0` 时 `(q,p)` 子系统退化为精确的辛 Verlet,且与 `key` 完全无关。
    """
    raise NotImplementedError("§6.1 BAOAB")


# ---------------------------------------------------------------- GLE 结构


def gle_drift_matrix(gle: GLEParams) -> Array:
    """`A = -L Lᵀ + K`,(d_s, d_s)。INV-3。"""
    raise NotImplementedError("INV-3 漂移矩阵")


def gle_diffusion_matrix(gle: GLEParams, kT: float) -> Array:
    """`Σ = √(2 kT) · L`,(d_s, d_s)。**推导量,禁止独立学习**(INV-3)。"""
    raise NotImplementedError("INV-3 扩散矩阵")


def stationary_covariance(gle: GLEParams, kT: float) -> Array:
    """`P`:`A P + P Aᵀ = -Σ Σᵀ` 的解,(d_s, d_s)。§5.3。

    由 INV-3 的参数化,`A + Aᵀ = -2 L Lᵀ` 而 `Σ Σᵀ = 2 kT L Lᵀ`,故 `P = kT · I`
    —— Lyapunov 可解不是外加的安全限制,是「存在合法 `Σ`」逼出的必要条件。

    实作应**解方程**而非硬写 `kT·I`:硬写会让 `Σ` 被误独立学习时(INV-3 的
    唯一逃逸口)静默通过,而解方程会在同一处露出不一致。
    """
    raise NotImplementedError("§5.3 定态协方差")


def sample_s(key: Array, gle: GLEParams, cg: CGParams, shape) -> Array:
    """从 `N(0, P)` **精确采样**。T0(§10)。

    不得从零或任意值起跑:自由 OU 需约 `1/λ_min(A)` 才弛豫到定态协方差,此期间
    任何协方差自检都会看到偏离 —— 而「实测协方差偏离」同时也是耦合项实作错误的
    症状,两者无法区分,且恰好落在「无自暴露形式」那一类。
    """
    raise NotImplementedError("§10 T0 前置条件")
