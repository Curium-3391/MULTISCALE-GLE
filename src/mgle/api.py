"""實作契約 —— 測試先行時唯一被測試引用的表面。

本模組是**契約**:每個名字底下的 docstring 註明它必須滿足的 spec 章節與 INV 編號,
函數體則一律是一行 —— 委派給實作模組,或在該層尚未實作時 `raise NotImplementedError`。
如此 api.py 始終是整份契約的可讀索引,數學留在各自聚焦的模組裡。

目前狀態:**T0、T1 已實作**(`mgle.gle`、`mgle.assign`、`mgle.coarse`、
`mgle.integrator`);T2 的 Sinkhorn + 隱式微分路徑仍為宣告。

之所以先凍結這層契約再寫實作:§10 的 T1/T2 是整套驗收裡**唯一還存在精確守恆量**
的窗口(`Γ ≠ 0` 之後能量不再守恆,該手段即永久失效),而能否在那個窗口裡
測到東西,取決於被測對象是否暴露出「同一個 `H`」與「由該 `H` 求得的力」這兩個
可分別取用的量。若先寫實作再補測試,`H` 與力極易分別以兩條程式碼路徑算出,
T2 便退化成自洽性檢查,測不出 INV-2 的 detach —— 這正是 INV-6 要防的
「bug 被偽裝成物理」。故契約先定。

數值精度:本套測試全程要求 float64。JAX 預設 float32 下,`O(Δt²)` 的能量振幅
會被舍入噪聲淹沒,收斂階擬合直接失效。見 tests/conftest.py。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Protocol, Union

import jax

from mgle import assign as _assign
from mgle import coarse as _coarse
from mgle import gle as _gle
from mgle import integrator as _integrator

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
    "assignment_fixed_point_residual",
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


# ---------------------------------------------------------------- 參數容器


@dataclass(frozen=True)
class CGParams:
    """粗粒層參數(§2.1、§2.2)。

    **`eps_reg` 是推導量,不是自由欄位。** 三尺度排序(§2.2 設計規則 4)

        eps_reg  ≪  m(delta_c)  ≪  m_c

    先前只寫在 docstring 裡,而 §2.2 自己建議的預設值不滿足它 —— 差 5 倍且方向相反,
    與體系尺度無關。挑一個新常數只是把同一個自由度換個值,它仍然**可以設錯而且不會
    報錯**。故改為由構造保證:

        eps_reg ≡ max( gamma_reg · m(delta_c),  eps_floor ),    m(delta_c) = m_c·atanh(√delta_c)

    `delta_c` 或 `m_c` 一動,`eps_reg` 自動跟著動,排序不可能再被違反。理由與 INV-3 的
    `Σ = √(2k_BT)·L` 完全平行:**把一個「可以設錯而且不會報錯」的自由度變成沒有這個
    自由度**。本 spec 已用過兩次(`Σ` 由 `L` 推、`h` 折進 `√(g·h)`),這是第三次。

    `m(delta_c)` 的反解對 `h = tanh²(m/m_c)` 成立;換 `h` 要一併換這裡。

    `eps_floor` 純粹是浮點下限,防止有人把 `delta_c` 調到荒謬的小值使 `eps_reg` 下溢,
    **不是物理參數**。任何合理設定下第一項都遠大於它。

    掃描 `eps_reg`(T1/T2 的歸因測試)靠改 `gamma_reg`,不是改 `eps_reg` —— 後者已無
    此欄位,`dataclasses.replace(cg, eps_reg=...)` 會直接 TypeError。

    `M_max` 為固定上限,張量形狀恆定不隨 `M` 變化(§2.1)。
    `M > M_max` 必須硬錯誤,不得靜默丟棄單元。
    """

    M_max: int
    m_c: float
    delta_c: float
    kT: float
    gamma_reg: float = 0.01
    eps_floor: float = 1e-12

    @property
    def m_delta_c(self) -> float:
        """`m(δ_c)`:`h(m) = δ_c` 的解,亦即跳過門檻對應的質量。"""
        return self.m_c * float(math.atanh(math.sqrt(self.delta_c)))

    @property
    def eps_reg(self) -> float:
        """`Q_I = μ_I/(m_I + ε_reg)` 的分母正則。**推導量,不可獨立設定。**"""
        return max(self.gamma_reg * self.m_delta_c, self.eps_floor)


@dataclass(frozen=True)
class GLEParams:
    """記憶核參數化(INV-3)。

    正實性由**結構**保證,不靠數值檢查::

        A = -L Lᵀ + K      L 下三角、對角經 softplus 且 ≥ lambda_floor;K 反對稱
        Σ = √(2 kT) · L    推導量,禁止進入優化器的參數列表
        Γ(t) = C e^{At} Cᵀ 兩側同一個 C,禁止獨立的 B

    `L` 對角下限使 `τ_M` 獲得構造性上界 `1/lambda_floor`(§5.3、§14.1)。

    這些約束在 `mgle.gle` 裡以**冪等投影**實現,不是斷言 —— 合法的參數原樣通過,
    不合法的直接投影回約束集。§10 T3 另有一組一次性結構檢查,驗的是參數**怎麼來的**
    (`Σ` 是否在優化器參數列表裡、`Γ` 兩側是否同一個 `C`),投影管不到那一層。
    """

    L: Array           # (d_s, d_s) 下三角
    K: Array           # (d_s, d_s) 反對稱
    C: Array           # (d_s, dim) 單一 C,Γ 兩側共用
    lambda_floor: float


@dataclass(frozen=True)
class State:
    """被積分的自由度(INV-1)。

    `(Q, P)` 不在此處 —— 粗粒變量永遠是 `(q, p)` 的函數,不獨立積分。

    註冊為 pytree,故可直接當 `lax.scan` 的 carry。三個欄位全是 data field,
    沒有 meta field —— §2.1 的形狀恆定(固定 `M_max` + 平滑佔據度)正是為了讓這裡
    不需要任何隨 `M` 變動的靜態元資料,JIT 因而只編譯一次。
    """

    q: Array           # (N, dim)
    p: Array           # (N, dim)
    s: Array           # (M_max, d_s) 輔助記憶變量


jax.tree_util.register_dataclass(State, data_fields=["q", "p", "s"], meta_fields=[])


# ---------------------------------------------------------------- 軟分配


class Assignment(Protocol):
    """§4.2 的兩種模式。`is_dynamic` 是 INV-2 要求的**顯式開關**,不得靠退火漸變。"""

    is_dynamic: bool


@dataclass(frozen=True)
class FrozenAssignment:
    """固定模式:`w` 凍結為常數張量,`∂w/∂q ≡ 0` 是**真的**,`H` 依然自洽。"""

    w: Array           # (N, M_max),行和為 1
    is_dynamic: bool = False


@dataclass(frozen=True)
class SinkhornAssignment:
    """動態模式:`w = w(q)`,力必須包含 `(∂w/∂q)ᵀ ∂V/∂w`(INV-2)。

    `epsilon` **固定,不退火**(§4.1)—— 它保證傳輸計劃對 cost(因而對 `q`)光滑,
    是 `H` 可微、能量可守恆的前提,不是數值技巧。

    `cost_fn: q -> (N, M_max)`。cost 的來源(歐氏、雙曲嵌入距離、……)由調用方給定;
    §12.1 已判明:只要它在 `w` 的計算圖上游,就同受 INV-2 管轄,鏈上任一環 detach
    即破壞保守性。

    **邊際:行硬約束 + 列 KL 軟錨定**(不平衡 OT)。行和 `Σ_I w_iI = 1`(§2.2)由
    row-softmax 閉式滿足;列和以強度 `tau_kl` 的 KL 軟錨向 `b`,**不被釘死**。

    平衡 OT(硬列邊際)會使 `m_I ≡ b_I`、`∂m/∂q ≡ 0`,佔據度閘門 `h(m_I)` 退化成
    常數乘子,INV-8 整套機制空轉。

    `tau_kl`:**能量單位**的列 KL 權重。加在 logits 上的對偶尺度是 `τ_KL/ε`,
    只是內部量 —— 以 logit 單位對外暴露會使 `τ_KL` 與 `ε` 不是獨立旋鈕,改 `ε`
    會靜默平移窗口(見 `mgle.assign`)。`τ_KL → ∞` 退回平衡 OT;`τ_KL = 0` 是
    **一等模式**(分支 1:閉式 row softmax,無不動點,§4.3 無對象),不是 debug 旗標。
    數值窗口未定,見 §4.6。

    `b`:列錨點,(M_max,),單位與 `m_I` 相同(質量,非機率)。**其形式是尚未決議的
    架構選擇** —— 均勻 `b` 會把質量主動灌進空槽,破壞 `k ≥ 2` 論證所依賴的
    「空槽停在 `m ≈ 0`」前提。見 §4.6。

    `delta_fp`:不動點殘差的硬錯誤門檻。未收斂的解沒有自曝形式,見 `mgle.assign`。

    梯度:**隱式微分,不 unroll**(§4.3)。理由有二,缺一不可 —— 數值穩定性,
    以及反傳顯存與迭代步數解耦。
    """

    cost_fn: Callable[[Array], Array]
    epsilon: float
    tau_kl: float
    b: Array
    max_iter: int = 1000
    tol: float = 1e-12
    delta_fp: float = 1e-8
    is_dynamic: bool = True


@dataclass(frozen=True)
class Model:
    """一次積分所需的全部靜態資訊。

    **`v_eff` 必須只依賴粗粒單元之間的相對位置**(§2.2「`V_eff` 的硬性要求」)。
    這是 §9.1 動量診斷與 §11-5 量級斷言的隱含前提:`V_eff` 若是絕對座標的逐點函數
    (神經網路參數化的預設情形),全局平移下能量改變是 `O(1)` 而非 `O(ε_reg/m_c)`,
    兩處論證一併落空,且不會有任何錯誤訊息。逐單元輸出與平移不變性並不衝突
    (如同 per-atom 神經網路勢)—— 要求的是輸入只含相對量。
    """

    masses: Array                        # (N,)
    v_fine: Callable[[Array], Array]     # q -> 標量
    v_eff: Callable[[Array], Array]      # (M_max, dim) -> (M_max,) 逐單元能量
    assignment: Union[FrozenAssignment, SinkhornAssignment]
    cg: CGParams
    gle: GLEParams
    g: Union[float, Array]               # 標量或 (M_max,),∈[0,1];T1/T2 強制 0


# ---------------------------------------------------------------- 派生量


def assignment_fixed_point_residual(assignment, q: Array) -> Array:
    """不平衡 Sinkhorn 的不動點殘差 `‖α + τ_b·(log m - log b)‖_∞`。

    未收斂的列更新沒有自曝形式:它看起來只是一個比較軟的錨點,前向 `w` 正常,
    只有梯度悄悄變成別的分支的。故此量必須可取用並被斷言。
    """
    return _assign.fixed_point_residual(assignment, q)


def assignment_weights(assignment, q: Array) -> Array:
    """`w`(N, M_max),行和為 1。§4.1–§4.3。

    動態模式下須對 `q` 可微且梯度完整(INV-2);`epsilon > 0` 使計劃**結構性稠密**,
    任何 `w_iI` 只指數衰減、不精確為零(§2.1)。
    """
    return _assign.weights(assignment, q)


def cell_mass(w: Array) -> Array:
    """`m_I = Σ_i w_iI`,形狀 (M_max,)。§2.2。"""
    return _coarse.cell_mass(w)


def cell_coordinate(w: Array, q: Array, cg: CGParams) -> Array:
    """`Q_I = μ_I / (m_I + ε_reg)`,形狀 (M_max, dim)。§2.2。

    **必須用歸一化形式**:未歸一化矩 `μ_I` 在全局平移下按質量加權地平移不同的量,
    `V_eff(μ_I)` 一般不再平移不變。

    **`ε_reg` 是必要條件而非修飾**:`m_I = 0` 時 `μ_I/m_I` 在 IEEE754 下得 `0/0 = NaN`,
    而 `NaN × h(0) = NaN`,不是零 —— 門控消不掉浮點奇異點。
    """
    return _coarse.cell_coordinate(w, q, cg)


def occupancy_gate(m: Array, m_c: float) -> Array:
    """`h(m) = tanh²(m / m_c)`。§2.2。

    `k = 2` 是**必要**的,理由是 `√h` 的可微性而非不變性破缺:若 `h ~ m`,
    `d√h/dm = h'/(2√h)` 在 `m → 0` 處發散,而 `ε > 0` 使任意小的 `m` 必然存在,
    反傳時必然踩到。§11-5 另證階數對 `ε_reg` 破缺量級無影響 —— 兩條推理不衝突。
    """
    return _coarse.occupancy_gate(m, m_c)


def coarse_potential(q: Array, model: Model) -> Array:
    """`Σ_I h(m_I) · V_eff(Q_I)`,標量。§2.2、INV-8。

    對**全部** `M_max` 個 slot 一律計算 —— 保守力層完全透明,「非活躍」只對 GLE
    耦合層有意義。若連 `V_eff` 一併跳過,殘餘質量對應的粒子懸空、力不完整,
    比溫度漂移更基礎的破壞(INV-8)。
    """
    return _coarse.coarse_potential(q, model)


def kinetic_energy(state: State, model: Model) -> Array:
    """`Σ_i |p_i|² / (2 m_i)`,標量。"""
    return _coarse.kinetic_energy(state, model)


def total_energy(state: State, model: Model) -> Array:
    """`H = T(p) + V_fine(q) + Σ_I h(m_I) V_eff(Q_I)`,標量。

    `g = 0` 時這是**精確守恆量**;`g > 0` 後不再守恆 —— T1/T2 是唯一能用它的窗口。

    `s` 不進入本式:`g = 0` 時 `s` 與 `(q,p)` 完全解耦。
    """
    return _coarse.total_energy(state, model)


def forces(state: State, model: Model) -> Array:
    """`-∂H/∂q`,形狀 (N, dim)。

    **必須與 `total_energy` 是同一個 `H`。** 動態模式下須含 `(∂w/∂q)ᵀ ∂V/∂w`
    整條鏈;鏈上任一環被 detach,力即不再保守,能量單調漂移(INV-2)。
    """
    return _coarse.forces(state, model)


def total_momentum(state: State) -> Array:
    """`Σ_i p_i`,形狀 (dim,)。**近似**守恆量 —— 破缺 `O(ε_reg/m_c)`(§2.2、§9.1)。"""
    return _coarse.total_momentum(state)


def baoab_step(state: State, model: Model, dt: float, key: Array) -> State:
    """BAOAB 一步。§6.1。

    B/A 步為標準 Velocity Verlet;O 步是 `ṡ = A s + √g C Q̇` 的**精確**指數傳播子,
    含噪聲協方差 `Σ_Δ = P - e^{AΔt} P e^{AᵀΔt}`。

    **不可直接取 S4 kernel 當 O 步** —— S4 的 ZOH 離散化只對應漂移部分 `e^{AΔt}`,
    不含 `Σ_Δ`,而 FDT 正是掛在這一項上(§6.2)。

    `g = 0` 時 `(q,p)` 子系統退化為精確的辛 Verlet,且與 `key` 完全無關。
    """
    return _integrator.baoab_step(state, model, dt, key)


# ---------------------------------------------------------------- GLE 結構


def gle_drift_matrix(gle: GLEParams) -> Array:
    """`A = -L Lᵀ + K`,(d_s, d_s)。INV-3。"""
    return _gle.drift_matrix(gle)


def gle_diffusion_matrix(gle: GLEParams, kT: float) -> Array:
    """`Σ = √(2 kT) · L`,(d_s, d_s)。**推導量,禁止獨立學習**(INV-3)。"""
    return _gle.diffusion_matrix(gle, kT)


def stationary_covariance(gle: GLEParams, kT: float) -> Array:
    """`P`:`A P + P Aᵀ = -Σ Σᵀ` 的解,(d_s, d_s)。§5.3。

    由 INV-3 的參數化,`A + Aᵀ = -2 L Lᵀ` 而 `Σ Σᵀ = 2 kT L Lᵀ`,故 `P = kT · I`
    —— Lyapunov 可解不是外加的安全限制,是「存在合法 `Σ`」逼出的必要條件。

    實作應**解方程**而非硬寫 `kT·I`:硬寫會讓 `Σ` 被誤獨立學習時(INV-3 的
    唯一逃逸口)靜默通過,而解方程會在同一處露出不一致。
    """
    return _gle.stationary_covariance(gle, kT)


def sample_s(key: Array, gle: GLEParams, cg: CGParams, shape) -> Array:
    """從 `N(0, P)` **精確採樣**。T0(§10)。

    不得從零或任意值起跑:自由 OU 需約 `1/λ_min(A)` 才弛豫到定態協方差,此期間
    任何協方差自檢都會看到偏離 —— 而「實測協方差偏離」同時也是耦合項實作錯誤的
    症狀,兩者無法區分,且恰好落在「無自暴露形式」那一類。
    """
    return _gle.sample_s(key, gle, cg, shape)
