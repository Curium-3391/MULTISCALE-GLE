"""T2b —— `g ≡ 0`,單元穿越 `m_c`:佔據度閘門的四項觀測量(補丁 P6)。

排在 T2 之後、T3 之前。T2 驗的是 `∂w/∂q`;本層驗的是 `∂m/∂q` 那條**另一條**鏈 ——
`h(m_I)` 的閘門力 `F^(A)`。兩者在列邊際被硬釘死時都不存在,T2b 因而是列邊際修正
之後才第一次有內容的一層。

**構型選擇**:把第六個錨點推到粒子雲外 `D = 3`,該 slot 的質量落到 `m = 0.696`,
正在過渡帶 `[8.0e-4, 0.8]` 內。這比補丁附的玩具腳本乾淨:那個腳本掃的是列錨 `b`
本身,等於外部宣告哪些 slot 是空的(§2.1 明令不得的離散判斷),而且它的活躍 slot
從未真正穿過 `m_c`(BRIEF §3 缺陷 2)。這裡是幾何拋棄,`b` 完全不必動。
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mgle import api
from testkit import stats, systems

pytestmark = pytest.mark.t2b

D_BAND = 3.0        # 該 slot 落在過渡帶內
D_EMPTY = 14.0      # 該 slot 實質清空,h' → 0
D_UNDERFLOW = 32.0  # m 與 μ 同時下溢為 0,ε_reg 真的受力
DT = 0.005


@pytest.fixture(scope="module")
def band_model(toy):
    return systems.make_t2b_model(toy, D_BAND)


@pytest.fixture(scope="module")
def empty_model(toy):
    return systems.make_t2b_model(toy, D_EMPTY)


# ---------------------------------------------------------------- 前置

def test_a_cell_really_sits_in_the_transition_band(toy, band_model):
    """**非空洞性前置檢查**:必須真的有單元落在 `[m(δ_c), m_c]` 內。

    T2b 的每一項都在問「過渡帶有人時會怎樣」。沒人時它們全部恆真 —— 這正是補丁
    附的玩具腳本的缺陷:`m0` 掃 24→12 而帶是 `[0.918, 4.0]`,41 個取樣點只有 3 個
    落在帶內,branch 1 與 branch 3 的 spread 只差 16%,那個比較不成立。
    先釘住這條,後面才有意義。
    """
    lo, hi = systems.transition_band(toy.cg)
    m = np.asarray(api.cell_mass(api.assignment_weights(band_model.assignment, toy.q0)))
    in_band = (m >= lo) & (m <= hi)
    assert in_band.sum() >= 1, f"過渡帶 [{lo:.3e}, {hi}] 內無單元:m_I = {np.round(m, 4)}"
    assert in_band.sum() < len(m), "全部單元都在帶內 —— 那是另一種退化,不是本層要測的"


# ---------------------------------------------------------------- P6-1 能量

@pytest.mark.slow
def test_energy_is_conserved_with_a_cell_in_the_band(toy, band_model, key):
    """P6-1:`g ≡ 0` 下能量守恆。**失敗是實作 bug,不是物理。**

    `F^(A)` 是 `H` 的真梯度的一部分,不是額外的力。它出現不該讓能量帳有任何變化;
    若有,是 `∂m/∂q` 那條鏈的梯度不完整(INV-2 在 `m` 上的翻版)。

    收斂階的指標是 `rms ΔH` 而非 `max|ΔH|`。後者是單點極值,對「振盪的哪一相位落在
    窗口裡」極度敏感:同一個實作、四個體系,`max` 擬合出的階橫跨 [1.911, 2.117],
    運氣差的抽樣低到 1.664;`rms` 橫跨 [1.909, 2.044]。校準層另有一條證明 `rms`
    沒有把訊號一起平均掉(辛 Euler 仍被判為一階)。
    """
    state = systems.initial_state(toy, key)
    errs = []
    for dt in (0.02, 0.01, 0.005):
        traj = systems.run_trajectory(band_model, state, dt, int(round(20.0 / dt)), key)
        errs.append(stats.rms_deviation(traj.energy))
    order = stats.convergence_order((0.02, 0.01, 0.005), errs)
    assert 1.8 < order < 2.2, f"order={order:.3f}, errs={errs}"


# ---------------------------------------------------------------- P6-2 規範響應

def test_v0_response_needs_a_populated_transition_band(toy, band_model, empty_model):
    """P6-2:`V_eff → V_eff + V_0` 的力響應,是規範恆等式的**證偽測試**。

    由 `Σ_I ∂m_I/∂q = 0`,常數移位只留下
    `-V_0 Σ_I (h'_I - h̄')·∂m_I/∂q` —— 響應完全來自 `h'` 的**不均勻**,不是飽和本身。
    故:過渡帶有人時響應非零;`h'` 到處一致時響應趨零。

    `h' ≡ 0` 的一致情形在 `M_max ≫ M` 下由**空槽**提供,而不是全體飽和 ——
    這正是 `k ≥ 2` 的用處(見下一條)。此處以 `D = 14` 的近空槽構型充當。
    """
    def response(model):
        import dataclasses
        shifted = dataclasses.replace(
            model, v_eff=lambda Q, _m=model: _m.v_eff(Q) + 1.0)
        st = api.State(q=toy.q0, p=toy.p0, s=jnp.zeros((toy.cg.M_max, toy.gle.L.shape[0])))
        return float(jnp.linalg.norm(api.forces(st, shifted) - api.forces(st, model)))

    r_band, r_empty = response(band_model), response(empty_model)
    assert r_band / r_empty > 30.0, (
        f"帶內有人時的 V_0 響應 {r_band:.3e} 未明顯高於空槽構型的 {r_empty:.3e} —— "
        "規範恆等式的證偽測試失去分辨力"
    )


def test_empty_slot_leaves_the_spread_only_because_k_is_two(toy, empty_model):
    """`k ≥ 2` 的**第二個、獨立的**論證:空槽整批退出 `spread(h'V)`。

    §11-5b 的論證來自 `√h` 的可微性;這一條來自空槽污染。兩者來源不同、互相補強。

    `h(0) = 0` 對 `k = 1` 與 `k = 2` 都成立,差別在 `h'(0)`:`k = 1` 時 `h'(0) = 1/m_c`
    是 `h'` 的**最大值**,空槽於是主導 `spread(h'V)`,P6-2 那條「`h'` 一致時應無響應」
    永假 —— 測到響應時分不清是過渡帶還是空槽。`k = 2` 使 `h'(0) = 0`,空槽退出。

    `k = 1` 的類比取同族的 `h = tanh(m/m_c)`(repo 的是 `tanh²`,不更換,只作對照)。
    """
    m = api.cell_mass(api.assignment_weights(empty_model.assignment, toy.q0))
    w = api.assignment_weights(empty_model.assignment, toy.q0)
    V = empty_model.v_eff(api.cell_coordinate(w, toy.q0, empty_model.cg))
    m_c = toy.cg.m_c
    x = m / m_c

    hp_k2 = jax.vmap(jax.grad(lambda mi: api.occupancy_gate(mi, m_c)))(m)
    hp_k1 = (1.0 - jnp.tanh(x) ** 2) / m_c

    spread_k2 = float(jnp.std(hp_k2 * V))
    spread_k1 = float(jnp.std(hp_k1 * V))
    empty = int(jnp.argmin(m))
    assert float(m[empty]) < 1e-20, f"這個構型的最小 m_I 是 {float(m[empty]):.3e},不算空槽"
    assert float(hp_k2[empty]) < 1e-12 < float(hp_k1[empty]), (
        f"k=2 的 h'(空槽)={float(hp_k2[empty]):.3e},k=1 的 ={float(hp_k1[empty]):.3e}"
    )
    assert spread_k1 / spread_k2 > 50.0, (
        f"spread(h'V):k=1 {spread_k1:.3e} vs k=2 {spread_k2:.3e} —— 差距不足,"
        "空槽污染的論證在本體系上不成立"
    )


# ---------------------------------------------------------------- P6-3 力的尺度

def test_occupancy_force_is_bounded_by_the_spread_not_the_magnitude(toy, band_model):
    """P6-3:`‖F^(A)‖` 的尺度是 `spread_I(h'_I V_I)`,不是 `|h'V|`。

    由 `Σ_I ∂m_I/∂q = 0`,對任意常數 `λ` 有
    `F^(A)_j = -Σ_I [h'_I V_I - λ]·∂m_I/∂q_j`,取 `λ = mean` 給出最緊的界:

        ‖F^(A)‖ ≤ ‖h'V - mean‖₂ · ‖∂m/∂q‖

    `O(V_eff/m_c)` 只是**沒用恆等式時**的粗上界。分母是質心項,不含 `F^(A)`。
    """
    terms = systems.occupancy_force_terms(band_model, toy.q0)
    coeff = terms["coeff"]
    a_norm = float(jnp.linalg.norm(terms["A"]))
    jac_norm = float(jnp.linalg.norm(terms["jac"]))
    spread_bound = float(jnp.linalg.norm(coeff - jnp.mean(coeff))) * jac_norm
    naive_bound = float(jnp.max(jnp.abs(coeff))) * jac_norm * np.sqrt(coeff.size)

    assert a_norm <= spread_bound * (1 + 1e-9), (
        f"‖F^(A)‖ = {a_norm:.4e} 超出 spread 界 {spread_bound:.4e} —— "
        "規範恆等式不成立,先查 Σ_I ∂m_I/∂q 是否為零"
    )
    assert spread_bound < naive_bound, (
        f"spread 界 {spread_bound:.4e} 沒有比 |h'V| 的粗界 {naive_bound:.4e} 緊"
    )
    # 分母不得含 F^(A)
    ratio = a_norm / float(jnp.linalg.norm(terms["centroid"]))
    assert 1e-6 < ratio < 1.0, f"‖F^(A)‖/‖質心項‖ = {ratio:.4e}"


def test_occupancy_force_depends_only_on_the_spread(toy, band_model):
    """P1 的**比例關係**本身,不只是它的上界。

    上一條驗的是 `‖F^(A)‖ ≤ spread·‖∂m/∂q‖` 這個**界**成立且比 `|h'V|` 的粗界緊。
    但界成立不蘊含尺度就是 `spread` —— 界可以鬆到毫無資訊。這一條驗的是等號那側:
    `F^(A)` 對 `coeff` 的**均勻分量完全不敏感**。

    做法是直接用 P1 的 `λ` 自由度:拿**真實的** `∂m/∂q`,餵 `coeff = λ·1 + δ`,
    掃 `λ` 十個數量級。`max|coeff|` 隨 `λ` 線性成長,`spread` 不動;若 `F^(A)` 的
    尺度真是 `spread`,它必須逐位不變。

    掃 `V_0` 分辨不了這件事:`coeff = h'(V+V_0)` 使 `spread` 與 `max` 同步
    正比於 `V_0`,兩個候選一起成長。必須動 `coeff` 的均勻分量本身才分得開。

    實測:`λ` 從 0 掃到 1e9,`‖F^(A)‖` 恆為 2.455153e-01,而 `max|coeff|` 從 1.97e-1
    長到 1e9。完全均勻的 `coeff` 給出 8.4e-15(相對 7.2e-16)。

    殘餘偏差**隨 `λ` 線性成長**(`λ = 1e4` 時 1.0e-12),那正是 `Σ_I λ·∂m_I/∂q` 這個
    精確相消在浮點上的舍入殘留,量級 `eps·λ·‖∂m/∂q‖`。容差因此也必須正比於 `λ`;
    寫成固定容差會在大 `λ` 處誤判。偏差以這個**形式**成長,本身就是又一層確認 ——
    若 `F^(A)` 真的對均勻分量有反應,偏差會遠大於舍入且不必是線性的。
    """
    jac = systems.occupancy_force_terms(band_model, toy.q0)["jac"]
    coeff = systems.occupancy_force_terms(band_model, toy.q0)["coeff"]
    delta = coeff - jnp.mean(coeff)

    def occupancy_force(c):
        return jnp.einsum("I,Ijk->jk", c, jac)

    reference = float(jnp.linalg.norm(occupancy_force(delta)))
    jac_norm = float(jnp.linalg.norm(jac))
    eps = float(np.finfo(np.float64).eps)
    for lam in (1.0, 1e2, 1e4, 1e6, 1e9):
        shifted = float(jnp.linalg.norm(occupancy_force(delta + lam)))
        tol = 1e-14 + 100.0 * eps * lam * jac_norm     # 舍入上界,正比於 λ
        assert abs(shifted - reference) <= tol, (
            f"λ = {lam:g} 使 ‖F^(A)‖ 從 {reference:.9e} 變成 {shifted:.9e},"
            f"偏差 {abs(shifted-reference):.3e} 超過舍入上界 {tol:.3e} —— "
            "F^(A) 對均勻分量不該有反應,先查 Σ_I ∂m_I/∂q 是否為零"
        )

    uniform = float(jnp.linalg.norm(occupancy_force(jnp.ones_like(coeff) * 3.7)))
    scale = 3.7 * float(jnp.linalg.norm(jac))
    assert uniform / scale < 1e-12, (
        f"完全均勻的 coeff 給出 ‖F^(A)‖ = {uniform:.3e}(相對 {uniform/scale:.3e})"
    )


# ---------------------------------------------------------------- ε_reg 守衛

def test_eps_reg_guard_holds_when_a_slot_underflows(toy):
    """`m` 與 `μ` 同時下溢為 0 時,`ε_reg` 必須擋住 `0/0`。

    §2.2 寫 `ε_reg` 是必要條件而非修飾時,舉的正是這個極限:`NaN × h(0) = NaN`,
    不是零 —— 乘一個趨於零的門控消不掉浮點奇異點。在列邊際被硬釘死的時候
    `m_I ≡ N/M_max`,這個極限**根本到不了**,這條斷言因而無從寫起。

    `D = 32` 下 `m_5` 與 `μ_5` 都真的下溢成 `0.0`,`μ/m` 是貨真價實的 `0/0`。
    """
    model = systems.make_t2b_model(toy, D_UNDERFLOW)
    q = toy.q0
    w = api.assignment_weights(model.assignment, q)
    m = api.cell_mass(w)
    mu = w.T @ q
    empty = int(jnp.argmin(m))
    assert float(m[empty]) == 0.0, f"m_{empty} = {float(m[empty]):.3e},尚未下溢,守衛未受力"
    assert float(jnp.max(jnp.abs(mu[empty]))) == 0.0

    st = api.State(q=q, p=toy.p0, s=jnp.zeros((toy.cg.M_max, toy.gle.L.shape[0])))
    for name, value in (("Q", api.cell_coordinate(w, q, model.cg)),
                        ("h", api.occupancy_gate(m, model.cg.m_c)),
                        ("V_cg", api.coarse_potential(q, model)),
                        ("F", api.forces(st, model))):
        assert bool(jnp.all(jnp.isfinite(value))), f"{name} 出現 NaN/inf"


# ---------------------------------------------------------------- P6-4 穿越駐留

@pytest.mark.slow
def test_band_crossing_is_temporally_resolved(toy, band_model, key):
    """P6-4:穿越 `[m(δ_c), m_c]` 的步數,報 `min` 與 `q10`,**不報均值**。

    `τ_cross ≲ 幾個 Δt` 時 `h(t)` 退化成階躍,`F^(A)` 成為未解析衝量(補丁 P5 第 3 層)。
    §14.3 那條「積分器側 `Δt` 不受 `τ_M` 約束」的紅利**不涵蓋**本項。

    均值會被少數長駐留段拉高而掩蓋短的那幾段,故看分位數。
    """
    lo, hi = systems.transition_band(toy.cg)
    state = systems.initial_state(toy, key)
    traj = systems.run_trajectory(band_model, state, DT, 8000, key, stride=1)
    m = traj.masses[:, int(np.argmin(traj.masses[0]))]

    in_band = (m >= lo) & (m <= hi)
    assert in_band.any(), f"整條軌跡沒有進過帶內,m 範圍 [{m.min():.4f}, {m.max():.4f}]"

    runs, cur = [], 0
    for flag in in_band:
        if flag:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    runs = np.array(runs)

    q10 = float(np.percentile(runs, 10))
    assert q10 >= 10.0, (
        f"τ_cross/Δt 的 q10 = {q10:.0f} 步(min={runs.min()},段數={len(runs)})—— "
        "掉到個位數即閘門在時間上不可解析。先查 m_c/⟨m⟩ 與 Δt,不要先動 h"
    )
