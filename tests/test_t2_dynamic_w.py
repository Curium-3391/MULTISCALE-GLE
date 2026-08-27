"""T2 —— `g ≡ 0`,`w = w(q)`:能量守恆,驗證 `∂w/∂q` 與隱式微分的力一致性(§10)。

**這是 `∂w/∂q` 唯一一次能被精確驗證的機會。** 一旦 `Γ ≠ 0`,能量不再守恆,
一個 detach 掉的 `w` 造成的單調能量漂移就與真實耗散混在一起,從觀測上不可分辨
(INV-2 的後果欄寫的正是這個)。所以 T2 必須在開啟記憶之前通過。

本檔案裡的測試分三組,缺任何一組這層都不算數:

1. **一致性** —— 力是不是 `total_energy` 那個 `H` 的梯度(有限差分直接驗)。
2. **分辨力** —— `w` 對 `q` 的依賴夠不夠強,弱到一定程度時 (1) 會自動通過而測不出東西。
3. **陰性對照** —— 刻意 detach 一次,確認這套量測真的會尖叫。
"""

from __future__ import annotations

import dataclasses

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


# ---------------------------------------------------------------- 傳輸計劃

def test_plan_marginals(toy, model):
    """行和為 1(§2.2);列和為 `N/M_max`,即 `w = N·π` 下的第二個邊際。"""
    N = toy.q0.shape[0]
    w = api.assignment_weights(model.assignment, toy.q0)
    assert w.shape == (N, toy.cg.M_max)
    assert float(jnp.max(jnp.abs(jnp.sum(w, axis=1) - 1.0))) < 1e-9
    assert float(jnp.max(jnp.abs(jnp.sum(w, axis=0) - N / toy.cg.M_max))) < 1e-6


def test_plan_is_structurally_dense(toy, model):
    """`ε > 0` ⟹ 計劃**結構性稠密**,任何 `w_iI` 只指數衰減、不精確為零(§2.1)。

    這不是數值細節:`m_I` 的連續性、`h(m_I)` 的平滑門控、以及 §2.1 判定
    「非活躍只是計算優化」的整條論證,全部建立在沒有精確零上。出現精確零通常意味著
    `ε` 被退火掉了(§4.1 明禁)或支撐集截斷把值也一起丟了(§4.4 明禁)。
    """
    w = np.asarray(api.assignment_weights(model.assignment, toy.q0))
    assert np.all(w > 0.0), f"出現精確零:{int((w == 0).sum())} 個"


def test_w_dependence_on_q_is_strong_enough_to_matter(toy, model):
    """**分辨力前提**:`w` 對 `q` 的依賴必須實質非零。

    若 `ε` 大到讓 `w` 近乎均勻,`(∂w/∂q)ᵀ ∂V/∂w` 便近乎為零,於是「detach 掉也照樣
    守恆」—— 本層所有測試會一致通過而什麼都沒測到。這個體系是測試自己挑的,
    所以這條前提必須由測試自己釘住,不能寄望實作。

    此閾值實際上是 §4.1「`ε` 固定不退火」的下游後果:§4.1 只規定了 `ε` 的**下界**側
    (`ε → 0` 時可微性消失),而這裡從測試那頭反推出**上界**側 —— `ε` 大到 `∂w/∂q`
    消失時,軟分配實質退化成均勻分配。1e-3 是照本玩具體系訂的經驗代理,不是可移植的
    物理量;§4.5 已把它列為待實測回填項,與 `δ_w`、漂移閾值並列。
    """
    q = toy.q0
    d = jax.random.normal(jax.random.key(3), q.shape)
    d = d / jnp.linalg.norm(d)
    w, tangent = jax.jvp(lambda x: api.assignment_weights(model.assignment, x), (q,), (d,))
    rel = float(jnp.linalg.norm(tangent)) / float(jnp.linalg.norm(w))
    assert rel > 1e-3, (
        f"∂w/∂q 的相對量級只有 {rel:.3g} —— T2 會退化成恆真測試。"
        "調小 SinkhornAssignment 的 epsilon 或加大 cost 的空間對比度,別放行"
    )


@pytest.mark.parametrize("seed", [0, 1])
def test_plan_jacobian_matches_finite_difference(toy, model, seed):
    """隱式微分求得的 `∂w/∂q` 必須等於不動點的真實導數(§4.3)。

    與力的測試分開做:這裡只驗分配層本身。力那條鏈更長,紅了以後要有辦法定位是
    `∂w/∂q` 錯、還是 `∂V/∂w` 錯。有限差分的對象是**收斂後的** `w`,故它驗的正是
    「隱式函數定理用對了沒有」,不需要另寫一份 unroll 的 Sinkhorn 來對照。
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
    """`F = -∂H/∂q`,**含 `(∂w/∂q)ᵀ ∂V/∂w` 整條鏈**(INV-2)。

    鏈上任一環被 detach,力即不再保守。這條有限差分是最直接的偵測:它比較的是
    同一個 `total_energy` 的方向導數與實作給出的力,detach 掉的那一項會整塊缺席。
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
    """動態模式下同樣只許 `O(ε_reg/m_c)` 的破缺。

    比 T1 多一層要求:cost 也必須只依賴相對位置(§2.2 對 `w` 的明文約束)。
    若 cost 用了固定錨點,`w` 會隨整體平移而變,破缺是 `O(1)` 而非 `O(ε_reg/m_c)`,
    §9.1 的動量診斷隨之失去意義 —— 而這一樣不會報錯。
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
    """能量誤差振幅 `O(Δt²)`。陽性證據,與下面的斜率檢定互補。"""
    errs = []
    for dt in DT_SCAN:
        traj = systems.run_trajectory(model, state0, dt, int(round(T_SCAN / dt)), key)
        errs.append(stats.oscillation_amplitude(traj.energy))
    order = stats.convergence_order(DT_SCAN, errs)
    assert 1.8 < order < 2.2, f"order={order:.3f}, errs={errs}"


@pytest.mark.slow
def test_no_secular_energy_drift(toy, long_run):
    """久期漂移 —— INV-2 違規的招牌症狀就是能量**單調**漂移。"""
    fit = stats.hac_slope(long_run.t, long_run.energy)
    frac = stats.drift_fraction(fit, long_run.t, toy.energy_scale)
    assert frac < DRIFT_TOL, f"累積漂移 {frac:.3g} 超過 {DRIFT_TOL}: {fit}"
    assert not fit.significant, f"{fit};累積漂移 {frac:.3g}"

# ---------------------------------------------------------------- 動量

EPS_SCAN = (2.0, 1.0, 0.5)


def _model_with_eps(toy, scale: float):
    cg = dataclasses.replace(toy.cg, eps_reg=toy.cg.eps_reg * scale)
    return dataclasses.replace(systems.make_dynamic_model(toy, g=0.0), cg=cg)


def test_balanced_marginals_pin_every_cell_mass(toy, model):
    """`m_I ≡ N/M_max`,與構型無關。

    **這條不是在慶祝一個好性質,是把一個尚未決議的架構事實釘住。**

    §4.1 說分配算子是熵正則 OT(Sinkhorn),§2.2 只釘了行邊際 `Σ_I w_iI = 1`;
    第二邊際 spec 從未指定。本測試取最直白的讀法 —— 平衡 OT,`b = 1/M_max · 1`
    —— 於是列和被釘死,**所有單元質量恆等於 `N/M_max`,不隨 `q` 變化**。

    後果是 INV-8 的佔據度機制整個落空:`h(m_I)` 是常數,`√(g·h)` 退化成 `√g` 乘一個
    數,`h(m_I) < δ_c` 的跳過永遠不觸發,`M_max` 也永遠沒有空 slot 可言。
    §2.1 那段論證證明了 `m_I` **連續**(`ε > 0` ⟹ 計劃稠密 ⟹ 沒有精確的零),
    然後當成 `m_I` **會變**在用 —— 連續不蘊含會變。

    要讓 `m_I` 真的浮動,分配算子必須是**半鬆弛或不平衡** OT(第二邊際自由或帶
    KL 懲罰),那不在目前的 `SinkhornAssignment` 契約裡。選項與取捨見 README 的
    「待決:OT 的第二邊際」。

    此測試在架構改成不平衡 OT 的那天會紅 —— 那正是它的用途:逼一次回頭檢視,
    而不是讓 INV-8 靜靜地繼續是死碼。
    """
    n = toy.q0.shape[0]
    w = api.assignment_weights(model.assignment, toy.q0)
    m = api.cell_mass(w)
    expected = n / toy.cg.M_max
    assert float(jnp.max(jnp.abs(m - expected))) < 1e-9, m

    q_shifted = toy.q0 + 0.5 * jax.random.normal(jax.random.key(9), toy.q0.shape)
    m2 = api.cell_mass(api.assignment_weights(model.assignment, q_shifted))
    assert float(jnp.max(jnp.abs(m2 - expected))) < 1e-9, m2


@pytest.mark.parametrize("eps_scale", [4.0, 1.0, 0.0])
def test_total_momentum_is_exactly_conserved(toy, state0, eps_scale):
    """動態模式下殘餘總力是機器精度,**與 `ε_reg` 無關**。

    比 T1 的判據強,而且強的理由是結構性的:平衡 OT 使所有 `m_I` 相等,故平移下
    `Q_I → Q_I + c·m_I/(m_I+ε_reg)` 的偏差對每個單元是**同一個常數**,相對座標
    `Q_I - Q_J` 完全不變。`V_eff` 只依賴相對位置(§2.2)⟹ 粗粒層逐字平移不變
    ⟹ `Σ_i F_i = 0`,`ε_reg` 根本不進來。

    §2.2 那條 `O(ε_reg/m_c)` 的破缺是對**一般** `m_I` 推的;在平衡 OT 下它恰好為零。
    T1 的凍結 `w` 沒有這個保護(隨機 softmax,`m_I` 離散度 17%),所以那裡才看得到
    線性於 `ε_reg` 的殘餘。

    這條同時是 `∂w/∂q` 那條路徑的嚴格檢查:總力為零要求隱式微分算出的
    `(∂w/∂q)ᵀ ∂V/∂w` 也精確相消。若隱式微分少了 `(I - ∂T/∂z)^{-1}` 這個因子
    (「收斂後多走一步」那個近似),前向的 `w` 一模一樣,但這裡的相消會壞掉。
    """
    model = _model_with_eps(toy, eps_scale)
    F = api.forces(state0, model)
    residual = float(jnp.linalg.norm(jnp.sum(F, axis=0)))
    scale = float(jnp.linalg.norm(F))
    assert residual / scale < 1e-13, (
        f"ε_reg={model.cg.eps_reg:.4g} 時殘餘總力 {residual:.3e}(力的量級 {scale:.3e})"
        " —— 平移不變性被破壞。依序查:cost 是否只依賴相對位置、"
        "V_eff 是否只依賴相對位置、隱式微分是否漏了 (I - ∂T/∂z)^{-1}"
    )


@pytest.mark.slow
def test_total_momentum_stays_conserved_along_trajectory(toy, model, state0, key):
    """軌跡層的同一條:動量沿軌跡不漂,力層的精確相消不被積分器破壞。"""
    n = int(round(40.0 / DT_LONG))
    traj = systems.run_trajectory(model, state0, DT_LONG, n, key, stride=5)
    scale = float(jnp.linalg.norm(state0.p))
    excursion = float(np.max(np.abs(traj.momentum - traj.momentum[0])))
    assert excursion / scale < 1e-12, f"動量漂移 {excursion:.3e}(動量量級 {scale:.3e})"


# ---------------------------------------------------------------- 陰性對照

@pytest.mark.slow
def test_detached_w_produces_detectable_drift(toy, model, state0):
    """**陰性對照:刻意違反 INV-2,確認這套量測真的會尖叫。**

    做法是把 `w` 在計算圖上 stop_gradient 掉,其餘一切照舊 —— 這正是 INV-2 描述的
    那種違規:前向的 `H` 一字未改,只有力少了 `(∂w/∂q)ᵀ ∂V/∂w` 一項。注意
    `Q_I = μ_I/(m_I+ε_reg)` 經由 `μ_I = Σ_i w_iI q_i` 仍帶著對 `q` 的直接依賴,
    所以這條壞掉的力看起來完全正常,量級也對,只是不再是任何 `H` 的梯度。

    然後沿這條壞軌跡量**正確的** `H`,要求它漂,且遠比正確力那條漂得多。

    這一條若失敗,讀法有兩種,都必須處理,不可放行:
    - 正確力那條也在漂 ⟹ 實作本來就漏了 `∂w/∂q`,兩條力其實是同一條;
    - 兩條都不漂 ⟹ 這個玩具體系對 INV-2 的違規不敏感,T2 的綠是安慰性的,
      要回去加大 `w` 對 `q` 的依賴(見 `test_w_dependence_on_q_is_strong_enough_to_matter`)。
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
    amp_bad = stats.oscillation_amplitude(H_bad)
    amp_good = stats.oscillation_amplitude(H_good)

    assert frac_good < DRIFT_TOL, (
        f"正確力也在漂({frac_good:.3g},{fit_good})—— 實作本身就漏了 ∂w/∂q,"
        "這條對照失去比較基準"
    )
    # 判據刻意用量級而非顯著性。實測 z:正確力 2.07,detach 2.52 —— `z` 在這裡
    # 幾乎沒有分辨力,而 drift_fraction 差 3500 倍。理由同動量那條:顯著性是
    # 篩檢統計量,值隨軌跡長度與自相關長度浮動,沒有尺度;而這條對照要問的是
    # 「T2 那兩個能量測試會不會抓到」,那就必須用它們自己的判據來問。
    assert frac_bad > 100.0 * DRIFT_TOL, (
        f"detach 掉 w 之後累積漂移只有 {frac_bad:.3g},未明顯超過 T2 的容差 "
        f"{DRIFT_TOL:.3g} —— test_no_secular_energy_drift 抓不到這個違規,"
        "本體系對 INV-2 不夠敏感,T2 的綠不可信"
    )
    assert frac_bad > 100.0 * max(frac_good, 1e-12), (
        f"detach 的漂移 {frac_bad:.3g} 沒有明顯高於正確力的 {frac_good:.3g}"
    )
    assert amp_bad > 10.0 * amp_good, (
        f"能量振幅 detach={amp_bad:.3g} vs 正確={amp_good:.3g} —— "
        "test_energy_error_is_second_order_in_dt 那條也抓不到,兩個能量測試同時失去分辨力"
    )
