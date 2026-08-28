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

from mgle import api, assign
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
    """行和精確為 1;列和**不**被釘死,只被 KL 軟錨向 `b`。

    行和由 row-softmax 閉式滿足,不是事後除法 —— 事後除法會讓 `H` 在支撐重建時
    因歸一化因子跳變(§4.4)。

    列和的斷言方向與平衡 OT **相反**:要求 `m` 明顯偏離 `b`。列被釘死正是本輪要修
    的缺陷(`m_I ≡ b_I` ⟹ `∂m/∂q ≡ 0` ⟹ 佔據度閘門空轉)。
    """
    n = toy.q0.shape[0]
    w = api.assignment_weights(model.assignment, toy.q0)
    assert w.shape == (n, toy.cg.M_max)
    assert float(jnp.max(jnp.abs(jnp.sum(w, axis=1) - 1.0))) < 1e-12

    m = api.cell_mass(w)
    b = model.assignment.b
    deviation = float(jnp.max(jnp.abs(m - b) / b))
    assert deviation > 0.1, (
        f"列和只偏離錨點 {deviation:.3e} —— 幾乎被釘死,等於退回平衡 OT。"
        f"查 τ_KL={model.assignment.tau_kl} 是否過大,或列更新是否寫成 α ← α - θ log(m/b)"
    )


def test_row_sum_identity_and_gauge_identity(toy, model):
    """`Σ_I m_I = N` 與 `Σ_I ∂m_I/∂q_j = 0`(逐 `j`)。

    後者是前者對 `q` 微分的直接結果,但值得單獨釘:它是 `F^(A)` 那項力的尺度為
    `spread_I(h'_I V_I)` 而非 `|h'V|` 的**前提**。前提沒了,`V_eff → V_eff + V_0`
    的常數移位會回到力裡,量級退回 `O(V_eff/m_c)`。

    前提會壞掉的具體途徑是支撐截斷(§4.4):截斷後行和變成 `1 - O(N_trunc·δ_w)`,
    缺額隨 `q` 變,規範自由度消失。本實作目前不做截斷,故此測試現在是恆真的 ——
    保留它,是為了截斷上線那天它會第一個紅。
    """
    n = toy.q0.shape[0]
    m = api.cell_mass(api.assignment_weights(model.assignment, toy.q0))
    assert abs(float(jnp.sum(m)) - n) < 1e-10

    jac = jax.jacfwd(lambda x: api.cell_mass(api.assignment_weights(model.assignment, x))
                     )(toy.q0)                      # (M, N, dim)
    gauge = jnp.sum(jac, axis=0)                     # Σ_I ∂m_I/∂q_j
    scale = float(jnp.max(jnp.abs(jac)))
    assert float(jnp.max(jnp.abs(gauge))) / scale < 1e-12, (
        f"Σ_I ∂m_I/∂q ≠ 0(相對 {float(jnp.max(jnp.abs(gauge)))/scale:.3e})—— "
        "行和不再對所有 q 精確為 1,F^(A) 的 spread 尺度論證失效"
    )


@pytest.mark.parametrize("case", ["reference", "piled", "perturbed"])
def test_fixed_point_residual_is_below_threshold(toy, model, case):
    """**顯式**斷言 `‖α + τ_b·(log m - log b)‖_∞ ≤ δ_fp`。

    這是主要守衛。實作裡另有一道 NaN 毒化,但那只能當第二道:NaN 會被下游的
    `where`、`nan_to_num` 吞掉,而「沒拋例外」的測試對 NaN 是綠的。

    未收斂的列更新沒有自曝形式 —— 前向 `w` 正常、行和正常、能量帳正常,它看起來
    只是一個比較軟的錨點,而梯度已經是別的分支的。
    """
    q = {"reference": toy.q0,
         "piled": jnp.zeros_like(toy.q0),
         "perturbed": toy.q0 + 0.5 * jax.random.normal(jax.random.key(9), toy.q0.shape),
         }[case]
    resid = float(api.assignment_fixed_point_residual(model.assignment, q))
    assert resid <= model.assignment.delta_fp, f"{case}: 殘差 {resid:.3e}"


def test_wrong_column_update_is_caught_by_the_residual(toy, model):
    """**陰性對照**:錯誤的列更新 `α ← α - θ·log(m/b)` 必須被殘差抓到。

    該式的不動點是 `m = b` —— 那是平衡 OT,亦即本輪要修的缺陷本身,而 `τ_b` 被降級
    成阻尼係數。它收斂得又快又乾淨,前向 `w` 完全正常。少了這條對照,
    上面那個殘差斷言可能只是在量「有沒有收斂」,而不是在量「收斂到哪個分支」。

    殘差公式在此**由測試獨立寫出**,不從實作 import —— 否則兩邊同時寫錯會一起通過。
    """
    a = model.assignment
    cost = a.cost_fn(toy.q0)
    log_b = jnp.log(a.b)
    tau_b = a.tau_kl / a.epsilon                       # logit 單位的內部量
    theta = min(0.5, a.epsilon / (a.epsilon + tau_b))

    alpha = jnp.zeros(cost.shape[1], cost.dtype)
    for _ in range(4000):                                    # 錯誤更新
        alpha = alpha - theta * (assign.log_cell_mass(cost, a.epsilon, alpha) - log_b)

    m_wrong = jnp.exp(assign.log_cell_mass(cost, a.epsilon, alpha))
    assert float(jnp.max(jnp.abs(m_wrong - a.b) / a.b)) < 1e-6, (
        "錯誤更新竟然沒有收斂到 m = b,這條對照的前提不成立"
    )
    resid = float(jnp.max(jnp.abs(alpha + tau_b * (jnp.log(m_wrong) - log_b))))
    assert resid > a.delta_fp * 1e3, (
        f"錯誤更新的殘差只有 {resid:.3e},未明顯超過 δ_fp={a.delta_fp:g} —— "
        "殘差斷言分辨不出分支,失去意義"
    )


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


def test_cell_masses_are_not_pinned_and_respond_to_q(toy, model):
    """**非空洞性前置檢查**:`‖∂m/∂q‖` 的相對量級必須 `> 1e-3`。

    與上一條 `test_w_dependence_on_q_is_strong_enough_to_matter` 同一性質、同一位置:
    若 `m` 不隨 `q` 變,`h(m_I)` 只是常數乘子,INV-8 的整套佔據度機制空轉,
    而本層所有測試照樣全綠 —— 缺的正是這條斷言,列邊際缺陷才通過了 T2。

    **此測試是反轉來的,不是新增的。** 它先前叫
    `test_balanced_marginals_pin_every_cell_mass`,斷言的是相反的事:平衡 Sinkhorn
    釘死列邊際 ⟹ `m_I ≡ N/M_max`,與構型無關。當時寫它是為了把一個**尚未決議**的
    架構事實釘住,並明說「架構改成不平衡 OT 的那天它會紅,那正是它的用途:逼一次
    回頭檢視,而不是讓 INV-8 靜靜地繼續是死碼」。那天到了,所以反轉而非刪除 ——
    保留同一條測試的沿革,`git blame` 才追得到當初為什麼加它。

    實測(`τ_b = 1.0`、均勻 `b`):相對量級 3.95e-2;平衡 OT 是 ~1e-15。
    """
    q = toy.q0
    d = jax.random.normal(jax.random.key(11), q.shape)
    d = d / jnp.linalg.norm(d)
    m, dm = jax.jvp(lambda x: api.cell_mass(api.assignment_weights(model.assignment, x)),
                    (q,), (d,))
    rel = float(jnp.linalg.norm(dm)) / float(jnp.linalg.norm(m))
    assert rel > 1e-3, (
        f"∂m/∂q 的相對量級只有 {rel:.3e} —— 佔據度閘門空轉,INV-8 沒有作用對象,"
        f"而本層測試會照樣全綠。查 τ_KL={model.assignment.tau_kl} 是否過大"
    )

    # 切向量非零還不夠:質量分佈本身也必須隨構型移動。
    piled = api.cell_mass(api.assignment_weights(model.assignment, jnp.zeros_like(q)))
    assert float(jnp.max(jnp.abs(piled - m))) > 0.1 * float(jnp.mean(m)), (
        f"把全部粒子堆到同一點,m_I 幾乎不動:{np.asarray(piled)} vs {np.asarray(m)}"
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
    """能量誤差 `O(Δt²)`。陽性證據,與下面的斜率檢定互補。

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
    """久期漂移 —— INV-2 違規的招牌症狀就是能量**單調**漂移。"""
    fit = stats.hac_slope(long_run.t, long_run.energy)
    frac = stats.drift_fraction(fit, long_run.t, toy.energy_scale)
    assert frac < DRIFT_TOL, f"累積漂移 {frac:.3g} 超過 {DRIFT_TOL}: {fit}"
    assert not fit.significant, f"{fit};累積漂移 {frac:.3g}"

# ---------------------------------------------------------------- 動量

EPS_SCAN = (2.0, 1.0, 0.5)


def _model_with_eps(toy, scale: float):
    # ε_reg 已是推導量,無此欄位;掃描要走 gamma_reg —— 兩者嚴格成正比
    # (ε_reg = max(γ·m(δ_c), ε_floor)),故 scale 的語意不變。
    cg = dataclasses.replace(toy.cg, gamma_reg=toy.cg.gamma_reg * scale)
    return dataclasses.replace(systems.make_dynamic_model(toy, g=0.0), cg=cg)


def test_momentum_breaking_appears_and_scales_with_eps_reg(toy, state0):
    """`ε_reg` 的平移破缺**首次成為可觀測量**,並在此驗它的量級。

    **這條測試是反轉來的,不是更新。** 它先前斷言的是「動量在任何 `ε_reg` 下都精確
    守恆」—— 那不是好性質,是**遮蔽**:平衡 OT 使所有 `m_I` 相等,於是
    `Q_I → Q_I + c·m_I/(m_I+ε_reg)` 對每個 `I` 移動同一個量,只依賴相對位置的
    `V_eff` 精確不變,`O(ε_reg/m_c)` 的破缺根本不出現。同理 §9.1 的動量漂移診斷與
    T5 的斜率判據,在列邊際修正之前全是恆真的。

    列 KL 軟錨定使 `m_I` 分散(實測離散度 131%,凍結 `w` 是 17%),破缺於是現形。
    三條斷言:

    1. `ε_reg → 0` 時仍回到機器精度 —— 破缺的唯一來源是 `ε_reg`,不是別處;
    2. `|Σ_i F_i| ∝ ε_reg` —— 歸因,持續注入型 bug 不會隨 `ε_reg → 0` 消失;
    3. `|Σ_i F_i|/|F| < ε_reg/m_c` —— **§11-5 那條量級斷言的首次實測**。
       至今它只有推導。前置因子依體系而定(本體系 0.0084),故這是上界檢查,
       不是預測值檢查。

    **殘餘的 0.25% 是二階項,不是雜訊。** `|ΣF|/ε_reg` 隨 `ε_reg` 遞減而**單調**
    收斂:0.289299 → 0.289693 → 0.289886 → 0.289981 → 0.290029。純雜訊不會單調。
    擬合 `|ΣF|/ε_reg = c₁ + c₂·ε_reg` 得 `c₁ = 0.290079`、`c₂ = -0.0487`,線性殘差
    3.3e-6(相對 1.1e-5)—— 亦即偏離線性的**方式**正是
    `|ΣF| = c₁·ε_reg + c₂·ε_reg² + …` 的下一階。這比「16 倍範圍內離散度 0.25%」
    是更強的確認:不只量級對,連偏離的函數形式都對。下面 5% 的容差是給 `c₂`
    留的餘裕,不是雜訊帶。
    """
    f0 = api.forces(state0, _model_with_eps(toy, 0.0))
    residual0 = float(jnp.linalg.norm(jnp.sum(f0, axis=0)))
    scale0 = float(jnp.linalg.norm(f0))
    assert residual0 / scale0 < 1e-13, (
        f"ε_reg=0 時殘餘總力仍有 {residual0:.3e} —— 有一個與 ε_reg 無關的動量來源。"
        "依序查:cost 是否只依賴相對位置、V_eff 是否只依賴相對位置、"
        "隱式微分是否漏了 (I - ∂R/∂α)^{-1}"
    )

    ratios, bounds = [], []
    for sc in EPS_SCAN:
        model = _model_with_eps(toy, sc)
        f = api.forces(state0, model)
        tot = float(jnp.linalg.norm(jnp.sum(f, axis=0)))
        ratios.append(tot / model.cg.eps_reg)
        bounds.append((tot / float(jnp.linalg.norm(f))) / (model.cg.eps_reg / model.cg.m_c))
    ratios = np.array(ratios)
    spread = float(np.ptp(ratios) / ratios.mean())
    assert spread < 0.05, f"|ΣF|/ε_reg 不是常數(離散度 {spread:.3f}):{ratios}"

    bounds = np.array(bounds)
    assert bounds.max() < 1.0, (
        f"相對破缺超出 §11-5 的 O(ε_reg/m_c) 上界:{bounds}(前置因子應 < 1)"
    )


@pytest.mark.slow
def test_momentum_drift_scales_linearly_with_eps_reg(toy, state0, key):
    """軌跡層的同一條歸因。與 T1 同形,但在列邊際修正之前這裡是恆真的。"""
    n = int(round(40.0 / DT_LONG))
    ratios = []
    for sc in EPS_SCAN:
        model = _model_with_eps(toy, sc)
        traj = systems.run_trajectory(model, state0, DT_LONG, n, key, stride=5)
        slope = np.array([stats.hac_slope(traj.t, traj.momentum[:, a]).slope
                          for a in range(traj.momentum.shape[1])])
        ratios.append(float(np.linalg.norm(slope)) / model.cg.eps_reg)
    ratios = np.array(ratios)
    spread = float(np.ptp(ratios) / ratios.mean())
    assert spread < 0.10, f"|斜率|/ε_reg 不是常數(離散度 {spread:.3f}):{ratios}"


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
