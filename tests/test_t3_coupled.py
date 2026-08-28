"""T3 —— 固定 `g > 0`:**耦合確實在把能量泵向 `k_BT`,且不過衝**(§10 T3)。

驗收標準的名稱在本層落地時改過:原本寫「定態溫度 = 目標溫度」,而那描述的是一件在
合理時間內不會發生的事(見 `test_coupling_warms_the_coarse_modes_toward_kT`)。
標題留著會讓人以為溫度已經驗過了 —— §15.14 那個形狀的標題層變體。

**能量守恆在這一層失效**,那是 INV-6 存在的整個理由。驗收改成定態統計,而統計判準
的分辨力已在 calibration 層量過 —— 沒有那一步,這裡的每個「通過」都無從判斷是實作對
還是判準沒有內容。

三條驗收的地位不同,不要當成三個平等的檢查:

| 驗收 | 現在的地位 |
|---|---|
| `Cov(s_I) = P` 對時變 `γ` | **本層唯一的強判準**,有解析基準且立即成立 |
| `γ` 確實隨軌跡變 | 前置條件 —— 它若不成立,上面那條退化成固定 `γ` 的測試 |
| 定態溫度 = `k_BT` | **只能驗方向,不能驗數值** —— 理由見該測試 |
"""

from __future__ import annotations

import numpy as np
import pytest

from mgle import api, gle as _gle
from mgle.integrator import coupling_gamma, o_step_operator, port_metric
from testkit import stats, systems

pytestmark = pytest.mark.t3

DT = 0.005
N_STEPS = 40_000
N_BURN = 4_000
G_FIXED = 0.3
BAND_DISTANCE = 3.0      # T2b 的幾何拋棄構型:一個單元真的落在過渡帶內


def _trajectory(toy, g, n=N_STEPS, burn=N_BURN, seed=0):
    """跑一條軌跡,記 `s`、粗粒溫度 `T_u`、細粒溫度 `T_f`、`γ`。"""
    import jax
    import jax.numpy as jnp

    model = systems.make_t2b_model(toy, BAND_DISTANCE, g=g)
    key = jax.random.key(seed)
    st = systems.initial_state(toy, key)

    def step(carry, _):
        s, k = carry
        k, sub = jax.random.split(k)
        s = api.baoab_step(s, model, DT, sub)
        t_f, t_u = systems.kinetic_temperatures(s, model)
        return (s, k), (s.s, t_u, t_f, coupling_gamma(s, model))

    _, out = jax.lax.scan(step, (st, key), None, length=n + burn)
    return tuple(np.asarray(o)[burn:] for o in out)


@pytest.fixture(scope="module")
def coupled(toy):
    return _trajectory(toy, G_FIXED)


@pytest.fixture(scope="module")
def uncoupled_control(toy):
    """同一初態、同一 key,只有 `g = 0` —— 恆溫器的陰性對照。"""
    return _trajectory(toy, 0.0)


# ---------------------------------------------------------------- 前置條件

@pytest.mark.slow
def test_gamma_actually_varies_along_the_trajectory(coupled):
    """前置:`γ` 必須真的在動,否則下面那條退化成固定 `γ` 的測試。

    **「固定 `g`」不等於「固定 `γ`」** —— `γ_I = √(g·h(m_I))` 而 `h` 隨 `q` 變。T3 因此
    已經是**狀態相關耦合**,INV-4 的逐點抵消論證在這裡第一次真正受力。

    這條寫成前置條件而不是註解,因為它是可以靜默失效的那一類:換一個構型讓所有單元
    都飽和(`h ≈ 1`),`γ` 就成了常數,`Cov(s_I) = P` 照樣綠 —— 而它驗的東西少了一半。
    T2b 的 `D = 3` 幾何拋棄構型是現成的素材,那裡真的有一個單元在過渡帶內。
    """
    _, _, _, gamma = coupled
    ratio = float(gamma.max() / gamma.min())
    per_slot_std = gamma.std(axis=0)
    assert ratio > 5.0, (
        f"γ 的動態範圍只有 {ratio:.2f} 倍 —— 構型裡沒有單元真的穿過過渡帶,"
        "本檔的耦合測試退化成固定 γ")
    assert float(per_slot_std.max()) > 0.02, (
        f"γ 逐 slot 的時間變異最大只有 {per_slot_std.max():.4f} —— "
        "空間上有差異但時間上不動,狀態相關耦合仍未受力")


# ---------------------------------------------------------------- 強判準

@pytest.mark.slow
def test_slot_covariance_is_P_under_time_varying_gamma(toy, coupled):
    """`Cov(s_I) = P`,**在 `γ` 沿軌跡大幅變動時仍然成立**。

    §6.2 的聯合 Lyapunov 解是對**固定** `γ` 的定態。時變 `γ` 需要額外理由,而理由比
    「對每個固定 `γ` 都成立」更強:`(s,s)` 塊的化簡

        I ⊗ (A P + P Aᵀ + Σ Σᵀ) = 0

    **完全不含 `γ`**,所以 `P` 是 `s` 邊際分佈的不變測度,與 `γ(t)` 怎麼變無關。
    這條測試是那個推論的實測確認 —— 若不成立,那是 Van Loan 回投的實作問題,
    而且會是 T3 唯一真正的新失敗模式。

    **兩個量並列,不是主從**(§10 T3):`θ̂` 只是 `Ĉ` 的跡,盲區 `d_s(d_s+1)/2 - 1 = 5`
    維。把誤差塞進 `K` 的實作偏差天然落在盲區裡,只驗溫度比會全部漏掉。

    容差來自 calibration 層量出的分辨下限:`std(θ̂) ≈ √(2/(n_eff·d_s))`,
    `n_eff ≈ T/τ_M`。本軌跡 `T = 200`、`τ_M = 0.0305` ⟹ 每 slot 約 6560 個獨立樣本,
    pooled 約 39000 ⟹ `std ≈ 0.006`(pooled)、`0.014`(逐 slot)。門檻取其約四倍。
    """
    s_traj, _, _, _ = coupled
    P = np.asarray(_gle.stationary_covariance(toy.gle, toy.cg.kT))
    pooled = s_traj.reshape(-1, s_traj.shape[-1])

    theta = stats.equipartition_ratio(pooled, P)
    struct = stats.whitened_covariance_deviation(pooled, P)
    assert abs(theta - 1.0) < 0.03, f"pooled θ̂ = {theta:.4f}"
    assert struct < 0.02, f"pooled 白化協方差偏離 = {struct:.4f}"

    for I in range(s_traj.shape[1]):
        t_I = stats.equipartition_ratio(s_traj[:, I], P)
        s_I = stats.whitened_covariance_deviation(s_traj[:, I], P)
        assert abs(t_I - 1.0) < 0.06, f"slot {I}: θ̂ = {t_I:.4f}"
        assert s_I < 0.06, f"slot {I}: 白化協方差偏離 = {s_I:.4f}"


# ---------------------------------------------------------------- 只驗方向

@pytest.mark.slow
def test_coupling_warms_the_coarse_modes_toward_kT(coupled, uncoupled_control):
    """恆溫器**方向**正確 —— 這一條刻意不驗數值,理由要寫清楚。

    §10 T3 寫的是「定態溫度 = 目標溫度」。實測發現那不是本層可達到的驗收:

    **GLE 只恆溫粗粒投影,不恆溫整個體系。** `γ` 只作用在 `range(β)` 上,細粒的內部
    模完全沒有噪聲也沒有阻尼,只能經 `V_fine` 與粗粒模交換能量。

    **慢的不是那個交換 —— 那個很快(`τ_eq ≈ 5–10`,見下一條測試)。慢的是恆溫器本身**:
    它要經 15 個粗粒自由度把 69 個自由度加熱到 `k_BT`,時標由 `g` 與 `γ` 決定
    (§14.1 的 `τ_therm`)。實測本軌跡(200 時間單位)`T_u/k_BT` 由 0.826 爬到 0.934、
    `T_f/k_BT` 由 0.803 爬到 0.833 —— 方向對,遠未到達。

    > 陰性對照同一窗口只有 `+0.015`(哈密頓系統,無熱庫),耦合則 `+0.107`。

    > **所以「定態溫度 = k_BT」在這裡是一個關於平衡態的斷言,而測試量到的是弛豫中的
    > 瞬態。** 把它寫成數值判準,得到的要嘛是一個必然失敗的測試,要嘛是一個把容差放到
    > 沒有內容的測試(§15.14)。改驗方向,並附陰性對照。

    陰性對照是同一初態、同一 key 的 `g = 0` 軌跡:哈密頓系統,`T_u` 無趨勢。
    """
    _, tu_on, tf_on, _ = coupled
    _, tu_off, tf_off, _ = uncoupled_control
    half = len(tu_on) // 2

    rise_on = float(tu_on[half:].mean() - tu_on[:half].mean())
    rise_off = float(tu_off[half:].mean() - tu_off[:half].mean())
    assert rise_on > 0.05, (
        f"耦合開啟後粗粒溫度未上升(Δ = {rise_on:+.4f})—— 恆溫器沒有在作用")
    assert rise_on > rise_off + 0.05, (
        f"耦合與陰性對照的升溫無法區分:on {rise_on:+.4f} vs off {rise_off:+.4f}")
    assert float(tu_on.mean()) < 1.2, (
        f"粗粒溫度 {tu_on.mean():.3f} 已超過 k_BT 甚多 —— 過衝表示 FDT 補噪過量,"
        "不是弛豫未完成")

    # 細粒側跟著升,證明能量確實經 V_fine 傳出去而不是只堆在粗粒投影裡
    assert float(tf_on[half:].mean() - tf_on[:half].mean()) > 0.0, (
        "細粒溫度未跟隨上升 —— 能量堆在粗粒投影裡,端口回投可能寫錯")


@pytest.mark.slow
def test_g_zero_path_is_untouched_by_the_coupled_branch(toy, key):
    """`g ≡ 0` 仍走定態公式,且與耦合分支**逐位**無關(§6.2 的靜態分派)。

    這條守的是「接上耦合時最可能動到的那條路徑」。T1 的
    `test_qp_is_independent_of_s_and_noise_at_g_zero` 從 `(q,p)` 那側守同一件事,
    這裡從 `s` 那側再守一次:`g = 0.0`(Python float)必須逐位等於接耦合之前的行為,
    而那由 `o_step_operator` 的定態公式決定,不含任何 `expm(2n×2n)` 的舍入。
    """
    import jax.numpy as jnp

    model = systems.make_frozen_model(toy, g=0.0)
    st = systems.initial_state(toy, key)
    out = api.baoab_step(st, model, DT, key)

    expA, chol = o_step_operator(model.gle, model.cg.kT, DT)
    import jax
    expected_s = st.s @ expA.T + jax.random.normal(key, st.s.shape,
                                                   dtype=st.s.dtype) @ chol.T
    assert jnp.array_equal(out.s, expected_s), (
        "g = 0 的 s 更新已不是定態公式的逐位結果 —— 耦合分支滲進了 g = 0 的路徑")


@pytest.mark.slow
def test_fine_and_coarse_equipartition_at_g_zero(toy):
    """**`τ_eq` 存不存在** —— 問在「它是多少」之前。

    `V_fine` 的彈簧項在 `r ≈ r₀` 附近幾乎是簡諧的,而純簡諧系統的簡正模之間永遠不
    交換能量(`τ_eq = ∞`)。若本體系接近可積,`T_u/T_f` 的漸近值會**記得初始條件**,
    那時「`τ_eq` 是多少」這個問題本身沒有意義,單一指數擬合會給出隨初態變動的數。

    判定用同一總能量、不同**分配**的三組初態(粗粒分量乘 `a`,細粒分量配平),
    `g = 0` 恆能,看漸近比值是否一致。實測(600 時間單位,末三段平均):

    | `a` | 初態 | `T_u/T_f` |
    |---|---|---|
    | 0.3 | 冷粗粒 | 0.986 |
    | 1.0 | Maxwell | 1.002 |
    | 2.0 | 熱粗粒(粗粒佔全部動能的 90%)| 1.159 |

    **結論:均分成立,`τ_eq` 存在且快** —— `a = 2.0` 的比值在 `t ≲ 10` 內就從 1.75
    掉到 1.07,故 `τ_eq ≈ 5–10` 時間單位(約 1500 步)。極端初態留下約 15% 的殘差,
    600 時間單位內不再衰減;它落在「弱不完全均分」而非「接近可積」那一側,但**T4 不該
    從極端初態出發**。

    這條測試只驗標準初態,因為那是所有其他測試用的初態;三組掃描是一次性的判定,
    數字記在上面的表裡。
    """
    import jax
    import jax.numpy as jnp

    model = systems.make_t2b_model(toy, BAND_DISTANCE, g=0.0)
    key = jax.random.key(1)
    st = systems.initial_state(toy, jax.random.key(0))

    def step(carry, _):
        s, k = carry
        k, sub = jax.random.split(k)
        s = api.baoab_step(s, model, DT, sub)
        return (s, k), systems.kinetic_temperatures(s, model)

    n = 24_000                                        # 120 時間單位 ≫ τ_eq
    _, (t_f, t_u) = jax.lax.scan(step, (st, key), None, length=n)
    t_f, t_u = np.asarray(t_f), np.asarray(t_u)
    ratio = float(t_u[n // 4:].mean() / t_f[n // 4:].mean())
    assert abs(ratio - 1.0) < 0.08, (
        f"T_u/T_f = {ratio:.4f} —— 粗粒投影與細粒內部模沒有均分。"
        "T4 的 κ 估計要求殘差力自相關在定態上量,不均分意味著『定態』是初始條件的函數")


@pytest.mark.slow
def test_kappa_rises_with_temperature(toy):
    """`dκ/dT > 0` —— §7.4b 那條慢迴路是**正反饋**,這條把符號釘住。

    迴路是 `g ↑ → 升溫 → τ_c 短 → κ ↑ → g(κ) ↑`,時標 `τ_therm ≳ 600`,比 `τ_M` 大
    四個數量級,**INV-7 的 EMA 對它無效**(`τ_g ≈ 0.3` 在 600 的尺度上等於沒有平滑)。

    符號若是負的,整段分析要重寫;所以它是個前提,不是觀察。實測(`g = 0`,縮放初始
    動量改變溫度,量粗粒速度自相關):

    | `T_f/k_BT` | `τ_c` | `κ` |
    |---|---|---|
    | 0.535 | 0.2995 | 0.1019 |
    | 0.781 | 0.2859 | 0.1067 |
    | 1.230 | 0.2604 | 0.1171 |
    | 1.893 | 0.2244 | 0.1359 |

    `d(log κ)/d(log T) = +0.227`。**迴路自我限制,條件是 FDT 成立** —— 聯合定態與 `γ`
    無關(§6.2),故 `T* = k_BT` 不隨 `g` 移動,正反饋只加速趨近。破壞它的是**只縮放
    一側**(摩擦或噪聲其一);共同縮放保住 FDT、也保住 `T*` 與 `g` 無關,它壞的是
    INV-4 的另一層(乘性噪聲的偽漂移)。兩層失效、兩種違反,不是一對一(§7.4b)。

    本測試只取兩個溫度,四點掃描的數字記在上表;要的是**符號**與大致斜率。
    """
    import jax
    import jax.numpy as jnp

    model = systems.make_t2b_model(toy, BAND_DISTANCE, g=0.0)
    st0 = systems.initial_state(toy, jax.random.key(0))
    A = np.asarray(_gle.drift_matrix(toy.gle))
    tau_M = 1.0 / np.min(np.abs(np.linalg.eigvals(A).real))

    def tau_c(scale, n=20_000, burn=2_000):
        st = api.State(q=st0.q, p=scale * st0.p, s=st0.s)
        key = jax.random.key(1)

        def step(carry, _):
            s, k = carry
            k, sub = jax.random.split(k)
            s = api.baoab_step(s, model, DT, sub)
            beta, G = port_metric(s, model)
            t_f, _ = systems.kinetic_temperatures(s, model)
            return (s, k), ((beta / model.masses[:, None]).T @ s.p, t_f)

        _, (u, t_f) = jax.lax.scan(step, (st, key), None, length=n + burn)
        u = np.asarray(u)[burn:].reshape(n, -1)
        u = u - u.mean(axis=0)
        c0 = (u * u).sum(axis=1).mean()
        acf = np.array([(u[:n - l] * u[l:]).sum(axis=1).mean() / c0
                        for l in range(0, 4000, 5)])
        cut = int(np.argmax(acf < 0)) if np.any(acf < 0) else len(acf)
        return float(np.sum(acf[:cut]) * 5 * DT), float(np.asarray(t_f)[burn:].mean())

    tc_cold, t_cold = tau_c(0.7)
    tc_hot, t_hot = tau_c(1.8)
    k_cold, k_hot = tau_M / tc_cold, tau_M / tc_hot

    assert t_hot > 2.0 * t_cold, f"兩個溫度太接近:{t_cold:.3f} vs {t_hot:.3f}"
    assert k_hot > k_cold, (
        f"κ 未隨溫度上升(冷 {k_cold:.4f} → 熱 {k_hot:.4f})—— §7.4b 那條迴路的"
        "符號論證失效,整段分析要重寫,不要放寬本測試")
    slope = np.log(k_hot / k_cold) / np.log(t_hot / t_cold)
    assert 0.1 < slope < 0.5, f"d(log κ)/d(log T) = {slope:.3f},與記錄的 +0.227 不符"
