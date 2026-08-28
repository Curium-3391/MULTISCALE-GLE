"""T3 —— 固定 `g > 0`:**耦合確實在把能量泵向 `k_BT`,且不過衝**(§10 T3)。

**「溫度被泵向 `k_BT`」目前沒有證據,相關斷言已移除。** 先前有一條測試斷言耦合軌跡
比 `g = 0` 對照升溫更多(`+0.107` 對 `+0.015`),它跑在 `Δt = 0.005`;在收斂的
`Δt = 0.0025` 上,耦合 `+0.027`、對照 `+0.066`,**符號翻轉**,兩者都落在窗口雜訊裡。
那條測試是假陽性,已刪。詳見 §10 T3 與 §15.15。

留下的是「不得過衝超過 `k_BT`」—— 它有支持,也是 §7.4b 那條迴路的守衛。但要記得
**沒有過衝不等於升溫已被觀測到**。

**能量守恆在這一層失效**,那是 INV-6 存在的整個理由。驗收改成定態統計,而統計判準
的分辨力已在 calibration 層量過 —— 沒有那一步,這裡的每個「通過」都無從判斷是實作對
還是判準沒有內容。

三條驗收的地位不同,不要當成三個平等的檢查:

| 驗收 | 現在的地位 |
|---|---|
| `Cov(s_I) = P` 對時變 `γ` | **本層唯一的強判準**,有解析基準,且已驗明對 `Δt` 不敏感 |
| `γ` 確實隨軌跡變 | 前置條件 —— 它若不成立,上面那條退化成固定 `γ` 的測試 |
| `g > 0` 需要更細的 `Δt` | **可重現的實測要求**,見 `test_g_positive_needs_a_finer_step_than_T1_T2` |
| 溫度被泵向 `k_BT` | **未建立,已移除斷言** —— 見下
"""

from __future__ import annotations

import numpy as np
import pytest

from mgle import api, gle as _gle
from mgle.integrator import coupling_gamma, o_step_operator, port_metric
from testkit import stats, systems

pytestmark = pytest.mark.t3

# **`Δt = 0.005` 在 `g > 0` 下不可用**,見 `test_g_positive_needs_a_finer_step`。
# T1/T2 的窗口是照 `V_fine` 的剛度選的,而 `g ≡ 0` 時 O 步對 `(q,p)` 是嚴格恆等映射,
# 耦合的分裂誤差根本不存在(§14.2 的「來源二」)。`γ ~ 0.5` 之後它就吃掉餘量:
# 同一段物理時間,`Δt = 0.005` 把 `T_f` 撐高約 0.04、`T_u` 撐高約 0.10。
DT = systems.DT_G_POSITIVE
N_STEPS = 80_000          # 200 時間單位。**不可再短** —— 過渡帶穿越是稀有事件,
                          # 120 單位的窗口只抓到 2.9 倍的 γ 動態範圍,200 單位抓到 45 倍
N_BURN = 8_000

# `g ≡ 0` 的兩條(均分判定、κ 對溫度)沿用 T1/T2 的步長:那條路徑的 O 步對 `(q,p)`
# 是嚴格恆等映射,**耦合的分裂誤差不存在**,收緊 `Δt` 只是白付一倍時間。
DT_G_ZERO = systems.DT_G_ZERO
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
def test_coarse_temperature_does_not_overshoot_kT(coupled):
    """不得過衝超過 `k_BT` —— 這是先前那條升溫測試裡**唯一有支持**的斷言,故單獨留下。

    它原本是為「FDT 補噪過量」寫的,而 §7.4b 之後它同時守著那條慢迴路:過衝正是
    「`T*` 依賴 `g`」的觀測形式,而 `T*` 與 `g` 無關靠的是 FDT 成立(§6.2)。

    > **沒有過衝不等於升溫已被觀測到。** 同一條測試先前還斷言「耦合升溫多於 `g = 0`
    > 對照」,那條在收斂的 `Δt` 上符號翻轉,已刪(§15.15)。留下的這條只說溫度沒有
    > 跑到 `k_BT` 之上,它不是「恆溫器在作用」的證據。
    """
    _, t_u, t_f, _ = coupled
    assert float(t_u.mean()) < 1.2, (
        f"粗粒溫度 {t_u.mean():.3f} 已超過 k_BT 甚多 —— 過衝表示 FDT 補噪過量,"
        "或 `T*` 依賴 `g`(§7.4b)")
    assert float(t_f.mean()) < 1.2, f"細粒溫度 {t_f.mean():.3f} 過衝"


@pytest.mark.slow
def test_g_positive_needs_a_finer_step_than_T1_T2(toy):
    """`g > 0` 的可用步長是 `Δt ≤ 0.0025`,不是 T1/T2 校準出來的 0.005。

    **這條是本層唯一從那次假陽性裡活下來的東西,所以它被釘成斷言。**

    T1/T2 的步長窗口照 `V_fine` 的剛度選,而 `g ≡ 0` 時 O 步對 `(q,p)` 是**嚴格**恆等
    映射 —— 耦合的分裂誤差不存在。`γ` 一大它就出現,而且**只出現在耦合那一條**:
    `g = 0` 的對照走另一條路徑,完全沒有這個誤差。**偏差因此不對稱,不會在對照相減時
    抵消**,這正是先前那條升溫測試失效的機制。

    實測(固定物理時間 200 單位,後半段平均):

    | `g` | `Δt` | `T_f` | `T_u` |
    |---|---|---|---|
    | 0.3 | 0.005 | 0.827 | 0.909 |
    | 0.3 | 0.0025 | 0.783 | 0.828 |
    | 0.3 | 0.00125 | 0.791 | 0.779 |
    | 0.9 | 0.005 | 0.819 | 0.918 |
    | 0.9 | 0.0025 | 0.785 | 0.792 |
    | 0.9 | 0.00125 | 0.788 | 0.810 |

    後兩個步長彼此一致,`0.005` 兩個 `g` 都偏高。**偏差不是大 `g` 專屬的。**
    """
    import jax
    import jax.numpy as jnp

    def mean_temps(dt, t_end=100.0, t_burn=10.0):
        model = systems.make_t2b_model(toy, BAND_DISTANCE, g=G_FIXED)
        st = systems.initial_state(toy, jax.random.key(0))

        def step(carry, _):
            c, k = carry
            k, sub = jax.random.split(k)
            c = api.baoab_step(c, model, dt, sub)
            return (c, k), systems.kinetic_temperatures(c, model)

        nb = int(round(t_burn / dt))
        _, (t_f, t_u) = jax.lax.scan(step, (st, jax.random.key(0)), None,
                                     length=int(round(t_end / dt)) + nb)
        return float(np.asarray(t_f)[nb:].mean()), float(np.asarray(t_u)[nb:].mean())

    coarse_f, _ = mean_temps(0.005, t_end=150.0)
    fine_f, _ = mean_temps(0.0025, t_end=150.0)

    # **偏差隨時間累積,不是固定偏移** —— 實測 100 單位差 0.014、200 單位差 0.044。
    # 那表示粗步長在 `g > 0` 下持續**注入**能量,不只是把不動點挪一點;門檻因此要
    # 連同窗口長度一起讀,縮短窗口會讓這條測試失去分辨力(120 單位那版就是這樣紅的)。
    assert coarse_f - fine_f > 0.015, (
        f"`Δt = 0.005` 與 `0.0025` 的 T_f 只差 {coarse_f - fine_f:+.4f}(150 時間單位)"
        " —— 若真的收斂了,本層的步長要求與那段修訂記錄都要重寫,不要放寬本測試")
    assert DT <= systems.DT_G_POSITIVE, f"本層的 DT = {DT},超過收斂步長"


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
        s = api.baoab_step(s, model, DT_G_ZERO, sub)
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
            s = api.baoab_step(s, model, DT_G_ZERO, sub)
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
        return (float(np.sum(acf[:cut]) * 5 * DT_G_ZERO),
                float(np.asarray(t_f)[burn:].mean()))

    tc_cold, t_cold = tau_c(0.7)
    tc_hot, t_hot = tau_c(1.8)
    k_cold, k_hot = tau_M / tc_cold, tau_M / tc_hot

    assert t_hot > 2.0 * t_cold, f"兩個溫度太接近:{t_cold:.3f} vs {t_hot:.3f}"
    assert k_hot > k_cold, (
        f"κ 未隨溫度上升(冷 {k_cold:.4f} → 熱 {k_hot:.4f})—— §7.4b 那條迴路的"
        "符號論證失效,整段分析要重寫,不要放寬本測試")
    slope = np.log(k_hot / k_cold) / np.log(t_hot / t_cold)
    assert 0.1 < slope < 0.5, f"d(log κ)/d(log T) = {slope:.3f},與記錄的 +0.227 不符"
