"""T0 —— 所有測試共用的前置條件(§10)。

`s` 必須從定態協方差**精確採樣**。若從零或任意值起跑,自由 OU 需約 `1/λ_min(A)`
才弛豫到定態,此期間任何協方差自檢都會看到偏離 —— 而「實測協方差偏離」同時也是
耦合項實作錯誤的症狀,兩者無法區分,且恰好落在 INV-7/INV-8 那個「無自暴露形式」
的類別裡。精確採樣把這個混淆源頭掐掉。

`g = 0` 時 `s` 與 `(q,p)` 完全解耦,故 T1/T2 表面上用不到這一層。仍排在最前面,
因為 T1/T2 的共用 fixture 就是照 T0 的規矩建初態的 —— 採樣器錯了,後面每一層
的初態都錯,而症狀要到 T3 才顯形。
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mgle import api
from testkit import systems

pytestmark = pytest.mark.t0


def test_stationary_covariance_solves_lyapunov(toy):
    """`A P + P Aᵀ = -Σ Σᵀ`。這是 `P` 的定義,不是它的性質。"""
    A = api.gle_drift_matrix(toy.gle)
    Sigma = api.gle_diffusion_matrix(toy.gle, toy.cg.kT)
    P = api.stationary_covariance(toy.gle, toy.cg.kT)
    residual = A @ P + P @ A.T + Sigma @ Sigma.T
    scale = float(jnp.linalg.norm(Sigma @ Sigma.T))
    assert float(jnp.linalg.norm(residual)) < 1e-10 * scale, residual


def test_stationary_covariance_is_kT_identity(toy):
    """`P = kT · I` —— INV-3 的參數化逼出來的,不是外加的。

    由 `A + Aᵀ = -2 L Lᵀ`(`K` 反對稱,抵消)與 `Σ Σᵀ = 2 kT L Lᵀ`,Lyapunov 方程
    的解只能是 `kT · I`。這條一旦不成立,唯一可能是 `Σ` 被當成獨立參數學了 ——
    INV-3 明列的**唯一逃逸口**。

    > 記號見 §5.3「記號約定」:`P ≡ ⟨ssᵀ⟩ = k_BT·I`。spec 初稿曾在 §2.1、§10 寫作
    > `N(0, k_BT P)`,與 `P = k_BT·I` 並存會得出 `(k_BT)²I`,已全文統一為 `P`。
    > 本測試斷言的是 Lyapunov 一致性(FDT 真正掛著的那一項),故不依賴記號選擇。
    """
    P = api.stationary_covariance(toy.gle, toy.cg.kT)
    d_s = toy.gle.L.shape[0]
    expected = toy.cg.kT * jnp.eye(d_s)
    assert float(jnp.max(jnp.abs(P - expected))) < 1e-10 * toy.cg.kT, P


def test_sample_s_matches_stationary_covariance(toy, key):
    """實測協方差 = `P`。樣本量給到 2 萬,容差按 `√(2/n)` 的抽樣誤差訂。"""
    d_s = toy.gle.L.shape[0]
    n = 20_000
    s = api.sample_s(key, toy.gle, toy.cg, (n, d_s))
    assert s.shape == (n, d_s)

    emp = np.asarray(jnp.einsum("ni,nj->ij", s, s) / n)
    P = np.asarray(api.stationary_covariance(toy.gle, toy.cg.kT))
    tol = 6.0 * np.sqrt(2.0 / n) * float(np.max(np.abs(P)))   # ~6σ
    assert np.max(np.abs(emp - P)) < tol, f"emp=\n{emp}\nP=\n{P}"

    mean = np.asarray(jnp.mean(s, axis=0))
    assert np.max(np.abs(mean)) < 6.0 * np.sqrt(toy.cg.kT / n)


def test_sample_s_is_not_a_zero_start(toy, key):
    """把 T0 明文點名的失敗模式釘成斷言:採樣器不得回傳零或常數。"""
    d_s = toy.gle.L.shape[0]
    s = api.sample_s(key, toy.gle, toy.cg, (512, d_s))
    assert float(jnp.max(jnp.abs(s))) > 0.0, "s 全零 —— 正是 T0 禁止的起跑方式"
    assert float(jnp.min(jnp.std(s, axis=0))) > 0.1 * np.sqrt(toy.cg.kT)


def test_sample_s_is_deterministic_given_key(toy, key):
    """同 key 同結果 —— 否則失敗的 T1/T2 無法逐位重現。"""
    d_s = toy.gle.L.shape[0]
    a = api.sample_s(key, toy.gle, toy.cg, (64, d_s))
    b = api.sample_s(key, toy.gle, toy.cg, (64, d_s))
    assert np.array_equal(np.asarray(a), np.asarray(b))
    c = api.sample_s(jax.random.split(key)[0], toy.gle, toy.cg, (64, d_s))
    assert not np.array_equal(np.asarray(a), np.asarray(c))


def test_toy_system_has_timescale_separation(toy):
    """體系本身必須落在 spec 的有效區內:`κ = τ_M/τ_c ≪ 1`(§7.2)。

    **這條驗的是玩具體系,不是 mgle。** 但它必須在 T0,因為 `g ≡ 0` 的各層對它
    完全不敏感 —— `s` 脫耦,`τ_M` 取任何值 T1/T2 都照樣綠。違反因此可以一路潛伏到
    T3,而 T3 量出來的定態溫度不會報錯,只是**不代表任何粗粒化情境**。

    實測 `τ_c ≈ 0.305`(粗粒速度自相關,`g ≡ 0` 軌跡 20000 步 × `Δt = 0.005`,
    積分至首次過零)。`τ_c` 由 `V_fine` 的剛度與質量決定,與 GLE 參數無關,故可
    寫成常數;`V_fine` 一改就要重量。

    > 建構時 `τ_M = 8.84` 曾給出 `κ ≈ 29`。修正見 `build_toy_system` 的 `tau_M`。
    """
    import numpy as np
    from mgle import gle as _gle

    # 實測值。**`τ_c` 隨溫度變**(§7.4b:`d(log τ_c)/d(log T) = -0.227`),此值量在
    # 標準初態的 `T_f ≈ 0.78 k_BT`;平衡後 `τ_c` 會短約 5%,`κ` 相應大約 10%。
    # 門檻 0.2 對這個差距有餘量,但引用這個數字時要記得它帶溫度。
    TAU_C = 0.3047
    A = np.asarray(_gle.drift_matrix(toy.gle))
    tau_M = 1.0 / np.min(np.abs(np.linalg.eigvals(A).real))
    kappa = tau_M / TAU_C
    assert kappa < 0.2, (
        f"κ = τ_M/τ_c = {kappa:.2f}(τ_M = {tau_M:.4g})—— 體系沒有時標分離,"
        "§7.2 的估計器不可信,T3 的定態溫度不代表任何粗粒化情境")
    # 另一側:`τ_M` 不能塌到步長上。這**不是穩定性** —— O 步用精確指數傳播子,
    # `Δt ≳ τ_M` 也不失穩(§14.3)—— 而是耦合分裂誤差在 `τ_M` 尺度上的取樣點數。
    #
    # **這條下限先前寫 4,那是錯的。** `Δt = 0.005` 給 `τ_M/Δt = 6.1`,高於 4 而被放行,
    # 但實測它在 `g > 0` 下產生累積性的溫度偏差(§14.2)。經驗下限改為 12,對應
    # `Δt ≤ 0.0025`;`0.00125` 與 `0.0025` 一致,故 12 大致夠。
    #
    # 門檻寫在 `g > 0` 的步長上,因為那是受約束的那一層 —— `g ≡ 0` 沒有這個誤差。
    ratio = tau_M / systems.DT_G_POSITIVE
    assert ratio >= systems.TAU_M_OVER_DT_MIN, (
        f"τ_M/Δt = {ratio:.1f} < {systems.TAU_M_OVER_DT_MIN} —— 耦合分裂誤差在 τ_M "
        "尺度上不可解析,會以累積性溫度偏差的形式出現(§14.2)")
