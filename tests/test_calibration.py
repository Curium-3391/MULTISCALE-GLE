"""量測工具自校準 —— 必須恆綠。

這一層不碰 mgle,任何時候都該是綠的。它存在的理由是:一個測不出漂移的漂移測試,
和一個真的通過了的測試,在 CI 面板上長得一模一樣。T1/T2 是整套驗收裡唯一還有精確
守恆量可用的窗口,若量測工具本身沒有分辨力,那個窗口等於沒開。

故此處同時驗兩件事:工具在**已知好**的輸入上不誤報,在**已知壞**的輸入上不漏報。
"""

from __future__ import annotations

import numpy as np
import pytest

from testkit import reference, stats

pytestmark = pytest.mark.calibration


def test_hac_slope_recovers_known_trend():
    """已知斜率必須落在 3σ 區間內,否則標準誤本身是錯的。"""
    t, y = reference.ar1_series(4000, rho=0.9, seed=1, slope=1e-3)
    fit = stats.hac_slope(t, y)
    assert abs(fit.slope - 1e-3) < 3.0 * fit.stderr, fit


def test_hac_not_fooled_by_autocorrelation():
    """強自相關但無趨勢 —— HAC 不該報顯著,樸素 OLS 會。

    這正是能量序列的情形:辛積分器的 `H` 在影子哈密頓量附近有界振盪,相鄰樣本高度
    相關。用 OLS 標準誤去檢定斜率,會把任何微小斜率都判成顯著,於是 T1 淪為噪聲報警器,
    真正的漂移反而淹沒在假警報裡。
    """
    n_significant_ols = 0
    for seed in range(12):
        t, y = reference.ar1_series(3000, rho=0.97, seed=seed)
        fit = stats.hac_slope(t, y)
        assert not fit.significant, f"HAC 誤報:seed={seed} {fit}"

        # 同一份資料的樸素 OLS 標準誤(把樣本當獨立)
        X = np.column_stack([np.ones(t.size), t])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        resid = y - X @ beta
        sigma2 = resid @ resid / (t.size - 2)
        se_ols = np.sqrt(sigma2 * np.linalg.inv(X.T @ X)[1, 1])
        if abs(beta[1] / se_ols) > 3.0:
            n_significant_ols += 1

    assert n_significant_ols >= 4, (
        f"12 次裡 OLS 只誤報 {n_significant_ols} 次 —— 這個對照太弱,"
        "說明 rho 或樣本數沒把自相關的影響做出來,本測試失去意義"
    )


def test_verlet_is_order_two_on_harmonic():
    """已知答案:辛積分器的能量振幅 `O(Δt²)`。工具在這裡必須報出 2。"""
    dts = [0.08, 0.04, 0.02, 0.01]
    errs = [stats.oscillation_amplitude(reference.harmonic_verlet(dt, 200.0)[1])
            for dt in dts]
    order = stats.convergence_order(dts, errs)
    assert 1.9 < order < 2.1, f"order={order:.3f}, errs={errs}"


def test_rms_metric_separates_first_from_second_order():
    """`rms_deviation` 必須能把一階和二階分開,否則它只是個比較平滑的雜訊。

    收斂階的指標從 `max|ΔH|` 換成 `rms ΔH`,理由是散佈:同一個實作、四個不同體系,
    `max` 擬合出的階橫跨 [1.911, 2.117],運氣差的抽樣低到 1.664;`rms` 橫跨
    [1.909, 2.044],窄了四倍。但換指標不能只看散佈變窄 —— 平均掉雜訊的同時也可能
    平均掉訊號,所以這裡用一個**已知一階**的對照證明它沒有。

    辛 Euler 是正確的對照:有界(故「階」有定義)但一階。顯式 Euler 是發散的,
    分不出階,只能拿來證明漂移偵測有分辨力(見上一條)。
    """
    dts = (0.08, 0.04, 0.02, 0.01)
    second = [stats.rms_deviation(reference.harmonic_verlet(dt, 200.0)[1]) for dt in dts]
    first = [stats.rms_deviation(reference.harmonic_symplectic_euler(dt, 200.0)[1])
             for dt in dts]
    order2 = stats.convergence_order(dts, second)
    order1 = stats.convergence_order(dts, first)
    assert 1.95 < order2 < 2.05, f"Verlet 的 rms 階 = {order2:.3f}"
    assert 0.95 < order1 < 1.05, f"辛 Euler 的 rms 階 = {order1:.3f}"
    assert order2 - order1 > 0.8, "rms 分不開一階與二階,它把訊號一起平均掉了"


def test_verlet_has_no_secular_drift():
    """辛積分器:振盪有界,斜率不顯著。工具在這裡若報顯著,就是會誤殺 T1。"""
    t, H = reference.harmonic_verlet(0.02, 4000.0)
    fit = stats.hac_slope(t[::10], H[::10])
    assert not fit.significant, fit
    assert stats.drift_fraction(fit, t[::10], scale=float(H[0])) < 1e-6, fit


def test_euler_drift_is_detected():
    """已知壞:顯式 Euler 能量指數發散。工具在這裡若報不出,它就沒有分辨力。

    這是整個測試套件的**分辨力下限**證明 —— T1/T2 的「無漂移」斷言之所以有意義,
    是因為同一支工具在這裡會尖叫。
    """
    t, H = reference.harmonic_euler(0.02, 50.0)
    fit = stats.hac_slope(t[::5], H[::5])
    assert fit.z > 10.0, f"漂移未被偵測:{fit}"
    assert fit.slope > 0.0, fit
    assert stats.drift_fraction(fit, t[::5], scale=float(H[0])) > 0.5, fit


@pytest.mark.slow
def test_toy_system_dt_window_is_order_two(toy):
    """選定的步長窗口對**這個玩具體系**確實是 2 階 —— 否則 T1 變紅時分不清病因。

    只積 `V_fine`。粗粒項刻意不含:含了就等於在測試裡另寫一份 `coarse_potential`,
    T1 會退化成自洽比對。粗粒層的剛度另以 `make_v_eff(amplitude=0.1)` 壓制,
    窗口本身留了餘量。
    """
    dts = [0.02, 0.01, 0.005]
    errs = []
    for dt in dts:
        _, H = reference.verlet_fine_only(toy.v_fine, toy.q0, toy.p0, toy.masses,
                                          dt, t_end=20.0)
        errs.append(stats.oscillation_amplitude(H))
    order = stats.convergence_order(dts, errs)
    assert 1.8 < order < 2.2, (
        f"玩具體系在 dt∈{dts} 不是 2 階(order={order:.3f}, errs={errs})—— "
        "T1 的步長窗口需重選,不要拿這組數去判實作"
    )
    assert errs[-1] / toy.energy_scale < 1e-4, (
        f"最小步長的能量振幅仍達 {errs[-1]:.3g}(能標 {toy.energy_scale:.3g}),窗口偏大"
    )


# ------------------------------------------------------------ 溫度判準的分辨力
# T3 一開 `g > 0`,能量守恆就不再是驗收標準 —— 那是 INV-6 存在的整個理由。第一條
# 驗收改成定態溫度,而溫度是本專案第一個**沒有精確守恆量可背書**的指標:收斂比能量
# 守恆慢、雜訊大,而「溫度看起來對」與「溫度判準什麼都測不到」在 CI 面板上長得一樣。
#
# 規矩已經有了(§15.5、`max → rms` 那次):**換指標之前先驗指標。**
# 下面四條是溫度判準的同構對照。體系取 §5.3 的參數化 `A = -LLᵀ + K`、`Σ = √(2kT)L`,
# 此時定態協方差恰為 `P = kT·I`(可解析核對),故任何偏離都歸因得到來源。

_L = np.array([[0.9, 0.0, 0.0], [0.3, 1.1, 0.0], [-0.2, 0.4, 0.8]])
_K = np.array([[0.0, 0.7, -0.3], [-0.7, 0.0, 0.5], [0.3, -0.5, 0.0]])
_A = -_L @ _L.T + _K
_kT = 1.0
_SIGMA = np.sqrt(2.0 * _kT) * _L
_DT = 0.1044          # ≈ 0.1·τ_M,τ_M = 1/|λ_min(A)| = 1.044
_P = _kT * np.eye(3)


def _ratio(sigma, n, seed):
    return stats.equipartition_ratio(
        reference.ou_exact(_A, sigma, _DT, n, seed), _P)


def test_temperature_target_is_the_analytic_stationary_covariance():
    """前置:`Σ = √(2kT)L` 下定態協方差必須恰為 `kT·I`,否則下面三條沒有基準。"""
    P = reference.ou_stationary_covariance(_A, _SIGMA)
    assert np.max(np.abs(P - _P)) < 1e-12, P


def test_temperature_ratio_does_not_false_alarm_on_a_correct_sampler():
    """正對照:採樣器正確時 `|θ̂ - 1|` 必須待在雜訊底以內。

    這條界定的是**誤報**那一側。n=50000 步、24 seeds 實測 `max|θ̂-1| = 0.028`,
    此處取 12 seeds 並留一倍餘量。
    """
    dev = [abs(_ratio(_SIGMA, 50_000, s) - 1.0) for s in range(12)]
    assert max(dev) < 0.06, f"正對照誤報:max|θ̂-1| = {max(dev):.4f}"


def test_temperature_ratio_resolves_a_known_amplitude_bias():
    """負對照(幅值):`Σ → √(1+δ)·Σ` 使定態溫度偏 `δ`,判準必須抓得到並抓得準。

    **判準是歸因,不是顯著性**:`θ̂ - 1` 必須一階正比於 `δ`,斜率為 1。這與 §9.1
    動量診斷用的是同一套邏輯 —— 顯著性沒有尺度,`z` 隨 `√n` 成長,測到的是軌跡長度。

    分辨下限(實測,24 seeds,判準「`min_seeds(θ̂-1|δ) > max_seeds(|θ̂-1| |0)`」):

    | 步數 n  | 可分辨的最小 δ |
    |---------|---------------|
    | 50,000  | 5%            |
    | 200,000 | 3%            |
    | 800,000 | 1%            |

    `δ_min ∝ n^{-1/2}`。**T3 的軌跡長度由這張表決定,不是由「跑起來夠快」決定。**
    """
    deltas = (0.05, 0.10, 0.20)
    got = [np.mean([_ratio(np.sqrt(1.0 + d) * _SIGMA, 50_000, 1000 + s) - 1.0
                    for s in range(6)]) for d in deltas]
    slope = np.polyfit(np.log(deltas), np.log(got), 1)[0]
    assert 0.9 < slope < 1.1, f"θ̂-1 對 δ 不是一階:slope={slope:.3f}, got={got}"
    for d, g in zip(deltas, got):
        assert abs(g / d - 1.0) < 0.15, f"δ={d} 的歸因偏離:θ̂-1={g:.4f}"


def test_temperature_ratio_is_blind_to_a_whole_class_of_structural_error():
    """負對照(結構):`Σ` 不由 `L` 推導,而是獨立給定 —— INV-3 唯一逃逸口在溫度側。

    **這條的結論是負面的,而且是本節最重要的一條**:純量溫度比對一整類結構誤差
    **完全失明,且與軌跡長度無關**。任何滿足 `tr(ΔP) = 0` 的 `Σ` 偏差,`θ̂` 的期望值
    恰為 1 —— 因為 `θ̂` 只看 `tr(Ĉ C⁻¹)`。

    實測(50000 步,24 seeds):`c = 0.1` 與 `c = 0.3` 兩個相差三倍的結構誤差,
    `mean(θ̂-1)` 分別是 `-0.0002` 與 `-0.0001`,而真實的 `P'` 對角已從
    `[1,1,1]` 歪到 `[0.935, 0.869, 1.196]`。**加長軌跡不會讓它現形。**

    `whitened_covariance_deviation` 看得到:同一組數字 `0.044` / `0.140`,
    對上零假設的 `0.036`。所以 T3 的溫度驗收**必須兩個量並用** —— 只驗溫度比,
    等於在 INV-3 的逃逸口上留一個「綠了什麼都不代表」的檢查(§15.13)。
    """
    from scipy.linalg import solve_continuous_lyapunov

    def dP(E):
        return solve_continuous_lyapunov(_A, -2.0 * _kT * E)

    e1, e2 = np.diag([1.0, -1.0, 0.0]), np.diag([0.0, 1.0, -1.0])
    blind = np.trace(dP(e2)) * e1 - np.trace(dP(e1)) * e2
    blind /= np.linalg.norm(blind)
    assert abs(np.trace(dP(blind))) < 1e-12, "盲方向構造失敗"

    q = 2.0 * _kT * (_L @ _L.T + 0.3 * blind)
    sigma = reference._psd_sqrt(q)
    p_true = reference.ou_stationary_covariance(_A, sigma)
    assert np.max(np.abs(np.diag(p_true) - 1.0)) > 0.1, "結構誤差太小,對照無意義"

    x = [reference.ou_exact(_A, sigma, _DT, 50_000, 2000 + s) for s in range(8)]
    ratios = [stats.equipartition_ratio(xi, _P) for xi in x]
    structs = [stats.whitened_covariance_deviation(xi, _P) for xi in x]
    null = [stats.whitened_covariance_deviation(
        reference.ou_exact(_A, _SIGMA, _DT, 50_000, s), _P) for s in range(8)]

    assert abs(np.mean(ratios) - 1.0) < 0.01, (
        f"溫度比意外看見了這個誤差(mean={np.mean(ratios):.4f})—— "
        "盲方向的構造或 equipartition_ratio 的定義變了,本測試的結論要重寫")
    assert min(structs) > max(null) * 1.5, (
        f"結構判準分不開:structs={np.round(structs,4).tolist()} "
        f"null_max={max(null):.4f}")
