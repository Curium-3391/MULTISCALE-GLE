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
