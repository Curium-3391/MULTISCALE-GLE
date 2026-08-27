"""量测工具自校准 —— 必须恒绿。

这一层不碰 mgle,任何时候都该是绿的。它存在的理由是:一个测不出漂移的漂移测试,
和一个真的通过了的测试,在 CI 面板上长得一模一样。T1/T2 是整套验收里唯一还有精确
守恒量可用的窗口,若量测工具本身没有分辨力,那个窗口等于没开。

故此处同时验两件事:工具在**已知好**的输入上不误报,在**已知坏**的输入上不漏报。
"""

from __future__ import annotations

import numpy as np
import pytest

from testkit import reference, stats

pytestmark = pytest.mark.calibration


def test_hac_slope_recovers_known_trend():
    """已知斜率必须落在 3σ 区间内,否则标准误本身是错的。"""
    t, y = reference.ar1_series(4000, rho=0.9, seed=1, slope=1e-3)
    fit = stats.hac_slope(t, y)
    assert abs(fit.slope - 1e-3) < 3.0 * fit.stderr, fit


def test_hac_not_fooled_by_autocorrelation():
    """强自相关但无趋势 —— HAC 不该报显著,朴素 OLS 会。

    这正是能量序列的情形:辛积分器的 `H` 在影子哈密顿量附近有界振荡,相邻样本高度
    相关。用 OLS 标准误去检定斜率,会把任何微小斜率都判成显著,于是 T1 沦为噪声报警器,
    真正的漂移反而淹没在假警报里。
    """
    n_significant_ols = 0
    for seed in range(12):
        t, y = reference.ar1_series(3000, rho=0.97, seed=seed)
        fit = stats.hac_slope(t, y)
        assert not fit.significant, f"HAC 误报:seed={seed} {fit}"

        # 同一份资料的朴素 OLS 标准误(把样本当独立)
        X = np.column_stack([np.ones(t.size), t])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        resid = y - X @ beta
        sigma2 = resid @ resid / (t.size - 2)
        se_ols = np.sqrt(sigma2 * np.linalg.inv(X.T @ X)[1, 1])
        if abs(beta[1] / se_ols) > 3.0:
            n_significant_ols += 1

    assert n_significant_ols >= 4, (
        f"12 次里 OLS 只误报 {n_significant_ols} 次 —— 这个对照太弱,"
        "说明 rho 或样本数没把自相关的影响做出来,本测试失去意义"
    )


def test_verlet_is_order_two_on_harmonic():
    """已知答案:辛积分器的能量振幅 `O(Δt²)`。工具在这里必须报出 2。"""
    dts = [0.08, 0.04, 0.02, 0.01]
    errs = [stats.oscillation_amplitude(reference.harmonic_verlet(dt, 200.0)[1])
            for dt in dts]
    order = stats.convergence_order(dts, errs)
    assert 1.9 < order < 2.1, f"order={order:.3f}, errs={errs}"


def test_verlet_has_no_secular_drift():
    """辛积分器:振荡有界,斜率不显著。工具在这里若报显著,就是会误杀 T1。"""
    t, H = reference.harmonic_verlet(0.02, 4000.0)
    fit = stats.hac_slope(t[::10], H[::10])
    assert not fit.significant, fit
    assert stats.drift_fraction(fit, t[::10], scale=float(H[0])) < 1e-6, fit


def test_euler_drift_is_detected():
    """已知坏:显式 Euler 能量指数发散。工具在这里若报不出,它就没有分辨力。

    这是整个测试套件的**分辨力下限**证明 —— T1/T2 的「无漂移」断言之所以有意义,
    是因为同一支工具在这里会尖叫。
    """
    t, H = reference.harmonic_euler(0.02, 50.0)
    fit = stats.hac_slope(t[::5], H[::5])
    assert fit.z > 10.0, f"漂移未被侦测:{fit}"
    assert fit.slope > 0.0, fit
    assert stats.drift_fraction(fit, t[::5], scale=float(H[0])) > 0.5, fit


@pytest.mark.slow
def test_toy_system_dt_window_is_order_two(toy):
    """选定的步长窗口对**这个玩具体系**确实是 2 阶 —— 否则 T1 变红时分不清病因。

    只积 `V_fine`。粗粒项刻意不含:含了就等于在测试里另写一份 `coarse_potential`,
    T1 会退化成自洽比对。粗粒层的刚度另以 `make_v_eff(amplitude=0.1)` 压制,
    窗口本身留了余量。
    """
    dts = [0.02, 0.01, 0.005]
    errs = []
    for dt in dts:
        _, H = reference.verlet_fine_only(toy.v_fine, toy.q0, toy.p0, toy.masses,
                                          dt, t_end=20.0)
        errs.append(stats.oscillation_amplitude(H))
    order = stats.convergence_order(dts, errs)
    assert 1.8 < order < 2.2, (
        f"玩具体系在 dt∈{dts} 不是 2 阶(order={order:.3f}, errs={errs})—— "
        "T1 的步长窗口需重选,不要拿这组数去判实作"
    )
    assert errs[-1] / toy.energy_scale < 1e-4, (
        f"最小步长的能量振幅仍达 {errs[-1]:.3g}(能标 {toy.energy_scale:.3g}),窗口偏大"
    )
