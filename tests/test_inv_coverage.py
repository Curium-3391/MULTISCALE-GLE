"""INV 覆蓋率 —— 每條 INV 對應的守衛,以及**還沒有守衛**的那幾條。

本檔不屬任何驗收層(無 tier 標記),故不受 INV-6 門禁管轄:它問的不是「這一層過了
沒」,而是「每條 INV 被違反時,有沒有東西會紅」。完整對照表見 `INV_COVERAGE.md`。

**存在的理由**:列邊際那輪的教訓是,一個機制空轉時**為它寫的保護也一起空轉**,
而保護的空轉更難發現 —— 它沒有觀測量,只有一段從未被執行的論證。那一輪同時空轉的
有五樣(`h(m_I)` 閘門、`ε_reg` 的 NaN 守衛、`k ≥ 2` 的必要性、§9.1 動量診斷、
§10 T5 斜率判據),而全套測試是綠的。測試沒寫壞,它們測的東西當時確實成立,
只是成立得毫無意義。

`xfail(strict=True)` 的用法要點:機制落地那天測試會 XPASS,而 strict 使 XPASS
**算失敗**。所以佔位不會靜靜地留在原地 —— 它會在正確的時刻叫一次,逼人把它改成
真斷言。docstring 不會被讀,紅燈會。
"""

from __future__ import annotations

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

from mgle import api


def test_eps_reg_is_derived_not_a_free_parameter(toy):
    """`ε_reg` 必須是**推導量**,不是可獨立設定的欄位(§2.2)。

    **判準是「它是推導來的」,不是「排序成立」。** 這與 INV-3 的
    `Σ = √(2k_BT)·L` 完全平行:現在沒有人去斷言 `Σ` 滿足 Lyapunov,而是斷言 `Σ`
    由 `L` 推 —— 排序成立是推導的推論,不需要單獨測。

    **這條先前是 `xfail`,原因是排序真的不成立。** §2.2 建議
    `m_c = m̄/5`、`ε_reg = 10⁻³·m̄`、`δ_c = 10⁻⁶`,並宣稱三者滿足排序;代進去得
    `ε_reg/m(δ_c) = 5`,要求「≪」而實得「>」,且與 `m̄` 無關。挑一個新常數只是把同一個
    自由度換個值,它仍然可以設錯而且不會報錯。故改為由構造保證,`xfail` 隨之取消。
    """
    cg = toy.cg
    field_names = {f.name for f in dataclasses.fields(cg)}
    assert "eps_reg" not in field_names, (
        f"eps_reg 仍是建構欄位:{sorted(field_names)} —— 自由度沒有被消掉"
    )
    with pytest.raises(TypeError):
        dataclasses.replace(cg, eps_reg=1.0)

    # 隨 δ_c 自動移動:ε_reg ∝ m(δ_c) = m_c·atanh(√δ_c)
    scaled = dataclasses.replace(cg, delta_c=cg.delta_c * 4.0)
    ratio = scaled.eps_reg / cg.eps_reg
    expected = scaled.m_delta_c / cg.m_delta_c
    assert abs(ratio - expected) < 1e-9 * expected, f"{ratio} vs {expected}"
    assert abs(ratio - 2.0) < 1e-3, f"δ_c 乘 4 應使 ε_reg 約乘 2(√),實得 {ratio}"

    # 排序成立是推論,不是被斷言出來的
    assert cg.eps_reg < 0.05 * cg.m_delta_c < cg.m_c


@pytest.mark.xfail(
    strict=True,
    reason="Γ 尚未實作(T3)。落地時把本測試改成真斷言,並注意:"
           "判準是 Γ 的兩側必須是**同一個張量**,不是數值相等 —— "
           "獨立的 B 初始化成 Cᵀ 時 allclose 一樣會過,而問題出在它們**各自可訓練**。"
           "結構性檢查看的是 B 在不在優化器的參數列表裡(§10 T3 第 1 類),"
           "數值上可查的必要條件是 Γ(0) = C Cᵀ 對稱 —— 獨立的 B 一般會破壞它。",
)
def test_gamma_kernel_uses_one_and_the_same_C(toy):
    """INV-3 的逃逸口:`Γ = C e^{At} Cᵀ` 兩側必須同一個 `C`,禁止獨立的 `B`。

    **這是目前唯一「機制已宣告、參數已存在、卻沒有任何東西在守」的 INV。**
    `GLEParams.C` 在 `src/` 除了欄位宣告零使用;下一個實作 `Γ` 的人最自然的寫法
    就是加一個獨立的 `B`,而 Wiener–Khinchin 隨即不適用,正實性從「由身份自帶」
    退回成「需要驗證」。INV-1/5/7 沒有守衛是因為機制還沒實作 —— 那是誠實的空白;
    這一條不是。
    """
    gamma = api.memory_kernel(toy.gle, jnp.asarray(0.0))   # 尚不存在
    assert float(jnp.max(jnp.abs(gamma - gamma.T))) < 1e-12


@pytest.mark.xfail(
    strict=True,
    reason="GLE 耦合層的跳過尚未實作(INV-8 的計算優化部分)。"
           "落地時判準必須寫在**被忽略的量**上:γ_I·‖Cᵀs_I‖ < δ_Γ,**不是** h < δ_c —— "
           "h 線性進 V_eff 但只有 √h 進耦合,寫在 h 上會差一個平方根,"
           "而且 ‖s‖ 大的單元會被錯誤跳過。δ_Γ 與保守力層的 δ_V 是兩個獨立容差,"
           "δ_Γ = δ_V² 只是兩者恰好相等時的特例,不得寫死(spec §2.1)。"
           "另需驗:保守力層 V_eff 仍對全部 M_max 個 slot 計算 —— "
           "一併跳過是比溫度漂移更基礎的破壞。",
)
def test_gle_skip_criterion_is_on_the_product(toy):
    """INV-8 的跳過條款:判準在 `γ_I·‖Cᵀs_I‖ < δ_Γ`,不在 `h` 上。"""
    raise NotImplementedError("§2.1 的 GLE 耦合層跳過")


def test_lambda_floor_does_not_bound_tau_M(toy):
    """INV-3 的對角下限買到 Hurwitz,**買不到 `τ_M` 的上界** —— 該宣稱曾寫在 §5.3。

    先前 §5.3、§10 T3、§14.1 三處都寫著「`τ_M` 因此獲得由構造保證的上界
    `1/λ_floor`」。錯在推論方向:

    - 對角非零 ⟹ 三角非奇異 ⟹ `LLᵀ ≻ 0` ⟹ `A` Hurwitz。**成立。**
    - 對角 `≥ λ_floor` ⟹ `σ_min(L) ≥ λ_floor`。**不成立** —— 非對角元夠大時
      `L` 仍可任意接近奇異,而 `τ_M ≤ 1/σ_min(L)²` 才是真正的上界。

    這條測試把反例釘成斷言,因為錯誤的宣稱不會自己變紅:它是一句話,不是一段程式。
    `prior_memory_time` 是正確的量,同時斷言它確實是上界。

    > **這個錯誤是被 §15.8 那條規矩抓到的** —— 規範文件裡的每個數值約束都該有一個
    > 代入實際值的檢查。第一次是 `ε_reg` 代預設值,這次是代玩具體系實際抽出的 `L`,
    > 而且那組 `L` 是隨機抽的、不是為了打臉構造的。
    """
    from mgle import gle as _gle

    # 反例:對角恰好守住 λ_floor,τ_M 仍隨非對角元任意增大
    floor = 0.2
    taus = []
    for off in (1.0, 5.0, 20.0):
        L = jnp.array([[floor, 0.0], [off, floor]])
        bad = api.GLEParams(L=L, K=jnp.zeros((2, 2)), C=jnp.zeros((2, 1)),
                            lambda_floor=floor)
        A = np.asarray(_gle.drift_matrix(bad))
        taus.append(1.0 / np.min(np.abs(np.linalg.eigvals(A).real)))
        assert float(jnp.min(jnp.diagonal(_gle.effective_L(bad)))) >= floor

    assert taus[0] > 1.0 / floor, (
        f"反例失效:非對角 1.0 時 τ_M = {taus[0]:.1f},未超過 1/λ_floor = {1/floor}")
    assert taus[-1] / taus[0] > 100.0, (
        f"τ_M 未隨非對角元發散:{[round(t, 1) for t in taus]} —— "
        "本測試的反例失去說服力,重寫它而不是放寬門檻")

    # 正確的上界對真實體系成立
    A = np.asarray(_gle.drift_matrix(toy.gle))
    tau_M = 1.0 / np.min(np.abs(np.linalg.eigvals(A).real))
    assert tau_M <= float(_gle.prior_memory_time(toy.gle)) * (1 + 1e-12), (
        f"τ_M = {tau_M:.4g} 超過先驗上界 {float(_gle.prior_memory_time(toy.gle)):.4g}")
