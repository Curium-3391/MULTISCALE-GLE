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

import jax.numpy as jnp
import numpy as np
import pytest

from mgle import api


@pytest.mark.xfail(
    strict=True,
    reason="§2.2 建議的預設值不滿足 §2.2 自己的排序,差 5 倍且方向相反。"
           "這是 spec 層級的待決事項,不是測試或體系參數的問題 —— 修好後本測試會 "
           "XPASS,strict 使它算失敗,屆時請移除本標記改回真斷言。",
)
def test_three_scale_ordering_holds(toy):
    """`ε_reg ≪ m(δ_c) ≪ m_c`(§2.2 設計規則 4)。

    三個量都已存在於 `CGParams`,只是先前只寫在 docstring 裡、沒有任何東西在檢查。
    `m(δ_c)` 由 `h(m) = δ_c` 反解,對 `h = tanh²(m/m_c)` 得 `m_c·atanh(√δ_c)`。

    **一檢查就發現排序不成立,而且是結構性的。** §2.2 建議
    `m_c = m̄/5`、`ε_reg = 10⁻³·m̄`、`δ_c = 10⁻⁶`,並宣稱「三者滿足上述排序」。
    以 `m_c` 為單位:

        ε_reg  = 10⁻³·m̄ = 5×10⁻³·m_c
        m(δ_c) ≈ √δ_c·m_c = 10⁻³·m_c
        ⟹ ε_reg / m(δ_c) = 5   —— 與 m̄ 無關,要求「≪」而實得「>」

    修法只有一個方向可行:放大 `δ_c` 需 `δ_c ≫ 0.25`,對一個跳過門檻而言荒謬;
    只能壓小 `ε_reg` 至 `≲ 2×10⁻⁵·m̄`,即比建議值小 50 倍。壓小 `ε_reg` 不傷別處 ——
    §11-5 的平移破缺是 `O(ε_reg/m_c)`,更小只會更好,而 §2.2 已註明
    `ε_reg → 0` 不發散。

    排序壞掉的後果不會報錯:`ε_reg ≳ m(δ_c)` 時,落在跳過區 `h < δ_c` 的單元其
    `Q = μ/(m+ε_reg)` 由正則項主導而非由質量主導 —— 座標本身失去意義。目前
    `h < δ_c` 的跳過尚未實作,故此違反暫時沒有觀測後果;實作那天就會有。
    """
    cg = toy.cg
    m_delta = cg.m_c * float(np.arctanh(np.sqrt(cg.delta_c)))
    assert cg.eps_reg < 0.1 * m_delta, (
        f"ε_reg = {cg.eps_reg:.3e} 未遠小於 m(δ_c) = {m_delta:.3e}"
    )
    assert m_delta < 0.1 * cg.m_c, (
        f"m(δ_c) = {m_delta:.3e} 未遠小於 m_c = {cg.m_c:.3e}"
    )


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
    reason="`h < δ_c` 的跳過尚未實作(INV-8 的計算優化部分),"
           "`CGParams.delta_c` 目前在 src/ 除欄位宣告零使用。"
           "落地時本測試要驗:跳過對能量收支的貢獻在容差以下,且保守力層 V_eff "
           "仍對全部 M_max 個 slot 計算 —— 後者一併跳過是比溫度漂移更基礎的破壞。",
)
def test_delta_c_skip_is_below_the_energy_tolerance(toy):
    """INV-8 的跳過條款:僅允許在 `h(m_I) < δ_c` 處跳過 GLE 耦合。"""
    raise NotImplementedError("§2.1 的 h < δ_c 跳過")
