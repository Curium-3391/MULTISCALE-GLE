# 多尺度可微模擬器

細粒度粒子系統 + 可學習跨尺度粗粒化 + 長時程穩定積分。

- **[`CLAUDE.md`](./CLAUDE.md)** —— 八條不可協商約束(INV)。動手改任何東西之前先讀。
- **[`MULTISCALE_GLE_SPEC.md`](./MULTISCALE_GLE_SPEC.md)** —— 架構 SPEC。
- `src/mgle/api.py` —— 實作契約(整份契約的可讀索引,函式體一律一行)。
- `src/mgle/gle.py` —— **T0**:INV-3 的結構性參數化與定態統計。
- `src/mgle/assign.py`、`coarse.py`、`integrator.py` —— **T1**:軟分配(固定模式)、
  粗粒派生量與力、BAOAB。
- `tests/` —— 驗收測試。**已完成 calibration / T0 / T1 / T2 三層。**

## 目前的狀態:測試先行

依 INV-6,T1、T2 的能量守恆測試先於實作寫成。這不是風格偏好:

`g = 0` 是整套驗收裡**唯一還存在精確守恆量**的窗口。一旦 `Γ ≠ 0`,`H` 不再守恆,
一個 detach 掉的 `w`(INV-2)造成的單調能量漂移,就與真實的物理耗散在觀測上不可
分辨 —— 力的 bug 會被偽裝成物理,不可證偽。所以能在這個窗口裡問出口的問題,
必須在窗口關上之前問完。

反過來,先寫實作再補測試會讓這個窗口自己關上:`H` 與力極易分別以兩條程式碼路徑算出,
T2 於是退化成自洽性檢查,測不出任何 detach。契約(`src/mgle/api.py`)先凍結,
就是為了讓「同一個 `H`」與「由該 `H` 求得的力」成為兩個可分別取用、可互相驗證的量。

## 跑測試

```bash
uv venv .venv && uv pip install --python .venv/bin/python -e ".[test]"
.venv/bin/python -m pytest tests            # 全部
.venv/bin/python -m pytest tests -m "not slow"   # 跳過長軌跡
```

現況:calibration 6 綠、**T0 5 綠**、**T1 11 綠**;T2 14 紅(`NotImplementedError`)—— 這是預期的。

## 層序門禁(INV-6 的機械化)

`tests/conftest.py` 把測試順序釘進 runner:**前一層有任何失敗,後面各層直接 skip**。

```
CALIBRATION → T0 → T1 → T2 → T3 → T4 → T5
```

寫成人類流程它會被繞過 —— CI 一次跑全部,T3 的溫度偏差與 T1 的力 bug 同時飄紅,
讀的人自然從最貴的那條開始查。

`CALIBRATION` 層排在最前且不依賴 `mgle`:它在已知好的輸入上驗工具不誤報,在已知壞的
輸入上驗工具不漏報。一個測不出漂移的漂移測試,和一個真的通過了的測試,在 CI 面板上
長得一模一樣。這一層綠了,下面各層的紅才可信。

## 實作順序建議

按層序補 `src/mgle/api.py` 的函數即可,每補一層就多一層由紅轉綠:

| 層 | 需要的 api 函數 |
|---|---|
| T0 | `gle_drift_matrix`、`gle_diffusion_matrix`、`stationary_covariance`、`sample_s` |
| T1 | `assignment_weights`(僅固定模式)、`cell_mass`、`cell_coordinate`、`occupancy_gate`、`coarse_potential`、`kinetic_energy`、`total_energy`、`forces`、`total_momentum`、`baoab_step` | ✅ `assign/coarse/integrator.py` |
| T2 | `assignment_weights` 的 Sinkhorn + 隱式微分路徑(§4.1–§4.3) | 待做 |

> **T1 的一個不明顯相依**:它表面上只測保守力層,但共用的 `run_trajectory` 會呼叫
> `baoab_step`,而 `test_qp_is_independent_of_s_and_noise_at_g_zero` 要真的積分。
> 所以 T1 就需要一個**能跑**的 O 步(`expm` + `Σ_Δ`),即使 `g=0` 時它對 `(q,p)`
> 必須是恆等映射。O 步的**正確性**(`Σ_Δ` 補對沒有)要到 T3 才被測到 —— 這是這套
> 層序裡少數幾個 bug 可以藏到後面的位置。

## 測試反饋回 spec 的部分(均已回寫)

寫斷言的過程浮出三件事,都已進 SPEC,列在這裡是為了讓讀程式碼的人知道該往哪一節看:

1. **`⟨ssᵀ⟩` 的記號已統一為 `P`** —— §5.3 新增「記號約定」,釘死 `P ≡ ⟨ssᵀ⟩ = k_BT·I`,
   並加了「斷言寫在 Lyapunov 方程上、不要硬寫 `k_BT·I`」的實作提示(`Σ` 被誤獨立學習時,
   硬寫常數的版本會靜默通過)。見 `tests/test_t0_precondition.py`。

2. **`V_eff` 只依賴粗粒單元之間的相對位置** —— §2.2 新增「`V_eff` 的硬性要求」,
   明列為 §9.1 動量診斷與 §11-5 量級斷言的**隱含前提**,並要求在實作中顯式測試。
   見兩個 `test_coarse_potential_is_translation_invariant`。

3. **`ε` 的上界** —— §4.1 只規定了 `ε` 的下界側(`ε → 0` 時可微性消失)。
   T2 的前提檢查 `‖∂w/∂q‖/‖w‖ > 1e-3` 是從測試那頭反推出的**上界**側:`ε` 大到
   `∂w/∂q` 消失時,軟分配實質退化成均勻分配,同時 T2 全層變成恆真測試。
   1e-3 是照玩具體系訂的經驗代理,不是可移植的物理量;已列入 §4.5 待實測回填項,
   與 `δ_w`、漂移閾值並列。

§15 記錄了流程層面的教訓(契約先凍結、校準層、INV-6 機械化、各層關鍵斷言、以及
步長窗口那條已知限制)。

## 待回寫 spec 的發現

**§9.1 與 §10 T5 的動量判據「斜率統計上不顯著異於零」不可能成立。** 理由是結構性的:
`ε_reg` 破缺產生的殘餘總力**期望值真的不是零**,而顯著性檢定沒有尺度 —— `z` 隨
`√T` 成長,軌跡夠長時任何非零斜率都會越過任何門檻。那個判據測到的是軌跡長度,
不是實作品質。

spec 自己其實兩邊都寫了:§10 T5 明說方向與構型相關的靜態破缺「會像一個恆定小外力
被積分器逐步累積成久期漂移」,§11-5 給出量級 `O(ε_reg/m_c)` —— 然後又要求斜率不顯著。

已實測(T1,凍結 `w`):

| `ε_reg` | 殘餘總力 \|ΣF\| | \|ΣF\|/`ε_reg` |
|---|---|---|
| 0 | 2.4e-15 | —(`V_fine` 自身殘差為 2.9e-15) |
| 1e-9 | 3.04e-11 | 0.0304 |
| 4e-3 | 1.21e-4 | 0.0303 |
| 1.6e-2 | 4.80e-4 | 0.0300 |

六個數量級上嚴格線性,`ε_reg → 0` 時降到機器精度。

**測試改用歸因判據**:漂移必須完全由 `ε_reg` 解釋 —— `ε_reg = 0` 時殘餘總力為機器
精度,且 `|ΣF| ∝ ε_reg`。一個「持續注入型 bug」(力層不對稱、`w` 縮並寫錯、積分器
動量洩漏)不會隨 `ε_reg → 0` 一起消失,這才是 §10 T5 真正想分辨的那件事。
推導寫在 `tests/test_t1_frozen_w.py::test_residual_total_force_is_exactly_the_eps_reg_breaking`。
