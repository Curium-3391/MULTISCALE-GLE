# 多尺度可微模拟器

细粒度粒子系统 + 可学习跨尺度粗粒化 + 长时程稳定积分。

- **[`CLAUDE.md`](./CLAUDE.md)** —— 八条不可协商约束(INV)。动手改任何东西之前先读。
- **[`MULTISCALE_GLE_SPEC.md`](./MULTISCALE_GLE_SPEC.md)** —— 架构 SPEC。
- `src/mgle/api.py` —— 实作契约。**目前只有接口,尚无实作。**
- `tests/` —— 验收测试。**已完成 calibration / T0 / T1 / T2 三层。**

## 目前的状态:测试先行

依 INV-6,T1、T2 的能量守恒测试先于实作写成。这不是风格偏好:

`g = 0` 是整套验收里**唯一还存在精确守恒量**的窗口。一旦 `Γ ≠ 0`,`H` 不再守恒,
一个 detach 掉的 `w`(INV-2)造成的单调能量漂移,就与真实的物理耗散在观测上不可
分辨 —— 力的 bug 会被伪装成物理,不可证伪。所以能在这个窗口里问出口的问题,
必须在窗口关上之前问完。

反过来,先写实作再补测试会让这个窗口自己关上:`H` 与力极易分别以两条代码路径算出,
T2 于是退化成自洽性检查,测不出任何 detach。契约(`src/mgle/api.py`)先冻结,
就是为了让「同一个 `H`」与「由该 `H` 求得的力」成为两个可分别取用、可互相验证的量。

## 跑测试

```bash
uv venv .venv && uv pip install --python .venv/bin/python -e ".[test]"
.venv/bin/python -m pytest tests            # 全部
.venv/bin/python -m pytest tests -m "not slow"   # 跳过长轨迹
```

现况:calibration 层 6 项全绿,T0/T1/T2 因 `NotImplementedError` 全红 —— 这是预期的。

## 层序门禁(INV-6 的机械化)

`tests/conftest.py` 把测试顺序钉进 runner:**前一层有任何失败,后面各层直接 skip**。

```
CALIBRATION → T0 → T1 → T2 → T3 → T4 → T5
```

写成人类流程它会被绕过 —— CI 一次跑全部,T3 的温度偏差与 T1 的力 bug 同时飘红,
读的人自然从最贵的那条开始查。

`CALIBRATION` 层排在最前且不依赖 `mgle`:它在已知好的输入上验工具不误报,在已知坏的
输入上验工具不漏报。一个测不出漂移的漂移测试,和一个真的通过了的测试,在 CI 面板上
长得一模一样。这一层绿了,下面各层的红才可信。

## 实作顺序建议

按层序补 `src/mgle/api.py` 的函数即可,每补一层就多一层由红转绿:

| 层 | 需要的 api 函数 |
|---|---|
| T0 | `gle_drift_matrix`、`gle_diffusion_matrix`、`stationary_covariance`、`sample_s` |
| T1 | `assignment_weights`(仅固定模式)、`cell_mass`、`cell_coordinate`、`occupancy_gate`、`coarse_potential`、`kinetic_energy`、`total_energy`、`forces`、`total_momentum`、`baoab_step` |
| T2 | `assignment_weights` 的 Sinkhorn + 隐式微分路径(§4.1–§4.3) |

## 测试反馈回 spec 的部分(均已回写)

写断言的过程浮出三件事,都已进 SPEC,列在这里是为了让读程式码的人知道该往哪一节看:

1. **`⟨ssᵀ⟩` 的记号已统一为 `P`** —— §5.3 新增「记号约定」,钉死 `P ≡ ⟨ssᵀ⟩ = k_BT·I`,
   并加了「断言写在 Lyapunov 方程上、不要硬写 `k_BT·I`」的实作提示(`Σ` 被误独立学习时,
   硬写常数的版本会静默通过)。见 `tests/test_t0_precondition.py`。

2. **`V_eff` 只依赖粗粒单元之间的相对位置** —— §2.2 新增「`V_eff` 的硬性要求」,
   明列为 §9.1 动量诊断与 §11-5 量级断言的**隐含前提**,并要求在实作中显式测试。
   见两个 `test_coarse_potential_is_translation_invariant`。

3. **`ε` 的上界** —— §4.1 只规定了 `ε` 的下界侧(`ε → 0` 时可微性消失)。
   T2 的前提检查 `‖∂w/∂q‖/‖w‖ > 1e-3` 是从测试那头反推出的**上界**侧:`ε` 大到
   `∂w/∂q` 消失时,软分配实质退化成均匀分配,同时 T2 全层变成恒真测试。
   1e-3 是照玩具体系订的经验代理,不是可移植的物理量;已列入 §4.5 待实测回填项,
   与 `δ_w`、漂移阈值并列。

§15 记录了流程层面的教训(契约先冻结、校准层、INV-6 机械化、各层关键断言、以及
步长窗口那条已知限制)。
