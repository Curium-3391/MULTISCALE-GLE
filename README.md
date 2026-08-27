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

## 已发现的 spec 问题(尚未回写 SPEC)

测试写到断言层级时浮出两处,都属于「不会报错、只会缓慢偏差」那一类:

1. **`⟨ssᵀ⟩` 的记号自相矛盾。** §2.1 与 §10 T3 写协方差为 `k_BT P`,§5.3 又钉死
   `P = k_BT·I`;两者并存得出 `(k_BT)²I`,与 §5.3 自己的 `⟨s(t)s(0)ᵀ⟩ = k_BT e^{At}`
   及 §6.2 的 `Σ_Δ = P - e^{AΔt}P e^{AᵀΔt}` 都矛盾。自洽的读法是
   `⟨ssᵀ⟩ = P = k_BT·I`。测试断言的是 Lyapunov 一致性(FDT 真正挂着的那一项),
   故不论 spec 日后采哪种记号都不必改。
   见 `tests/test_t0_precondition.py::test_stationary_covariance_is_kT_identity`。

2. **`V_eff` 必须只依赖粗粒单元之间的相对位置 —— spec 没写。** §2.2 论证平移不变性
   时只处理到 `Q_I → Q_I + c` 便宣称破缺止于 `O(ε_reg/m_c)`,那一步默认了
   `Σ_I h(m_I) V_eff(Q_I + c) = Σ_I h(m_I) V_eff(Q_I)`。`V_eff` 若是绝对坐标的逐点
   函数(神经网路参数化的预设情形),破缺是 `O(1)`,§9.1 的动量诊断与 §11-5 的量级
   全部落空。逐单元输出与平移不变性不冲突(如同 per-atom 神经网路势),但这是硬性
   要求。已钉成断言:两个 `test_coarse_potential_is_translation_invariant`。
