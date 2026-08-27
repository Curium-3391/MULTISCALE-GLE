"""测试自带的量测与建模工具。不属于 mgle 套件,不随实作发布。

float64 在这里再设一次(conftest 已设过):这些模组一旦被别的入口点单独 import,
预设 float32 会让 `O(Δt²)` 的能量振幅沉进舍入噪声里,而症状是「收敛阶拟合不出 2」
—— 一个会被误判成实作 bug 的测试环境 bug。
"""

import jax

jax.config.update("jax_enable_x64", True)
