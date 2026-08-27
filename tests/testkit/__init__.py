"""測試自帶的量測與建模工具。不屬於 mgle 套件,不隨實作發佈。

float64 在這裡再設一次(conftest 已設過):這些模組一旦被別的入口點單獨 import,
預設 float32 會讓 `O(Δt²)` 的能量振幅沉進舍入噪聲裡,而症狀是「收斂階擬合不出 2」
—— 一個會被誤判成實作 bug 的測試環境 bug。
"""

import jax

jax.config.update("jax_enable_x64", True)
