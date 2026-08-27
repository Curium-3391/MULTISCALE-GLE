"""多尺度可微模拟器。

**动手改这里之前先读仓库根目录的 CLAUDE.md。** 那里的八条 INV 违反时不会产生
错误讯息,只会产生缓慢的数值偏差。

目前只有 `mgle.api` 的接口契约,尚无实作 —— 依 INV-6,T1/T2 的能量守恒测试先行。
"""

from mgle.api import *  # noqa: F401,F403
from mgle import api as api  # noqa: F401
