"""多尺度可微模擬器。

**動手改這裡之前先讀倉庫根目錄的 CLAUDE.md。** 那裡的八條 INV 違反時不會產生
錯誤訊息,只會產生緩慢的數值偏差。

目前只有 `mgle.api` 的接口契約,尚無實作 —— 依 INV-6,T1/T2 的能量守恆測試先行。
"""

from mgle.api import *  # noqa: F401,F403
from mgle import api as api  # noqa: F401
