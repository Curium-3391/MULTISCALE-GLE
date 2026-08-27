"""軟分配層(§4)。

INV-2 要求「`w` 是否為 `q` 的函數」是**顯式開關**,不得靠退火漸變。所以這裡是一個
在追蹤期就決定的 Python 分支,不是 `lax.cond` —— 兩種模式編出來的計算圖不同,
固定模式下 `∂w/∂q ≡ 0` 是圖上真的沒有那條邊,而不是一個算出來剛好是零的張量。
差別在反傳:前者不可能漏,後者只要有人在上游插一個 `stop_gradient` 就變成同一個東西。
"""

from __future__ import annotations

import jax

__all__ = ["weights"]


def weights(assignment, q: jax.Array) -> jax.Array:
    """`w`(N, M_max),行和為 1。

    固定模式:直接回傳常數張量。**不做行歸一化** —— 那會把呼叫端給錯的 `w`
    默默修好,而 `Σ_I w_iI = 1`(§2.2)是分配算子的輸出性質,不是本層該補的結構
    不變量。與 `mgle.gle` 那些冪等投影的差別在此:那裡投影的是 INV-3 明文規定
    由參數化保證的東西,這裡沒有對應的規定。
    """
    if getattr(assignment, "is_dynamic", False):
        raise NotImplementedError("§4.1–§4.3 Sinkhorn + 隱式微分(T2)")
    return assignment.w
