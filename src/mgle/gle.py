"""GLE 記憶核的結構性參數化(INV-3)與定態統計。

INV-3 的立場是:`Γ` 的正實性由**參數化結構**保證,不靠數值檢查。本模組因此把
約束寫成**冪等投影**而不是斷言 —— `tril`、對角下限、反對稱化,對已經合法的輸入
逐位不變,對不合法的輸入直接投影回約束集。差別在於:斷言會在某個沒人看的日誌裡
印一行然後繼續跑,投影則使得「持有一個非法的 `A`」在型別上就不可能。

§10 T3 另有一組**一次性結構檢查**(`L` 是否下三角、`Σ` 是否在優化器參數列表裡、
`Γ` 兩側是否同一個 `C`、`K` 是否嚴格反對稱)。那組檢查驗的是**參數是怎麼來的**,
本模組的投影管不到 —— 一個被獨立學習的 `Σ` 不會因為這裡投影過就變成推導量。
兩者不重疊,都需要。

本模組刻意不 import `mgle.api`:它只需要物件上有 `.L`、`.K`、`.lambda_floor`,
不需要知道那是哪個 dataclass。這樣 api 可以單向 import 本模組而不產生循環。
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

__all__ = [
    "effective_L",
    "effective_K",
    "drift_matrix",
    "diffusion_matrix",
    "stationary_covariance",
    "sample_s",
]


def effective_L(gle) -> jax.Array:
    """把 `L` 投影到約束集:下三角,且對角 `≥ λ_floor`。

    對角下限不是數值保險,是 §5.3 明列的第二個逃逸口:`L` 對角趨零 ⟹ `S = LLᵀ`
    趨奇異 ⟹ `λ_min(A) → 0` ⟹ `τ_M → ∞`,§14 的整條量級鏈失效。附帶好處是
    `τ_M` 因此獲得由構造保證的上界 `1/λ_floor`,死鎖判定有先驗可查的量。

    投影是冪等的:合法的 `L`(下三角、對角經 softplus 後恆正且已達下限)原樣返回。
    softplus 本身屬於「原始參數 → `L`」那一段,不在這裡 —— 這裡收到的已經是 `L`。
    """
    L = jnp.tril(gle.L)
    diag = jnp.maximum(jnp.diagonal(L), gle.lambda_floor)
    return L - jnp.diag(jnp.diagonal(L)) + jnp.diag(diag)


def effective_K(gle) -> jax.Array:
    """把 `K` 投影到反對稱矩陣:`(K - Kᵀ)/2`。對已反對稱的 `K` 逐位不變。

    `K` 反對稱是 `A + Aᵀ = -2S` 的前提,而該式又是「存在合法 `Σ`」的必要條件
    (§5.3)。對稱分量漏進來,Lyapunov 方程的解就不再是 `kT·I`,定態溫度隨之偏掉。
    """
    K = gle.K
    return 0.5 * (K - K.T)


def drift_matrix(gle) -> jax.Array:
    """`A = -L Lᵀ + K`(INV-3)。

    這是 port-Hamiltonian / GENERIC 的標準分解:`-LLᵀ` 是不可逆塊,`K` 是可逆塊。
    `K` 自由貢獻複本徵值,故振盪型記憶核不受限制 —— §11-4 已把「表達力損失」
    移出已接受近似,靠的就是這個形式。

    **禁止改用 HiPPO/S4 的預設 `A`**:那些矩陣沒有 `A + Aᵀ ≺ 0` 的保證,
    正實性隨即退回成需要驗證的性質。
    """
    L = effective_L(gle)
    return -(L @ L.T) + effective_K(gle)


def diffusion_matrix(gle, kT: float) -> jax.Array:
    """`Σ = √(2 kT) · L` —— **推導量,不獨立學習**(INV-3)。

    由 `A + Aᵀ = -2 L Lᵀ` 與 Lyapunov 方程,`Σ Σᵀ = 2 kT L Lᵀ` 是「定態協方差為
    `kT·I`」逼出來的唯一選擇。把 `Σ` 當獨立參數學,就等於允許系統學到一個與摩擦
    不匹配的噪聲幅值 —— 症狀是緩慢的溫度偏差,沒有錯誤訊息。
    """
    return jnp.sqrt(2.0 * kT) * effective_L(gle)


def stationary_covariance(gle, kT: float) -> jax.Array:
    """解 `A P + P Aᵀ = -Σ Σᵀ`,回傳 `P`(§5.3)。

    **刻意去解,而不是直接回傳 `kT·I`。** 由 INV-3 的參數化,答案結構上就是
    `kT·I`,硬寫一個常數也能讓 T0 通過 —— 但那樣寫,`Σ` 被誤獨立學習時
    (INV-3 明列的唯一逃逸口)這個函式仍然回傳漂亮的 `kT·I`,不一致被吞掉,
    要到 T3 量定態溫度時才以「緩慢溫度偏差」的面目出現。去解方程,則同一個
    不一致在這裡就露出來。這是 §5.3 那條實作提示的字面實作。

    解法:`d_s` 很小,直接把方程 Kronecker 向量化成 `d_s² × d_s²` 的線性系統。
    不需要 Bartels–Stewart,也不需要 SciPy —— 後者無法進 JIT 與反傳。
    """
    A = drift_matrix(gle)
    Sigma = diffusion_matrix(gle, kT)
    Q = Sigma @ Sigma.T

    d = A.shape[0]
    eye = jnp.eye(d, dtype=A.dtype)
    M = jnp.kron(eye, A) + jnp.kron(A, eye)
    P = jnp.linalg.solve(M, -Q.reshape(-1)).reshape(d, d)
    # P 在數學上對稱;對稱化只消掉線性求解帶進來的 O(eps) 不對稱,不掩蓋任何東西。
    return 0.5 * (P + P.T)


def sample_s(key, gle, cg, shape) -> jax.Array:
    """從 `N(0, P)` 精確採樣(§10 T0)。`shape` 的末軸為 `d_s`。

    協方差取自 `stationary_covariance`,不取捷徑寫成 `√kT · z`:採樣器與定態
    協方差必須是同一個來源,否則「實測協方差偏離 `P`」這個 T3 的判據會因為兩邊
    各錯一半而互相抵消。
    """
    P = stationary_covariance(gle, cg.kT)
    chol = jnp.linalg.cholesky(P)
    z = jax.random.normal(key, shape, dtype=P.dtype)
    return z @ chol.T
