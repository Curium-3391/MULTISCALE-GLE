"""BAOAB 分裂積分器(§6)。

```
B  p ← p + (Δt/2) F(q)
A  q ← q + (Δt/2) p/m
O  s ← e^{AΔt} s + η,   η ~ N(0, Σ_Δ)
A  q ← q + (Δt/2) p/m
B  p ← p + (Δt/2) F(q)
```

`g = 0` 時兩個半步 A 共用同一個 `p`,合起來就是一次完整漂移,整體逐字等同於
Velocity Verlet —— 辛、二階、能量有界振盪。O 步此時只動 `s`,對 `(q,p)` 是**嚴格的**
恆等映射,不是近似:`√g` 對稱耦合的兩條腿同時歸零,`p` 的更新式裡根本沒有 `s`。
T1 的逐位比對測試驗的就是這件事。

**O 步不是 S4 的 ZOH 離散化**(§6.2)。兩者的漂移部分 `e^{AΔt}` 確實是同一個對象,
但 S4 的 `(Ā, B̄)` 是純確定性 LTI 離散化,沒有噪聲協方差的對應物。FDT 正是掛在
`Σ_Δ` 這一項上 —— 補錯則定態溫度錯,而症狀是緩慢的溫度偏差,難查。
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl

from mgle import gle as _gle
from mgle.assign import weights
from mgle.coarse import cell_mass, forces, occupancy_gate

__all__ = ["o_step_operator", "coupled_generator", "coupled_o_step_operator",
           "port_metric", "coupling_gamma", "baoab_step"]


def _coupling_is_off(g) -> bool:
    """`g` 是否在**追蹤期**就確定為零。

    刻意要求靜態零而非執行期比較:兩條 O 步路徑的語意不同(定態公式 vs Van Loan),
    而 `g = 0` 那條必須對 `(q, p)` 是**逐位**恆等映射。寫成 `lax.cond` 會讓兩條都被
    追蹤,`expm` 的舍入滲進 `g = 0` 的路徑,`test_qp_is_independent_of_s_and_noise_at_g_zero`
    隨之失敗 —— 看起來像 INV-4 滲漏,實則是分派方式的問題(§6.2)。

    陣列型 `g`(逐單元)一律走耦合路徑,即使它恰好全零:那是執行期才知道的事。
    """
    return isinstance(g, (int, float)) and float(g) == 0.0


def o_step_operator(gle, kT: float, dt: float):
    """回傳 `(e^{AΔt}, chol(Σ_Δ))`。

    `Σ_Δ = P - e^{AΔt} P e^{AᵀΔt}`(§6.2 的 Lyapunov 形式)。`P` 取自
    `mgle.gle.stationary_covariance`,與 `sample_s` 同源 —— 兩邊必須是同一個 `P`,
    否則初態與傳播子各自偏一點、互相抵消,§10 T3 的協方差判據就驗不出東西。

    小 `dt` 下 `Σ_Δ ≈ 2 kT S Δt`,由 `λ_floor` 保證正定,故 Cholesky 恆可解;
    相減的相消誤差在 f64 下相對量級約 `eps/(2λ_floor Δt)`,可忽略。
    """
    A = _gle.drift_matrix(gle)
    P = _gle.stationary_covariance(gle, kT)
    expA = jsl.expm(A * dt)
    Sigma_delta = P - expA @ P @ expA.T
    Sigma_delta = 0.5 * (Sigma_delta + Sigma_delta.T)
    return expA, jnp.linalg.cholesky(Sigma_delta)


def baoab_step(state, model, dt: float, key):
    """BAOAB 一步。`g ≡ 0` 走定態公式的 O 步,`g > 0` 走 Van Loan 的耦合 O 步。

    **分派是追蹤期的靜態分支,不是執行期比較**(`_coupling_is_off`)。一律改走
    Van Loan 會在 `g = 0` 付出 `expm` 的舍入,而 T1 的逐位比對測試會因此失敗 ——
    看起來像 INV-4 滲漏。語意不同的兩條路徑不得用執行期條件切換(§6.2)。

    力在一步內算兩次(B 步各一次)。可以把上一步的末端力帶進 carry 省一半,
    但那要讓 `State` 多帶一個與物理無關的欄位,在 T1/T2 綠燈之前不值得 ——
    快取的力一旦與當前 `q` 不同步,症狀正是能量緩慢漂移。
    """
    from mgle.api import State

    inv_m = 1.0 / model.masses[:, None]
    q, p, s = state.q, state.p, state.s

    p = p + 0.5 * dt * forces(State(q=q, p=p, s=s), model)      # B
    q = q + 0.5 * dt * p * inv_m                                 # A

    if _coupling_is_off(model.g):                                # O
        expA, chol = o_step_operator(model.gle, model.cg.kT, dt)
        noise = jax.random.normal(key, s.shape, dtype=s.dtype)
        s = s @ expA.T + noise @ chol.T
    else:
        p, s = _coupled_o_step(State(q=q, p=p, s=s), model, dt, key)

    q = q + 0.5 * dt * p * inv_m                                 # A
    p = p + 0.5 * dt * forces(State(q=q, p=p, s=s), model)      # B

    return State(q=q, p=p, s=s)


def coupling_gamma(state, model):
    """`γ_I = √(g · h(m_I))`(INV-4 的 `√g` 對稱耦合 + INV-8 的平滑佔據度門控)。

    **「固定 `g`」不等於「固定 `γ`」。** `h(m_I)` 隨 `q` 變,所以 T3 即使 `g` 是外部
    給的常數,耦合仍是**狀態相關**的 —— `γ` 每一步都要重算,不能在追蹤期算一次帶著走。
    INV-4 的逐點抵消論證在這裡第一次真正受力:抵消必須對**當步的** `γ` 成立,而不是
    對某個預先算好的 `γ`。

    `√` 而非 `g·h` 本身:兩腿各拿一個 `√(g·h)`,乘起來才是 `g·h`(§5.3)。
    """
    w = weights(model.assignment, state.q)
    h = occupancy_gate(cell_mass(w), model.cg.m_c)
    return jnp.sqrt(jnp.asarray(model.g) * h)


def _coupled_o_step(state, model, dt: float, key):
    """`g > 0` 的 O 步:`(u, s)` 聯合精確傳播,再把 `Δu` 經同一個 `β` 回投到 `p`。

    `q` 在 O 步被凍結,故 `β`、`G`、`γ` 在這一步之內是常數,聯合系統是常係數 OU,
    可用 Van Loan 精確傳播(§6.2)。

    **回投必須經 `G` 的偽逆,理由是功率逐點抵消(INV-4)。** 端口結構規定粗粒側的
    衝量 `Δπ` 經**同一個 `β`** 回到細粒側:

        Δp_i = Σ_I β_iI Δπ_I     ⟹     Δu_I = Σ_J G_IJ Δπ_J

    故 `Δπ = G⁺ Δu`。`G` 在單元線性相關時奇異(§5.3b),用 `pinv` 而非 `solve` ——
    奇異方向上沒有可回投的動量,偽逆給的正是「該方向不動 `p`」。

    > **不可改成「直接把 `u_new` 寫回 `p`」**:那需要一個 `u → p` 的逆映射,而 `β`
    > 的零空間(細粒度內部運動)不在粗粒座標的像裡。硬寫回會把細模的動量一併改掉,
    > 破壞的正是 §5.3 那條逐點抵消,而症狀是能量緩慢漂移 —— 與 INV-4 的失效模式同型。
    """
    beta, G = port_metric(state, model)
    gamma = coupling_gamma(state, model)
    p, s = state.p, state.s
    M, dim = G.shape[0], p.shape[1]

    phi, sq, n_u = coupled_o_step_operator(model.gle, model.cg.kT, dt, G, gamma)

    u = (beta / model.masses[:, None]).T @ p                    # (M, dim)
    x = jnp.concatenate([u.reshape(-1), s.reshape(-1)])
    noise = jax.random.normal(key, x.shape, dtype=x.dtype)
    x = phi @ x + sq @ noise

    du = x[:n_u].reshape(M, dim) - u
    return p + beta @ jnp.linalg.pinv(G) @ du, x[n_u:].reshape(s.shape)

def port_metric(state, model):
    """端口度量 `G_IJ = Σ_i β_iI β_iJ / m_i`,以及 `β_iI = w_iI/(m_I + ε_reg)`。

    **SPEC 從未寫過這一步該長什麼樣。** §5.3 的耦合寫在 `Q̇` 上,而被積分的動量是
    細粒度的 `p_i`;把 `p` 映到 `Q̇` 需要一個度量,把 `Cᵀ s` 的回投映回 `p` 也需要。
    兩邊用**同一個** `β`,功率才逐點抵消(§5.3 的恆等式)——這是 INV-4 在離散側的形式。

    `G` 在一步之內是常數(`q` 在 O 步被凍結),故可進 `expm`。
    """
    w = weights(model.assignment, state.q)
    m = cell_mass(w)
    beta = w / (m + model.cg.eps_reg)[None, :]
    return beta, (beta / model.masses[:, None]).T @ beta


def coupled_generator(gle, G, gamma):
    """凍結 `q` 後 `(u, s)` 線性 SDE 的生成元,`u_I ≡ Q̇_I`。

        u̇_I = -Σ_J G_IJ γ_J Cᵀ s_J
        ṡ_I =  A s_I + γ_I C u_I

    兩個非對角塊都用**同一個 `C`**:`u→s` 用 `C`,`s→u` 用 `Cᵀ`。`G = I`、`γ` 均勻時
    兩者恰為負轉置,亦即該部分反對稱、不產生功率 —— 這是 §5.3 逐點抵消論證的離散形式,
    也是 INV-3「禁止獨立的 `B`」在本層的可檢查後果:獨立的 `B` 會破壞這個負轉置關係。
    """
    A = _gle.drift_matrix(gle)
    C = gle.C
    M = gamma.shape[0]
    d_s, dim = A.shape[0], C.shape[1]
    n_u, n_s = M * dim, M * d_s

    # A_us[(I,d),(J,a)] = -G[I,J]·γ[J]·C[a,d]
    a_us = (-G[:, None, :, None] * gamma[None, None, :, None]
            * C.T[None, :, None, :]).reshape(n_u, n_s)
    # A_su[(I,a),(J,d)] = δ_IJ·γ[I]·C[a,d]
    a_su = (gamma[:, None, None, None] * C[None, :, None, :]
            * jnp.eye(M, dtype=G.dtype)[:, None, :, None]).reshape(n_s, n_u)

    big = jnp.zeros((n_u + n_s, n_u + n_s), dtype=A.dtype)
    big = big.at[:n_u, n_u:].set(a_us)
    big = big.at[n_u:, :n_u].set(a_su)
    big = big.at[n_u:, n_u:].set(jnp.kron(jnp.eye(M, dtype=A.dtype), A))
    return big, n_u


def coupled_o_step_operator(gle, kT: float, dt: float, G, gamma):
    """耦合 O 步的精確傳播子 `(Φ, √Q, n_u)`,噪聲協方差走 **Van Loan 積分**。

    **不可用 §6.2 的定態公式,但理由不是「沒有定態」。** 直接解聯合 Lyapunov 之後
    (§6.2 已更正):`s` 的定態**恆為 `P`**,與 `γ` 無關;沒有定態的是 `u` 區塊,
    而且只在 `γ_I = 0` 時 —— 該 slot 的粗粒速度完全脫耦、無阻尼。真正的理由是
    **`Q` 本來就是有限時間積分**,這個積分不需要定態存在就有定義:

        Q = ∫₀^Δt e^{A_big τ} K Kᵀ e^{A_bigᵀ τ} dτ = Φ₁₂ Φᵀ
        其中 expm([[A_big, KKᵀ], [0, -A_bigᵀ]]·Δt) = [[Φ, Φ₁₂], [0, e^{-A_bigᵀΔt}]]

    **定態公式是本式在「該子系統定態存在」時的退化情形,而且是恆等不是近似**:`P` 存在時
    `d/dτ[e^{Aτ}Pe^{Aᵀτ}] = -e^{Aτ}ΣΣᵀe^{Aᵀτ}`,兩邊積分即得
    `∫ = P - e^{AΔt}Pe^{AᵀΔt}`。實測相對差 8.6e-14。

    `√Q` 用對稱特徵分解而非 Cholesky:`γ = 0` 時 `u` 區塊完全沒有噪聲,`Q` 在該區塊
    奇異,Cholesky 會失敗。

    > **本函數由 `_coupled_o_step` 呼叫(T3)。**`g ≡ 0` 仍走 `o_step_operator` 的定態公式,分派由**追蹤期
    > 靜態分支**決定(`_coupling_is_off`)—— 一律改走 Van Loan 會在 `g = 0` 付出
    > `expm` 的舍入,`test_qp_is_independent_of_s_and_noise_at_g_zero` 的逐位比對隨之失效。
    """
    A = _gle.drift_matrix(gle)
    Sigma = _gle.diffusion_matrix(gle, kT)
    big, n_u = coupled_generator(gle, G, gamma)
    n = big.shape[0]
    M = gamma.shape[0]

    kkt = jnp.zeros((n, n), dtype=A.dtype)
    kkt = kkt.at[n_u:, n_u:].set(jnp.kron(jnp.eye(M, dtype=A.dtype), Sigma @ Sigma.T))

    zero = jnp.zeros((n, n), dtype=A.dtype)
    expanded = jsl.expm(jnp.block([[big, kkt], [zero, -big.T]]) * dt)
    phi = expanded[:n, :n]
    q = expanded[:n, n:] @ phi.T
    return phi, _psd_factor(q), n_u


def _psd_factor(q):
    """對稱 PSD 平方根。耦合後的噪聲協方差在 `u` 區塊奇異,不能用 Cholesky。"""
    q = 0.5 * (q + q.T)
    vals, vecs = jnp.linalg.eigh(q)
    return vecs * jnp.sqrt(jnp.clip(vals, 0.0))
