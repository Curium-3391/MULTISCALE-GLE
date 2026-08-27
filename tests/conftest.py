"""全域測試設定 —— 內含 INV-6 的機械化。

INV-6 說「先在強制 `g≡0` 下驗證能量守恆,再開啟記憶」。寫成人類流程它會被繞過:
CI 一次跑全部,T3 的溫度偏差和 T1 的力 bug 同時飄紅,讀的人自然從最貴的那條開始查。
所以這裡把順序釘進 runner:**前一層有任何失敗,後面各層直接 skip**,理由行裡印出
是哪一層擋住的。

這不是保守做法,是 INV-6 的字面要求 —— 力的 bug 若在 `Γ ≠ 0` 的測試裡顯形,
它看起來就是「物理耗散」,不可證偽。
"""

from __future__ import annotations

import jax
import pytest

# 必須在任何 jnp 陣列生成前設定。float32 下 `O(Δt²)` 的能量振幅會沉進舍入噪聲,
# 收斂階擬合直接失效 —— 症狀長得像實作 bug,實則是測試環境 bug。
jax.config.update("jax_enable_x64", True)

# 層序。calibration 排最前:量測工具壞掉時,下面每一層的綠都不可信。
TIER_ORDER = ["calibration", "t0", "t1", "t2", "t2b", "t3", "t4", "t5"]
_TIER_INDEX = {name: i for i, name in enumerate(TIER_ORDER)}

_failed_tiers: dict[str, str] = {}


def _tier_of(item) -> str | None:
    for name in TIER_ORDER:
        if item.get_closest_marker(name) is not None:
            return name
    return None


def pytest_collection_modifyitems(config, items):
    """按層排序。未標層的測試排在最後,不參與門禁。"""
    items.sort(key=lambda it: _TIER_INDEX.get(_tier_of(it) or "", len(TIER_ORDER)))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    if report.failed and report.when in ("setup", "call"):
        tier = _tier_of(item)
        if tier is not None:
            _failed_tiers.setdefault(tier, item.nodeid)
    return report


def pytest_runtest_setup(item):
    tier = _tier_of(item)
    if tier is None:
        return
    my_rank = _TIER_INDEX[tier]
    for name, first_failure in _failed_tiers.items():
        if _TIER_INDEX[name] < my_rank:
            pytest.skip(
                f"INV-6 門禁:{name.upper()} 未通過({first_failure}),"
                f"{tier.upper()} 的結果在此之前不具意義 —— 先修前一層。"
            )


def pytest_report_header(config):
    return ("INV-6 門禁已啟用:層序 " + " → ".join(t.upper() for t in TIER_ORDER)
            + ";前層失敗則後層 skip。x64 已開啟。")


# ---------------------------------------------------------------- fixtures

@pytest.fixture(scope="session")
def toy():
    from testkit.systems import build_toy_system
    return build_toy_system()


@pytest.fixture(scope="session")
def key():
    return jax.random.key(0)
