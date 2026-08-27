"""全域测试设定 —— 内含 INV-6 的机械化。

INV-6 说「先在强制 `g≡0` 下验证能量守恒,再开启记忆」。写成人类流程它会被绕过:
CI 一次跑全部,T3 的温度偏差和 T1 的力 bug 同时飘红,读的人自然从最贵的那条开始查。
所以这里把顺序钉进 runner:**前一层有任何失败,后面各层直接 skip**,理由行里印出
是哪一层挡住的。

这不是保守做法,是 INV-6 的字面要求 —— 力的 bug 若在 `Γ ≠ 0` 的测试里显形,
它看起来就是「物理耗散」,不可证伪。
"""

from __future__ import annotations

import jax
import pytest

# 必须在任何 jnp 阵列生成前设定。float32 下 `O(Δt²)` 的能量振幅会沉进舍入噪声,
# 收敛阶拟合直接失效 —— 症状长得像实作 bug,实则是测试环境 bug。
jax.config.update("jax_enable_x64", True)

# 层序。calibration 排最前:量测工具坏掉时,下面每一层的绿都不可信。
TIER_ORDER = ["calibration", "t0", "t1", "t2", "t3", "t4", "t5"]
_TIER_INDEX = {name: i for i, name in enumerate(TIER_ORDER)}

_failed_tiers: dict[str, str] = {}


def _tier_of(item) -> str | None:
    for name in TIER_ORDER:
        if item.get_closest_marker(name) is not None:
            return name
    return None


def pytest_collection_modifyitems(config, items):
    """按层排序。未标层的测试排在最后,不参与门禁。"""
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
                f"INV-6 门禁:{name.upper()} 未通过({first_failure}),"
                f"{tier.upper()} 的结果在此之前不具意义 —— 先修前一层。"
            )


def pytest_report_header(config):
    return ("INV-6 门禁已启用:层序 " + " → ".join(t.upper() for t in TIER_ORDER)
            + ";前层失败则后层 skip。x64 已开启。")


# ---------------------------------------------------------------- fixtures

@pytest.fixture(scope="session")
def toy():
    from testkit.systems import build_toy_system
    return build_toy_system()


@pytest.fixture(scope="session")
def key():
    return jax.random.key(0)
