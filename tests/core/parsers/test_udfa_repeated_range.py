# ABOUTME: UDFA lines that repeat one temperature range (UMIST 7244, 7246) keep one copy
# ABOUTME: and warn, so duplicate_policy = "sum" does not double them

import math

import pytest

from jaff.core.parsers.network._formats.udfa.reaction import UdfaReaction
from tests.helpers.jaff_logs import jaff_records

REPEATED = (
    "7244:NN:CH4:CN:HCN:CH3:::2:6.93e-13:2.51:-20.93:160:300:M:B:"
    '"10.1016/0009-2614(93)87083-B":"Sims I et al":'
    "6.93e-13:2.51:-20.93:160:300:M:B:"
    '"10.1016/0009-2614(93)87083-B":"Sims I et al":'
)


def _parse(line, state=None):
    return UdfaReaction().parse(line, 7, {} if state is None else state, "r.rates")


def test_a_repeated_range_becomes_one_segment():
    segments = _parse(REPEATED)

    assert len(segments) == 1
    assert (segments[0]["tmin"], segments[0]["tmax"]) == (160.0, 300.0)


def test_the_repeat_is_recorded_for_a_warning():
    state = {}
    _parse(REPEATED, state)

    assert state["repeated_ranges"] == [7]


def test_same_range_with_other_parameters_is_kept():
    line = REPEATED.replace(
        "6.93e-13:2.51:-20.93:160:300:M:B:", "1e-12:0:0:160:300:M:B:", 1
    )

    assert len(_parse(line)) == 2


@pytest.mark.parametrize("policy", ["preserve-first", "sum"])
def test_the_network_rate_is_not_doubled(make_network, caplog, policy):
    with jaff_records(caplog) as records:
        net = make_network([REPEATED], reactions={"duplicate_policy": policy})

    rate = net.reactions[0].rate.coefficient.subs(net.symbols.tgas, 200.0)
    expected = 6.93e-13 * (200.0 / 300.0) ** 2.51 * math.exp(20.93 / 200.0)
    assert float(rate) == pytest.approx(expected, rel=1e-12, abs=0)
    assert sum("repeat a temperature range" in r.message for r in records) == 1
