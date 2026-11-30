"""Invariants that must hold for any 1.7 plan, independent of the exact
optimum (so they don't need re-capturing when the model is retuned).

Stacked on test_main_1p7.py, whose scenario constants are reused.
"""

from __future__ import annotations

import contextlib
import io
import re
import sys

import pytest

from factorylib.endfield.main import main

from .test_main_1p7 import MIXED_1P7, quota_multiples

# Mixed scenarios exercising the 1.7 code paths; "-f" snaps recipe
# multiples to nice fractions, which is where rounding could break balances.
SCENARIOS = {
    "mixed-L": [*MIXED_1P7],
    "mixed-L-quota": [*MIXED_1P7, "-z", "nonzero"],
    "mixed-L-quota-max": [*MIXED_1P7, "-z", "max"],
    "mixed-L-diversity": [*MIXED_1P7, "-D", "2400", "-d"],
    "guide": ["-f", *MIXED_1P7, "-D", "2400", "-P", "11000", "-z", "nonzero", "-d"],
}

_NET_RE = re.compile(r"^### (.+) \(net (\S+)\)$", re.M)


@pytest.fixture(scope="module", params=list(SCENARIOS), ids=list(SCENARIOS))
def report(request):
    """The CLI's report for each scenario (run once per module)."""
    buf = io.StringIO()
    old_argv = sys.argv
    sys.argv = ["factorylib-endfield", *SCENARIOS[request.param]]
    try:
        with contextlib.redirect_stdout(buf):
            main()
    finally:
        sys.argv = old_argv
    return buf.getvalue()


def test_no_material_ends_with_a_negative_balance(report, request):
    """The model's core constraint: every material's net balance >= 0, up
    to float noise. Not checked for the "-f" scenario: snapping recipe
    multiples to nice fractions after solving is documented as not
    guaranteed feasible, and the size of the deficit varies between
    platforms (e.g. -0.04/min of HC Wuling Battery locally, -0.17/min of
    Luminarite on CI), so a bound there would be flaky."""
    if "-f" in SCENARIOS[request.node.callspec.id]:
        pytest.skip("-f snapping is not guaranteed feasible")
    nets = _NET_RE.findall(report)
    assert nets, "balance sheet not found in report"
    for name, net in nets:
        value = float(net.removesuffix("/min"))
        assert value >= -1e-6, f"{name} has negative net balance {net}"


def test_nwez_quota_delivery_is_positive_and_at_most_the_real_rate(report, request):
    """The depot recipe consumes 30/30/60 per multiple and is capped at 1
    multiple, so what's delivered can't exceed the real 30/30/60-per-minute
    consumption rate. With "-z" it must also be nonzero; without it the
    recipe must not appear."""
    multiples = quota_multiples(report)
    if "-z" not in SCENARIOS[request.node.callspec.id]:
        assert multiples is None
        return
    assert multiples is not None
    assert 0 < multiples <= 1 + 1e-9
    if "max" in SCENARIOS[request.node.callspec.id]:
        assert multiples == pytest.approx(1.0)
