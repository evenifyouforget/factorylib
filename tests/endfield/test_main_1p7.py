"""Tests for the Endfield 1.7 additions to factorylib.endfield.main
(Forge of Luminance arrays, Forge of Equilibrium, NWEZ rebuilding quota,
sellable diversity penalty).

The golden objectives below were captured by running the CLI on this
branch, the same way test_main_golden.py does for 1.4. They pin current
behavior so that later changes to the 1.7 model are noticed; they are not
independently derived "correct" answers.
"""

from __future__ import annotations

import re
import shlex
import sys
from fractions import Fraction
from pathlib import Path

import pytest

import factorylib.endfield.main as endfield_main
from factorylib.endfield.main import calculate_array_efficiency, main

# Supply flags shared by the README's 1.7 examples.
SUPPLY_1P7 = ["-O", "600", "-F", "120", "-C", "600", "-I", "540", "-X", "250"]
MIXED_1P7 = ["-t", "mixed", *SUPPLY_1P7, "-M", "16", "-L"]

README_SELLABLE_GOLDEN = 5294.577230000028
MIXED_L_GOLDEN = 20002.910068430203
MIXED_L_QUOTA_GOLDEN = 20078.3533875915
MIXED_L_QUOTA_MAX_GOLDEN = 39640.71823835524
MIXED_L_DIVERSITY_GOLDEN = 19592.17063350892
README_GUIDE_GOLDEN = 19382.085670980054

_SCORE_RE = re.compile(r"Maximized score: (\S+)")
QUOTA_RECIPE = "North Wuling EZ Rebuilding: Deliver to Depot"


def _run_main(argv, capsys):
    old_argv = sys.argv
    sys.argv = ["factorylib-endfield", *argv]
    try:
        main()
    finally:
        sys.argv = old_argv
    return capsys.readouterr().out


def quota_multiples(report: str) -> float | None:
    """Multiples of the NWEZ depot recipe in the "Recipes Used" list (None
    if absent). Printed as "1/10" or "[1/10 = 0.1]" depending on the mode."""
    match = re.search(
        rf"^- (?:\[(\S+) = [^\]]+\]|(\S+)) multiples of {re.escape(QUOTA_RECIPE)}",
        report,
        re.M,
    )
    if match is None:
        return None
    return float(Fraction(match.group(1) or match.group(2)))


def _score(output: str) -> float:
    match = _SCORE_RE.search(output)
    assert match is not None, "report did not contain a 'Maximized score' line"
    return float(match.group(1))


# -- calculate_array_efficiency ----------------------------------------------


def test_array_efficiency_with_the_default_five_cell_belt():
    """With 5 cells per belt every pulse sees each item exactly once, so
    the belt-adjusted efficiency equals the per-stack-height base chance."""
    light_dark, eq = calculate_array_efficiency()
    assert light_dark[0] is None
    assert light_dark[1:] == pytest.approx([0.2, 0.4, 0.6, 1.0])
    assert eq[:2] == [None, None]
    assert eq[2] == pytest.approx(0.4)
    assert eq[3] is None
    assert eq[4] == pytest.approx(0.8)


def test_array_efficiency_with_a_longer_belt(monkeypatch):
    """A 10-cell belt passes every item through two pulses, so each item
    gets two independent chances: 1 - (1 - p)**2."""
    monkeypatch.setattr(endfield_main, "LUMINANCE_CELLS_PER_BELT", 10)
    light_dark, eq = calculate_array_efficiency()
    assert light_dark[1:] == pytest.approx(
        [1 - (1 - p) ** 2 for p in (0.2, 0.4, 0.6, 1.0)]
    )
    assert eq[2] == pytest.approx(1 - (1 - 0.4) ** 2)
    assert eq[4] == pytest.approx(1 - (1 - 0.8) ** 2)


def test_array_efficiency_with_a_partial_extra_pulse(monkeypatch):
    """With 7 cells, phases 0-2 give one hit and phases 3-4 give two."""
    monkeypatch.setattr(endfield_main, "LUMINANCE_CELLS_PER_BELT", 7)
    light_dark, _ = calculate_array_efficiency()
    p = 0.4
    expected = 0.2 * 3 * p + 0.2 * 2 * (1 - (1 - p) ** 2)
    assert light_dark[2] == pytest.approx(expected)


def test_array_efficiency_is_monotonic_in_stack_height():
    light_dark, eq = calculate_array_efficiency()
    values = [v for v in light_dark if v is not None]
    assert values == sorted(values)
    assert eq[4] > eq[2]


# -- golden objectives -------------------------------------------------------


def test_readme_sellable_1p7_golden_objective(capsys):
    argv = "-O 600 -F 120 -C 600 -I 540 -X 340 -T 12 -M 16 -L".split()
    output = _run_main(argv, capsys)
    assert _score(output) == pytest.approx(README_SELLABLE_GOLDEN)


def test_mixed_with_forge_of_luminance_golden_objective(capsys):
    output = _run_main(MIXED_1P7, capsys)
    assert _score(output) == pytest.approx(MIXED_L_GOLDEN)
    assert QUOTA_RECIPE not in output


def test_nwez_rebuilding_goal_golden_objective_and_recipe_used(capsys):
    output = _run_main([*MIXED_1P7, "-z", "nonzero"], capsys)
    assert _score(output) == pytest.approx(MIXED_L_QUOTA_GOLDEN)
    assert QUOTA_RECIPE in output


def test_nwez_max_mode_delivers_the_full_quota(capsys):
    """ "-z max" rewards every delivery linearly, so the depot recipe runs
    at its cap of 1 multiple (the full 30/30/60 per minute) instead of the
    token amount "-z nonzero" settles for."""
    output = _run_main([*MIXED_1P7, "-z", "max"], capsys)
    assert _score(output) == pytest.approx(MIXED_L_QUOTA_MAX_GOLDEN)
    assert quota_multiples(output) == pytest.approx(1.0)


def test_sellable_diversity_penalty_costs_score(capsys):
    plain = _score(_run_main([*MIXED_1P7, "-D", "2400"], capsys))
    penalized = _score(_run_main([*MIXED_1P7, "-D", "2400", "-d"], capsys))
    assert penalized == pytest.approx(MIXED_L_DIVERSITY_GOLDEN)
    assert penalized < plain


def test_readme_guide_command_golden_objective(capsys):
    argv = ["-f", *MIXED_1P7, "-D", "2400", "-P", "11000", "-z", "nonzero", "-d"]
    output = _run_main(argv, capsys)
    assert _score(output) == pytest.approx(README_GUIDE_GOLDEN)
    assert QUOTA_RECIPE in output


def test_forge_of_luminance_is_off_without_the_flag(capsys):
    """Without -L no Forge of Luminance recipe is built, so the 1.4
    default scenario is unchanged by the 1.7 additions."""
    output = _run_main(["-t", "sellable"], capsys)
    assert "Forge of Luminance" not in output
    assert _score(output) == pytest.approx(2293.8239875000017)


# -- array and belt pools stay separate ---------------------------------------


def test_light_dark_and_equilibrium_arrays_have_separate_pools(capsys):
    """Regression for a naming bug where the Dark arrays and the belts
    were named "L-Array T{i}" / "Belt in L-Array T{i}" too, so the
    Light, Dark and Equilibrium arrays silently shared capacity."""
    output = _run_main([*MIXED_1P7, "-D", "2400"], capsys)
    headings = set(re.findall(r"^### ((?:Belt in )?[LDE]-Array T\d)", output, re.M))
    for tier in range(1, 5):
        assert f"L-Array T{tier}" in headings
        assert f"D-Array T{tier}" in headings
        assert f"Belt in L-Array T{tier}" in headings
        assert f"Belt in D-Array T{tier}" in headings
    for tier in (2, 4):
        assert f"E-Array T{tier}" in headings
        assert f"Belt in E-Array T{tier}" in headings
    assert "E-Array T1" not in headings
    assert "E-Array T3" not in headings


# -- README examples ----------------------------------------------------------


def _readme_commands() -> list[list[str]]:
    readme = Path(__file__).resolve().parents[2] / "README.md"
    commands = []
    for block in re.findall(r"```sh\n(.*?)```", readme.read_text(), re.S):
        for line in block.splitlines():
            if "-m factorylib.endfield" not in line:
                continue
            # Drop the shell redirect; output goes to the report we parse.
            line = line.split(">")[0]
            parts = shlex.split(line.split("-m factorylib.endfield", 1)[1])
            # Drop "-o PATH": rendering the diagram is covered elsewhere
            # and is slow for these larger scenarios.
            if "-o" in parts:
                i = parts.index("-o")
                del parts[i : i + 2]
            commands.append(parts)
    return commands


def test_readme_examples_were_found():
    assert len(_readme_commands()) >= 5


@pytest.mark.parametrize("argv", _readme_commands(), ids=lambda a: " ".join(a)[:60])
def test_every_readme_example_runs(argv, capsys):
    if "-h" in argv:
        with pytest.raises(SystemExit) as excinfo:
            _run_main(argv, capsys)
        assert excinfo.value.code == 0
        return
    output = _run_main(argv, capsys)
    assert "# Result 0:" in output
    assert _score(output) > 0
