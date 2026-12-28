# ABOUTME: KIDA rows whose formula JAFF cannot compute (grain formulas 0, 10, 11 or an
# ABOUTME: unknown number) are reported: a warning, or a ParserError when strict

import pytest

from jaff.errors import ParserError
from tests.helpers.jaff_logs import jaff_records

# Real kida.uva.2024 rows (file line in the comment).
# line 7951: ITYPE 0, formula 0 (grain charging)
GRAIN_CHARGING = "GRAIN0     e-                     GRAIN-                                                   3.400e-03  5.000e-01  0.000e+00 1.00e+00 0.00e+00 logn  0  -9999   9999  0  7352 1  1"
# line 7964: ITYPE 10, formula 10 (H2 formation on grains)
XH_TO_H2 = "XH         XH                     H2                                                       1.000e+00  0.000e-00  0.000e+00 1.00e+00 0.00e+00 logn 10  -9999   9999 10  7365 1  1"
# line 7965: ITYPE 11, formula 11 (H sticking to grains)
H_TO_XH = "H                                 XH                                                       7.920e-05  5.000e-01  0.000e+00 1.00e+00 0.00e+00 logn 11  -9999   9999 11  7366 1  1"
# line 7973: ITYPE 4, formula 3 (Kooij)
KOOIJ = "C+         CS2                    CS+        CS                                            1.000E-09  0.000E+00  0.000E+00 2.00e+00 0.00e+00 logn  4  -9999   9999  3  7374 1  1"
# line 7974 with its formula changed from 3 to 9, a number KIDA does not define
UNKNOWN = "H+         CS2                    HCS+       S                                             1.000E-09  0.000E+00  0.000E+00 2.00e+00 0.00e+00 logn  4  -9999   9999  9  7375 1  1"
# networks/GOW/GOW.jet line 47: formula 7, a rate from the .jfunc file
JFUNC = "H          CR                     H+         e-                                            0.000e+00  0.000e+00  0.000e+00 2.00e+00 0.00e+00 logn  1  -9999   9999  7     1 1  1"


def _warnings(make_network, caplog, lines):
    with jaff_records(caplog) as records:
        make_network(lines, funcfile=False)

    return [r.message for r in records if "KIDA formula" in r.message]


def test_grain_formulas_are_warned_about(make_network, caplog):
    warnings = _warnings(make_network, caplog, [GRAIN_CHARGING, XH_TO_H2, H_TO_XH, KOOIJ])

    assert len(warnings) == 1
    assert "grain physics" in warnings[0]
    for reaction in ("GRAIN0 + e- -> GRAIN-", "XH + XH -> H2", "H -> XH"):
        assert reaction in warnings[0]
    assert "C+ + CS2" not in warnings[0]


def test_grain_formulas_are_an_error_when_strict(make_network):
    with pytest.raises(ParserError, match="grain physics"):
        make_network([GRAIN_CHARGING, KOOIJ], funcfile=False, strict=True)


def test_unknown_formula_is_warned_about(make_network, caplog):
    warnings = _warnings(make_network, caplog, [UNKNOWN, KOOIJ])

    assert len(warnings) == 1
    assert "KIDA formula 9 is unknown" in warnings[0]
    assert "H+ + CS2 -> HCS+ + S" in warnings[0]


def test_unknown_formula_is_an_error_when_strict(make_network):
    with pytest.raises(ParserError, match="KIDA formula 9 is unknown"):
        make_network([UNKNOWN, KOOIJ], funcfile=False, strict=True)


def test_supported_formulas_and_jfunc_placeholder_are_silent(make_network, caplog):
    assert not _warnings(make_network, caplog, [KOOIJ, JFUNC])
