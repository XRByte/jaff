# ABOUTME: PRIZMO dust lines (species with DUST) while grain physics is unsupported:
# ABOUTME: categorised freeze_out / desorption with rate 0, warned about (an error if strict)

import pytest

from jaff.errors import ParserError
from tests.helpers.jaff_logs import jaff_records

FREEZE = "CO -> CO_DUST         []"
EVAPORATE = "CO_DUST -> CO         []    1390."


def _rxn(net, verbatim):
    return next(r for r in net.reactions if r.verbatim == verbatim)


def test_freeze_out_is_categorised_with_a_zero_rate(make_network):
    rxn = _rxn(make_network([FREEZE, EVAPORATE]), "CO -> CO(ice)")

    assert rxn.categories.key == "1_body|thermal|freeze_out"
    assert float(rxn.rate.coefficient) == pytest.approx(0.0)


def test_evaporation_is_categorised_with_a_zero_rate(make_network):
    rxn = _rxn(make_network([FREEZE, EVAPORATE]), "CO(ice) -> CO")

    assert rxn.categories.key == "1_body|thermal|desorption"
    assert float(rxn.rate.coefficient) == pytest.approx(0.0)


def test_evaporation_keeps_its_binding_energy(make_network):
    rxn = _rxn(make_network([FREEZE, "CO_DUST -> CO [] 1.39d3"]), "CO(ice) -> CO")

    assert rxn._metadata["binding_energy"] == pytest.approx(1390.0)


def test_evaporation_needs_a_binding_energy(make_network):
    with pytest.raises(ParserError, match="binding energy"):
        make_network([FREEZE, "CO_DUST -> CO [] 1e3 * Tgas"])


def test_dust_on_both_sides_is_an_error(make_network):
    with pytest.raises(ParserError, match="dust reaction"):
        make_network(["CO_DUST + H_DUST -> HCO_DUST [] 1e-10"])


def test_an_empty_rate_is_an_error(make_network):
    with pytest.raises(ParserError, match="empty rate") as error:
        make_network(["H + H -> H2 [] 1e-17", "H + H -> H2 []"])

    assert "Line number: 2" in str(error.value)


def test_dust_reactions_are_warned_about(make_network, caplog):
    with jaff_records(caplog) as records:
        make_network([FREEZE, EVAPORATE])

    warnings = [r.message for r in records if "grain physics" in r.message]
    assert len(warnings) == 1
    assert "CO -> CO(ice)" in warnings[0]
    assert "CO(ice) -> CO" in warnings[0]


def test_dust_reactions_are_an_error_when_strict(make_network):
    with pytest.raises(ParserError, match="grain physics"):
        make_network([FREEZE, EVAPORATE], strict=True)


def test_no_warning_without_dust_reactions(make_network, caplog):
    with jaff_records(caplog) as records:
        make_network(["H + H -> H2 [] 1e-17", "H2 -> H + H [] 1e-17"])

    assert not [r for r in records if "grain physics" in r.message]
