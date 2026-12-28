# ABOUTME: KIDA parser: processes the bucket of fixed-width KIDA reaction lines
# ABOUTME: Registered with the format-parser registry

"""KIDA parser: a single fixed-width reaction line-type."""

from __future__ import annotations

from ......errors import ParserError
from .._parser import Parser, register
from .._record import ParsedRecord, ParseResult
from .reaction import KIDA_GRAIN_FORMULAS, KIDA_OPEN_TMAX, KidaReaction


@register
class KidaParser(Parser):
    """Parses the KIDA fixed-width reaction format."""

    name = "kida"
    priority = 80

    def __init__(self):
        self.handlers = [KidaReaction()]

    def process(self, records) -> ParseResult:
        """Parse each KIDA reaction record into a :class:`ParsedRecord`."""
        state = self._initial_state()
        by_name = {h.name: h for h in self.handlers}
        parsed = []

        for rec in records:
            handler = by_name[rec.format]
            parsed.append((rec, handler.parse(rec.line, rec.nline, state, self.file)))

        _resolve_open_tmax([fields for _, fields in parsed])

        reactions = [
            ParsedRecord(
                **fields,
                source_index=rec.source_index,
                nline=rec.nline,
                sub_order=rec.sub_order,
            )
            for rec, fields in parsed
        ]

        return ParseResult(reactions, {})

    def post_process(self, network) -> None:
        """Report the reactions whose formula JAFF cannot compute.

        Their rate is 0: the grain formulas (:data:`KIDA_GRAIN_FORMULAS`) wait on
        grain physics, and an unknown formula number has no rate law.  Each group
        gets one warning, or an error when the network is ``strict``.

        Raises
        ------
        ParserError
            If the network is ``strict`` and has such reactions.
        """
        by_formula: dict[int, list[str]] = {}
        for rea in network.reactions.with_format(self.name):
            formula = rea._metadata.get("formula")
            if formula is not None:
                by_formula.setdefault(formula, []).append(rea.verbatim)

        grain = [v for f in KIDA_GRAIN_FORMULAS for v in by_formula.pop(f, [])]
        if grain:
            self._report(
                network,
                "JAFF has no grain physics yet: these reactions (KIDA formula 0, 10 "
                "or 11) have rate 0:\n" + "\n".join(f"  {v}" for v in grain),
            )
        for formula, verbatims in sorted(by_formula.items()):
            self._report(
                network,
                f"KIDA formula {formula} is unknown: these reactions have rate 0:\n"
                + "\n".join(f"  {v}" for v in verbatims),
            )

    def _report(self, network, message: str) -> None:
        """Log *message* as a warning, or raise it if the network is strict.

        Raises
        ------
        ParserError
            If the network is ``strict``.
        """
        if network.config.strict:
            raise ParserError(message, fname=self.file)

        network.logger.warning(message)


def _resolve_open_tmax(rows: list[dict]) -> None:
    """Map KIDA's ``Tmax = 9999`` "no upper limit" to ``None`` in place.

    9999 is a real bound when another row of the same reaction starts at a
    higher temperature (e.g. ``3000-9999`` followed by ``10000-20000``);
    otherwise the row is open-ended.
    """
    starts: dict[tuple, list[float]] = {}
    for f in rows:
        if f["tmin"] is not None:
            starts.setdefault((tuple(f["reactants"]), tuple(f["products"])), []).append(
                f["tmin"]
            )

    for f in rows:
        if f["tmax"] != KIDA_OPEN_TMAX:
            continue

        lo = float("-inf") if f["tmin"] is None else f["tmin"]
        later = starts.get((tuple(f["reactants"]), tuple(f["products"])), [])
        if not any(t > lo for t in later):
            f["tmax"] = None
