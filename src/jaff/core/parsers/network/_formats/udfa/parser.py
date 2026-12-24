# ABOUTME: UDFA parser: processes the bucket of colon-delimited reaction lines
# ABOUTME: Registered with the format-parser registry; warns about repeated ranges

"""UDFA parser: a single colon-delimited reaction line-type."""

from __future__ import annotations

from .._parser import Parser, register
from .._record import ParsedRecord, ParseResult
from .reaction import UdfaReaction, UdfaReactionFallback


@register
class UdfaParser(Parser):
    """Parses the UDFA (UMIST) colon-delimited reaction format."""

    name = "udfa"
    priority = 50

    def __init__(self):
        self.handlers = [UdfaReaction(), UdfaReactionFallback()]
        self._repeated_ranges: list[int] = []

    def process(self, records) -> ParseResult:
        """Parse each UDFA reaction record into a :class:`ParsedRecord`."""
        state = self._initial_state()
        by_name = {h.name: h for h in self.handlers}
        reactions: list[ParsedRecord] = []

        for rec in records:
            handler = by_name[rec.format]
            segments = handler.parse(rec.line, rec.nline, state, self.file)
            for i, fields in enumerate(segments):
                reactions.append(
                    ParsedRecord(
                        **fields,
                        source_index=rec.source_index,
                        nline=rec.nline,
                        sub_order=rec.sub_order + i,
                    )
                )

        self._repeated_ranges = state.get("repeated_ranges", [])

        return ParseResult(reactions, {})

    def post_process(self, network) -> None:
        """Warn once about lines that repeat a temperature range (kept once)."""
        if not self._repeated_ranges:
            return
        lines = ", ".join(str(n) for n in sorted(set(self._repeated_ranges)))
        network.logger.warning(
            f"UDFA lines that repeat a temperature range with the same parameters "
            f"(lines {lines}): each range is kept once"
        )
