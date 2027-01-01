"""
Kostenlimit, Kostenprotokoll und Schutz der öffentlichen Protokolle.

Protokolle von GitHub Actions sind bei öffentlichen Repositories für andere
einsehbar. Deshalb werden dort weder Prognosen noch Begründungen, Recherchen
oder Fehlertexte ausgegeben (Fehlertexte können Antworten der KI enthalten).
"""

from __future__ import annotations

import logging
import os
import sys
import time
import traceback
from dataclasses import dataclass, field

from forecasting_tools import ForecastBot, ForecastReport, MetaculusQuestion
from forecasting_tools.ai_models.resource_managers.monetary_cost_manager import (
    MonetaryCostManager,
)

# Nur für die Fehlersuche auf dem eigenen Rechner: zeigt alle Details an.
SHOW_DETAILS_ENV = "BOT_SHOW_DETAILS"


def describe_error(error: BaseException) -> str:
    """Fehlerarten und HTTP-Status ohne Fehlertext, von außen nach innen."""
    names: list[str] = []
    seen: set[int] = set()
    todo: list[BaseException | None] = [error]
    while todo:
        current = todo.pop(0)
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        status = getattr(current, "status_code", None) or getattr(
            getattr(current, "response", None), "status_code", None
        )
        name = type(current).__name__ + (f" (HTTP {status})" if status else "")
        if name not in names:
            names.append(name)
        if isinstance(current, BaseExceptionGroup):
            todo.extend(current.exceptions)
        todo.extend([current.__cause__, current.__context__])
    return " < ".join(names[:5])


class _RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        text = f"{record.levelname} {record.name}:{record.lineno} (Text ausgeblendet)"
        if record.exc_info and record.exc_info[1]:
            text += f" {describe_error(record.exc_info[1])}"
        return text


def _redacted_excepthook(exc_type, exc, tb) -> None:
    print(f"❌  Abbruch: {describe_error(exc)}", file=sys.stderr)
    for frame in traceback.extract_tb(tb)[-5:]:
        print(f"    {frame.filename}:{frame.lineno} {frame.name}", file=sys.stderr)


def setup_logging() -> None:
    if os.getenv(SHOW_DETAILS_ENV) == "1":
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        )
        return

    import litellm

    litellm.suppress_debug_info = True
    handler = logging.StreamHandler()
    handler.setFormatter(_RedactingFormatter())
    logging.basicConfig(level=logging.WARNING, handlers=[handler], force=True)
    # Diese Logger bringen eigene Ausgaben mit, an den Einstellungen oben vorbei.
    for name in ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy"):
        logging.getLogger(name).handlers = [handler]
    logging.captureWarnings(True)
    sys.excepthook = _redacted_excepthook


@dataclass
class CostEntry:
    url: str
    usd: float
    minutes: float
    research: str
    status: str


@dataclass
class CostLog:
    entries: list[CostEntry] = field(default_factory=list)

    def to_markdown(self, usd_per_run_limit: float) -> str:
        if not self.entries:
            return "Keine neuen Fragen in diesem Lauf, keine KI-Kosten."
        lines = [
            "| Frage | Kosten in $ | Dauer in Min. | Recherche | Status |",
            "|---|---:|---:|---|---|",
        ]
        for e in self.entries:
            lines.append(
                f"| {e.url} | {e.usd:.4f} | {e.minutes:.1f} | {e.research} | {e.status} |"
            )
        total = sum(e.usd for e in self.entries)
        done = [e for e in self.entries if e.status.startswith("ok")]
        lines += [
            "",
            f"Summe: {total:.4f} $ für {len(self.entries)} Frage(n), davon "
            f"{len(done)} erfolgreich. Limit pro Lauf: {usd_per_run_limit:.2f} $.",
        ]
        if done:
            average = sum(e.usd for e in done) / len(done)
            lines.append(f"Durchschnitt je erfolgreicher Frage: {average:.4f} $.")
        if any(e.usd == 0 for e in done):
            lines += [
                "",
                "⚠️ Für mindestens eine Frage wurden keine Kosten gemeldet. Bei "
                "bezahlten Modellen greift das Limit im Bot dann nicht.",
            ]
        return "\n".join(lines)

    def publish(self, usd_per_run_limit: float) -> None:
        """Gibt die Tabelle im Protokoll und auf der Übersichtsseite des Laufs aus."""
        table = self.to_markdown(usd_per_run_limit)
        print(f"\nKostenprotokoll\n\n{table}\n")
        summary_path = os.getenv("GITHUB_STEP_SUMMARY")
        if summary_path:
            with open(summary_path, "a", encoding="utf-8") as f:
                f.write(f"## Kostenprotokoll\n\n{table}\n")


class CostControlledBot(ForecastBot):
    """ForecastBot mit Limit pro Frage und Protokoll der Kosten jeder Frage."""

    max_usd_per_question: float

    def __init__(self, *args, max_usd_per_question: float, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.max_usd_per_question = max_usd_per_question
        self.cost_log = CostLog()
        self._research_notes: dict[str | None, str] = {}

    def note_research(self, question: MetaculusQuestion, note: str) -> None:
        """Steht im öffentlichen Kostenprotokoll, daher nur Anzahlen und Zustände."""
        self._research_notes[question.page_url] = note

    async def _run_individual_question(
        self, question: MetaculusQuestion
    ) -> ForecastReport:
        start = time.time()
        status = "abgebrochen"
        with MonetaryCostManager(self.max_usd_per_question) as costs:
            try:
                report = await super()._run_individual_question(question)
                status = "ok"
                if report.errors:
                    status = f"ok, {len(report.errors)} Teilfehler"
                return report
            except Exception as error:
                status = f"Fehler: {describe_error(error)}"
                raise
            finally:
                self.cost_log.entries.append(
                    CostEntry(
                        url=question.page_url or "unbekannt",
                        usd=costs.current_usage,
                        minutes=(time.time() - start) / 60,
                        research=self._research_notes.get(question.page_url, "-"),
                        status=status,
                    )
                )
