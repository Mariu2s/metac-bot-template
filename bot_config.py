"""
Einstellungen des Bots an einer Stelle: Modelle, Kostenlimits, Turniere.

Zum Wechseln eines Modells reicht es, hier den Namen zu ändern. Modellnamen
stehen auf https://openrouter.ai/models und bekommen "openrouter/" davor.
"""

from __future__ import annotations

from forecasting_tools import GeneralLlm

# Schreibt die eigentliche Prognose und Begründung (fünfmal pro Frage).
FORECAST_MODEL = "openrouter/google/gemini-3.8-flash"
# Plant die Suchanfragen und liest die Zahlen aus der Begründung aus.
HELPER_MODEL = "openrouter/anthropic/claude-haiku-5.5"
# "keenable" nutzt die eigene Recherche in research.py (Suche kostenlos).
RESEARCHER = "keenable"

PREDICTIONS_PER_QUESTION = 5

# Limits in US-Dollar. Geprüft wird vor jedem KI-Aufruf. Aufrufe, die schon
# laufen, werden zu Ende geführt, daher ist eine kleine Überschreitung möglich.
# Die feste Obergrenze ist das Limit am OpenRouter-Schlüssel.
MAX_USD_PER_QUESTION = 0.40
MAX_USD_PER_RUN = 3.00

# Fällt die Websuche aus, wartet der Bot auf den nächsten Lauf. Erst wenn die Frage
# so bald schließt, gibt er eine vorsichtige Prognose ohne Recherche ab.
MINUTES_BEFORE_CLOSE_WITHOUT_RESEARCH = 60

# Turniere für den Modus "tournament".
TOURNAMENTS: list[str | int] = ["minibench"]


def build_llms() -> dict[str, str | GeneralLlm]:
    return {
        # max_tokens begrenzt, was ein einzelner Aufruf höchstens kosten kann.
        "default": GeneralLlm(
            model=FORECAST_MODEL,
            temperature=None,
            timeout=160,
            allowed_tries=2,
            max_tokens=16_000,
        ),
        "summarizer": GeneralLlm(
            model=HELPER_MODEL, temperature=None, allowed_tries=2, max_tokens=4_000
        ),
        "researcher": RESEARCHER,
        "parser": GeneralLlm(
            model=HELPER_MODEL, temperature=None, allowed_tries=2, max_tokens=4_000
        ),
    }
