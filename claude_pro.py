"""
Testmodus ohne API-Kosten: ruft Claude über Claude Code mit dem eigenen
Claude-Abo auf statt über OpenRouter. Nur für den Testbereich gedacht.

Anmeldung: Umgebungsvariable CLAUDE_CODE_OAUTH_TOKEN (erzeugt mit
`claude setup-token`) oder eine bestehende Anmeldung auf dem eigenen Rechner.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
from typing import Any

from forecasting_tools import GeneralLlm, MetaculusQuestion
from forecasting_tools.ai_models.ai_utils.response_types import TextTokenCostResponse

FORECAST_MODEL = "sonnet"
HELPER_MODEL = "haiku"
# Weniger Durchläufe als im echten Betrieb, um das Abo-Kontingent zu schonen.
PREDICTIONS_PER_QUESTION = 2
TIMEOUT_SECONDS = 300

SYSTEM_PROMPT = (
    "Answer the user's request directly in plain text. Follow the requested "
    "output format exactly. You have no tools."
)
# Das Kind-Programm braucht diese Schlüssel nicht. Ein API-Schlüssel hätte
# außerdem Vorrang vor dem Abo und würde Geld kosten.
_REMOVED_ENV_MARKERS = ("TOKEN", "KEY", "SECRET")
_KEPT_ENV = {"CLAUDE_CODE_OAUTH_TOKEN"}


class ClaudeProError(RuntimeError):
    """Claude Code hat keine verwertbare Antwort geliefert."""

    # Erscheint im öffentlichen Protokoll, z. B. 401 (Anmeldung abgelehnt) oder 429 (Kontingent).
    status_code: int | None = None


class ClaudeProLlm(GeneralLlm):
    _limiter = asyncio.Semaphore(2)

    def __init__(self, cli_model: str) -> None:
        super().__init__(model=f"claude-code/{cli_model}", allowed_tries=2)
        self.cli_model = cli_model

    async def _mockable_direct_call_to_model(self, prompt: Any) -> TextTokenCostResponse:
        if not isinstance(prompt, str):
            prompt = "\n\n".join(m["content"] for m in self.model_input_to_message(prompt))
        async with self._limiter:
            data = await self._run_claude(prompt)
        usage = data.get("usage") or {}
        tokens_in = usage.get("input_tokens") or 0
        tokens_out = usage.get("output_tokens") or 0
        return TextTokenCostResponse(
            data=data["result"],
            prompt_tokens_used=tokens_in,
            completion_tokens_used=tokens_out,
            total_tokens_used=tokens_in + tokens_out,
            model=self.model,
            cost=0,
        )

    async def _run_claude(self, prompt: str) -> dict[str, Any]:
        executable = shutil.which("claude")
        if not executable:
            raise ClaudeProError("Claude Code ist nicht installiert.")
        env = {
            k: v
            for k, v in os.environ.items()
            if k in _KEPT_ENV or not any(m in k.upper() for m in _REMOVED_ENV_MARKERS)
        }
        # Leerer Ordner und keine Werkzeuge: Texte aus der Websuche können
        # Claude so nicht dazu bringen, Dateien zu lesen oder etwas auszuführen.
        with tempfile.TemporaryDirectory() as empty_dir:
            process = await asyncio.create_subprocess_exec(
                executable,
                "--print",
                "--safe-mode",
                "--strict-mcp-config",
                "--no-session-persistence",
                "--output-format=json",
                f"--model={self.cli_model}",
                f"--system-prompt={SYSTEM_PROMPT}",
                "--tools=",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=empty_dir,
                env=env,
            )
            try:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(prompt.encode("utf-8")), TIMEOUT_SECONDS
                )
            except BaseException:
                if process.returncode is None:
                    process.kill()
                    await process.wait()
                raise
        try:
            data = json.loads(stdout)
        except ValueError:
            raise ClaudeProError(
                f"Keine JSON-Antwort: {stderr.decode(errors='replace')[:500]}"
            ) from None
        if process.returncode != 0 or data.get("is_error") or not data.get("result"):
            error = ClaudeProError(f"Fehlermeldung: {str(data.get('result'))[:500]}")
            error.status_code = data.get("api_error_status")
            raise error
        return data


def build_claude_pro_llms() -> dict[str, str | GeneralLlm]:
    return {
        "default": ClaudeProLlm(FORECAST_MODEL),
        "summarizer": ClaudeProLlm(HELPER_MODEL),
        "researcher": "keenable",
        "parser": ClaudeProLlm(HELPER_MODEL),
    }


def one_question_per_type(
    questions: list[MetaculusQuestion],
) -> list[MetaculusQuestion]:
    """Je Fragetyp eine Frage: prüft alles Wichtige und schont das Kontingent."""
    return list({type(q): q for q in reversed(questions)}.values())[::-1]
