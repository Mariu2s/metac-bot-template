"""
Websuche und Seitenabruf über Keenable (https://docs.keenable.ai).

Funktioniert ohne Schlüssel. Ein kostenloser KEENABLE_API_KEY hebt die strengeren
Grenzen auf, die ohne Schlüssel pro IP-Adresse gelten.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

BASE_URL = "https://api.keenable.ai/v1"
APP_TITLE = "metac-bot-template"
MAX_WAIT_SECONDS = 30


class KeenableSearcher:
    def __init__(self, timeout_seconds: int = 60) -> None:
        self.api_key = (os.getenv("KEENABLE_API_KEY") or "").strip() or None
        self.timeout_seconds = timeout_seconds

    async def search(self, query: str, **options: Any) -> list[dict[str, Any]]:
        """Treffer mit title, url, snippet und, falls bekannt, published_at."""
        body = await self._post("search", {"query": query, **options})
        return [item for item in body["results"] if item.get("url")]

    async def fetch(
        self, urls: list[str], max_chars: int, max_age_hours: float
    ) -> list[dict[str, Any]]:
        """Seiteninhalte in der Reihenfolge der Adressen, auch fehlgeschlagene."""
        body = await self._post(
            "fetch",
            {
                "urls": urls,
                "content": {"max_chars": max_chars},
                "retrieval": {"max_age_hours": max_age_hours},
            },
        )
        return body["results"]

    async def _post(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        return await asyncio.to_thread(self._post_with_retry, endpoint, payload)

    def _post_with_retry(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return self._post_once(endpoint, payload)
        except HTTPError as error:
            # Andere 4xx-Fehler wären beim zweiten Mal dieselben.
            if error.code != 429 and error.code < 500:
                raise
            retry_after = error.headers.get("Retry-After") or ""
            wait = int(retry_after) if retry_after.isdigit() else 5
            if wait > MAX_WAIT_SECONDS:
                raise
        except (OSError, ValueError):  # Verbindung, Zeitüberschreitung, kaputte Antwort
            wait = 5
        time.sleep(wait)
        return self._post_once(endpoint, payload)

    def _post_once(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{BASE_URL}/{endpoint}" + ("" if self.api_key else "/public")
        request = Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "X-Keenable-Title": APP_TITLE,
            },
            method="POST",
        )
        if self.api_key:
            request.add_unredirected_header("X-API-Key", self.api_key)
        with urlopen(request, timeout=self.timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))
