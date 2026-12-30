"""HTTP client for the Mac-hosted persona-voice endpoint."""

from __future__ import annotations

import httpx


class MacUnreachableError(Exception):
    """The Mac persona-voice service could not be reached in time."""


def fetch_persona_audio(
    text: str, character_key: str, *, base_url: str, timeout: float = 60.0
) -> tuple[bytes, int]:
    """Return ``(raw_pcm_bytes, sample_rate)`` for ``text`` in the given persona."""
    try:
        resp = httpx.post(
            f"{base_url}/speak/stream",
            json={"text": text, "persona": character_key},
            timeout=httpx.Timeout(timeout, connect=3.0),
        )
    except httpx.TransportError as exc:
        raise MacUnreachableError(str(exc)) from exc
    if not resp.is_success:
        # A reachable Mac returning an error is a bug to surface, not a fallback case.
        raise RuntimeError(f"Mac persona-voice error {resp.status_code}: {resp.text}")
    return resp.content, int(resp.headers["X-Sample-Rate"])
