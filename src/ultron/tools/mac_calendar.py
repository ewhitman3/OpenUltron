"""Tool bridging to the Mac's Google Calendar via the mac bridge's /tool RPC."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from ultron.core.config import JARVIS_MAC_BASE_URL
from ultron.core.registry import ToolRegistry
from ultron.core.types import ToolResult
from ultron.tools._stubs import BaseTool, ToolSpec

_TZ_SUFFIX_RE = re.compile(r"(Z|[+-]\d{2}:\d{2})$")


def _as_bare_local(iso_str: str) -> str:
    """Strip any trailing 'Z' or numeric UTC offset the model attached, so
    the Mac always receives a bare local wall-clock string regardless of
    what the model sent -- the Mac's own ``datetime.astimezone()`` call
    already treats a naive datetime as the system's real local time (DST
    included), which a model's own offset arithmetic keeps getting wrong."""
    return _TZ_SUFFIX_RE.sub("", iso_str)


class MacCalendarUnreachableError(Exception):
    """The Mac calendar bridge (POST /tool) could not be reached in time."""


def call_mac_tool(name: str, args: dict, *, base_url: str, timeout: float = 15.0) -> dict:
    """POST ``{"name": name, "args": args}`` to the Mac's ``/tool`` RPC endpoint."""
    try:
        resp = httpx.post(
            f"{base_url}/tool",
            json={"name": name, "args": args},
            timeout=httpx.Timeout(timeout, connect=3.0),
        )
    except httpx.TransportError as exc:
        raise MacCalendarUnreachableError(str(exc)) from exc
    body: Any = None
    try:
        body = resp.json()
    except ValueError:
        body = None
    if isinstance(body, dict) and "error" in body:
        # A reachable Mac returning an error is a bug to surface, not a fallback case.
        raise RuntimeError(f"Mac calendar bridge error: {body['error']}")
    if not resp.is_success:
        raise RuntimeError(f"Mac calendar bridge error {resp.status_code}: {resp.text}")
    return body


@ToolRegistry.register("calendar_list")
class CalendarListTool(BaseTool):
    """List or search Google Calendar events via the Mac calendar bridge."""

    tool_id = "calendar_list"
    is_local = False

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.tool_id,
            description=(
                "List upcoming Google Calendar events in a time range, or search "
                "event titles within that range, via the Mac's Google Calendar bridge."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "start": {
                        "type": "string",
                        "description": (
                            "Local wall-clock start of the range to list "
                            "events in, with NO timezone suffix -- no 'Z', "
                            "no '+/-HH:MM' offset, just the date and time "
                            "as you'd say it (e.g. '2026-10-08T09:00:00' "
                            "for 9am). Do not attempt any UTC conversion."
                        ),
                    },
                    "end": {
                        "type": "string",
                        "description": (
                            "Local wall-clock end of the range to list "
                            "events in, with NO timezone suffix -- no 'Z', "
                            "no '+/-HH:MM' offset (e.g. "
                            "'2026-10-09T00:00:00'). Do not attempt any "
                            "UTC conversion."
                        ),
                    },
                    "query": {
                        "type": "string",
                        "description": "Optional text to filter event titles by.",
                    },
                },
                "required": ["start", "end"],
            },
            category="calendar",
        )

    def execute(self, **params: Any) -> ToolResult:
        try:
            response = call_mac_tool(
                "get_calendar_events",
                {
                    "start": _as_bare_local(params["start"]),
                    "end": _as_bare_local(params["end"]),
                    "query": params.get("query", ""),
                },
                base_url=JARVIS_MAC_BASE_URL,
            )
        except (MacCalendarUnreachableError, RuntimeError) as exc:
            return ToolResult(tool_name=self.tool_id, content=str(exc), success=False)

        events = json.loads(response["result"])
        if not events:
            return ToolResult(
                tool_name=self.tool_id,
                content="No calendar events found for that range.",
                success=True,
            )
        lines = [f"{event['title']} — {event['start']}" for event in events]
        return ToolResult(
            tool_name=self.tool_id,
            content="\n".join(lines),
            success=True,
            metadata={"count": len(events)},
        )


@ToolRegistry.register("calendar_create")
class CalendarCreateTool(BaseTool):
    """Create a real Google Calendar event via the Mac calendar bridge."""

    tool_id = "calendar_create"
    is_local = False

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.tool_id,
            description=(
                "Create a real Google Calendar event via the Mac's Google Calendar "
                "bridge. If no end time is given by the caller, default the event "
                "to a 30-minute duration."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Event title.",
                    },
                    "start": {
                        "type": "string",
                        "description": (
                            "Local wall-clock start time of the event, "
                            "with NO timezone suffix -- no 'Z', no "
                            "'+/-HH:MM' offset, just the date and time as "
                            "you'd say it (e.g. '2026-10-08T09:00:00' for "
                            "9am). Do not attempt any UTC conversion."
                        ),
                    },
                    "end": {
                        "type": "string",
                        "description": (
                            "Local wall-clock end time of the event, with "
                            "NO timezone suffix -- no 'Z', no '+/-HH:MM' "
                            "offset (e.g. '2026-10-08T09:30:00'). Do not "
                            "attempt any UTC conversion."
                        ),
                    },
                    "description": {
                        "type": "string",
                        "description": "Optional event description.",
                    },
                },
                "required": ["title", "start", "end"],
            },
            category="calendar",
        )

    def execute(self, **params: Any) -> ToolResult:
        try:
            response = call_mac_tool(
                "create_calendar_event",
                {
                    "title": params["title"],
                    "start": _as_bare_local(params["start"]),
                    "end": _as_bare_local(params["end"]),
                    "description": params.get("description", ""),
                },
                base_url=JARVIS_MAC_BASE_URL,
            )
        except (MacCalendarUnreachableError, RuntimeError) as exc:
            return ToolResult(tool_name=self.tool_id, content=str(exc), success=False)

        event = json.loads(response["result"])
        content = f"Created \"{event['title']}\" — {event['start']} to {event['end']}"
        return ToolResult(tool_name=self.tool_id, content=content, success=True)
