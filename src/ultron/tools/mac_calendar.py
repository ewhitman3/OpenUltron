"""Tool bridging to the Mac's Google Calendar via the mac bridge's /tool RPC."""

from __future__ import annotations

import json
from typing import Any

import httpx

from ultron.core.config import JARVIS_MAC_BASE_URL
from ultron.core.registry import ToolRegistry
from ultron.core.types import ToolResult
from ultron.tools._stubs import BaseTool, ToolSpec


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
                            "ISO 8601 start of the range to list events in, "
                            "written with the user's own local UTC offset "
                            "(e.g. '2026-10-08T09:00:00-08:00'). Never "
                            "convert it to UTC ('Z') yourself."
                        ),
                    },
                    "end": {
                        "type": "string",
                        "description": (
                            "ISO 8601 end of the range to list events in, "
                            "written with the user's own local UTC offset "
                            "(e.g. '2026-10-09T00:00:00-08:00'). Never "
                            "convert it to UTC ('Z') yourself."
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
                    "start": params["start"],
                    "end": params["end"],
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
                            "ISO 8601 start time of the event, written with "
                            "the user's own local UTC offset (e.g. "
                            "'2026-10-08T09:00:00-08:00'). Never convert it "
                            "to UTC ('Z') yourself."
                        ),
                    },
                    "end": {
                        "type": "string",
                        "description": (
                            "ISO 8601 end time of the event, written with "
                            "the user's own local UTC offset (e.g. "
                            "'2026-10-08T09:30:00-08:00'). Never convert it "
                            "to UTC ('Z') yourself."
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
                    "start": params["start"],
                    "end": params["end"],
                    "description": params.get("description", ""),
                },
                base_url=JARVIS_MAC_BASE_URL,
            )
        except (MacCalendarUnreachableError, RuntimeError) as exc:
            return ToolResult(tool_name=self.tool_id, content=str(exc), success=False)

        event = json.loads(response["result"])
        content = f"Created \"{event['title']}\" — {event['start']} to {event['end']}"
        return ToolResult(tool_name=self.tool_id, content=content, success=True)
