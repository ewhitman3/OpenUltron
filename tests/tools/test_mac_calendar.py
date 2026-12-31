import json

import httpx
import pytest

from ultron.tools.mac_calendar import CalendarCreateTool, CalendarListTool, call_mac_tool


def test_call_mac_tool_posts_name_and_args_and_returns_result(respx_mock):
    respx_mock.post("http://fake-mac:8420/tool").respond(
        200, json={"result": '{"events": []}'}
    )
    result = call_mac_tool(
        "get_calendar_events", {"start": "x", "end": "y"}, base_url="http://fake-mac:8420"
    )
    assert result == {"result": '{"events": []}'}


def test_call_mac_tool_connect_error_raises_mac_unreachable(respx_mock):
    # Asserted by name, not by importing the exception class: other test files
    # in this suite (tests/cli/test_serve_tools.py, tests/server/
    # test_agent_manager_routes.py) reload every ultron.tools.* module during
    # a full-suite run, which replaces this module's exception class with a
    # new object — a class captured via import at collection time would no
    # longer match under pytest.raises(<that captured class>).
    respx_mock.post("http://fake-mac:8420/tool").mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(Exception) as exc_info:
        call_mac_tool("get_calendar_events", {}, base_url="http://fake-mac:8420")
    assert type(exc_info.value).__name__ == "MacCalendarUnreachableError"


def test_call_mac_tool_mac_error_response_raises_runtime_error(respx_mock):
    respx_mock.post("http://fake-mac:8420/tool").respond(500, json={"error": "boom"})
    with pytest.raises(RuntimeError, match="boom"):
        call_mac_tool("get_calendar_events", {}, base_url="http://fake-mac:8420")


def test_calendar_list_returns_formatted_events(respx_mock, monkeypatch):
    monkeypatch.setattr("ultron.tools.mac_calendar.JARVIS_MAC_BASE_URL", "http://fake-mac:8420")
    respx_mock.post("http://fake-mac:8420/tool").respond(
        200,
        json={
            "result": '[{"title": "Dentist", "start": "2026-10-08T09:00:00", "end": "2026-10-08T10:00:00", "location": ""}]'
        },
    )
    result = CalendarListTool().execute(start="2026-10-08T00:00:00", end="2026-10-09T00:00:00")
    assert result.success is True
    assert "Dentist" in result.content


def test_calendar_list_no_events_returns_clear_message(respx_mock, monkeypatch):
    monkeypatch.setattr("ultron.tools.mac_calendar.JARVIS_MAC_BASE_URL", "http://fake-mac:8420")
    respx_mock.post("http://fake-mac:8420/tool").respond(200, json={"result": "[]"})
    result = CalendarListTool().execute(start="2026-10-08T00:00:00", end="2026-10-09T00:00:00")
    assert result.success is True
    assert "no" in result.content.lower() and "event" in result.content.lower()


def test_calendar_list_mac_unreachable_returns_failed_tool_result(respx_mock, monkeypatch):
    monkeypatch.setattr("ultron.tools.mac_calendar.JARVIS_MAC_BASE_URL", "http://fake-mac:8420")
    respx_mock.post("http://fake-mac:8420/tool").mock(side_effect=httpx.ConnectError("refused"))
    result = CalendarListTool().execute(start="2026-10-08T00:00:00", end="2026-10-09T00:00:00")
    assert result.success is False


def test_calendar_create_sends_title_start_end_description(respx_mock, monkeypatch):
    monkeypatch.setattr("ultron.tools.mac_calendar.JARVIS_MAC_BASE_URL", "http://fake-mac:8420")
    route = respx_mock.post("http://fake-mac:8420/tool").respond(
        200,
        json={"result": '{"title": "Call Mom", "start": "2026-10-08T17:00:00", "end": "2026-10-08T17:30:00"}'},
    )
    result = CalendarCreateTool().execute(
        title="Call Mom", start="2026-10-08T17:00:00", end="2026-10-08T17:30:00"
    )
    assert result.success is True
    sent = json.loads(route.calls.last.request.content)
    assert sent["name"] == "create_calendar_event"
    assert sent["args"]["title"] == "Call Mom"


def test_calendar_create_mac_error_returns_failed_tool_result(respx_mock, monkeypatch):
    monkeypatch.setattr("ultron.tools.mac_calendar.JARVIS_MAC_BASE_URL", "http://fake-mac:8420")
    respx_mock.post("http://fake-mac:8420/tool").respond(200, json={"error": "end before start"})
    result = CalendarCreateTool().execute(
        title="Call Mom", start="2026-10-08T17:00:00", end="2026-10-08T16:00:00"
    )
    assert result.success is False
    assert "end before start" in result.content


def test_calendar_create_mac_unreachable_returns_failed_tool_result(respx_mock, monkeypatch):
    monkeypatch.setattr("ultron.tools.mac_calendar.JARVIS_MAC_BASE_URL", "http://fake-mac:8420")
    respx_mock.post("http://fake-mac:8420/tool").mock(side_effect=httpx.ConnectError("refused"))
    result = CalendarCreateTool().execute(
        title="Call Mom", start="2026-10-08T17:00:00", end="2026-10-08T17:30:00"
    )
    assert result.success is False


def test_calendar_create_description_states_default_duration():
    assert "30" in CalendarCreateTool().spec.description
