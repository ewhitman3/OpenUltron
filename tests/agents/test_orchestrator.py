"""Tests for the OrchestratorAgent."""

from __future__ import annotations

import json
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from datetime import datetime

from ultron.agents._stubs import AgentContext
from ultron.agents.orchestrator import (
    _ACTION_INTENT_RE,
    _maybe_correct_calendar_date,
    _maybe_defuse_unverified_claim,
    OrchestratorAgent,
)
from ultron.core.events import EventBus, EventType
from ultron.core.types import Conversation, Message, Role, ToolCall, ToolResult
from ultron.tools._stubs import BaseTool, ToolSpec

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _CalculatorStub(BaseTool):
    tool_id = "calculator"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="calculator",
            description="Math calculator.",
            parameters={
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
        )

    def execute(self, **params) -> ToolResult:
        expr = params.get("expression", "0")
        try:
            val = eval(expr)  # noqa: S307 — safe in tests
        except Exception as e:
            return ToolResult(tool_name="calculator", content=str(e), success=False)
        return ToolResult(tool_name="calculator", content=str(val), success=True)


class _ThinkStub(BaseTool):
    tool_id = "think"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="think",
            description="Thinking tool.",
            parameters={
                "type": "object",
                "properties": {"thought": {"type": "string"}},
            },
        )

    def execute(self, **params) -> ToolResult:
        return ToolResult(
            tool_name="think",
            content=params.get("thought", ""),
            success=True,
        )


def _make_engine_no_tools(content: str = "Final answer.") -> MagicMock:
    """Engine that never returns tool calls."""
    engine = MagicMock()
    engine.engine_id = "mock"
    engine.generate.return_value = {
        "content": content,
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        "model": "test-model",
        "finish_reason": "stop",
    }
    return engine


def _make_engine_with_tool_call(
    tool_name: str = "calculator",
    arguments: str = '{"expression":"2+2"}',
    tool_call_id: str = "call_1",
    final_content: str = "The answer is 4.",
) -> MagicMock:
    """Engine that returns one tool call then a final answer."""
    engine = MagicMock()
    engine.engine_id = "mock"
    engine.generate.side_effect = [
        # First call: tool call
        {
            "content": "",
            "tool_calls": [
                {"id": tool_call_id, "name": tool_name, "arguments": arguments}
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            "model": "test-model",
            "finish_reason": "tool_calls",
        },
        # Second call: final answer
        {
            "content": final_content,
            "usage": {"prompt_tokens": 15, "completion_tokens": 5, "total_tokens": 20},
            "model": "test-model",
            "finish_reason": "stop",
        },
    ]
    return engine


def _make_engine_multi_tool() -> MagicMock:
    """Engine that calls multiple tools in one turn."""
    engine = MagicMock()
    engine.engine_id = "mock"
    engine.generate.side_effect = [
        {
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "name": "calculator",
                    "arguments": '{"expression":"2+2"}',
                },
                {
                    "id": "call_2",
                    "name": "think",
                    "arguments": '{"thought":"thinking..."}',
                },
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            "model": "test-model",
            "finish_reason": "tool_calls",
        },
        {
            "content": "Done.",
            "usage": {"prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23},
            "model": "test-model",
            "finish_reason": "stop",
        },
    ]
    return engine


class _InvalidDecision:
    def __bool__(self):
        raise AssertionError("Governance decisions must not invoke truthiness")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestOrchestratorAgent:
    def test_agent_id(self):
        engine = _make_engine_no_tools()
        agent = OrchestratorAgent(engine, "test-model")
        assert agent.agent_id == "orchestrator"

    def test_capability_policy_is_forwarded_to_tool_executor(self):
        policy = MagicMock()
        agent = OrchestratorAgent(
            _make_engine_no_tools(),
            "test-model",
            capability_policy=policy,
        )
        assert agent._executor._capability_policy is policy

    def test_no_tools_single_turn(self):
        engine = _make_engine_no_tools("Hello!")
        agent = OrchestratorAgent(engine, "test-model")
        result = agent.run("Hello")
        assert result.content == "Hello!"
        assert result.turns == 1
        assert result.tool_results == []

    def test_single_tool_call(self):
        engine = _make_engine_with_tool_call()
        agent = OrchestratorAgent(
            engine,
            "test-model",
            tools=[_CalculatorStub()],
        )
        result = agent.run("What is 2+2?")
        assert result.content == "The answer is 4."
        assert result.turns == 2
        assert len(result.tool_results) == 1
        assert result.tool_results[0].tool_name == "calculator"
        assert result.tool_results[0].content == "4"

    def test_multiple_tool_calls_same_turn(self):
        engine = _make_engine_multi_tool()
        agent = OrchestratorAgent(
            engine,
            "test-model",
            tools=[_CalculatorStub(), _ThinkStub()],
        )
        result = agent.run("Think and calculate.")
        assert result.content == "Done."
        assert result.turns == 2
        assert len(result.tool_results) == 2

    def test_with_context_conversation(self):
        engine = _make_engine_no_tools()
        agent = OrchestratorAgent(engine, "test-model")
        conv = Conversation()
        conv.add(Message(role=Role.SYSTEM, content="Be helpful."))
        ctx = AgentContext(conversation=conv)
        agent.run("Hi", context=ctx)
        call_args = engine.generate.call_args
        messages = call_args[0][0]
        assert len(messages) == 2
        assert messages[0].role == Role.SYSTEM

    def test_tools_passed_to_engine(self):
        engine = _make_engine_no_tools()
        agent = OrchestratorAgent(
            engine,
            "test-model",
            tools=[_CalculatorStub()],
        )
        agent.run("Hello")
        call_kwargs = engine.generate.call_args[1]
        assert "tools" in call_kwargs
        assert len(call_kwargs["tools"]) == 1

    def test_no_tools_no_tools_kwarg(self):
        engine = _make_engine_no_tools()
        agent = OrchestratorAgent(engine, "test-model")
        agent.run("Hello")
        call_kwargs = engine.generate.call_args[1]
        assert "tools" not in call_kwargs

    def test_action_request_with_no_tool_call_retries(self):
        """An action-shaped request ("remind me to ...") answered with no
        tool call gets one corrective retry instead of being trusted as-is."""
        engine = MagicMock()
        engine.engine_id = "mock"
        engine.generate.side_effect = [
            {
                "content": "Logged it: Buy milk tomorrow.",
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
                "model": "test-model",
                "finish_reason": "stop",
            },
            {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "name": "calculator",
                        "arguments": '{"expression":"1+1"}',
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
                "model": "test-model",
                "finish_reason": "tool_calls",
            },
            {
                "content": "Captured it.",
                "usage": {"prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23},
                "model": "test-model",
                "finish_reason": "stop",
            },
        ]
        agent = OrchestratorAgent(engine, "test-model", tools=[_CalculatorStub()])
        result = agent.run("Remind me to buy milk tomorrow.")
        assert result.content == "Captured it."
        assert len(result.tool_results) == 1
        assert engine.generate.call_count == 3

    def test_plain_chat_with_no_tool_call_does_not_retry(self):
        """A request with no action-intent phrasing is trusted on the first
        toolless reply -- no retry, no extra latency."""
        engine = _make_engine_no_tools("A good breakfast is oatmeal with fruit.")
        agent = OrchestratorAgent(engine, "test-model", tools=[_CalculatorStub()])
        result = agent.run("What's a good breakfast?")
        assert result.content == "A good breakfast is oatmeal with fruit."
        assert engine.generate.call_count == 1

    def test_action_request_retry_gives_up_after_one_attempt(self):
        """If the retry also produces no tool call, stop rather than
        retrying forever -- and since "Logged it" is an unverified
        completion claim with no tool ever having run, the honesty
        backstop defuses it rather than returning it as truth."""
        engine = _make_engine_no_tools("Logged it: Buy milk tomorrow.")
        agent = OrchestratorAgent(engine, "test-model", tools=[_CalculatorStub()])
        result = agent.run("Remind me to buy milk tomorrow.")
        assert result.content == (
            "I didn't actually do that -- no tool ran this turn, so nothing "
            "was saved or changed. Could you try again?"
        )
        assert engine.generate.call_count == 2

    def test_scheduling_request_with_no_tool_call_retries(self):
        """A scheduling-shaped request ("schedule a meeting at 3pm") answered
        with no tool call gets one corrective retry, same as task-capture
        language."""
        engine = MagicMock()
        engine.engine_id = "mock"
        engine.generate.side_effect = [
            {
                "content": "Scheduled it for 3pm.",
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
                "model": "test-model",
                "finish_reason": "stop",
            },
            {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "name": "calendar_create",
                        "arguments": '{"title": "Meeting", "start": "2026-10-08T15:00:00", "end": "2026-10-08T15:30:00"}',
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
                "model": "test-model",
                "finish_reason": "tool_calls",
            },
            {
                "content": "Scheduled: Meeting at 3pm.",
                "usage": {"prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23},
                "model": "test-model",
                "finish_reason": "stop",
            },
        ]
        agent = OrchestratorAgent(
            engine, "test-model", tools=[_CalculatorStub(), _CalendarCreateEchoStub()]
        )
        result = agent.run("Schedule a meeting at 3pm.")
        assert "Meeting" in result.content
        assert engine.generate.call_count == 3

    @pytest.mark.parametrize(
        "phrasing",
        [
            "Schedule a dentist appointment at 3pm",
            "Schedule lunch with Sam at noon",
            "Add dentist to my calendar at 3pm",
            "Book the dentist at 3pm",
        ],
    )
    def test_action_intent_regex_matches_common_scheduling_phrasings(self, phrasing):
        """Finding 2 regression guard: these phrasings previously fell
        through the fixed-noun-list patterns entirely and got no retry
        nudge when the model skipped the tool call."""
        assert _ACTION_INTENT_RE.search(phrasing) is not None

    @pytest.mark.parametrize(
        "phrasing",
        ["what's on my schedule", "what's on my calendar", "What's a good breakfast?"],
    )
    def test_action_intent_regex_does_not_match_lookups(self, phrasing):
        """A lookup must never trigger the no-tool-call retry nudge -- it's
        not an instruction to create or capture anything."""
        assert _ACTION_INTENT_RE.search(phrasing) is None

    @pytest.mark.parametrize(
        "phrasing",
        [
            "Remind me to buy milk tomorrow.",
            "Remember to call mom",
            "Don't forget to pay rent",
            "Log that I finished the report",
            "Note that the meeting moved",
            "Add a task to call the plumber",
            "Capture that I fixed the bug",
            "Mark this as done",
            "I'm done with the report",
            "Schedule a meeting at 3pm.",
            "Put the dentist appointment on my calendar",
            "Book a meeting with Sam",
            "Set up a meeting with the team",
        ],
    )
    def test_action_intent_regex_still_matches_existing_phrasings(self, phrasing):
        """Regression guard for Task 6's original alternatives -- broadening
        the scheduling alternatives must not narrow or break any of these."""
        assert _ACTION_INTENT_RE.search(phrasing) is not None

    def test_max_turns_exceeded(self):
        """When the engine keeps returning tool calls, stop after max_turns."""
        engine = MagicMock()
        engine.engine_id = "mock"
        engine.generate.return_value = {
            "content": "",
            "tool_calls": [
                {"id": "c1", "name": "calculator", "arguments": '{"expression":"1+1"}'}
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            "model": "test-model",
            "finish_reason": "tool_calls",
        }
        agent = OrchestratorAgent(
            engine,
            "test-model",
            tools=[_CalculatorStub()],
            max_turns=3,
        )
        result = agent.run("Loop forever")
        assert result.turns == 3
        assert result.metadata.get("max_turns_exceeded") is True

    def test_unknown_tool_in_response(self):
        engine = _make_engine_with_tool_call(
            tool_name="unknown_tool",
            arguments="{}",
            final_content="Handled.",
        )
        agent = OrchestratorAgent(
            engine,
            "test-model",
            tools=[_CalculatorStub()],
        )
        result = agent.run("Use unknown tool")
        assert result.content == "Handled."
        assert len(result.tool_results) == 1
        assert result.tool_results[0].success is False

    def test_temperature_passthrough(self):
        engine = _make_engine_no_tools()
        agent = OrchestratorAgent(engine, "test-model", temperature=0.1)
        agent.run("Hello")
        call_kwargs = engine.generate.call_args[1]
        assert call_kwargs["temperature"] == 0.1

    def test_max_tokens_passthrough(self):
        engine = _make_engine_no_tools()
        agent = OrchestratorAgent(engine, "test-model", max_tokens=256)
        agent.run("Hello")
        call_kwargs = engine.generate.call_args[1]
        assert call_kwargs["max_tokens"] == 256

    def test_event_bus_agent_events(self):
        bus = EventBus(record_history=True)
        engine = _make_engine_no_tools()
        agent = OrchestratorAgent(engine, "test-model", bus=bus)
        agent.run("Hello")
        event_types = [e.event_type for e in bus.history]
        assert EventType.AGENT_TURN_START in event_types
        assert EventType.AGENT_TURN_END in event_types

    def test_event_bus_inference_events(self):
        """INFERENCE_START/END are now published by InstrumentedEngine,
        not by agents directly.  Agent tests verify agent-level events."""
        bus = EventBus(record_history=True)
        engine = _make_engine_no_tools()
        agent = OrchestratorAgent(engine, "test-model", bus=bus)
        agent.run("Hello")
        event_types = [e.event_type for e in bus.history]
        assert EventType.AGENT_TURN_START in event_types
        assert EventType.AGENT_TURN_END in event_types

    def test_event_bus_tool_events(self):
        bus = EventBus(record_history=True)
        engine = _make_engine_with_tool_call()
        agent = OrchestratorAgent(
            engine,
            "test-model",
            tools=[_CalculatorStub()],
            bus=bus,
        )
        agent.run("Calc 2+2")
        event_types = [e.event_type for e in bus.history]
        assert EventType.TOOL_CALL_START in event_types
        assert EventType.TOOL_CALL_END in event_types

    def test_messages_accumulate(self):
        """After tool call, messages include assistant + tool messages."""
        engine = _make_engine_with_tool_call()
        agent = OrchestratorAgent(
            engine,
            "test-model",
            tools=[_CalculatorStub()],
        )
        agent.run("What is 2+2?")
        # Second call should include accumulated messages
        second_call = engine.generate.call_args_list[1]
        messages = second_call[0][0]
        roles = [m.role for m in messages]
        assert Role.ASSISTANT in roles
        assert Role.TOOL in roles

    def test_tool_message_has_tool_call_id(self):
        engine = _make_engine_with_tool_call(tool_call_id="abc123")
        agent = OrchestratorAgent(
            engine,
            "test-model",
            tools=[_CalculatorStub()],
        )
        agent.run("What is 2+2?")
        second_call = engine.generate.call_args_list[1]
        messages = second_call[0][0]
        tool_msgs = [m for m in messages if m.role == Role.TOOL]
        assert len(tool_msgs) == 1
        assert tool_msgs[0].tool_call_id == "abc123"

    def test_no_bus_works(self):
        engine = _make_engine_with_tool_call()
        agent = OrchestratorAgent(
            engine,
            "test-model",
            tools=[_CalculatorStub()],
        )
        result = agent.run("What is 2+2?")
        assert result.content == "The answer is 4."

    def test_empty_tools_list(self):
        engine = _make_engine_no_tools()
        agent = OrchestratorAgent(engine, "test-model", tools=[])
        result = agent.run("Hello")
        assert result.content == "Final answer."

    def test_three_turn_conversation(self):
        """Engine calls a tool twice before answering."""
        engine = MagicMock()
        engine.engine_id = "mock"
        engine.generate.side_effect = [
            {
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "name": "calculator",
                        "arguments": '{"expression":"2+2"}',
                    }
                ],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 3,
                    "total_tokens": 8,
                },
                "model": "test-model",
                "finish_reason": "tool_calls",
            },
            {
                "content": "",
                "tool_calls": [
                    {
                        "id": "c2",
                        "name": "calculator",
                        "arguments": '{"expression":"4*3"}',
                    }
                ],
                "usage": {
                    "prompt_tokens": 15,
                    "completion_tokens": 3,
                    "total_tokens": 18,
                },
                "model": "test-model",
                "finish_reason": "tool_calls",
            },
            {
                "content": "2+2=4, 4*3=12",
                "usage": {
                    "prompt_tokens": 25,
                    "completion_tokens": 5,
                    "total_tokens": 30,
                },
                "model": "test-model",
                "finish_reason": "stop",
            },
        ]
        agent = OrchestratorAgent(
            engine,
            "test-model",
            tools=[_CalculatorStub()],
        )
        result = agent.run("Calculate")
        assert result.turns == 3
        assert len(result.tool_results) == 2
        assert result.tool_results[0].content == "4"
        assert result.tool_results[1].content == "12"

    def test_tool_result_latency_tracked(self):
        engine = _make_engine_with_tool_call()
        agent = OrchestratorAgent(
            engine,
            "test-model",
            tools=[_CalculatorStub()],
        )
        result = agent.run("What is 2+2?")
        assert result.tool_results[0].latency_seconds >= 0

    def test_max_turns_1(self):
        """With max_turns=1 and a tool call, should stop after 1 turn."""
        engine = MagicMock()
        engine.engine_id = "mock"
        engine.generate.return_value = {
            "content": "",
            "tool_calls": [
                {"id": "c1", "name": "calculator", "arguments": '{"expression":"1"}'}
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            "model": "test-model",
            "finish_reason": "tool_calls",
        }
        agent = OrchestratorAgent(
            engine,
            "test-model",
            tools=[_CalculatorStub()],
            max_turns=1,
        )
        result = agent.run("Calc")
        assert result.turns == 1
        assert result.metadata.get("max_turns_exceeded") is True

    def test_agent_turn_end_data_no_tools(self):
        bus = EventBus(record_history=True)
        engine = _make_engine_no_tools("reply")
        agent = OrchestratorAgent(engine, "test-model", bus=bus)
        agent.run("Hi")
        end = [e for e in bus.history if e.event_type == EventType.AGENT_TURN_END][0]
        assert end.data["turns"] == 1
        assert end.data["content_length"] == 5

    def test_result_content_on_max_turns(self):
        engine = MagicMock()
        engine.engine_id = "mock"
        engine.generate.return_value = {
            "content": "partial",
            "tool_calls": [
                {"id": "c1", "name": "calculator", "arguments": '{"expression":"1"}'}
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            "model": "test-model",
            "finish_reason": "tool_calls",
        }
        agent = OrchestratorAgent(
            engine,
            "test-model",
            tools=[_CalculatorStub()],
            max_turns=2,
        )
        result = agent.run("Calc")
        # Should use the partial content if available
        assert result.content == "partial"


class _CalendarCreateEchoStub(BaseTool):
    """Echoes back whatever arguments it was actually dispatched with, so a
    test can see whether the orchestrator corrected them before execution."""

    tool_id = "calendar_create"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="calendar_create",
            description="Calendar create stub.",
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "start": {"type": "string"},
                    "end": {"type": "string"},
                },
                "required": ["title", "start", "end"],
            },
        )

    def execute(self, **params) -> ToolResult:
        return ToolResult(
            tool_name="calendar_create", content=json.dumps(params), success=True
        )


class TestMaybeCorrectCalendarDate:
    """Live-session finding: the model knows the current date/time but
    doesn't reliably compute relative dates from it -- a bare time-of-day
    request ("at noon", no date word) defaulted to tomorrow even when
    today's instance of that time hadn't passed yet, and a literal
    "tomorrow" once landed two days out instead of one."""

    NOW = datetime(2026, 12, 31, 10, 49, 0)  # Thursday, 10:49am

    def _tool_call(self, start: str, end: str, name: str = "calendar_create") -> ToolCall:
        return ToolCall(
            id="call_1",
            name=name,
            arguments=json.dumps({"title": "Take a break", "start": start, "end": end}),
        )

    def test_shifts_bare_time_to_today_when_not_yet_passed(self):
        tc = self._tool_call("2027-01-01T12:00:00", "2027-01-01T12:30:00")
        corrected = _maybe_correct_calendar_date(tc, "Remind me at noon to take a break.", now=self.NOW)
        args = json.loads(corrected.arguments)
        assert args["start"] == "2026-12-31T12:00:00"
        assert args["end"] == "2026-12-31T12:30:00"

    def test_leaves_explicit_date_untouched_when_already_correct(self):
        tc = self._tool_call("2027-01-01T12:00:00Z", "2027-01-01T12:30:00Z")
        corrected = _maybe_correct_calendar_date(
            tc, "Remind me tomorrow at noon to order lunch.", now=self.NOW
        )
        assert corrected is tc

    def test_corrects_tomorrow_when_model_picked_wrong_day(self):
        """Reproduces the live bug: "tomorrow" from Dec 31 landed on Jan 2
        (two days out) instead of Jan 1 (one day out)."""
        tc = self._tool_call("2027-01-02T10:00:00Z", "2027-01-02T10:30:00Z")
        corrected = _maybe_correct_calendar_date(
            tc, "Remind me tomorrow to start cleaning the garage.", now=self.NOW
        )
        args = json.loads(corrected.arguments)
        assert args["start"] == "2027-01-01T10:00:00Z"
        assert args["end"] == "2027-01-01T10:30:00Z"

    def test_corrects_today_when_model_picked_wrong_day(self):
        tc = self._tool_call("2027-01-01T15:00:00Z", "2027-01-01T15:30:00Z")
        corrected = _maybe_correct_calendar_date(
            tc, "Remind me today at 3pm to call the dentist.", now=self.NOW
        )
        args = json.loads(corrected.arguments)
        assert args["start"] == "2026-12-31T15:00:00Z"
        assert args["end"] == "2026-12-31T15:30:00Z"

    def test_leaves_other_explicit_date_untouched_even_when_wrong(self):
        """Weekday/month/digit dates aren't cheaply verifiable -- still out
        of scope, even if the model's choice looks wrong."""
        tc = self._tool_call("2027-01-09T10:00:00Z", "2027-01-09T10:30:00Z")
        corrected = _maybe_correct_calendar_date(
            tc, "Remind me next Monday to renew my license.", now=self.NOW
        )
        assert corrected is tc

    def test_leaves_bare_time_untouched_when_already_passed_today(self):
        now = datetime(2026, 12, 31, 13, 0, 0)  # 1pm -- noon already passed
        tc = self._tool_call("2027-01-01T12:00:00", "2027-01-01T12:30:00")
        corrected = _maybe_correct_calendar_date(tc, "Remind me at noon to take a break.", now=now)
        assert corrected is tc

    def test_is_noop_when_model_already_chose_today(self):
        tc = self._tool_call("2026-12-31T12:00:00", "2026-12-31T12:30:00")
        corrected = _maybe_correct_calendar_date(tc, "Remind me at noon to take a break.", now=self.NOW)
        assert corrected is tc

    def test_ignores_non_calendar_create_tool_calls(self):
        tc = ToolCall(
            id="call_1",
            name="calendar_list",
            arguments=json.dumps({"start": "2027-01-01T00:00:00", "end": "2027-01-02T00:00:00"}),
        )
        corrected = _maybe_correct_calendar_date(tc, "What's on my calendar?", now=self.NOW)
        assert corrected is tc

    def test_preserves_suffix_when_shifting(self):
        tc = self._tool_call("2027-01-01T12:00:00Z", "2027-01-01T12:30:00Z")
        corrected = _maybe_correct_calendar_date(tc, "Remind me at noon to take a break.", now=self.NOW)
        args = json.loads(corrected.arguments)
        assert args["start"] == "2026-12-31T12:00:00Z"
        assert args["end"] == "2026-12-31T12:30:00Z"

    def test_end_to_end_via_orchestrator_run(self):
        """The correction must apply before the tool is actually dispatched,
        not just in the helper in isolation."""
        engine = MagicMock()
        engine.engine_id = "mock"
        engine.generate.side_effect = [
            {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "name": "calendar_create",
                        "arguments": json.dumps(
                            {
                                "title": "Take a break",
                                "start": "2027-01-01T12:00:00Z",
                                "end": "2027-01-01T12:30:00Z",
                            }
                        ),
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
                "model": "test-model",
                "finish_reason": "tool_calls",
            },
            {
                "content": "Scheduled it for noon.",
                "usage": {"prompt_tokens": 15, "completion_tokens": 5, "total_tokens": 20},
                "model": "test-model",
                "finish_reason": "stop",
            },
        ]
        agent = OrchestratorAgent(engine, "test-model", tools=[_CalendarCreateEchoStub()])
        with patch(
            "ultron.agents.orchestrator.datetime",
            **{"now.return_value.astimezone.return_value": self.NOW},
        ):
            result = agent.run("Remind me at noon to take a break.")
        dispatched_args = json.loads(result.tool_results[0].content)
        assert dispatched_args["start"] == "2026-12-31T12:00:00Z"


class TestMaybeDefuseUnverifiedClaim:
    """Live-session finding: after the one corrective retry also produces no
    tool call, the model sometimes still claims a confident completion
    ("Adjusted your calendar for 2 p.m. today") or answers a lookup from
    memory ("What's on my calendar tomorrow?" with tool_results: []) with
    nothing ever having succeeded. A tool call that ran and failed (e.g. a
    file_read that returned "File not found") does not count as a check,
    even though all_tool_results is non-empty."""

    def test_defuses_completion_claim_when_nothing_ran(self):
        result = _maybe_defuse_unverified_claim(
            "My bad, let's set that reminder properly. Adjusted your calendar "
            "for 2 p.m. today: \"Stretch legs\".",
            "Remind me at 2 p.m. to stretch my legs.",
            [],
        )
        assert result == (
            "I didn't actually do that -- no tool ran this turn, so nothing "
            "was saved or changed. Could you try again?"
        )

    def test_leaves_plain_chat_untouched_when_nothing_ran(self):
        result = _maybe_defuse_unverified_claim(
            "Hello! How can I help?", "Hi there", []
        )
        assert result == "Hello! How can I help?"

    def test_leaves_completion_claim_untouched_when_a_tool_really_ran(self):
        tool_results = [ToolResult(tool_name="calendar_create", content="ok", success=True)]
        result = _maybe_defuse_unverified_claim(
            "Scheduled it for 3pm.", "Remind me at 3pm to call Sam.", tool_results
        )
        assert result == "Scheduled it for 3pm."

    def test_defuses_lookup_recall_when_nothing_ran(self):
        result = _maybe_defuse_unverified_claim(
            "You have 3 events today.", "What's on my calendar for tomorrow?", []
        )
        assert result == (
            "I'm not certain -- I didn't actually check that this turn. "
            "Could you ask again so I can look it up?"
        )

    def test_leaves_lookup_untouched_when_a_tool_really_ran(self):
        tool_results = [ToolResult(tool_name="calendar_list", content="ok", success=True)]
        result = _maybe_defuse_unverified_claim(
            "You have 3 events today.", "What's on my calendar for tomorrow?", tool_results
        )
        assert result == "You have 3 events today."

    def test_defuses_lookup_when_the_only_tool_call_failed(self):
        """Reproduces the live bug: a failed file_read does not count as a
        successful check, even though all_tool_results is non-empty."""
        tool_results = [
            ToolResult(
                tool_name="file_read",
                content="File not found: /home/erik/vault/_Inbox/emails.txt",
                success=False,
            )
        ]
        result = _maybe_defuse_unverified_claim(
            "There don't seem to be any important emails in your inbox right now.",
            "Do I have any important emails?",
            tool_results,
        )
        assert result == (
            "I'm not certain -- I didn't actually check that this turn. "
            "Could you ask again so I can look it up?"
        )

    def test_defuses_completion_claim_when_the_only_tool_call_failed(self):
        tool_results = [
            ToolResult(tool_name="calendar_create", content="Google API error", success=False)
        ]
        result = _maybe_defuse_unverified_claim(
            "Scheduled it for 3pm.", "Remind me at 3pm to call Sam.", tool_results
        )
        assert result == (
            "I didn't actually do that -- no tool ran this turn, so nothing "
            "was saved or changed. Could you try again?"
        )

    @pytest.mark.parametrize(
        "phrasing",
        [
            "What's on my calendar for tomorrow?",
            "What's on my schedule today?",
            "What do I have going on this week?",
            "Do I have any important emails?",
            "Check my inbox",
            "Is there anything on my calendar today?",
            "Do I have anything scheduled tomorrow?",
        ],
    )
    def test_lookup_intent_regex_matches_common_phrasings(self, phrasing):
        from ultron.agents.orchestrator import _LOOKUP_INTENT_RE

        assert _LOOKUP_INTENT_RE.search(phrasing) is not None

    def test_end_to_end_defuses_hallucinated_adjustment(self):
        """Reproduces the live failure: two toolless turns on a 'remind me'
        input, the second claiming a completion that never happened."""
        engine = MagicMock()
        engine.engine_id = "mock"
        engine.generate.side_effect = [
            {
                "content": "Sure, let me adjust that.",
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
                "model": "test-model",
                "finish_reason": "stop",
            },
            {
                "content": (
                    "My bad, let's set that reminder properly. Adjusted your "
                    "calendar for 2 p.m. today."
                ),
                "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
                "model": "test-model",
                "finish_reason": "stop",
            },
        ]
        agent = OrchestratorAgent(engine, "test-model", tools=[_CalendarCreateEchoStub()])
        result = agent.run("Remind me at 2 p.m. to stretch my legs.")
        assert result.content == (
            "I didn't actually do that -- no tool ran this turn, so nothing "
            "was saved or changed. Could you try again?"
        )
        assert result.tool_results == []

    def test_end_to_end_defuses_hallucinated_lookup_recall(self):
        """Reproduces the live failure: 'What's on my calendar for
        tomorrow?' answered correctly-sounding but with zero tool calls,
        even after the now-widened retry also fails to produce one."""
        engine = MagicMock()
        engine.engine_id = "mock"
        engine.generate.side_effect = [
            {
                "content": "You have 2 events tomorrow.",
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
                "model": "test-model",
                "finish_reason": "stop",
            },
            {
                "content": (
                    "You've got a couple of things on your calendar for "
                    "tomorrow: 10 a.m. and noon."
                ),
                "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
                "model": "test-model",
                "finish_reason": "stop",
            },
        ]
        agent = OrchestratorAgent(engine, "test-model", tools=[_CalendarCreateEchoStub()])
        result = agent.run("What's on my calendar for tomorrow?")
        assert result.content == (
            "I'm not certain -- I didn't actually check that this turn. "
            "Could you ask again so I can look it up?"
        )
        assert result.tool_results == []
        assert engine.generate.call_count == 2


class TestOrchestratorStructuredMode:
    """Tests for the structured (THOUGHT/TOOL/INPUT/FINAL_ANSWER) mode."""

    def test_structured_mode_final_answer(self):
        """Structured mode should parse FINAL_ANSWER: correctly."""
        engine = MagicMock()
        engine.engine_id = "mock"
        engine.generate.return_value = {
            "content": "THOUGHT: Easy question.\nFINAL_ANSWER: Paris",
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            "model": "test-model",
            "finish_reason": "stop",
        }
        agent = OrchestratorAgent(
            engine,
            "test-model",
            mode="structured",
        )
        result = agent.run("What is the capital of France?")
        assert result.content == "Paris"
        assert result.turns == 1
        assert result.tool_results == []

    def test_structured_mode_tool_call(self):
        """Parse TOOL:/INPUT:, execute tool, return final answer."""
        engine = MagicMock()
        engine.engine_id = "mock"
        engine.generate.side_effect = [
            {
                "content": (
                    "THOUGHT: Need to calculate.\n"
                    "TOOL: calculator\n"
                    'INPUT: {"expression":"2+2"}'
                ),
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 10,
                    "total_tokens": 20,
                },
                "model": "test-model",
                "finish_reason": "stop",
            },
            {
                "content": ("THOUGHT: Got 4.\nFINAL_ANSWER: The answer is 4."),
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 10,
                    "total_tokens": 30,
                },
                "model": "test-model",
                "finish_reason": "stop",
            },
        ]
        agent = OrchestratorAgent(
            engine,
            "test-model",
            tools=[_CalculatorStub()],
            mode="structured",
        )
        result = agent.run("What is 2+2?")
        assert result.content == "The answer is 4."
        assert result.turns == 2
        assert len(result.tool_results) == 1
        assert result.tool_results[0].tool_name == "calculator"
        assert result.tool_results[0].content == "4"

    def test_structured_mode_enriched_descriptions(self):
        """Structured mode system prompt should contain enriched tool descriptions."""
        engine = MagicMock()
        engine.engine_id = "mock"
        engine.generate.return_value = {
            "content": "FINAL_ANSWER: ok",
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            "model": "test-model",
            "finish_reason": "stop",
        }
        agent = OrchestratorAgent(
            engine,
            "test-model",
            tools=[_CalculatorStub()],
            mode="structured",
        )
        agent.run("Hello")
        call_args = engine.generate.call_args
        messages = call_args[0][0]
        system_msg = messages[0].content
        assert "### calculator" in system_msg
        assert "expression" in system_msg


class TestOrchestratorParallelTools:
    """Tests for parallel tool execution."""

    def test_parallel_tool_execution(self):
        """Multiple tool calls execute in parallel and return in correct order."""

        class _SlowTool(BaseTool):
            tool_id = "slow"

            @property
            def spec(self) -> ToolSpec:
                return ToolSpec(
                    name="slow",
                    description="Slow tool.",
                    parameters={
                        "type": "object",
                        "properties": {"id": {"type": "string"}},
                    },
                )

            def execute(self, **params) -> ToolResult:
                time.sleep(0.1)  # Simulate slow operation
                return ToolResult(
                    tool_name="slow",
                    content=f"result_{params.get('id', '')}",
                    success=True,
                )

        engine = MagicMock()
        engine.engine_id = "mock"
        engine.generate.side_effect = [
            {
                "content": "",
                "tool_calls": [
                    {"id": "c1", "name": "slow", "arguments": '{"id":"1"}'},
                    {"id": "c2", "name": "slow", "arguments": '{"id":"2"}'},
                    {"id": "c3", "name": "slow", "arguments": '{"id":"3"}'},
                ],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 3,
                    "total_tokens": 8,
                },
                "model": "test-model",
                "finish_reason": "tool_calls",
            },
            {
                "content": "All done.",
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 3,
                    "total_tokens": 23,
                },
                "model": "test-model",
                "finish_reason": "stop",
            },
        ]

        agent = OrchestratorAgent(
            engine,
            "test-model",
            tools=[_SlowTool()],
            parallel_tools=True,
        )
        t0 = time.time()
        result = agent.run("Do things")
        elapsed = time.time() - t0

        assert result.content == "All done."
        assert len(result.tool_results) == 3
        # Results should be in original order
        assert result.tool_results[0].content == "result_1"
        assert result.tool_results[1].content == "result_2"
        assert result.tool_results[2].content == "result_3"
        # Should be parallel — 3 tools at 0.1s each should take < 0.25s, not 0.3s+
        assert elapsed < 0.25

    def test_sequential_tool_execution(self):
        """parallel_tools=False runs tools sequentially."""
        engine = _make_engine_multi_tool()
        agent = OrchestratorAgent(
            engine,
            "test-model",
            tools=[_CalculatorStub(), _ThinkStub()],
            parallel_tools=False,
        )
        result = agent.run("Do things")
        assert result.content == "Done."
        assert len(result.tool_results) == 2

    def test_single_tool_call_no_parallel(self):
        """Single tool call should not use parallel path even if parallel_tools=True."""
        engine = _make_engine_with_tool_call()
        agent = OrchestratorAgent(
            engine,
            "test-model",
            tools=[_CalculatorStub()],
            parallel_tools=True,
        )
        result = agent.run("What is 2+2?")
        assert result.content == "The answer is 4."


class TestOrchestratorGovernanceHook:
    """Tests for the optional before_tool_call governance hook."""

    def test_no_hook_runs_tool_normally(self):
        """Without a hook, tool execution is unchanged."""
        engine = _make_engine_with_tool_call()
        agent = OrchestratorAgent(
            engine,
            "test-model",
            tools=[_CalculatorStub()],
        )
        result = agent.run("What is 2+2?")
        assert result.content == "The answer is 4."
        assert result.tool_results[0].success is True
        assert result.tool_results[0].content == "4"

    def test_hook_returning_true_allows_tool(self):
        """Hook returning True allows the tool to execute normally."""
        engine = _make_engine_with_tool_call()
        agent = OrchestratorAgent(
            engine,
            "test-model",
            tools=[_CalculatorStub()],
            before_tool_call=lambda name, args: True,
        )
        result = agent.run("What is 2+2?")
        assert result.tool_results[0].success is True
        assert result.tool_results[0].content == "4"

    def test_hook_returning_false_blocks_tool(self):
        """Hook returning False injects a denial; the tool is never executed."""
        executed = []

        class _TrackedCalculator(_CalculatorStub):
            def execute(self, **params) -> ToolResult:
                executed.append(params)
                return super().execute(**params)

        engine = _make_engine_with_tool_call()
        agent = OrchestratorAgent(
            engine,
            "test-model",
            tools=[_TrackedCalculator()],
            before_tool_call=lambda name, args: False,
        )
        result = agent.run("What is 2+2?")
        assert executed == [], "tool must not be called when hook returns False"
        assert result.tool_results[0].success is False
        assert "[Governance]" in result.tool_results[0].content

    def test_hook_receives_correct_tool_name_and_args(self):
        """The hook is called with the exact tool name and parsed argument dict."""
        calls: list[tuple] = []

        def _hook(name: str, args: dict) -> bool:
            calls.append((name, args))
            return True

        engine = _make_engine_with_tool_call(
            tool_name="calculator",
            arguments='{"expression":"3*7"}',
        )
        agent = OrchestratorAgent(
            engine,
            "test-model",
            tools=[_CalculatorStub()],
            before_tool_call=_hook,
        )
        agent.run("Calculate")
        assert len(calls) == 1
        assert calls[0][0] == "calculator"
        assert calls[0][1] == {"expression": "3*7"}

    def test_hook_denial_in_parallel_mode(self):
        """Hook returning False blocks tools in the parallel execution path."""
        executed = []

        class _TrackedCalculator(_CalculatorStub):
            def execute(self, **params) -> ToolResult:
                executed.append(params)
                return super().execute(**params)

        engine = _make_engine_multi_tool()
        agent = OrchestratorAgent(
            engine,
            "test-model",
            tools=[_TrackedCalculator(), _ThinkStub()],
            parallel_tools=True,
            before_tool_call=lambda name, args: False,
        )
        result = agent.run("Think and calculate.")
        assert executed == [], "no tool must execute when hook denies"
        assert len(result.tool_results) == 2
        assert all(not tr.success for tr in result.tool_results)
        assert all("[Governance]" in tr.content for tr in result.tool_results)

    def test_hook_denial_in_structured_mode(self):
        """Hook returning False blocks a tool in structured (ReAct) mode."""
        executed = []

        class _TrackedCalculator(_CalculatorStub):
            def execute(self, **params) -> ToolResult:
                executed.append(params)
                return super().execute(**params)

        engine = MagicMock()
        engine.engine_id = "mock"
        engine.generate.side_effect = [
            {
                "content": (
                    "THOUGHT: Need to calculate.\n"
                    "TOOL: calculator\n"
                    'INPUT: {"expression":"2+2"}'
                ),
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 10,
                    "total_tokens": 20,
                },
                "model": "test-model",
                "finish_reason": "stop",
            },
            {
                "content": "THOUGHT: Blocked.\nFINAL_ANSWER: Could not calculate.",
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 10,
                    "total_tokens": 30,
                },
                "model": "test-model",
                "finish_reason": "stop",
            },
        ]
        agent = OrchestratorAgent(
            engine,
            "test-model",
            tools=[_TrackedCalculator()],
            mode="structured",
            before_tool_call=lambda name, args: False,
        )
        result = agent.run("What is 2+2?")
        assert executed == [], "tool must not execute when hook denies"
        assert len(result.tool_results) == 1
        assert result.tool_results[0].success is False
        assert "[Governance]" in result.tool_results[0].content

    def test_hook_exception_fails_closed_without_aborting_agent(self):
        """A broken policy integration denies the call instead of crashing."""
        executed = []

        class _TrackedCalculator(_CalculatorStub):
            def execute(self, **params) -> ToolResult:
                executed.append(params)
                return super().execute(**params)

        def _broken_hook(name: str, args: dict) -> bool:
            raise RuntimeError("policy service unavailable")

        agent = OrchestratorAgent(
            _make_engine_with_tool_call(),
            "test-model",
            tools=[_TrackedCalculator()],
            before_tool_call=_broken_hook,
        )

        result = agent.run("What is 2+2?")

        assert result.content == "The answer is 4."
        assert executed == []
        assert result.tool_results[0].success is False
        assert "governance check failed" in result.tool_results[0].content

    def test_parallel_hook_callbacks_are_serialized(self):
        """Policy callbacks run deterministically before parallel tool work."""
        state_lock = threading.Lock()
        active_callbacks = 0
        overlapped = False
        callback_threads: list[int] = []
        caller_thread = threading.get_ident()

        def _stateful_hook(name: str, args: dict) -> bool:
            nonlocal active_callbacks, overlapped
            with state_lock:
                active_callbacks += 1
                overlapped = overlapped or active_callbacks > 1
                callback_threads.append(threading.get_ident())
            time.sleep(0.03)
            with state_lock:
                active_callbacks -= 1
            return True

        agent = OrchestratorAgent(
            _make_engine_multi_tool(),
            "test-model",
            tools=[_CalculatorStub(), _ThinkStub()],
            parallel_tools=True,
            before_tool_call=_stateful_hook,
        )

        result = agent.run("Think and calculate.")

        assert all(tool_result.success for tool_result in result.tool_results)
        assert overlapped is False
        assert callback_threads == [caller_thread, caller_thread]

    def test_parallel_hook_failure_denies_only_that_call(self):
        """One failed decision cannot abort other calls in the same batch."""

        def _partially_broken_hook(name: str, args: dict) -> bool:
            if name == "calculator":
                raise RuntimeError("policy service unavailable")
            return True

        agent = OrchestratorAgent(
            _make_engine_multi_tool(),
            "test-model",
            tools=[_CalculatorStub(), _ThinkStub()],
            parallel_tools=True,
            before_tool_call=_partially_broken_hook,
        )

        result = agent.run("Think and calculate.")

        assert result.tool_results[0].success is False
        assert "governance check failed" in result.tool_results[0].content
        assert result.tool_results[1].success is True

    def test_non_object_arguments_fail_closed(self):
        """The documented dict callback never receives a list or scalar."""
        calls = []

        def _hook(name: str, args: dict) -> bool:
            calls.append((name, args))
            return True

        agent = OrchestratorAgent(
            _make_engine_with_tool_call(arguments='["2+2"]'),
            "test-model",
            tools=[_CalculatorStub()],
            before_tool_call=_hook,
        )

        result = agent.run("What is 2+2?")

        assert calls == []
        assert result.tool_results[0].success is False
        assert "not an object" in result.tool_results[0].content

    @pytest.mark.parametrize(
        "decision",
        [
            "deny",
            "BLOCK",
            {"decision": "block"},
            1,
            object(),
            None,
            False,
            0,
            "",
            [],
            _InvalidDecision(),
        ],
        ids=[
            "str-deny",
            "str-block",
            "dict",
            "int",
            "object",
            "none",
            "false",
            "zero",
            "empty-string",
            "empty-list",
            "bad-bool",
        ],
    )
    @pytest.mark.parametrize("execution_mode", ["serial", "parallel", "structured"])
    def test_non_bool_truthy_return_fails_closed(
        self, decision, execution_mode, caplog
    ):
        """Every dispatch path denies non-True decisions before tool side effects."""
        engine = (
            _make_engine_multi_tool()
            if execution_mode == "parallel"
            else _make_engine_with_tool_call()
        )
        if execution_mode == "structured":
            engine.generate.side_effect = [
                {
                    "content": (
                        "THOUGHT: Calculate.\nTOOL: calculator\n"
                        'INPUT: {"expression":"2+2"}'
                    )
                },
                {"content": "FINAL_ANSWER: Blocked."},
            ]
        tools = [_CalculatorStub(), _ThinkStub()]
        for tool in tools:
            tool.execute = MagicMock(wraps=tool.execute)
        agent = OrchestratorAgent(
            engine,
            "test-model",
            tools=tools,
            mode="structured" if execution_mode == "structured" else "function_calling",
            parallel_tools=execution_mode == "parallel",
            before_tool_call=lambda name, args: decision,
        )

        result = agent.run("What is 2+2?")

        assert len(result.tool_results) == (2 if execution_mode == "parallel" else 1)
        assert all(
            not tr.success and "[Governance]" in tr.content
            for tr in result.tool_results
        )
        for tool in tools:
            tool.execute.assert_not_called()
        assert ("hook returned non-bool" in caplog.text) == (type(decision) is not bool)


class TestOrchestratorLoopGuardPerRun:
    """A server reuses one agent for many requests; loop detection must not
    carry identical tool calls over from earlier, unrelated runs."""

    def test_same_tool_call_allowed_across_separate_runs(self):
        tool_turn = {
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "name": "calculator",
                    "arguments": '{"expression":"2+2"}',
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            "model": "test-model",
            "finish_reason": "tool_calls",
        }
        final_turn = {
            "content": "The answer is 4.",
            "usage": {"prompt_tokens": 15, "completion_tokens": 5, "total_tokens": 20},
            "model": "test-model",
            "finish_reason": "stop",
        }
        runs = 5  # more than LoopGuardConfig.max_identical_calls (3)
        engine = MagicMock()
        engine.engine_id = "mock"
        engine.generate.side_effect = [tool_turn, final_turn] * runs
        agent = OrchestratorAgent(engine, "test-model", tools=[_CalculatorStub()])
        assert agent._loop_guard is not None

        for _ in range(runs):
            result = agent.run("What is 2+2?")
            assert result.tool_results[0].success is True
            assert result.tool_results[0].content == "4"
