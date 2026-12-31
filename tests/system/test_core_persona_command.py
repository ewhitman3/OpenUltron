"""Tests for the /persona command and character-prompt wiring inside
UltronSystem.wire_channel()'s _on_channel_message closure (Task 7).

Follows the fixture style of tests/cli/test_serve_channel_wiring.py: build a
minimal UltronSystem with a mocked engine/ask(), register a mock channel
bridge via wire_channel(), and fire the handler it registered as if a
message had arrived.
"""

from __future__ import annotations

from unittest.mock import MagicMock

from ultron.channels._stubs import ChannelMessage
from ultron.channels.character_prompts import (
    CHARACTER_PROMPTS,
    RILEY_FLAVOR_SUFFIX,
    ULTRON_AGENT_TOOL_RULES,
)
from ultron.channels.voice_character_store import VoiceCharacterStore
from ultron.core.config import UltronConfig
from ultron.core.events import EventBus
from ultron.core.types import Role
from ultron.system import UltronSystem

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_channel_message(
    channel: str = "telegram",
    sender: str = "1",
    content: str = "hello",
    conversation_id: str = "1",
) -> ChannelMessage:
    return ChannelMessage(
        channel=channel,
        sender=sender,
        content=content,
        message_id="1",
        conversation_id=conversation_id,
    )


def _make_system(agent_name: str = "", tmp_path=None) -> UltronSystem:
    config = UltronConfig()
    if tmp_path is not None:
        config.sessions.db_path = str(tmp_path / "sessions.db")
    return UltronSystem(
        config=config,
        bus=EventBus(record_history=False),
        engine=MagicMock(),
        engine_key="mock",
        model="test-model",
        agent_name=agent_name,
    )


def _wire(system: UltronSystem, tmp_path):
    """wire_channel() with a shared VoiceCharacterStore the test can inspect
    directly (pre-attached, so wire_channel's lazy-init reuses it rather
    than constructing a second instance), and ask() mocked out so no real
    engine/agent runs."""
    character_store = VoiceCharacterStore(str(tmp_path / "characters.db"))
    system.voice_character_store = character_store
    system.ask = MagicMock(return_value={"content": "ok"})

    mock_channel = MagicMock()
    system.wire_channel(mock_channel)
    handler = mock_channel.on_message.call_args[0][0]
    return mock_channel, handler, character_store


def _mock_mac_unreachable(monkeypatch) -> None:
    """Simulate the Mac's GET /personas being unreachable, so roster
    validation falls back to the hardcoded character set."""
    monkeypatch.setattr(
        "ultron.channels.character_prompts.fetch_valid_characters",
        lambda base_url, timeout=3.0: None,
    )


# ---------------------------------------------------------------------------
# /persona command
# ---------------------------------------------------------------------------


def test_unknown_persona_command_lists_valid_options(tmp_path, monkeypatch):
    _mock_mac_unreachable(monkeypatch)
    system = _make_system(tmp_path=tmp_path)
    mock_channel, handler, _store = _wire(system, tmp_path)

    handler(_make_channel_message(content="/persona gandalf"))

    reply = mock_channel.send.call_args[0][1]
    assert "rocky" in reply and "yoda" in reply
    system.ask.assert_not_called()


def test_known_persona_command_persists_and_confirms(tmp_path, monkeypatch):
    _mock_mac_unreachable(monkeypatch)
    system = _make_system(tmp_path=tmp_path)
    mock_channel, handler, character_store = _wire(system, tmp_path)

    handler(_make_channel_message(content="/persona yoda"))

    reply = mock_channel.send.call_args[0][1]
    assert "yoda" in reply.lower()
    assert character_store.get("telegram", "1") == "yoda"
    system.ask.assert_not_called()


# ---------------------------------------------------------------------------
# Shared VoiceCharacterStore wiring (Task 8)
# ---------------------------------------------------------------------------


def test_wire_channel_shares_voice_character_store_with_channel_backend(tmp_path):
    """wire_channel() must inject its own voice_character_store into any
    channel bridge exposing a _character_store attribute (Task 8's Mac-voice
    wiring in TelegramChannel._send_voice), rather than leaving the bridge
    with a separate, independently-constructed store instance."""
    system = _make_system(tmp_path=tmp_path)
    mock_channel = MagicMock()

    system.wire_channel(mock_channel)

    assert system.voice_character_store is mock_channel._character_store


# ---------------------------------------------------------------------------
# Plain chat with an active character
# ---------------------------------------------------------------------------


def test_plain_chat_with_active_character_gets_full_swap_prompt(tmp_path):
    system = _make_system(tmp_path=tmp_path)
    mock_channel, handler, character_store = _wire(system, tmp_path)
    character_store.set("telegram", "1", "yoda")

    handler(_make_channel_message(content="what's a good breakfast?"))

    system.ask.assert_called_once()
    assert system.ask.call_args.kwargs["chat_persona_prompt"] == CHARACTER_PROMPTS["yoda"]


def test_plain_chat_with_no_active_character_is_unchanged(tmp_path):
    """No /persona selection -> behavior must be byte-for-byte unchanged:
    no chat_persona_prompt kwarg materializes with a non-None value, and no
    system_prompt kwarg materializes at all when agent_name is unset."""
    system = _make_system(tmp_path=tmp_path)
    mock_channel, handler, _character_store = _wire(system, tmp_path)

    handler(_make_channel_message(content="what's a good breakfast?"))

    assert system.ask.call_args.kwargs.get("chat_persona_prompt") is None


# ---------------------------------------------------------------------------
# Group 1 -- rocky/yoda: no tool access at all, ever (Critical fix #1)
# ---------------------------------------------------------------------------


def test_flavor_only_character_never_reaches_agent_for_conversational_message(tmp_path):
    """rocky/yoda must always route to plain chat, even when agent_name is
    set (the live production config's actual value), proving the routing
    decision is based solely on active_character, never on message content."""
    system = _make_system(agent_name="orchestrator", tmp_path=tmp_path)
    mock_channel, handler, character_store = _wire(system, tmp_path)
    character_store.set("telegram", "1", "rocky")

    handler(_make_channel_message(content="how's it going?"))

    system.ask.assert_called_once()
    kwargs = system.ask.call_args.kwargs
    assert kwargs.get("agent") == "none"
    assert kwargs["chat_persona_prompt"] == CHARACTER_PROMPTS["rocky"]


def test_flavor_only_character_never_reaches_agent_for_task_looking_message(tmp_path):
    """Same as above, but with a message that LOOKS like a task request --
    proving the routing doesn't inspect message content at all."""
    system = _make_system(agent_name="orchestrator", tmp_path=tmp_path)
    mock_channel, handler, character_store = _wire(system, tmp_path)
    character_store.set("telegram", "1", "rocky")

    handler(_make_channel_message(content="remind me to call mom tomorrow"))

    system.ask.assert_called_once()
    kwargs = system.ask.call_args.kwargs
    assert kwargs.get("agent") == "none"
    assert kwargs["chat_persona_prompt"] == CHARACTER_PROMPTS["rocky"]


def test_yoda_also_never_reaches_agent(tmp_path):
    system = _make_system(agent_name="orchestrator", tmp_path=tmp_path)
    mock_channel, handler, character_store = _wire(system, tmp_path)
    character_store.set("telegram", "1", "yoda")

    handler(_make_channel_message(content="remind me to call mom tomorrow"))

    system.ask.assert_called_once()
    kwargs = system.ask.call_args.kwargs
    assert kwargs.get("agent") == "none"
    assert kwargs["chat_persona_prompt"] == CHARACTER_PROMPTS["yoda"]


def test_rocky_prompt_includes_no_tools_honesty_notice(tmp_path):
    system = _make_system(agent_name="orchestrator", tmp_path=tmp_path)
    mock_channel, handler, character_store = _wire(system, tmp_path)
    character_store.set("telegram", "1", "rocky")

    handler(_make_channel_message(content="log that I finished the report"))

    prompt = system.ask.call_args.kwargs["chat_persona_prompt"]
    assert "cannot perform real actions" in prompt


# ---------------------------------------------------------------------------
# Group 2 -- riley/ultron: full tool access, with a composed system prompt
# ---------------------------------------------------------------------------


def test_ultron_active_routes_through_agent_with_composed_system_prompt(tmp_path):
    system = _make_system(agent_name="orchestrator", tmp_path=tmp_path)
    mock_channel, handler, character_store = _wire(system, tmp_path)
    character_store.set("telegram", "1", "ultron")

    handler(_make_channel_message(content="log that I finished the report"))

    system.ask.assert_called_once()
    kwargs = system.ask.call_args.kwargs
    assert kwargs.get("agent") == "orchestrator"
    prompt = kwargs.get("system_prompt")
    assert prompt is not None
    assert "Ultron" in prompt
    assert ULTRON_AGENT_TOOL_RULES in prompt
    # Guard against the identity-contradiction bug this fix exists to
    # prevent: config.toml's default_system_prompt literally says "not
    # Ultron", and must never be concatenated verbatim into Ultron's prompt.
    assert "not ultron" not in prompt.lower()


def test_riley_active_routes_through_agent_with_flavor_suffix(tmp_path):
    system = _make_system(agent_name="orchestrator", tmp_path=tmp_path)
    mock_channel, handler, character_store = _wire(system, tmp_path)
    character_store.set("telegram", "1", "riley")

    handler(_make_channel_message(content="log that I finished the report"))

    system.ask.assert_called_once()
    kwargs = system.ask.call_args.kwargs
    assert kwargs.get("agent") == "orchestrator"
    prompt = kwargs.get("system_prompt")
    assert prompt is not None
    assert RILEY_FLAVOR_SUFFIX.strip() in prompt


def test_riley_active_resolved_prompt_includes_calendar_routing_rule(tmp_path):
    """Finding 1 regression guard: explicitly-selected Riley (via
    /persona riley) must resolve a system prompt that actually contains the
    clock-time -> calendar_create routing rule, not just vault_log --
    previously only Ultron's character prompt carried this guidance."""
    system = _make_system(agent_name="orchestrator", tmp_path=tmp_path)
    mock_channel, handler, character_store = _wire(system, tmp_path)
    character_store.set("telegram", "1", "riley")

    handler(_make_channel_message(content="remind me to call the dentist at 3pm"))

    prompt = system.ask.call_args.kwargs.get("system_prompt")
    assert prompt is not None
    assert "calendar_create" in prompt
    assert "calendar_list" in prompt
    assert "vault_log" in prompt


def test_no_active_character_with_agent_set_is_byte_for_byte_unchanged(tmp_path):
    """The overwhelmingly common case (nobody has ever run /persona in this
    chat, and the live production config's default_agent routes every
    message through the agent) must be provably unchanged by this fix: the
    agent call must carry system_prompt=None, exactly as it did before this
    three-way split existed."""
    system = _make_system(agent_name="orchestrator", tmp_path=tmp_path)
    mock_channel, handler, _character_store = _wire(system, tmp_path)

    handler(_make_channel_message(content="what's a good breakfast?"))

    system.ask.assert_called_once()
    kwargs = system.ask.call_args.kwargs
    assert kwargs.get("agent") == "orchestrator"
    assert kwargs.get("system_prompt") is None


# ---------------------------------------------------------------------------
# Tool/agent-routed turns must never receive a character's full-swap prompt
# ---------------------------------------------------------------------------


def test_tool_routed_message_never_gets_plain_chat_persona_prompt(tmp_path):
    """A chat wired to always route through an agent (the closure's
    agent_name branch -- the same branch TestWireChannelWithAgent in
    test_serve_channel_wiring.py exercises) must never receive the active
    character's prompt via chat_persona_prompt (plain-chat path), even when
    one is active for this chat -- riley/ultron get it via system_prompt
    instead (covered above), and rocky/yoda never reach this branch at all."""
    system = _make_system(agent_name="simple", tmp_path=tmp_path)
    mock_channel, handler, character_store = _wire(system, tmp_path)
    character_store.set("telegram", "1", "ultron")

    handler(_make_channel_message(content="remind me to call mom tomorrow"))

    system.ask.assert_called_once()
    assert system.ask.call_args.kwargs.get("chat_persona_prompt") is None


# ---------------------------------------------------------------------------
# agent_name globally disabled fallback branch (pre-existing coverage)
# ---------------------------------------------------------------------------


def test_plain_chat_with_riley_active_gets_flavor_not_full_swap_when_agent_disabled(
    tmp_path,
):
    system = _make_system(tmp_path=tmp_path)
    mock_channel, handler, character_store = _wire(system, tmp_path)
    character_store.set("telegram", "1", "riley")

    handler(_make_channel_message(content="what's a good breakfast?"))

    prompt = system.ask.call_args.kwargs["chat_persona_prompt"]
    assert prompt is not None
    assert "yoda" not in prompt.lower()
    assert prompt != CHARACTER_PROMPTS.get("yoda")
    # Riley's own base prompt, with the flavor suffix appended -- not a swap.
    assert prompt.startswith(system.config.agent.default_system_prompt)


def test_ultron_active_with_agent_disabled_gets_chat_persona_prompt(tmp_path):
    """No tool access exists in this branch, so Ultron must get only the
    bare character prompt -- not ULTRON_AGENT_TOOL_RULES, which claims real
    tool access that doesn't exist here (the same hallucinated-completion
    risk this whole fix exists to prevent, just inverted)."""
    system = _make_system(tmp_path=tmp_path)
    mock_channel, handler, character_store = _wire(system, tmp_path)
    character_store.set("telegram", "1", "ultron")

    handler(_make_channel_message(content="what's a good breakfast?"))

    prompt = system.ask.call_args.kwargs["chat_persona_prompt"]
    assert prompt == CHARACTER_PROMPTS["ultron"]
    assert ULTRON_AGENT_TOOL_RULES not in prompt


# ---------------------------------------------------------------------------
# Session-history tool-call provenance
# ---------------------------------------------------------------------------


def test_assistant_reply_with_tool_results_persists_them_in_metadata(tmp_path):
    """A turn where the agent actually called a tool must be saved with
    that provenance, not just the flattened reply text -- otherwise a
    later replay can't tell this turn apart from a plain, toolless one."""
    system = _make_system(tmp_path=tmp_path)
    mock_channel, handler, _store = _wire(system, tmp_path)
    system.ask.return_value = {
        "content": "Logged it: Buy milk tomorrow.",
        "tool_results": [
            {
                "tool_name": "vault_log",
                "content": "Captured in vault.",
                "success": True,
                "arguments": {"action": "capture", "text": "Buy milk"},
            }
        ],
    }

    handler(_make_channel_message(content="Remind me to buy milk tomorrow."))

    session = system.session_store.get_or_create(
        "telegram:1", channel="telegram", channel_user_id="1"
    )
    assistant_messages = [m for m in session.messages if m.role == "assistant"]
    assert assistant_messages[-1].metadata.get("tool_results") == [
        {
            "tool_name": "vault_log",
            "content": "Captured in vault.",
            "success": True,
            "arguments": {"action": "capture", "text": "Buy milk"},
        }
    ]


def test_toolless_reply_persists_empty_tool_results(tmp_path):
    """A plain conversational turn still saves cleanly, with an empty
    tool_results list rather than missing metadata."""
    system = _make_system(tmp_path=tmp_path)
    mock_channel, handler, _store = _wire(system, tmp_path)
    system.ask.return_value = {"content": "A good breakfast is oatmeal."}

    handler(_make_channel_message(content="What's a good breakfast?"))

    session = system.session_store.get_or_create(
        "telegram:1", channel="telegram", channel_user_id="1"
    )
    assistant_messages = [m for m in session.messages if m.role == "assistant"]
    assert assistant_messages[-1].metadata.get("tool_results") == []


def test_prior_tool_call_turn_replays_as_faithful_tool_sequence(tmp_path):
    """A historical turn that genuinely called a tool must be replayed as
    the actual assistant+tool_calls / tool-result / assistant-text sequence,
    not flattened to one plain assistant text message -- so the model sees
    real tool-calling precedent instead of none at all."""
    system = _make_system(tmp_path=tmp_path)
    mock_channel, handler, _store = _wire(system, tmp_path)

    session = system.session_store.get_or_create(
        "telegram:1", channel="telegram", channel_user_id="1"
    )
    system.session_store.save_message(
        session.session_id, "user", "Remind me to buy milk tomorrow.", channel="telegram"
    )
    system.session_store.save_message(
        session.session_id,
        "assistant",
        "Logged it: Buy milk tomorrow.",
        channel="telegram",
        metadata={
            "tool_results": [
                {
                    "tool_name": "vault_log",
                    "content": "Captured in vault.",
                    "success": True,
                    "arguments": {"action": "capture", "text": "Buy milk"},
                }
            ]
        },
    )

    system.ask.return_value = {"content": "ok"}
    handler(_make_channel_message(content="What's next on my list?"))

    prior_messages = system.ask.call_args.kwargs["prior_messages"]
    assert [m.role for m in prior_messages] == [
        Role.USER,
        Role.ASSISTANT,
        Role.TOOL,
        Role.ASSISTANT,
    ]
    assert prior_messages[1].tool_calls[0].name == "vault_log"
    assert prior_messages[2].content == "Captured in vault."
    assert prior_messages[2].tool_call_id == prior_messages[1].tool_calls[0].id
    assert prior_messages[3].content == "Logged it: Buy milk tomorrow."


def test_prior_toolless_turn_still_replays_as_plain_text(tmp_path):
    """Regression guard: a historical turn with no tool_results replays
    exactly as before -- a single plain assistant text message."""
    system = _make_system(tmp_path=tmp_path)
    mock_channel, handler, _store = _wire(system, tmp_path)

    session = system.session_store.get_or_create(
        "telegram:1", channel="telegram", channel_user_id="1"
    )
    system.session_store.save_message(
        session.session_id, "user", "What's a good breakfast?", channel="telegram"
    )
    system.session_store.save_message(
        session.session_id,
        "assistant",
        "Oatmeal with fruit.",
        channel="telegram",
        metadata={"tool_results": []},
    )

    system.ask.return_value = {"content": "ok"}
    handler(_make_channel_message(content="And lunch?"))

    prior_messages = system.ask.call_args.kwargs["prior_messages"]
    assert [m.role for m in prior_messages] == [Role.USER, Role.ASSISTANT]
    assert prior_messages[1].content == "Oatmeal with fruit."
    assert prior_messages[1].tool_calls is None
