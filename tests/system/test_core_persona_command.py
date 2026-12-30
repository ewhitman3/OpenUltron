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
from ultron.channels.character_prompts import CHARACTER_PROMPTS
from ultron.channels.voice_character_store import VoiceCharacterStore
from ultron.core.config import UltronConfig
from ultron.core.events import EventBus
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


def test_plain_chat_with_riley_active_gets_flavor_not_full_swap(tmp_path):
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


def test_plain_chat_with_no_active_character_is_unchanged(tmp_path):
    """No /persona selection -> behavior must be byte-for-byte unchanged:
    no chat_persona_prompt kwarg materializes with a non-None value."""
    system = _make_system(tmp_path=tmp_path)
    mock_channel, handler, _character_store = _wire(system, tmp_path)

    handler(_make_channel_message(content="what's a good breakfast?"))

    assert system.ask.call_args.kwargs.get("chat_persona_prompt") is None


# ---------------------------------------------------------------------------
# Tool/agent-routed turns must never receive a character's full-swap prompt
# ---------------------------------------------------------------------------


def test_tool_routed_message_never_gets_persona_prompt(tmp_path):
    """A chat wired to always route through an agent (the closure's
    agent_name branch -- the same branch TestWireChannelWithAgent in
    test_serve_channel_wiring.py exercises) must never receive the active
    character's full-swap prompt, even when one is active for this chat."""
    system = _make_system(agent_name="simple", tmp_path=tmp_path)
    mock_channel, handler, character_store = _wire(system, tmp_path)
    character_store.set("telegram", "1", "yoda")

    handler(_make_channel_message(content="remind me to call mom tomorrow"))

    system.ask.assert_called_once()
    assert system.ask.call_args.kwargs.get("chat_persona_prompt") is None
