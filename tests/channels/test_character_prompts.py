from ultron.channels.character_prompts import (
    TOOL_ROUTING_RULES,
    ULTRON_AGENT_TOOL_RULES,
    with_tool_routing_rules,
)


def test_tool_rules_route_clock_time_requests_to_calendar_create():
    assert "calendar_create" in ULTRON_AGENT_TOOL_RULES
    assert "clock time" in ULTRON_AGENT_TOOL_RULES.lower()


def test_tool_rules_still_require_vault_log_for_task_capture():
    assert "vault_log" in ULTRON_AGENT_TOOL_RULES
    assert "never file_write" in ULTRON_AGENT_TOOL_RULES


def test_tool_rules_never_claim_calendar_create_success_without_a_call():
    """Finding 4: calendar_create needs the same anti-hallucination rule
    vault_log already has -- otherwise the model can claim it scheduled
    something without the Mac-bridge call actually having succeeded."""
    assert "calendar_create returned success" in ULTRON_AGENT_TOOL_RULES


def test_shared_tool_routing_rules_is_the_single_source_of_truth():
    """ULTRON_AGENT_TOOL_RULES must be built from the shared constant, not
    an independent copy that can drift from it."""
    assert TOOL_ROUTING_RULES in ULTRON_AGENT_TOOL_RULES
    assert "calendar_create" in TOOL_ROUTING_RULES
    assert "calendar_list" in TOOL_ROUTING_RULES
    assert "vault_log" in TOOL_ROUTING_RULES
    assert "calendar_create returned success" in TOOL_ROUTING_RULES


def test_with_tool_routing_rules_appends_to_a_nonempty_base():
    result = with_tool_routing_rules("You are Riley.")
    assert result.startswith("You are Riley.")
    assert TOOL_ROUTING_RULES in result


def test_with_tool_routing_rules_handles_empty_base():
    assert with_tool_routing_rules("") == TOOL_ROUTING_RULES
    assert with_tool_routing_rules(None) == TOOL_ROUTING_RULES


def test_tool_rules_require_reporting_a_failed_tool_honestly():
    """Live-session finding: file_read failed ('File not found') and the
    model answered 'no important emails' anyway. The narrow vault_log/
    calendar_create guards don't cover this -- file_read isn't even named
    by them. Need a general rule covering any tool's failure."""
    rules_lower = TOOL_ROUTING_RULES.lower()
    assert "failed" in rules_lower
    assert "never substitute a plausible-sounding answer" in rules_lower


def test_tool_rules_forbid_inventing_a_clock_time_for_vague_phrasing():
    """Live-session finding: 'tomorrow morning' names no specific hour --
    the same category as the rule's own 'this afternoon' example, which
    should go to vault_log -- but the model invented its own 9am and
    called calendar_create anyway. Tighten the rule's own examples and
    forbid inventing an hour that wasn't given."""
    rules_lower = TOOL_ROUTING_RULES.lower()
    assert "tomorrow morning" in rules_lower
    assert "invent" in rules_lower


def test_tool_rules_forbid_claiming_an_action_with_no_tool_call_this_turn():
    """Live-session finding: asked to adjust a calendar event (no edit tool
    exists), the model said 'Adjusted that' with zero tool call. Asked the
    same calendar question twice, the second answer reused the first
    turn's tool result with no fresh call -- which would hide a Mac that
    went to sleep in between."""
    rules_lower = TOOL_ROUTING_RULES.lower()
    assert "unless a tool actually ran and succeeded this turn" in rules_lower
    assert "not certain" in rules_lower


def test_tool_rules_say_no_email_tool_is_configured():
    """Live-session finding: asked about email, the model called file_read
    on an invented path ('/home/erik/vault/_Inbox/emails.txt') that never
    existed -- there is no email tool enabled and no Gmail connector
    configured at all. Tell the model plainly rather than letting it
    fabricate a file path to answer an email question."""
    rules_lower = TOOL_ROUTING_RULES.lower()
    assert "no email tool configured" in rules_lower
    assert "never call file_read on an invented path" in rules_lower
