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
