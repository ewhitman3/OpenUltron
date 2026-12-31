from ultron.channels.character_prompts import ULTRON_AGENT_TOOL_RULES


def test_tool_rules_route_clock_time_requests_to_calendar_create():
    assert "calendar_create" in ULTRON_AGENT_TOOL_RULES
    assert "clock time" in ULTRON_AGENT_TOOL_RULES.lower()


def test_tool_rules_still_require_vault_log_for_task_capture():
    assert "vault_log" in ULTRON_AGENT_TOOL_RULES
    assert "never file_write" in ULTRON_AGENT_TOOL_RULES
