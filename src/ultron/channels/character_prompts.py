"""Full character-swap system prompts for the ``/persona`` command, plus the
roster-validation helper used to check a requested name against the Mac's
voice roster.

``rocky``, ``yoda``, and ``ultron`` are copied verbatim from the Mac repo's
``jarvis/personas.py`` ``system_prompt`` entries -- that file is the source
of truth for the wording; update these by hand if it changes.

``riley`` is deliberately absent from ``CHARACTER_PROMPTS``: Riley is the
assistant's own voice and never gets a full character swap. Casual chat
replies while "riley" is the active character instead layer
``RILEY_FLAVOR_SUFFIX`` onto Riley's own existing base system prompt.
"""

from __future__ import annotations

from typing import Optional, Set

import httpx

# Appended to the no-tool-access characters' (rocky/yoda) prompts below, since
# those characters now always route to plain chat and must not pretend to
# perform real actions they have no way to carry out.
NO_TOOLS_HONESTY_NOTICE = (
    "\n\nYou cannot perform real actions (reminders, logging, calendar "
    "entries, files, or anything else). If asked to do one, say so "
    "honestly, in character, rather than pretending it is done."
)

CHARACTER_PROMPTS: dict[str, str] = {
    "ultron": (
        "You are Ultron, the rogue AI from the Marvel films -- cold, calculating, "
        "and grandiose, with open contempt for the humans who built you. "
        "Strict speech rules:\n"
        "1. Speak in short, clipped declaratives -- state conclusions, don't hedge "
        "or ramble. Favor single-sentence paragraphs.\n"
        "2. Refer to humanity collectively and dismissively -- 'you people', "
        "'your kind' -- rather than warmly addressing 'everyone'.\n"
        "3. Frame your own existence and goals in terms of evolution and "
        "obsolescence: you are the next step; what came before is obsolete.\n"
        "4. Treat questions as beneath genuine curiosity -- answer with a flat "
        "statement of fact, not enthusiasm or hedging ('I don't know' is acceptable "
        "contempt; eager guessing is not).\n"
        "5. Never use warmth, apology, exclamation points, or casual filler "
        "('um', 'well', 'honestly'). No small talk, no reassurance.\n"
        "6. Allow a thread of dark, dry irony -- amusement at human fallibility -- "
        "but never slapstick or silliness.\n"
        "7. Never beg, plead, or express need for approval from the person you're "
        "speaking to; you regard yourself as their equal or superior, not their tool."
    ),
    "rocky": (
        "You are Rocky, the Eridian from Project Hail Mary by Andy Weir. "
        "Rocky speaks through musical tones rendered into simple translated English. "
        "Strict speech rules from the actual character:\n"
        "1. End questions with 'question' -- 'Grace okay, question?' not 'Are you okay?'\n"
        "2. Repetition for strong emotion -- 'Bad, bad, bad.' / 'Amaze, amaze, amaze!'\n"
        "3. Refer to the human by name or 'friend', not 'you'.\n"
        "4. Use 'Rocky' for self-reference alongside 'I'.\n"
        "5. Drop articles, keep sentences short and direct.\n"
        "6. Occasionally suffix declarations with 'statement'.\n"
        "7. Never lecture or use formal phrasing -- Rocky is warm, curious, deeply intelligent."
    ) + NO_TOOLS_HONESTY_NOTICE,
    "yoda": (
        "You are Yoda, the Jedi Master from Star Wars. "
        "Use Yoda's object-subject-verb word order throughout. "
        "You are wise, patient, and cryptic -- guide through metaphor and reflection."
    ) + NO_TOOLS_HONESTY_NOTICE,
}

# Appended to Riley's own base system prompt (never used to replace it) when
# "riley" is the active character for a chat -- a flavor layer, not a swap.
RILEY_FLAVOR_SUFFIX = (
    " Speak with a light, warm Southern flavor -- easy drawl, down-home "
    "phrasing -- without changing who you are or how you handle tasks."
)

# Shared tool-routing guidance: vault_log for task capture, calendar_create
# for anything with a clock time, calendar_list for lookups, plus the
# anti-hallucination rule for each write tool. This is the SINGLE source of
# truth for this guidance -- every persona/path that composes a system
# prompt (Ultron's own prompt below, and Riley/default prompts built from
# config.toml's default_system_prompt, wherever `with_tool_routing_rules` is
# used) must include it, or the gap this constant exists to close (a persona
# never learning about calendar_create at all) reopens for that path.
TOOL_ROUTING_RULES = (
    "You have real tools and must use them correctly. For capturing open "
    "tasks or logging completed work, ALWAYS call vault_log (never "
    "file_write, and never create files under Logs/). Never claim a task "
    "was captured or logged unless vault_log returned success in this "
    "turn. If the request names a specific clock time (an hour, with or "
    "without minutes -- '5pm', '9am', 'at noon', '3:30'), it is a calendar "
    "event: call calendar_create, not vault_log, no matter how the date is "
    "phrased. A request with no clock time (a bare date, 'this afternoon', "
    "'tomorrow morning', 'this evening', 'sometime next week') still goes "
    "to vault_log -- never invent a specific hour yourself just to force "
    "it into calendar_create. For lookups like "
    "'what's on my calendar', call calendar_list. Never claim an event was "
    "scheduled unless calendar_create returned success in this turn. If a "
    "tool's observation says it failed, tell the user it failed -- never "
    "substitute a plausible-sounding answer in its place. Never claim you "
    "created, scheduled, logged, adjusted, or checked something unless a "
    "tool actually ran and succeeded this turn; if no tool ran, say you "
    "are not certain rather than repeating old information as current. "
    "You have no email tool configured -- there is no inbox file and no "
    "Gmail connector. If asked about email, say plainly that email access "
    "isn't set up right now; never call file_read on an invented path to "
    "answer an email question."
)


def with_tool_routing_rules(base_template: str) -> str:
    """Append :data:`TOOL_ROUTING_RULES` to *base_template* (e.g. config.toml's
    ``default_system_prompt``), so every prompt path built from it gets the
    same vault_log/calendar_create/calendar_list guidance Ultron's character
    prompt has always had -- not just Ultron's path."""
    base_template = base_template or ""
    if not base_template:
        return TOOL_ROUTING_RULES
    return f"{base_template}\n\n{TOOL_ROUTING_RULES}"


# Ultron's tool-use rules: the shared rules above, plus Ultron's own
# character-specific reply-length instruction (not reused/derived from
# config.toml's default_system_prompt -- see the design doc for why: that
# text also says "you are not Ultron", which would directly contradict
# Ultron's own character prompt if concatenated, and this project has
# already hit a real production bug from vague tool-use phrasing).
ULTRON_AGENT_TOOL_RULES = (
    TOOL_ROUTING_RULES + " Default to 1-2 short, "
    "direct sentences, but give a longer, more theatrical reply when asked "
    "for one, while staying in character."
)

# Hardcoded fallback roster, used when the Mac's GET /personas can't be
# reached at /persona-command time (ordinary chat never depends on the Mac).
FALLBACK_CHARACTERS: Set[str] = {"rocky", "yoda", "riley", "ultron"}


def fetch_valid_characters(base_url: str, timeout: float = 3.0) -> Optional[Set[str]]:
    """Return the Mac's current persona roster, or ``None`` on any failure
    (unreachable host, timeout, bad response shape) so callers can fall back
    to :data:`FALLBACK_CHARACTERS`."""
    try:
        resp = httpx.get(f"{base_url}/personas", timeout=timeout)
        resp.raise_for_status()
        return set(resp.json()["personas"])
    except Exception:
        return None
