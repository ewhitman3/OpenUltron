"""Deterministic Obsidian vault logging tool for task capture and completions."""

from __future__ import annotations

import re
import threading
from difflib import SequenceMatcher
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from ultron.core.registry import ToolRegistry
from ultron.core.types import ToolResult
from ultron.tools._stubs import BaseTool, ToolSpec

_VAULT_LOCK = threading.Lock()
_CHECKBOX_PREFIX = re.compile(r"^\s*[-*]\s*\[[ xX]\]\s*")
_DEFAULT_VAULT = "/home/erik/vault"


def _clean_line(value: str) -> str:
    collapsed = " ".join(str(value or "").splitlines()).strip()
    return _CHECKBOX_PREFIX.sub("", collapsed).strip()


def _insert_into_captured(existing: str, day_str: str, new_lines: list[str]) -> str:
    block = "\n".join(new_lines)
    if not existing.strip():
        return f"# {day_str}\n\n## Captured\n{block}\n"

    lines = existing.splitlines()
    captured_idx = next(
        (i for i, line in enumerate(lines) if line.strip().lower() == "## captured"),
        None,
    )
    if captured_idx is None:
        prefix = existing if existing.endswith("\n") else existing + "\n"
        return f"{prefix}\n## Captured\n{block}\n"

    insert_at = len(lines)
    for i in range(captured_idx + 1, len(lines)):
        if lines[i].startswith("## "):
            insert_at = i
            break

    while insert_at > captured_idx + 1 and lines[insert_at - 1].strip() == "":
        insert_at -= 1

    updated = lines[:insert_at] + new_lines + lines[insert_at:]
    return "\n".join(updated) + "\n"


_FUZZY_MATCH_THRESHOLD = 0.7


def _containment_ratio(a: str, b: str) -> float:
    """How much of the SHORTER string's content is recognizable within the
    other, via difflib's matching blocks. Unlike SequenceMatcher.ratio(),
    this isn't diluted when one side has extra padding (STT noise, reworded
    filler words) -- a short captured task fully present inside a longer,
    reworded completion still scores high.
    """
    matcher = SequenceMatcher(None, a, b)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    shorter = min(len(a), len(b)) or 1
    return matched / shorter


def _mark_existing_done(existing: str, summary: str) -> tuple[str, bool]:
    """Mark the best-matching open task done.

    Tries an exact substring match first (fast path, preserves prior
    behavior); falls back to fuzzy similarity so re-phrased completions
    (STT noise, reworded text) still find the task they're closing out.
    """
    needle = summary.lower()
    if len(needle) < 6:
        return existing, False
    lines = existing.splitlines()
    open_task_idxs = [
        i for i, line in enumerate(lines) if re.match(r"^\s*-\s*\[\s\]\s+", line)
    ]

    for i in open_task_idxs:
        if needle in lines[i].lower():
            lines[i] = re.sub(r"^(\s*-\s*)\[\s\]", r"\1[x]", lines[i], count=1)
            return "\n".join(lines) + "\n", True

    best_idx, best_ratio = None, _FUZZY_MATCH_THRESHOLD
    for i in open_task_idxs:
        task_text = _clean_line(lines[i]).lower()
        ratio = _containment_ratio(needle, task_text)
        if ratio > best_ratio:
            best_idx, best_ratio = i, ratio
    if best_idx is not None:
        lines[best_idx] = re.sub(
            r"^(\s*-\s*)\[\s\]", r"\1[x]", lines[best_idx], count=1
        )
        return "\n".join(lines) + "\n", True

    return existing, False


@ToolRegistry.register("vault_log")
class VaultLogTool(BaseTool):
    """Append formatted open or completed tasks to Erik's Obsidian vault."""

    tool_id = "vault_log"

    def __init__(self, vault_dir: Optional[str] = None) -> None:
        self._vault_dir = Path(vault_dir or _DEFAULT_VAULT).expanduser()

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="vault_log",
            description=(
                "Log an open task or completed work in Erik's Obsidian vault "
                "(/home/erik/vault). Always use this instead of file_write for "
                "capturing tasks or logging completions. For action='capture', "
                "writes a timestamped checkbox item (plus optional 5-min starter "
                "step) to Daily Notes/YYYY-MM-DD.md. For action='complete', updates "
                "BOTH Daily Notes/YYYY-MM-DD.md and Completed_Log.md."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["capture", "complete"],
                        "description": (
                            "'capture' for open/upcoming tasks (including requests "
                            "mentioning a 5-minute starter step). 'complete' only "
                            "for work Erik says is finished or completed."
                        ),
                    },
                    "text": {
                        "type": "string",
                        "description": "Concise task description or completion summary.",
                    },
                    "starter_step": {
                        "type": "string",
                        "description": (
                            "Optional concrete 5-minute starter step for open tasks "
                            "(action='capture')."
                        ),
                    },
                    "category": {
                        "type": "string",
                        "description": (
                            "Short category tag for action='complete', such as "
                            "Setup, Admin, Errands, or Work."
                        ),
                    },
                },
                "required": ["action", "text"],
            },
            category="filesystem",
            required_capabilities=["file:write"],
        )

    def execute(self, **params: Any) -> ToolResult:
        action = str(params.get("action", "")).strip().lower()
        text = _clean_line(params.get("text", ""))
        starter = _clean_line(params.get("starter_step", ""))
        category = _clean_line(params.get("category", "")).strip("[]") or "General"

        if action not in ("capture", "complete"):
            return ToolResult(
                tool_name="vault_log",
                content=f"Invalid action {action!r}. Use 'capture' or 'complete'.",
                success=False,
            )
        if not text:
            return ToolResult(
                tool_name="vault_log",
                content="Missing required 'text' argument.",
                success=False,
            )

        now = datetime.now()
        day_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H:%M")
        daily_path = self._vault_dir / "Daily Notes" / f"{day_str}.md"
        completed_path = self._vault_dir / "Completed_Log.md"

        try:
            with _VAULT_LOCK:
                daily_path.parent.mkdir(parents=True, exist_ok=True)
                existing_daily = (
                    daily_path.read_text(encoding="utf-8")
                    if daily_path.exists()
                    else ""
                )

                if action == "capture":
                    new_lines = [f"- [ ] {time_str} — {text}"]
                    if starter:
                        new_lines.append(f"  - [ ] 5-min starter: {starter}")
                    daily_path.write_text(
                        _insert_into_captured(existing_daily, day_str, new_lines),
                        encoding="utf-8",
                    )
                    return ToolResult(
                        tool_name="vault_log",
                        content=(
                            f"Captured in {daily_path}:\n" + "\n".join(new_lines)
                        ),
                        success=True,
                    )

                updated_daily, matched = _mark_existing_done(existing_daily, text)
                if matched:
                    daily_path.write_text(updated_daily, encoding="utf-8")
                    daily_line = f"Marked existing task [x] in {daily_path}"
                else:
                    done_line = f"- [x] {time_str} — {text}"
                    daily_path.write_text(
                        _insert_into_captured(existing_daily, day_str, [done_line]),
                        encoding="utf-8",
                    )
                    daily_line = f"Appended '{done_line}' to {daily_path}"

                existing_log = (
                    completed_path.read_text(encoding="utf-8")
                    if completed_path.exists()
                    else ""
                )
                if not existing_log.strip():
                    prefix = "# Completed Tasks Log\n"
                else:
                    prefix = (
                        existing_log
                        if existing_log.endswith("\n")
                        else existing_log + "\n"
                    )
                log_line = f"- {day_str} {time_str} | [{category}] {text}"
                completed_path.write_text(f"{prefix}{log_line}\n", encoding="utf-8")

                return ToolResult(
                    tool_name="vault_log",
                    content=f"{daily_line}\nAppended '{log_line}' to {completed_path}",
                    success=True,
                )
        except OSError as exc:
            return ToolResult(
                tool_name="vault_log",
                content=f"Vault write failed: {exc}",
                success=False,
            )
