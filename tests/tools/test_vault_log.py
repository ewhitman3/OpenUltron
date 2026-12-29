"""Tests for the vault_log tool, including fuzzy completion matching."""

from __future__ import annotations

from ultron.tools.vault_log import VaultLogTool


class TestVaultLogTool:
    def test_spec(self):
        tool = VaultLogTool()
        assert tool.spec.name == "vault_log"
        assert tool.spec.category == "filesystem"

    def test_capture_writes_open_task(self, tmp_path):
        tool = VaultLogTool(vault_dir=str(tmp_path))
        result = tool.execute(action="capture", text="Organize tax receipts")
        assert result.success is True
        daily = next((tmp_path / "Daily Notes").glob("*.md"))
        assert "- [ ]" in daily.read_text(encoding="utf-8")
        assert "Organize tax receipts" in daily.read_text(encoding="utf-8")

    def test_complete_exact_match_marks_existing_task(self, tmp_path):
        tool = VaultLogTool(vault_dir=str(tmp_path))
        tool.execute(action="capture", text="Organize tax receipts")
        result = tool.execute(action="complete", text="Organize tax receipts", category="Admin")
        assert result.success is True
        daily = next((tmp_path / "Daily Notes").glob("*.md"))
        content = daily.read_text(encoding="utf-8")
        assert "- [x]" in content
        assert content.count("Organize tax receipts") == 1  # marked in place, not duplicated
        assert "Organize tax receipts" in (tmp_path / "Completed_Log.md").read_text(encoding="utf-8")

    def test_complete_fuzzy_match_marks_existing_task(self, tmp_path):
        tool = VaultLogTool(vault_dir=str(tmp_path))
        tool.execute(action="capture", text="Organize tax receipts")
        # Reworded completion (e.g. STT noise / rephrasing) should still find
        # and mark the same open task rather than appending a duplicate line.
        result = tool.execute(
            action="complete",
            text="organized all my old tax receipts from last year",
            category="Admin",
        )
        assert result.success is True
        daily = next((tmp_path / "Daily Notes").glob("*.md"))
        content = daily.read_text(encoding="utf-8")
        assert content.count("- [ ]") == 0  # the open task was marked done, not left open
        assert content.count("- [x]") == 1  # exactly one completed line, no duplicate append

    def test_complete_unrelated_text_appends_new_line(self, tmp_path):
        tool = VaultLogTool(vault_dir=str(tmp_path))
        tool.execute(action="capture", text="Organize tax receipts")
        result = tool.execute(action="complete", text="Set up the Telegram gateway", category="Setup")
        assert result.success is True
        daily = next((tmp_path / "Daily Notes").glob("*.md"))
        content = daily.read_text(encoding="utf-8")
        # Original task stays open; unrelated completion is appended separately.
        assert content.count("- [ ]") == 1
        assert content.count("- [x]") == 1
