from ultron.channels.voice_character_store import VoiceCharacterStore


def test_set_then_get_returns_the_character(tmp_path):
    store = VoiceCharacterStore(str(tmp_path / "characters.db"))
    store.set("telegram", "123", "yoda")
    assert store.get("telegram", "123") == "yoda"


def test_get_on_unset_chat_returns_none(tmp_path):
    store = VoiceCharacterStore(str(tmp_path / "characters.db"))
    assert store.get("telegram", "999") is None


def test_set_overwrites_previous_character(tmp_path):
    store = VoiceCharacterStore(str(tmp_path / "characters.db"))
    store.set("telegram", "123", "yoda")
    store.set("telegram", "123", "rocky")
    assert store.get("telegram", "123") == "rocky"


def test_clear_removes_the_character(tmp_path):
    store = VoiceCharacterStore(str(tmp_path / "characters.db"))
    store.set("telegram", "123", "yoda")
    store.clear("telegram", "123")
    assert store.get("telegram", "123") is None


def test_different_chats_are_independent(tmp_path):
    store = VoiceCharacterStore(str(tmp_path / "characters.db"))
    store.set("telegram", "123", "yoda")
    assert store.get("telegram", "456") is None
