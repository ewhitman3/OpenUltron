import httpx
import pytest

from ultron.speech.mac_persona_voice import MacUnreachableError, fetch_persona_audio


def test_fetch_persona_audio_returns_bytes_and_sample_rate(respx_mock):
    respx_mock.post("http://fake-mac:8420/speak/stream").respond(
        200, content=b"\x01\x02\x03\x04", headers={"X-Sample-Rate": "24000"}
    )
    audio, rate = fetch_persona_audio("hello", "yoda", base_url="http://fake-mac:8420")
    assert audio == b"\x01\x02\x03\x04"
    assert rate == 24000


def test_connection_error_raises_mac_unreachable(respx_mock):
    respx_mock.post("http://fake-mac:8420/speak/stream").mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(MacUnreachableError):
        fetch_persona_audio("hello", "yoda", base_url="http://fake-mac:8420")


def test_timeout_raises_mac_unreachable(respx_mock):
    respx_mock.post("http://fake-mac:8420/speak/stream").mock(side_effect=httpx.TimeoutException("slow"))
    with pytest.raises(MacUnreachableError):
        fetch_persona_audio("hello", "yoda", base_url="http://fake-mac:8420")


def test_mac_error_response_raises_runtime_error_not_mac_unreachable(respx_mock):
    respx_mock.post("http://fake-mac:8420/speak/stream").respond(400, json={"error": "Unknown persona key"})
    with pytest.raises(RuntimeError, match="Unknown persona") as exc_info:
        fetch_persona_audio("hello", "not-a-character", base_url="http://fake-mac:8420")
    assert not isinstance(exc_info.value, MacUnreachableError)
