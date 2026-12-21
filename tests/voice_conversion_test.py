import anyio
from httpx import AsyncClient
import pytest

from speaches.executors.rvc import _parse_model_id


def test_parse_model_id() -> None:
    assert _parse_model_id("owner/repo/model") == ("owner/repo", "model.pth")
    assert _parse_model_id("owner/repo/subdir/model") == ("owner/repo", "subdir/model.pth")
    assert _parse_model_id("owner/repo/model.pth") == ("owner/repo", "model.pth")
    assert _parse_model_id("owner/repo") == ("owner/repo", None)


@pytest.mark.asyncio
async def test_voice_conversion_model_not_found(aclient: AsyncClient) -> None:
    async with await anyio.open_file("audio.wav", "rb") as file:
        data = await file.read()
    res = await aclient.post(
        "/v1/audio/voice-conversion",
        files={"file": ("audio.wav", data, "audio/wav")},
        data={"model": "owner/does-not-exist/model", "response_format": "wav"},
    )
    assert res.status_code == 404
