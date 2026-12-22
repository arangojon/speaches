from pathlib import Path
from unittest.mock import Mock

import anyio
from httpx import AsyncClient
import numpy as np
import pytest

from speaches.executors.rvc import _parse_model_id, rvc_model_registry
from speaches.executors.rvc.pipeline import RVCPipeline


def test_parse_model_id() -> None:
    assert _parse_model_id("owner/repo/model") == ("owner/repo", "model.pth")
    assert _parse_model_id("owner/repo/subdir/model") == ("owner/repo", "subdir/model.pth")
    assert _parse_model_id("owner/repo/model.pth") == ("owner/repo", "model.pth")
    assert _parse_model_id("owner/repo") == ("owner/repo", None)


@pytest.mark.parametrize("model_id", ["owner/repo/../voice", "owner/repo//voice", "owner/repo/C:/voice"])
def test_parse_model_id_rejects_unsafe_paths(model_id: str) -> None:
    with pytest.raises(ValueError, match="Invalid RVC model ID"):
        _parse_model_id(model_id)


def test_rvc_index_matches_checkpoint(tmp_path: Path) -> None:
    checkpoint = tmp_path / "voice.pth"
    (tmp_path / "added_IVF256_Flat_nprobe_1_other_voice_v2.index").touch()
    assert rvc_model_registry._find_index_file(checkpoint) is None

    conventional_index = tmp_path / "added_IVF256_Flat_nprobe_1_voice_v2.index"
    conventional_index.touch()
    assert rvc_model_registry._find_index_file(checkpoint) == conventional_index

    exact_index = checkpoint.with_suffix(".index")
    exact_index.touch()
    assert rvc_model_registry._find_index_file(checkpoint) == exact_index


@pytest.mark.parametrize("sample_count", [0, 1, 319, 399])
def test_rvc_rejects_short_audio(sample_count: int) -> None:
    pipeline = RVCPipeline(Mock(tgt_sr=40000, device="cpu"), Mock())
    with pytest.raises(ValueError, match="at least 25 ms"):
        pipeline.convert(np.zeros(sample_count, dtype=np.float32))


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
