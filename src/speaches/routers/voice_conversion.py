from typing import Annotated

from fastapi import APIRouter, Form, HTTPException
from fastapi.responses import StreamingResponse

from speaches.api_types import (
    MAX_SPEECH_SAMPLE_RATE,
    MIN_SPEECH_SAMPLE_RATE,
    SpeechResponseFormat,
)
from speaches.audio import stream_audio_as_formatted_bytes
from speaches.dependencies import AudioFileDependency, ExecutorRegistryDependency
from speaches.executors.shared.handler_protocol import VoiceConversionRequest
from speaches.model_aliases import ModelId
from speaches.routers.speech import response_format_to_mime_type

router = APIRouter(tags=["voice-conversion"])


@router.post("/v1/audio/voice-conversion")
def convert_voice(
    executor_registry: ExecutorRegistryDependency,
    audio: AudioFileDependency,
    model: Annotated[ModelId, Form()],
    pitch: Annotated[int, Form(ge=-24, le=24)] = 0,
    index_rate: Annotated[float, Form(ge=0.0, le=1.0)] = 0.5,
    filter_radius: Annotated[int, Form(ge=0, le=7)] = 3,
    rms_mix_rate: Annotated[float, Form(ge=0.0, le=1.0)] = 0.25,
    protect: Annotated[float, Form(ge=0.0, le=1.0)] = 0.33,
    response_format: Annotated[SpeechResponseFormat, Form()] = "wav",
    sample_rate: Annotated[int | None, Form(ge=MIN_SPEECH_SAMPLE_RATE, le=MAX_SPEECH_SAMPLE_RATE)] = None,
) -> StreamingResponse:
    rvc_executor = executor_registry.voice_conversion[0]
    try:
        rvc_executor.model_registry.get_model_files(model)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(
            status_code=404,
            detail=f"RVC model '{model}' is not installed locally. Download it using `POST /v1/models/{model}`.",
        ) from e

    conversion_request = VoiceConversionRequest(
        model=model,
        audio=audio,
        pitch=pitch,
        index_rate=index_rate,
        filter_radius=filter_radius,
        rms_mix_rate=rms_mix_rate,
        protect=protect,
    )
    try:
        converted_audio = rvc_executor.model_manager.handle_voice_conversion_request(conversion_request)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    return StreamingResponse(
        stream_audio_as_formatted_bytes(
            (audio_chunk for audio_chunk in [converted_audio]),
            audio_format=response_format,
            sample_rate=sample_rate,
        ),
        media_type=response_format_to_mime_type(response_format),
    )
