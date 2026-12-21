from pathlib import Path
from tempfile import NamedTemporaryFile

import gradio as gr

from speaches.api_types import SUPPORTED_SPEECH_RESPONSE_FORMATS
from speaches.config import Config
from speaches.ui.utils import http_client_from_gradio_req, openai_client_from_gradio_req


def create_voice_conversion_tab(config: Config, api_key_input: gr.Textbox) -> None:
    async def update_model_dropdown(api_key: str, request: gr.Request) -> gr.Dropdown:
        openai_client = openai_client_from_gradio_req(request, config, api_key or None)
        models = (await openai_client.models.list(extra_query={"task": "voice-conversion"})).data
        model_ids: list[str] = [model.id for model in models]
        return gr.Dropdown(choices=model_ids, label="RVC Model")

    async def handle_voice_conversion(
        audio_path: str | None,
        model: str | None,
        pitch: int,
        index_rate: float,
        filter_radius: int,
        rms_mix_rate: float,
        protect: float,
        response_format: str,
        api_key: str,
        request: gr.Request,
    ) -> Path:
        if not audio_path:
            raise gr.Error("Please record or upload an audio file.")
        if not model:
            raise gr.Error("Please select an RVC model.")
        http_client = http_client_from_gradio_req(request, config, api_key or None)
        with Path(audio_path).open("rb") as file:  # noqa: ASYNC230
            response = await http_client.post(
                "/v1/audio/voice-conversion",
                files={"file": file},
                data={
                    "model": model,
                    "pitch": str(pitch),
                    "index_rate": str(index_rate),
                    "filter_radius": str(filter_radius),
                    "rms_mix_rate": str(rms_mix_rate),
                    "protect": str(protect),
                    "response_format": response_format,
                },
            )
        response.raise_for_status()
        with NamedTemporaryFile(suffix=f".{response_format}", delete=False) as output_file:
            output_file.write(response.content)
            return Path(output_file.name)

    with gr.Tab(label="Voice Conversion") as tab:
        audio = gr.Audio(type="filepath", label="Input Audio")
        model_dropdown = gr.Dropdown(choices=[], label="RVC Model")
        pitch_slider = gr.Slider(minimum=-24, maximum=24, step=1, label="Pitch (semitones)", value=0)
        index_rate_slider = gr.Slider(minimum=0.0, maximum=1.0, step=0.05, label="Index Rate", value=0.5)
        filter_radius_slider = gr.Slider(minimum=0, maximum=7, step=1, label="Filter Radius", value=3)
        rms_mix_rate_slider = gr.Slider(minimum=0.0, maximum=1.0, step=0.05, label="RMS Mix Rate", value=0.25)
        protect_slider = gr.Slider(minimum=0.0, maximum=1.0, step=0.05, label="Protect", value=0.33)
        response_format_dropdown = gr.Dropdown(
            choices=SUPPORTED_SPEECH_RESPONSE_FORMATS,
            label="Response Format",
            value="wav",
        )
        button = gr.Button("Convert Voice")
        output = gr.Audio(type="filepath")
        button.click(
            handle_voice_conversion,
            [
                audio,
                model_dropdown,
                pitch_slider,
                index_rate_slider,
                filter_radius_slider,
                rms_mix_rate_slider,
                protect_slider,
                response_format_dropdown,
                api_key_input,
            ],
            output,
        )
        tab.select(update_model_dropdown, inputs=[api_key_input], outputs=model_dropdown)
