# Voice Conversion (RVC)

`speaches` supports RVC v2 voice conversion models stored on the Hugging Face Hub. Each model is identified by the repository and the path to its `.pth` file without the extension, for example `kevinwang676/RVC-models/syz`. The registry lists candidate checkpoints. The server checks the version when it loads the checkpoint, and explicit model IDs can be downloaded even when absent from the registry.

Feature retrieval uses a matching `.index` file in the same directory as the checkpoint. To enable it, set `RVC_TRUSTED_INDEX_SHA256` to a JSON array containing the SHA-256 digests of indexes you trust. Conversion runs without feature retrieval when no approved index is available.

## Download an RVC model

```bash
export SPEACHES_BASE_URL="http://localhost:8000"

# List available voice conversion models
curl "$SPEACHES_BASE_URL/v1/registry?task=voice-conversion"

# Download an RVC model
curl -X POST "$SPEACHES_BASE_URL/v1/models/kevinwang676/RVC-models/syz"
```

The HuBERT feature extractor and RMVPE pitch predictor used by RVC are downloaded from `lj1995/VoiceConversionWebUI` on first use.

## Convert audio

```bash
curl "$SPEACHES_BASE_URL/v1/audio/voice-conversion" \
  -F "file=@input.wav" \
  -F "model=kevinwang676/RVC-models/syz" \
  -F "pitch=0" \
  -F "response_format=wav" \
  --output converted.wav
```

Available form fields:

- `model` (required): RVC model ID
- `pitch`: pitch shift in semitones (`-24` to `24`, default `0`)
- `index_rate`: feature retrieval ratio (`0` to `1`, default `0.5`)
- `filter_radius`: pitch median filtering radius (`0` to `7`, default `3`)
- `rms_mix_rate`: volume envelope mix rate (`0` to `1`, default `0.25`)
- `protect`: voiceless consonant protection (`0` to `1`, default `0.33`)
- `response_format`: `pcm`, `mp3`, `wav`, `flac`, `opus`, or `aac` (default `wav`)
- `sample_rate`: optional output sample rate between `8000` and `48000`

## Combine with text-to-speech

Pass `rvc_model` to `/v1/audio/speech` to synthesize speech and automatically run the result through an RVC model:

```bash
curl "$SPEACHES_BASE_URL/v1/audio/speech" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "speaches-ai/Kokoro-82M-v1.0-ONNX",
    "voice": "af_heart",
    "input": "Hello world!",
    "response_format": "wav",
    "rvc_model": "kevinwang676/RVC-models/syz",
    "rvc_pitch": 0
  }' \
  --output speech.wav
```

The same options are available in the web UI through the Voice Conversion tab and the optional RVC model selector in the Text-to-Speech tab.
