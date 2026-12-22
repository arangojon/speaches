from __future__ import annotations

from hashlib import sha256
import logging
import math
import threading
from typing import TYPE_CHECKING, cast

import huggingface_hub
import numpy as np
from scipy import signal
import torch
from torch.nn import functional

from speaches.audio import resample_audio_data
from speaches.executors.rvc.models import Synthesizer
from speaches.executors.rvc.rmvpe import RMVPE

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
WINDOW = 160
F0_MIN = 50
F0_MAX = 1100
HUBERT_MODEL_ID = "lj1995/VoiceConversionWebUI"
HUBERT_SUBFOLDER = "hubert_base"
RMVPE_MODEL_ID = "lj1995/VoiceConversionWebUI"
RMVPE_FILENAME = "rmvpe.pt"


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda:0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _remap_weight_norm_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    remapped: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        new_key = key
        if new_key.endswith(".weight_g"):
            new_key = f"{new_key[:-9]}.parametrizations.weight.original0"
        elif new_key.endswith(".weight_v"):
            new_key = f"{new_key[:-9]}.parametrizations.weight.original1"
        remapped[new_key] = value
    return remapped


class RVCVoiceModel:
    def __init__(
        self, model_path: Path, index_path: Path | None, device: str, trusted_index_sha256: set[str]
    ) -> None:
        self.model_path = model_path
        self.device = device
        try:
            checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        except Exception as e:
            raise ValueError(f"Unable to load RVC checkpoint '{model_path.name}' with restricted deserialization.") from e
        if not isinstance(checkpoint, dict) or "weight" not in checkpoint or "config" not in checkpoint:
            raise ValueError(f"Invalid RVC model checkpoint: {model_path}")

        config = list(checkpoint["config"])
        version = str(checkpoint.get("version", "v1"))
        if version != "v2":
            raise ValueError(f"Unsupported RVC model version '{version}'. Only v2 models are supported.")

        weight = _remap_weight_norm_keys(checkpoint["weight"])
        if "emb_g.weight" in weight:
            config[-3] = int(weight["emb_g.weight"].shape[0])
        self.tgt_sr = int(config[-1])
        self.use_f0 = bool(checkpoint.get("f0", 1))
        self.energy = bool(checkpoint.get("energy", False))
        self.n_spk = int(config[-3])
        vocoder = str(checkpoint.get("vocoder", "Default"))

        self.net_g = Synthesizer(
            *config,
            use_f0=self.use_f0,
            text_enc_hidden_dim=768,
            vocoder=vocoder,
            energy=self.energy,
        )
        state_dict = {key: value for key, value in weight.items() if not key.startswith("enc_q.")}
        missing_keys, unexpected_keys = self.net_g.load_state_dict(state_dict, strict=False)
        if unexpected_keys:
            logger.warning(f"Unexpected keys when loading RVC model '{model_path}': {unexpected_keys[:10]}")
        if missing_keys:
            logger.warning(f"Missing keys when loading RVC model '{model_path}': {missing_keys[:10]}")
        self.net_g.eval().to(device).float()

        self.index = None
        self.big_npy: np.typing.NDArray[np.float32] | None = None
        if index_path is not None and trusted_index_sha256:
            self._load_index(index_path, trusted_index_sha256)

    def _load_index(self, index_path: Path, trusted_index_sha256: set[str]) -> None:
        try:
            import faiss
        except ImportError:
            logger.warning("faiss is not installed, skipping RVC index loading")
            return
        try:
            index_data = index_path.read_bytes()
            if sha256(index_data).hexdigest() not in trusted_index_sha256:
                logger.warning("Skipping untrusted RVC index '%s'", index_path)
                return
            index = faiss.deserialize_index(np.frombuffer(index_data, dtype=np.uint8))
            if index.d != 768 or index.ntotal == 0:
                logger.warning("Skipping empty or incompatible RVC index '%s'", index_path)
                return
            self.index = index
            self.big_npy = index.reconstruct_n(0, index.ntotal).astype(np.float32)
        except Exception:
            logger.exception(f"Failed to load RVC index file: {index_path}")
            self.index = None
            self.big_npy = None


class RVCFeatureExtractor:
    def __init__(self, device: str) -> None:
        self.device = device
        self._hubert = None
        self._rmvpe: RMVPE | None = None
        self._lock = threading.Lock()

    def _load_hubert(self) -> None:
        if self._hubert is not None:
            return
        from transformers import HubertModel

        try:
            model = HubertModel.from_pretrained(HUBERT_MODEL_ID, subfolder=HUBERT_SUBFOLDER, local_files_only=True)
        except Exception:  # noqa: BLE001
            try:
                model = HubertModel.from_pretrained(HUBERT_MODEL_ID, subfolder=HUBERT_SUBFOLDER)
            except Exception:
                logger.exception(
                    f"Failed to load HuBERT from '{HUBERT_MODEL_ID}/{HUBERT_SUBFOLDER}', falling back to facebook/hubert-base-ls960"
                )
                model = HubertModel.from_pretrained("facebook/hubert-base-ls960")
        self._hubert = model.eval().to(self.device).float()

    def _load_rmvpe(self) -> None:
        if self._rmvpe is not None:
            return
        try:
            model_path = huggingface_hub.hf_hub_download(
                repo_id=RMVPE_MODEL_ID, filename=RMVPE_FILENAME, local_files_only=True
            )
        except Exception:  # noqa: BLE001
            model_path = huggingface_hub.hf_hub_download(repo_id=RMVPE_MODEL_ID, filename=RMVPE_FILENAME)
        self._rmvpe = RMVPE(model_path, device=self.device)

    def extract_features(self, audio: np.typing.NDArray[np.float32]) -> torch.Tensor:
        with self._lock:
            self._load_hubert()
        assert self._hubert is not None
        input_values = torch.from_numpy(audio).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = self._hubert(input_values, output_hidden_states=True)
        hidden_states = outputs.hidden_states
        assert hidden_states is not None
        return hidden_states[12]

    def infer_f0(self, audio: np.typing.NDArray[np.float32]) -> np.typing.NDArray[np.float32]:
        with self._lock:
            self._load_rmvpe()
        assert self._rmvpe is not None
        return self._rmvpe.infer_from_audio(audio, thred=0.03)


_feature_extractors: dict[str, RVCFeatureExtractor] = {}
_feature_extractors_lock = threading.Lock()


def get_feature_extractor(device: str) -> RVCFeatureExtractor:
    with _feature_extractors_lock:
        if device not in _feature_extractors:
            _feature_extractors[device] = RVCFeatureExtractor(device)
        return _feature_extractors[device]


def _resize_f0(f0: np.typing.NDArray[np.float32], target_len: int) -> np.typing.NDArray[np.float32]:
    if len(f0) == 0:
        return np.zeros(target_len, dtype=np.float32)
    source = np.array(f0, dtype=np.float32)
    source[source < 0.001] = np.nan
    resized = np.interp(
        np.arange(0, len(source) * target_len, len(source)) / target_len,
        np.arange(0, len(source)),
        source,
    )
    return np.nan_to_num(resized).astype(np.float32)


def _post_process_f0(
    f0: np.typing.NDArray[np.float32], f0_up_key: int
) -> tuple[np.typing.NDArray[np.int32], np.typing.NDArray[np.float32]]:
    f0 = f0 * (2 ** (f0_up_key / 12))
    f0_mel = 1127 * np.log(1 + f0 / 700)
    f0_mel_min = 1127 * math.log(1 + F0_MIN / 700)
    f0_mel_max = 1127 * math.log(1 + F0_MAX / 700)
    f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - f0_mel_min) * 254 / (f0_mel_max - f0_mel_min) + 1
    f0_mel[f0_mel <= 1] = 1
    f0_mel[f0_mel > 255] = 255
    return np.round(f0_mel).astype(np.int32), f0.astype(np.float32)


def _rms_envelope(audio: np.typing.NDArray[np.float32], sample_rate: int) -> np.typing.NDArray[np.float32]:
    tensor = torch.from_numpy(np.ascontiguousarray(audio)).float()
    frame_length = sample_rate // 2 * 2
    hop_length = sample_rate // 2
    if tensor.numel() < frame_length:
        rms_value = torch.sqrt(torch.mean(tensor.pow(2)) + 1e-10)
        return rms_value.reshape(1).numpy()
    pad = frame_length // 2
    padded = functional.pad(tensor.unsqueeze(0).unsqueeze(0), (pad, pad), mode="reflect").squeeze(0).squeeze(0)
    frames = padded.unfold(0, frame_length, hop_length)
    rms = torch.sqrt(torch.mean(frames.pow(2), dim=1) + 1e-10)
    return rms.numpy()


def _interpolate_envelope(envelope: np.typing.NDArray[np.float32], target_length: int) -> torch.Tensor:
    if len(envelope) == 1:
        return torch.full((target_length,), float(envelope[0]), dtype=torch.float32)
    tensor = torch.from_numpy(envelope).float().view(1, 1, -1)
    return functional.interpolate(tensor, size=target_length, mode="linear").view(-1)


def _change_rms(
    source_audio: np.typing.NDArray[np.float32],
    source_rate: int,
    target_audio: np.typing.NDArray[np.float32],
    target_rate: int,
    rate: float,
) -> np.typing.NDArray[np.float32]:
    if rate == 1.0:
        return target_audio
    source_rms = _rms_envelope(source_audio, source_rate)
    target_rms = _rms_envelope(target_audio, target_rate)
    source_interp = _interpolate_envelope(source_rms, target_audio.shape[0])
    target_interp = _interpolate_envelope(target_rms, target_audio.shape[0])
    result = torch.from_numpy(np.ascontiguousarray(target_audio)) * (
        torch.pow(source_interp, 1 - rate)
        * torch.pow(torch.maximum(target_interp, torch.zeros_like(target_interp) + 1e-6), rate - 1)
    )
    return result.numpy().astype(np.float32)


class RVCPipeline:
    def __init__(self, model: RVCVoiceModel, extractor: RVCFeatureExtractor) -> None:
        self.model = model
        self.extractor = extractor
        self.x_pad = 1
        self.x_query = 6
        self.x_center = 38
        self.x_max = 41
        self.sample_rate = SAMPLE_RATE
        self.window = WINDOW
        self.t_pad = self.sample_rate * self.x_pad
        self.t_pad_tgt = model.tgt_sr * self.x_pad
        self.t_pad2 = self.t_pad * 2
        self.t_query = self.sample_rate * self.x_query
        self.t_center = self.sample_rate * self.x_center
        self.t_max = self.sample_rate * self.x_max
        self.device = model.device
        self.bh, self.ah = cast(
            "tuple[np.ndarray, np.ndarray]", signal.butter(N=5, Wn=48, btype="high", fs=self.sample_rate)
        )

    def _compute_pitch(
        self,
        audio_pad: np.typing.NDArray[np.float32],
        p_len: int,
        f0_up_key: int,
        filter_radius: int,
    ) -> tuple[np.typing.NDArray[np.int32], np.typing.NDArray[np.float32]]:
        f0 = self.extractor.infer_f0(audio_pad)
        f0 = _resize_f0(f0, p_len)
        if filter_radius > 2:
            radius = filter_radius if filter_radius % 2 != 0 else filter_radius + 1
            f0 = signal.medfilt(f0, radius)
        pitch, pitchf = _post_process_f0(f0, f0_up_key)
        return pitch[:p_len], pitchf[:p_len]

    def _voice_conversion(
        self,
        audio0: np.typing.NDArray[np.float32],
        pitch: np.typing.NDArray[np.int32] | None,
        pitchf: np.typing.NDArray[np.float32] | None,
        index_rate: float,
        protect: float,
    ) -> np.typing.NDArray[np.float32]:
        if len(audio0) < 160:
            return np.zeros(max(0, len(audio0) - 2 * self.t_pad_tgt), dtype=np.float32)
        feats = torch.from_numpy(audio0).float().view(1, -1)
        pitch_guidance = pitch is not None and pitchf is not None
        if feats.shape[1] < 10:
            return np.zeros(max(0, len(audio0) - 2 * self.t_pad_tgt), dtype=np.float32)

        with torch.no_grad():
            feats = self.extractor.extract_features(audio0)
            feats0 = feats.clone() if protect < 0.5 and pitch_guidance else None

            if self.model.index is not None and self.model.big_npy is not None and index_rate != 0:
                npy = feats[0].cpu().numpy().astype(np.float32)
                score, ix = self.model.index.search(npy, k=min(8, self.model.index.ntotal))
                score = np.maximum(score, 1e-6)
                weight = np.where(ix >= 0, np.square(1 / score), 0)
                weight_sum = weight.sum(axis=1, keepdims=True)
                normalized_weight = weight / np.where(weight_sum > 0, weight_sum, 1)
                neighbors = self.model.big_npy[np.maximum(ix, 0)]
                npy = np.sum(neighbors * normalized_weight[:, :, None], axis=1).astype(np.float32)
                retrieved = torch.from_numpy(npy).unsqueeze(0).to(self.device)
                has_neighbors = torch.from_numpy(weight_sum > 0).unsqueeze(0).to(self.device)
                feats = torch.where(has_neighbors, retrieved * index_rate + (1 - index_rate) * feats, feats)

            feats = functional.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
            if feats0 is not None:
                feats0 = functional.interpolate(feats0.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)

            p_len = audio0.shape[0] // self.window
            if feats.shape[1] < p_len:
                p_len = feats.shape[1]
                if pitch_guidance:
                    assert pitch is not None and pitchf is not None
                    pitch = pitch[:p_len]
                    pitchf = pitchf[:p_len]

            if not pitch_guidance:
                pitch_tensor = None
                pitchf_tensor = None
            else:
                assert pitch is not None and pitchf is not None
                pitch_tensor = torch.from_numpy(pitch[:p_len]).long().unsqueeze(0).to(self.device)
                pitchf_tensor = torch.from_numpy(pitchf[:p_len]).float().unsqueeze(0).to(self.device)

            if feats0 is not None:
                assert pitchf_tensor is not None
                pitchff = pitchf_tensor.clone()
                pitchff[pitchf_tensor > 0] = 1
                pitchff[pitchf_tensor < 1] = protect
                pitchff = pitchff.unsqueeze(-1)
                feats = (feats * pitchff + feats0 * (1 - pitchff)).to(feats0.dtype)

            p_len_tensor = torch.tensor([p_len], device=self.device).long()
            feats = feats.float()
            sid = torch.tensor([0], device=self.device).long()
            audio1 = self.model.net_g.infer(
                feats,
                p_len_tensor,
                pitch_tensor,
                pitchf_tensor,
                sid,
                None,
            )[0][0, 0]
            return audio1.data.cpu().float().numpy()

    def convert(
        self,
        audio: np.typing.NDArray[np.float32],
        f0_up_key: int = 0,
        index_rate: float = 0.5,
        filter_radius: int = 3,
        rms_mix_rate: float = 0.25,
        protect: float = 0.33,
    ) -> np.typing.NDArray[np.float32]:
        if len(audio) < 400:
            raise ValueError("RVC requires at least 25 ms of input audio.")
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        audio = signal.filtfilt(self.bh, self.ah, audio)

        audio_max = np.abs(audio).max() / 0.95
        if audio_max > 1:
            audio /= audio_max

        opt_ts: list[int] = []
        if len(audio) + 2 * self.t_pad > self.t_max:
            padded = np.pad(audio, (self.window // 2, self.window // 2), mode="reflect")
            for t in range(self.t_center, len(padded), self.t_center):
                segment = padded[t : t + 2 * self.t_query]
                if len(segment) == 0:
                    continue
                opt_ts.append(t + int(np.argmin(np.abs(segment))))

        audio_pad = np.pad(audio, (self.t_pad, self.t_pad), mode="reflect")
        p_len = audio_pad.shape[0] // self.window

        if self.model.use_f0:
            pitch, pitchf = self._compute_pitch(audio_pad, p_len, f0_up_key, filter_radius)
        else:
            pitch = None
            pitchf = None

        audio_opt: list[np.typing.NDArray[np.float32]] = []
        s = 0
        last_t: int | None = None
        for raw_t in opt_ts:
            t = raw_t // self.window * self.window
            if t - s < 160:
                continue
            segment_audio = audio_pad[s : t + self.t_pad2 + self.window]
            if len(segment_audio) < 320:
                continue
            pitch_seg = pitch[s // self.window : (t + self.t_pad2) // self.window] if pitch is not None else None
            pitchf_seg = pitchf[s // self.window : (t + self.t_pad2) // self.window] if pitchf is not None else None
            converted = self._voice_conversion(segment_audio, pitch_seg, pitchf_seg, index_rate, protect)
            audio_opt.append(converted[self.t_pad_tgt : -self.t_pad_tgt])
            s = t
            last_t = t

        if s < len(audio_pad):
            segment_audio = audio_pad[s:]
            if len(segment_audio) >= 320:
                if last_t is not None and pitch is not None and pitchf is not None:
                    pitch_seg = pitch[s // self.window :]
                    pitchf_seg = pitchf[s // self.window :]
                else:
                    pitch_seg = pitch
                    pitchf_seg = pitchf
                converted = self._voice_conversion(segment_audio, pitch_seg, pitchf_seg, index_rate, protect)
                audio_opt.append(converted[self.t_pad_tgt : -self.t_pad_tgt])

        audio_output = np.concatenate(audio_opt)
        if audio_output.size == 0:
            raise ValueError("RVC produced no audio from the input.")
        if rms_mix_rate != 1:
            audio_output = _change_rms(audio, self.sample_rate, audio_output, self.model.tgt_sr, rms_mix_rate)
        audio_max = np.abs(audio_output).max() / 0.99
        if audio_max > 1:
            audio_output /= audio_max
        return audio_output.astype(np.float32)


def convert_audio_array(
    model: RVCVoiceModel,
    audio: np.typing.NDArray[np.float32],
    input_sample_rate: int,
    pitch: int = 0,
    index_rate: float = 0.5,
    filter_radius: int = 3,
    rms_mix_rate: float = 0.25,
    protect: float = 0.33,
) -> tuple[np.typing.NDArray[np.float32], int]:
    if input_sample_rate != SAMPLE_RATE:
        audio = resample_audio_data(audio, input_sample_rate, SAMPLE_RATE)
    extractor = get_feature_extractor(model.device)
    pipeline = RVCPipeline(model, extractor)
    converted = pipeline.convert(
        audio,
        f0_up_key=pitch,
        index_rate=index_rate,
        filter_radius=filter_radius,
        rms_mix_rate=rms_mix_rate,
        protect=protect,
    )
    return converted, model.tgt_sr
