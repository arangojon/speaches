from __future__ import annotations

from glob import escape
import logging
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any

import huggingface_hub
from huggingface_hub.errors import CacheNotFound
from pydantic import BaseModel

from speaches.api_types import Model
from speaches.audio import Audio
from speaches.executors.rvc.pipeline import RVCVoiceModel, convert_audio_array, get_device
from speaches.executors.shared.base_model_manager import BaseModelManager
from speaches.hf_utils import (
    HfModelFilter,
    get_cached_model_repos_info,
    get_model_card_data_from_cached_repo_info,
    get_model_repo_path,
)
from speaches.model_registry import ModelRegistry
from speaches.tracing import traced

if TYPE_CHECKING:
    from collections.abc import Generator

    from speaches.executors.shared.handler_protocol import VoiceConversionRequest, VoiceConversionResponse

logger = logging.getLogger(__name__)

TASK_NAME_TAG = "voice-conversion"
TAGS = {"rvc"}
RVC_INDEX_NAME = re.compile(r"added_.+_nprobe_\d+_(.+)_v2", re.IGNORECASE)

hf_model_filter = HfModelFilter(tags=TAGS)


class RVCModelFiles(BaseModel):
    model: Path
    index: Path | None = None


class RVCModel(Model):
    pass


def _is_rvc_repo(repo_id: str, model_card_data: huggingface_hub.ModelCardData | None) -> bool:
    if "rvc" in repo_id.lower():
        return True
    if model_card_data is None:
        return False
    if hf_model_filter.passes_filter(repo_id, model_card_data):
        return True
    tags = {tag.lower() for tag in (model_card_data.tags or [])}
    if "rvc" in tags:
        return True
    pipeline_tag = getattr(model_card_data, "pipeline_tag", None)
    return pipeline_tag in ("voice-conversion", "audio-to-audio")


def _parse_model_id(model_id: str) -> tuple[str, str | None]:
    parts = model_id.split("/")
    if len(parts) < 2 or any(
        not part or part.endswith((".", " ")) or "\\" in part or ":" in part for part in parts
    ):
        raise ValueError(f"Invalid RVC model ID '{model_id}'. Expected 'owner/repo/path/to/model'.")
    repo_id = "/".join(parts[:2])
    if len(parts) == 2:
        return repo_id, None
    relative_path = "/".join(parts[2:])
    if not relative_path.endswith(".pth"):
        relative_path = f"{relative_path}.pth"
    return repo_id, relative_path


def _latest_snapshot_dir(repo_id: str) -> Path:
    try:
        repo_path = get_model_repo_path(repo_id)
    except CacheNotFound as e:
        raise FileNotFoundError(f"RVC model repository '{repo_id}' is not installed locally") from e
    if repo_path is None:
        raise FileNotFoundError(f"RVC model repository '{repo_id}' is not installed locally")
    snapshots_dir = repo_path / "snapshots"
    if not snapshots_dir.exists():
        raise FileNotFoundError(f"RVC model repository '{repo_id}' has no snapshots")
    snapshots = sorted(
        (path for path in snapshots_dir.iterdir() if path.is_dir()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not snapshots:
        raise FileNotFoundError(f"RVC model repository '{repo_id}' has no snapshots")
    return snapshots[0]


class RVCModelRegistry(ModelRegistry):
    def list_remote_models(self) -> Generator[RVCModel]:
        models = huggingface_hub.list_models(search="rvc", expand=["siblings"], limit=200)
        for model in models:
            siblings = getattr(model, "siblings", None)
            if not siblings:
                continue
            created = int(model.created_at.timestamp()) if model.created_at is not None else 0
            for sibling in siblings:
                filename = getattr(sibling, "rfilename", None)
                if not filename or not filename.endswith(".pth"):
                    continue
                if "pretrained" in filename.lower():
                    continue
                relative = Path(filename).with_suffix("").as_posix()
                yield RVCModel(
                    id=f"{model.id}/{relative}",
                    created=created,
                    owned_by=model.id.split("/")[0],
                    task=TASK_NAME_TAG,
                )

    def list_local_models(self) -> Generator[RVCModel]:
        try:
            cached_repo_infos = get_cached_model_repos_info()
        except CacheNotFound:
            return
        for cached_repo_info in cached_repo_infos:
            model_card_data = get_model_card_data_from_cached_repo_info(cached_repo_info)
            if not _is_rvc_repo(cached_repo_info.repo_id, model_card_data):
                continue
            try:
                snapshot = _latest_snapshot_dir(cached_repo_info.repo_id)
            except FileNotFoundError:
                continue
            for pth_file in sorted(snapshot.rglob("*.pth")):
                relative = pth_file.relative_to(snapshot).with_suffix("").as_posix()
                yield RVCModel(
                    id=f"{cached_repo_info.repo_id}/{relative}",
                    created=int(cached_repo_info.last_modified),
                    owned_by=cached_repo_info.repo_id.split("/")[0],
                    task=TASK_NAME_TAG,
                )

    def _find_pth_file(self, snapshot: Path, relative_path: str | None, model_id: str) -> Path:
        if relative_path is not None:
            pth_file = snapshot / relative_path
            if pth_file.is_file():
                return pth_file
            raise FileNotFoundError(f"RVC model file '{relative_path}' not found in repository")
        pth_files = sorted(snapshot.rglob("*.pth"))
        if len(pth_files) == 1:
            return pth_files[0]
        if not pth_files:
            raise FileNotFoundError(f"No .pth files found for RVC model '{model_id}'")
        available = ", ".join(f"{model_id}/{p.relative_to(snapshot).with_suffix('').as_posix()}" for p in pth_files[:10])
        raise ValueError(f"Multiple RVC models found in repository. Use one of: {available}")

    def _find_index_file(self, pth_file: Path) -> Path | None:
        exact_index = pth_file.with_suffix(".index")
        if exact_index.is_file():
            return exact_index
        matches = []
        for index in pth_file.parent.glob("added_*.index"):
            match = RVC_INDEX_NAME.fullmatch(index.stem)
            if match is not None and match[1].casefold() == pth_file.stem.casefold() and index.is_file():
                matches.append(index)
        return matches[0] if len(matches) == 1 else None

    def get_model_files(self, model_id: str) -> RVCModelFiles:
        repo_id, relative_path = _parse_model_id(model_id)
        snapshot = _latest_snapshot_dir(repo_id)
        pth_file = self._find_pth_file(snapshot, relative_path, model_id)
        index_file = self._find_index_file(pth_file)
        return RVCModelFiles(model=pth_file, index=index_file)

    def download_model_files(self, model_id: str) -> None:
        repo_id, relative_path = _parse_model_id(model_id)
        if relative_path is None:
            allow_patterns = ["*.pth", "*.index", "README.md", ".gitattributes"]
        else:
            parent = Path(relative_path).parent.as_posix()
            allow_patterns = [escape(relative_path), "README.md", ".gitattributes"]
            if parent == ".":
                allow_patterns.append("*.index")
            else:
                allow_patterns.append(f"{escape(parent)}/*.index")
        snapshot = Path(
            huggingface_hub.snapshot_download(repo_id=repo_id, repo_type="model", allow_patterns=allow_patterns)
        )
        try:
            self._find_pth_file(snapshot, relative_path, model_id)
        except FileNotFoundError as e:
            raise ValueError(str(e)) from e


rvc_model_registry = RVCModelRegistry(hf_model_filter=hf_model_filter)


class RVCModelManager(BaseModelManager[RVCVoiceModel]):
    def __init__(self, ttl: int, trusted_index_sha256: set[str]) -> None:
        super().__init__(ttl)
        self.trusted_index_sha256 = {digest.lower() for digest in trusted_index_sha256}

    def _load_fn(self, model_id: str) -> RVCVoiceModel:
        model_files = rvc_model_registry.get_model_files(model_id)
        device = get_device()
        logger.info(f"Loading RVC model '{model_id}' on {device}")
        return RVCVoiceModel(model_files.model, model_files.index, device, self.trusted_index_sha256)

    @traced()
    def handle_voice_conversion_request(
        self, request: VoiceConversionRequest, **_kwargs: Any
    ) -> VoiceConversionResponse:
        with self.load_model(request.model) as model:
            converted, sample_rate = convert_audio_array(
                model,
                request.audio.data,
                request.audio.sample_rate,
                pitch=request.pitch,
                index_rate=request.index_rate,
                filter_radius=request.filter_radius,
                rms_mix_rate=request.rms_mix_rate,
                protect=request.protect,
            )
            return Audio(converted, sample_rate=sample_rate, name=request.audio.name)
