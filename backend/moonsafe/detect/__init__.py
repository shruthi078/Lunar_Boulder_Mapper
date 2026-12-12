"""MoonSafe API adapter for the experimental lunar boulder YOLO detector."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping

from ml.detector.inference import detect_boulders as _run_yolo, warmup_model as _warmup_yolo


MODEL_VERSION = "yolov8n-lunar-boulder-100pct-v2"

_DEFAULT_DEVICE_LOCK = threading.Lock()
_CACHED_DEFAULT_DEVICE: str | None = None

_DETECTION_CACHE_LOCK = threading.Lock()
_DETECTION_CACHE: OrderedDict[tuple[Any, ...], list[dict[str, Any]]] = OrderedDict()
_DETECTION_CACHE_MAX_ENTRIES = 32


def _resolve_default_device() -> str:
    """Select the fastest available compute device (respecting MOONSAFE_DEVICE)."""
    env_device = os.environ.get("MOONSAFE_DEVICE", "").strip()
    if env_device:
        return env_device
    global _CACHED_DEFAULT_DEVICE
    if _CACHED_DEFAULT_DEVICE is not None:
        return _CACHED_DEFAULT_DEVICE
    with _DEFAULT_DEVICE_LOCK:
        if _CACHED_DEFAULT_DEVICE is not None:
            return _CACHED_DEFAULT_DEVICE
        device = "cpu"
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                device = "cuda:0"
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                device = "mps"
        except Exception:
            device = "cpu"
        _CACHED_DEFAULT_DEVICE = device
        return device


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _build_cache_key(
    img_path: Path,
    weights: Path,
    image_metadata: Mapping[str, Any] | None,
    config_options: Mapping[str, Any],
) -> tuple[Any, ...]:
    img_stat = img_path.stat()
    w_stat = weights.stat()
    resolved_image_id = (
        str(image_metadata.get("image_id"))
        if image_metadata is not None and image_metadata.get("image_id")
        else img_path.stem
    )
    opts_json = json.dumps(dict(config_options), sort_keys=True, default=str, separators=(",", ":"))
    return (
        _file_sha256(img_path),
        img_stat.st_size,
        str(weights.resolve()),
        w_stat.st_mtime_ns,
        resolved_image_id,
        opts_json,
    )


def _clone_detections(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**item, "bbox_px": list(item["bbox_px"])} for item in items]


def warmup_detector(weights_path: str | Path | None = None) -> bool:
    """Pre-load YOLO weights in memory if configured and present on disk."""
    if weights_path is None:
        return False
    return _warmup_yolo(weights_path)


def _adaptive_tile_size(image_metadata: Mapping[str, Any] | None) -> int:
    if not image_metadata:
        return 640
    w = int(image_metadata.get("width_px") or 0)
    h = int(image_metadata.get("height_px") or 0)
    max_dim = max(w, h)
    # Run a single pass for images up to 1500px (covers 1400x1400 NAC scenes in 1 pass),
    # and 960px tiles for larger strips.
    if max_dim <= 1500:
        return max(640, max_dim)
    return 960


def detect_boulders(
    image_path: str | Path,
    *,
    image_metadata: Mapping[str, Any] | None = None,
    weights_path: str | Path | None = None,
    options: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run the trained YOLO model through the existing tiled inference pipeline."""
    if weights_path is None:
        raise FileNotFoundError(
            "Set MOONSAFE_WEIGHTS_PATH to the deployed lunar boulder checkpoint."
        )

    config_options = dict(options or {})
    config_options.setdefault("model_version", MODEL_VERSION)
    config_options.setdefault("slicing_backend", "builtin")
    config_options.setdefault("device", _resolve_default_device())
    config_options.setdefault("tile_size", _adaptive_tile_size(image_metadata))
    config_options.setdefault("tile_overlap_ratio", 0.12)
    config_options.setdefault("image_size", 800)

    img_path = Path(image_path)
    w_path = Path(weights_path)
    use_cache = os.environ.get("MOONSAFE_DISABLE_DETECTION_CACHE") != "1" and img_path.is_file() and w_path.is_file()

    cache_key: tuple[Any, ...] | None = None
    if use_cache:
        cache_key = _build_cache_key(img_path, w_path, image_metadata, config_options)
        with _DETECTION_CACHE_LOCK:
            cached = _DETECTION_CACHE.get(cache_key)
            if cached is not None:
                _DETECTION_CACHE.move_to_end(cache_key)
                return _clone_detections(cached)

    detections = _run_yolo(
        image_path,
        image_metadata=image_metadata,
        weights_path=weights_path,
        options=config_options,
    )

    if cache_key is not None:
        with _DETECTION_CACHE_LOCK:
            _DETECTION_CACHE[cache_key] = _clone_detections(detections)
            _DETECTION_CACHE.move_to_end(cache_key)
            while len(_DETECTION_CACHE) > _DETECTION_CACHE_MAX_ENTRIES:
                _DETECTION_CACHE.popitem(last=False)

    return detections


__all__ = ["MODEL_VERSION", "detect_boulders", "warmup_detector"]
