"""FastAPI application and route wiring for MoonSafe."""

from __future__ import annotations

import io
import json
import os
import tempfile
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Mapping, Sequence

from fastapi import FastAPI, File, Form, Header, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

from ..dotenv import load_project_dotenv

from .adapters import (
    DefaultDetectorAdapter,
    DefaultLandingAdvisorAdapter,
    DefaultRiskGridAdapter,
    DetectorPort,
    GeoMapperPort,
    GeoModuleAdapter,
    ImageIngestorPort,
    IngestModuleAdapter,
    LandingAdvisorPort,
    RiskGridPort,
)
from .errors import GeminiAdvisorError, GeminiNotConfiguredError, MoonSafeAPIError, UnsupportedImageryError
from .runner import JobRunner
from .schemas import (
    CreateJobRequest,
    LandingAdvisoryRequest,
    ThresholdRecommendRequest,
    ThresholdUpdateRequest,
    build_units_summary,
    format_image_response,
)
from .storage import LocalFileJobStore, StorageBackend

_SUPPORTED_RASTER_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
_UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming buffer


async def _stream_upload_to_file(upload: UploadFile, dest: Path) -> int:
    """Stream an UploadFile to disk in chunks so large rasters are not buffered in RAM."""
    total_bytes = 0
    with dest.open("wb") as out:
        while True:
            chunk = await upload.read(_UPLOAD_CHUNK_BYTES)
            if not chunk:
                break
            out.write(chunk)
            total_bytes += len(chunk)
    return total_bytes


def _job_status_payload(job: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "job_id": job["job_id"],
        "image_id": job["image_id"],
        "status": job["status"],
        "stage": job["stage"],
        "created_at": job["created_at"],
        "started_at": job["started_at"],
        "completed_at": job["completed_at"],
        "threshold_config": job["threshold_config"],
        "require_georeferencing": job["require_georeferencing"],
        "error": job["error"],
        "landing_advice_error": job.get("landing_advice_error"),
        "screening_only": True,
        "poll_url": f"/api/jobs/{job['job_id']}",
        "results_url": f"/api/jobs/{job['job_id']}/results",
    }


def _render_preview_png(image_path: Path, max_dim: int) -> tuple[bytes, int, int]:
    try:
        from PIL import Image, ImageMath
    except ImportError as exc:
        raise UnsupportedImageryError("Pillow is required to render image previews") from exc

    try:
        with Image.open(image_path) as img:
            if img.format == "JPEG" and max(img.size) > max_dim:
                # Let libjpeg decode directly at a reduced DCT scale for fast previews.
                img.draft("L" if img.mode == "L" else "RGB", (max_dim, max_dim))
            if img.mode in {"I;16", "I;16B", "I;16L", "I", "F"}:
                # Normalize 16-bit / float NAC rasters into 8-bit grayscale for browser preview.
                float_img = img.convert("F")
                if max(float_img.size) > max_dim:
                    float_img.thumbnail((max_dim, max_dim))
                try:
                    import numpy as np

                    arr = np.asarray(float_img, dtype=np.float32)
                    lo = float(arr.min())
                    hi = float(arr.max())
                    if hi > lo:
                        norm = np.clip((arr - lo) * (255.0 / (hi - lo)), 0.0, 255.0).astype(np.uint8)
                    else:
                        norm = np.zeros(arr.shape, dtype=np.uint8)
                    img = Image.fromarray(norm, mode="L")
                except ImportError:
                    lo, hi = float_img.getextrema()
                    if hi > lo:
                        scale = 255.0 / (hi - lo)
                        img = ImageMath.lambda_eval(lambda a: (a["x"] - lo) * scale, x=float_img).convert("L")
                    else:
                        img = float_img.convert("L")
            else:
                if img.mode not in {"L", "RGB", "RGBA"}:
                    img = img.convert("RGB")
                if max(img.size) > max_dim:
                    img.thumbnail((max_dim, max_dim))

            buf = io.BytesIO()
            img.save(buf, format="PNG", compress_level=1)
            return (buf.getvalue(), img.width, img.height)
    except Exception as exc:
        raise UnsupportedImageryError(f"Could not render preview for {image_path.name}: {exc}") from exc


def _configured_cors_origins() -> list[str]:
    """Read comma-separated browser origins for hosted UI deployments."""
    raw = os.environ.get("MOONSAFE_CORS_ORIGINS", "")
    origins = list(dict.fromkeys(origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()))
    return origins or ["*"]


def create_app(
    *,
    storage: StorageBackend | None = None,
    data_dir: str | Path | None = None,
    ingestor: ImageIngestorPort | None = None,
    detector: DetectorPort | None = None,
    geo_mapper: GeoMapperPort | None = None,
    risk_calculator: RiskGridPort | None = None,
    landing_advisor: LandingAdvisorPort | None = None,
    weights_path: str | Path | None = None,
    check_detector_on_submit: bool = True,
    cors_origins: Sequence[str] | None = None,
) -> FastAPI:
    """Create the MoonSafe FastAPI application with replaceable ports and store."""
    load_project_dotenv()
    resolved_data_dir = Path(
        data_dir or os.environ.get("MOONSAFE_DATA_DIR") or (Path(tempfile.gettempdir()) / "moonsafe_data")
    )
    resolved_weights = weights_path or os.environ.get("MOONSAFE_WEIGHTS_PATH")

    store: StorageBackend = storage or LocalFileJobStore(resolved_data_dir)
    ingestor_port: ImageIngestorPort = ingestor or IngestModuleAdapter()
    detector_port: DetectorPort = detector or DefaultDetectorAdapter(weights_path=resolved_weights)
    geo_port: GeoMapperPort = geo_mapper or GeoModuleAdapter()
    risk_port: RiskGridPort = risk_calculator or DefaultRiskGridAdapter()
    advisor_port: LandingAdvisorPort = landing_advisor or DefaultLandingAdvisorAdapter()

    try:
        job_workers = max(1, int(os.environ.get("MOONSAFE_JOB_WORKERS", "2")))
    except ValueError:
        job_workers = 2

    runner = JobRunner(
        store=store,
        detector=detector_port,
        geo_mapper=geo_port,
        risk_calculator=risk_port,
        landing_advisor=advisor_port,
        max_workers=job_workers,
        check_detector_on_submit=check_detector_on_submit,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if detector is None and resolved_weights and Path(resolved_weights).is_file():
            def _warmup() -> None:
                try:
                    from moonsafe.detect import warmup_detector

                    warmup_detector(resolved_weights)
                except Exception:
                    pass

            threading.Thread(target=_warmup, name="moonsafe-warmup", daemon=True).start()
        try:
            yield
        finally:
            runner.shutdown(wait=True)

    app = FastAPI(
        title="MoonSafe API",
        description=(
            "Screening-only API connecting LRO NAC image ingestion, boulder detection, "
            "2D geospatial mapping, and boulder-risk grid calculation."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cors_origins) if cors_origins is not None else _configured_cors_origins(),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.store = store
    app.state.runner = runner

    @app.exception_handler(MoonSafeAPIError)
    async def _handle_moonsafe_error(_request: Request, exc: MoonSafeAPIError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_payload())

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "screening_only": True}

    @app.post("/api/v1/images", status_code=201, include_in_schema=False)
    @app.post("/api/images", status_code=201)
    async def upload_image(
        file: UploadFile = File(...),
        manifest: UploadFile | None = File(default=None),
        metadata_json: str | None = Form(default=None),
        overwrite: bool = Form(default=False),
    ) -> dict[str, Any]:
        filename = Path(file.filename or "upload.bin").name
        ext = Path(filename).suffix.lower()
        if ext not in _SUPPORTED_RASTER_EXTENSIONS:
            raise UnsupportedImageryError(
                f"Unsupported image extension {ext!r}; supported extensions: {sorted(_SUPPORTED_RASTER_EXTENSIONS)}",
                details={"filename": filename, "supported_extensions": sorted(_SUPPORTED_RASTER_EXTENSIONS)},
            )

        manifest_bytes = await manifest.read() if manifest is not None else None
        explicit_meta: Mapping[str, Any] | None = None
        if metadata_json is not None and metadata_json.strip():
            try:
                parsed = json.loads(metadata_json)
            except json.JSONDecodeError as exc:
                raise UnsupportedImageryError(f"Invalid metadata_json payload: {exc}") from exc
            if not isinstance(parsed, Mapping):
                raise UnsupportedImageryError("metadata_json must decode to a JSON object")
            explicit_meta = dict(parsed)

        # Stage on the same filesystem as LocalFileJobStore when available so final storage is an O(1) move.
        stage_parent: Path | None = None
        if hasattr(store, "root_dir") and isinstance(getattr(store, "root_dir"), Path):
            stage_parent = store.root_dir
            stage_parent.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix="moonsafe_upload_", dir=stage_parent) as tmp_dir:
            tmp_path = Path(tmp_dir)
            tmp_image = tmp_path / filename
            total_bytes = await _stream_upload_to_file(file, tmp_image)
            if total_bytes == 0:
                raise UnsupportedImageryError("Uploaded image file is empty")

            tmp_manifest: Path | None = None
            if manifest_bytes is not None:
                tmp_manifest = tmp_path / f"{filename}.json"
                tmp_manifest.write_bytes(manifest_bytes)

            metadata = ingestor_port.load(tmp_image, manifest_path=tmp_manifest, metadata=explicit_meta)

            # Avoid silent overwrite when different uploads share a filename without an explicit image_id.
            has_explicit_id = bool(explicit_meta and explicit_meta.get("image_id"))
            if not has_explicit_id and manifest_bytes is not None:
                try:
                    has_explicit_id = bool(json.loads(manifest_bytes.decode("utf-8")).get("image_id"))
                except Exception:
                    has_explicit_id = False

            image_id = metadata["image_id"]
            if not has_explicit_id and not overwrite:
                image_id = f"{metadata['image_id']}_{uuid.uuid4().hex[:8]}"
                metadata = {**metadata, "image_id": image_id}

            if hasattr(store, "save_image_from_path"):
                stored = store.save_image_from_path(
                    image_id,
                    filename,
                    tmp_image,
                    metadata,
                    manifest_bytes=manifest_bytes,
                    overwrite=overwrite,
                )
            else:
                stored = store.save_image(
                    image_id,
                    filename,
                    tmp_image.read_bytes(),
                    metadata,
                    manifest_bytes=manifest_bytes,
                    overwrite=overwrite,
                )
        for stale_preview in stored.image_path.parent.glob(".preview_*.png"):
            stale_preview.unlink(missing_ok=True)
        return format_image_response(stored.metadata, created_at=stored.created_at)

    @app.get("/api/v1/images", include_in_schema=False)
    @app.get("/api/images")
    def list_images() -> dict[str, Any]:
        images = [
            format_image_response(item.metadata, created_at=item.created_at)
            for item in store.list_images()
        ]
        return {"images": images, "count": len(images)}

    @app.get("/api/v1/images/{image_id}", include_in_schema=False)
    @app.get("/api/images/{image_id}")
    def get_image(image_id: str) -> dict[str, Any]:
        stored = store.get_image(image_id)
        return format_image_response(stored.metadata, created_at=stored.created_at)

    @app.get("/api/v1/images/{image_id}/preview", include_in_schema=False)
    @app.get("/api/images/{image_id}/preview")
    def preview_image(
        image_id: str,
        max_dim: int = Query(default=1024, ge=64, le=4096),
    ) -> Response:
        stored = store.get_image(image_id)
        cache_path = stored.image_path.parent / f".preview_{max_dim}.png"
        if cache_path.is_file():
            return FileResponse(
                cache_path,
                media_type="image/png",
                headers={
                    "X-MoonSafe-Image-Id": stored.image_id,
                    "Cache-Control": "public, max-age=3600",
                },
            )
        png_bytes, width, height = _render_preview_png(stored.image_path, max_dim=max_dim)
        try:
            cache_path.write_bytes(png_bytes)
        except OSError:
            pass
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={
                "X-MoonSafe-Image-Id": stored.image_id,
                "X-MoonSafe-Preview-Dimensions": f"{width}x{height}",
                "Cache-Control": "public, max-age=3600",
            },
        )

    @app.post("/api/v1/jobs", status_code=202, include_in_schema=False)
    @app.post("/api/jobs", status_code=202)
    def create_job(
        request: CreateJobRequest,
        x_gemini_api_key: str | None = Header(default=None, alias="X-Gemini-Api-Key"),
    ) -> dict[str, Any]:
        job = runner.submit_job(request, header_api_key=x_gemini_api_key)
        return _job_status_payload(job)

    @app.get("/api/v1/jobs", include_in_schema=False)
    @app.get("/api/jobs")
    def list_jobs() -> dict[str, Any]:
        jobs = [_job_status_payload(job) for job in store.list_jobs()]
        return {"jobs": jobs, "count": len(jobs)}

    @app.get("/api/v1/jobs/{job_id}", include_in_schema=False)
    @app.get("/api/jobs/{job_id}")
    def get_job_status(job_id: str) -> dict[str, Any]:
        return _job_status_payload(store.get_job(job_id))

    @app.post("/api/v1/jobs/{job_id}/cancel", include_in_schema=False)
    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, Any]:
        return _job_status_payload(runner.cancel_job(job_id))

    @app.get("/api/v1/jobs/{job_id}/results", include_in_schema=False)
    @app.get("/api/jobs/{job_id}/results")
    def get_job_results(job_id: str) -> dict[str, Any]:
        job = store.get_job(job_id)
        if job["status"] == "failed":
            err = job.get("error") or {}
            raise MoonSafeAPIError(
                err.get("code", "job_failed"),
                err.get("message", f"Job {job_id!r} failed"),
                status_code=503 if err.get("code") in {"missing_model_weights", "risk_module_unavailable"} else 422,
                details=err.get("details"),
            )
        if job["status"] != "completed":
            raise MoonSafeAPIError(
                "job_not_ready",
                f"Job {job_id!r} is currently {job['status']!r}; poll /api/jobs/{job_id}",
                status_code=409,
                details={"job_id": job_id, "status": job["status"]},
            )

        stored_image = store.get_image(job["image_id"])
        georef_summary = job["georeferencing_summary"]
        coord_frame = georef_summary["coordinate_frame"]
        return {
            "job_id": job["job_id"],
            "image_id": job["image_id"],
            "status": job["status"],
            "screening_only": True,
            "coordinate_frame": coord_frame,
            "units": build_units_summary(coord_frame),
            "image_metadata": stored_image.metadata,
            "detections": job["detections"],
            "risk_grid": job["risk_grid"],
            "threshold_config": job["threshold_config"],
            "georeferencing_summary": georef_summary,
            "landing_advice": job.get("landing_advice"),
            "landing_advice_error": job.get("landing_advice_error"),
        }

    @app.patch("/api/v1/jobs/{job_id}/thresholds", include_in_schema=False)
    @app.patch("/api/jobs/{job_id}/thresholds")
    def update_thresholds(job_id: str, request: ThresholdUpdateRequest) -> dict[str, Any]:
        updated_job = runner.recalculate_thresholds(job_id, request)
        coord_frame = updated_job["risk_grid"].get("coordinate_frame", "image_px")
        return {
            "job_id": updated_job["job_id"],
            "image_id": updated_job["image_id"],
            "coordinate_frame": coord_frame,
            "units": build_units_summary(coord_frame),
            "threshold_config": updated_job["threshold_config"],
            "risk_grid": updated_job["risk_grid"],
            "recalculated_without_detection": True,
            "screening_only": True,
        }

    @app.get("/api/v1/gemini/status", include_in_schema=False)
    @app.get("/api/gemini/status")
    def get_gemini_status() -> dict[str, Any]:
        from moonsafe.landing import gemini_status_summary

        return gemini_status_summary()

    @app.post("/api/v1/thresholds/recommend", include_in_schema=False)
    @app.post("/api/thresholds/recommend")
    def recommend_thresholds(
        request: ThresholdRecommendRequest,
        x_gemini_api_key: str | None = Header(default=None, alias="X-Gemini-Api-Key"),
    ) -> dict[str, Any]:
        from moonsafe.landing import (
            GeminiAdvisorError as LandingAdvisorError,
            GeminiNotConfiguredError as LandingNotConfiguredError,
            recommend_thresholds_for_vehicle,
        )

        effective_key = (
            x_gemini_api_key.strip()
            if isinstance(x_gemini_api_key, str) and x_gemini_api_key.strip()
            else request.gemini_api_key
        )
        try:
            return recommend_thresholds_for_vehicle(
                request.vehicle_query,
                history=[turn.model_dump() for turn in request.history],
                gemini_api_key=effective_key,
                gemini_model=request.gemini_model,
            )
        except LandingNotConfiguredError as exc:
            raise GeminiNotConfiguredError(str(exc)) from exc
        except LandingAdvisorError as exc:
            status = 401 if exc.upstream_status in {401, 403} else 502
            raise GeminiAdvisorError(
                str(exc),
                status_code=status,
                details={"upstream_status": exc.upstream_status},
            ) from exc

    @app.post("/api/v1/jobs/{job_id}/landing-advice", include_in_schema=False)
    @app.post("/api/jobs/{job_id}/landing-advice")
    def create_landing_advice(
        job_id: str,
        request: LandingAdvisoryRequest,
        x_gemini_api_key: str | None = Header(default=None, alias="X-Gemini-Api-Key"),
    ) -> dict[str, Any]:
        return runner.evaluate_landing_advice(
            job_id,
            request,
            header_api_key=x_gemini_api_key,
        )

    @app.get("/api/v1/jobs/{job_id}/landing-advice", include_in_schema=False)
    @app.get("/api/jobs/{job_id}/landing-advice")
    def get_landing_advice(job_id: str) -> dict[str, Any]:
        job = store.get_job(job_id)
        return {
            "job_id": job["job_id"],
            "image_id": job["image_id"],
            "landing_advice": job.get("landing_advice"),
            "landing_advice_error": job.get("landing_advice_error"),
            "screening_only": True,
        }

    return app


app = create_app()
