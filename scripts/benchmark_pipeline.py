#!/usr/bin/env python3
"""Benchmark MoonSafe upload, preprocessing, YOLO inference, geo/risk scoring, and E2E API latency.

Usage (from repo root):
  PYTHONPATH=backend:. python scripts/benchmark_pipeline.py
  PYTHONPATH=backend:. python scripts/benchmark_pipeline.py --image path/to/nac.png --weights models/moonsafe-yolov8n-lunar-100pct-v2.pt
  PYTHONPATH=backend:. python scripts/benchmark_pipeline.py --api-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import io
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


def _ensure_repo_paths() -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    for entry in (repo_root / "backend", repo_root):
        s = str(entry)
        if s not in sys.path:
            sys.path.insert(0, s)
    return repo_root


def _create_synthetic_lunar_png(dest: Path, size: int) -> Path:
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(42)
    base = rng.integers(85, 145, size=(size, size), dtype=np.uint8)
    # Add synthetic bright/dark crater-like patches so PNG compression is realistic.
    for _ in range(40):
        cx = int(rng.integers(20, max(21, size - 20)))
        cy = int(rng.integers(20, max(21, size - 20)))
        r = int(rng.integers(4, 18))
        base[max(0, cy - r) : min(size, cy + r), max(0, cx - r) : min(size, cx + r)] = 200
    Image.fromarray(base, mode="L").save(dest, format="PNG")
    return dest


def _fmt_ms(seconds: float) -> str:
    return f"{seconds * 1000.0:8.2f} ms"


def _summarize(label: str, samples_s: list[float]) -> None:
    if not samples_s:
        return
    mean_s = statistics.mean(samples_s)
    min_s = min(samples_s)
    max_s = max(samples_s)
    print(f"  {label:<40} mean={_fmt_ms(mean_s)}  min={_fmt_ms(min_s)}  max={_fmt_ms(max_s)}")


def benchmark_local_stages(
    image_path: Path,
    weights_path: Path | None,
    runs: int,
) -> None:
    from PIL import Image

    from ml.detector.config import DetectorConfig
    from ml.detector.inference import _to_uint8_rgb
    from ml.detector.slicing import generate_tile_windows
    from moonsafe.detect import _adaptive_tile_size, detect_boulders, warmup_detector
    from moonsafe.geo import GeoConfig, process_detections
    from moonsafe.ingest import load_image_metadata
    from moonsafe.landing import extract_ml_landing_candidates
    from moonsafe.risk import compute_risk_grid

    print(f"\n[1/2] Stage-by-stage local benchmark ({image_path.name}, {image_path.stat().st_size / 1024:.1f} KB, runs={runs})")

    ingest_times: list[float] = []
    decode_times: list[float] = []
    meta: dict[str, Any] = {}
    for _ in range(runs):
        t0 = time.perf_counter()
        meta = load_image_metadata(
            image_path,
            metadata={"gsd_x_m_per_px": 0.5, "gsd_y_m_per_px": 0.5, "coverage": "valid"},
        )
        ingest_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        with Image.open(image_path) as img:
            rgb = _to_uint8_rgb(img)
        tile_sz = _adaptive_tile_size(meta)
        _ = generate_tile_windows(rgb.shape[1], rgb.shape[0], (tile_sz, tile_sz), 0.12)
        decode_times.append(time.perf_counter() - t0)

    _summarize("Ingest metadata validation", ingest_times)
    _summarize("Image decode + RGB + tile windows", decode_times)

    raw_detections: list[dict[str, Any]] = []
    if weights_path is not None and weights_path.is_file():
        t_warm = time.perf_counter()
        warmup_detector(weights_path)
        print(f"  {'Model warmup (weights load)':<40} {_fmt_ms(time.perf_counter() - t_warm)}")

        # Cold uncached inference vs warm cached inference
        prev_disable = os.environ.get("MOONSAFE_DISABLE_DETECTION_CACHE")
        os.environ["MOONSAFE_DISABLE_DETECTION_CACHE"] = "1"
        yolo_uncached_times: list[float] = []
        try:
            for _ in range(runs):
                t0 = time.perf_counter()
                raw_detections = detect_boulders(
                    image_path,
                    image_metadata=meta,
                    weights_path=weights_path,
                )
                yolo_uncached_times.append(time.perf_counter() - t0)
        finally:
            if prev_disable is None:
                os.environ.pop("MOONSAFE_DISABLE_DETECTION_CACHE", None)
            else:
                os.environ["MOONSAFE_DISABLE_DETECTION_CACHE"] = prev_disable

        _summarize(f"YOLO inference (uncached, {len(raw_detections)} dets)", yolo_uncached_times)

        # Cached repeat run
        _ = detect_boulders(image_path, image_metadata=meta, weights_path=weights_path)
        t0 = time.perf_counter()
        _ = detect_boulders(image_path, image_metadata=meta, weights_path=weights_path)
        print(f"  {'YOLO inference (cache hit)':<40} {_fmt_ms(time.perf_counter() - t0)}")
    else:
        print("  YOLO inference: skipped (no --weights / MOONSAFE_WEIGHTS_PATH found; using 500 synthetic boxes for geo/risk benchmark)")
        w, h = int(meta["width_px"]), int(meta["height_px"])
        raw_detections = [
            {
                "detection_id": f"{meta['image_id']}_det_{i:04d}",
                "image_id": meta["image_id"],
                "bbox_px": [float((i * 37) % max(10, w - 20)), float((i * 53) % max(10, h - 20)), float(((i * 37) % max(10, w - 20)) + 12), float(((i * 53) % max(10, h - 20)) + 12)],
                "confidence": 0.75,
                "model_version": DetectorConfig.model_version,
            }
            for i in range(500)
        ]

    geo_times: list[float] = []
    risk_times: list[float] = []
    landing_ml_times: list[float] = []
    geo_cfg = GeoConfig(size_method="max_bbox_extent")
    thresholds = {
        "threshold_profile": "lander",
        "cell_size_m": 10.0,
        "caution_boulder_size_m": 0.5,
        "unsafe_boulder_size_m": 1.0,
        "caution_boulder_count": 1,
        "unsafe_boulder_count": 3,
        "min_valid_coverage": 0.8,
    }

    for _ in range(runs):
        t0 = time.perf_counter()
        mapped = process_detections(meta, raw_detections, config=geo_cfg)
        geo_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        grid = compute_risk_grid(meta, mapped, threshold_config=thresholds)
        risk_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        _ = extract_ml_landing_candidates(meta, mapped, grid, threshold_config=thresholds)
        landing_ml_times.append(time.perf_counter() - t0)

    _summarize("Geospatial mapping (process_detections)", geo_times)
    _summarize("Risk grid scoring (compute_risk_grid)", risk_times)
    _summarize("ML landing candidate scoring", landing_ml_times)


def benchmark_api_flow(
    image_path: Path,
    weights_path: Path | None,
    runs: int,
    include_gemini: bool,
) -> None:
    try:
        from fastapi.testclient import TestClient
    except ImportError:
        print("\n[2/2] API E2E benchmark skipped (httpx/TestClient not installed).")
        return

    from moonsafe.api.app import create_app

    has_weights = weights_path is not None and weights_path.is_file()
    print(f"\n[2/2] FastAPI TestClient E2E benchmark (weights={'yes' if has_weights else 'no'}, runs={runs})")

    with tempfile.TemporaryDirectory(prefix="moonsafe_bench_data_") as tmp_data:
        app = create_app(
            data_dir=tmp_data,
            weights_path=weights_path if has_weights else None,
            check_detector_on_submit=has_weights,
        )
        with TestClient(app) as client:
            upload_times: list[float] = []
            preview_times: list[float] = []
            job_times: list[float] = []
            total_times: list[float] = []
            image_bytes = image_path.read_bytes()

            for i in range(runs):
                t_total_start = time.perf_counter()

                t_up = time.perf_counter()
                up_resp = client.post(
                    "/api/images",
                    files={"file": (image_path.name, io.BytesIO(image_bytes), "image/png")},
                    data={
                        "metadata_json": '{"gsd_x_m_per_px": 0.5, "gsd_y_m_per_px": 0.5, "coverage": "valid"}',
                        "overwrite": "true",
                    },
                )
                up_resp.raise_for_status()
                upload_times.append(time.perf_counter() - t_up)
                image_id = up_resp.json()["image_id"]

                t_prev = time.perf_counter()
                prev_resp = client.get(f"/api/images/{image_id}/preview?max_dim=1024")
                prev_resp.raise_for_status()
                preview_times.append(time.perf_counter() - t_prev)

                if has_weights:
                    t_job = time.perf_counter()
                    job_resp = client.post(
                        "/api/jobs",
                        json={
                            "image_id": image_id,
                            "threshold_profile": "lander",
                            "include_landing_advice": include_gemini,
                        },
                    )
                    job_resp.raise_for_status()
                    job_id = job_resp.json()["job_id"]

                    while True:
                        st = client.get(f"/api/jobs/{job_id}").json()
                        if st["status"] in {"completed", "failed"}:
                            break
                        time.sleep(0.02)

                    if st["status"] == "completed":
                        res_resp = client.get(f"/api/jobs/{job_id}/results")
                        res_resp.raise_for_status()
                    job_times.append(time.perf_counter() - t_job)

                total_times.append(time.perf_counter() - t_total_start)

            _summarize("API upload + ingest (POST /api/images)", upload_times)
            _summarize("API preview render (GET /preview)", preview_times)
            if job_times:
                _summarize("API job submit -> poll -> /results", job_times)
                _summarize("Total E2E (upload -> results)", total_times)


def benchmark_live_server(api_url: str, image_path: Path, include_gemini: bool) -> None:
    import json
    import urllib.request

    base = api_url.rstrip("/")
    print(f"\n[Live Server] Benchmarking {base} with {image_path.name}")
    boundary = "----MoonSafeBenchBoundary"
    img_bytes = image_path.read_bytes()
    meta_json = '{"gsd_x_m_per_px":0.5,"gsd_y_m_per_px":0.5,"coverage":"valid"}'
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="metadata_json"\r\n\r\n{meta_json}\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{image_path.name}"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n"
    ).encode("utf-8") + img_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    t_total = time.perf_counter()
    req = urllib.request.Request(
        f"{base}/api/images",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    t_up = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as resp:
        up_json = json.loads(resp.read().decode("utf-8"))
    print(f"  {'Live HTTP upload':<40} {_fmt_ms(time.perf_counter() - t_up)}")
    image_id = up_json["image_id"]

    job_req = urllib.request.Request(
        f"{base}/api/jobs",
        data=json.dumps(
            {
                "image_id": image_id,
                "threshold_profile": "lander",
                "include_landing_advice": include_gemini,
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_job = time.perf_counter()
    with urllib.request.urlopen(job_req, timeout=30) as resp:
        job_id = json.loads(resp.read().decode("utf-8"))["job_id"]

    while True:
        with urllib.request.urlopen(f"{base}/api/jobs/{job_id}", timeout=30) as resp:
            st = json.loads(resp.read().decode("utf-8"))
        if st["status"] in {"completed", "failed"}:
            break
        time.sleep(0.1)

    if st["status"] == "completed":
        with urllib.request.urlopen(f"{base}/api/jobs/{job_id}/results", timeout=30) as resp:
            _ = resp.read()
    print(f"  {'Live screening job -> results':<40} {_fmt_ms(time.perf_counter() - t_job)} (status={st['status']})")
    print(f"  {'Total E2E time':<40} {_fmt_ms(time.perf_counter() - t_total)}")


def main() -> None:
    repo_root = _ensure_repo_paths()
    parser = argparse.ArgumentParser(description="Benchmark MoonSafe upload & screening pipeline")
    parser.add_argument("--image", type=Path, default=None, help="Path to lunar image (PNG/JPG/TIFF)")
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path(os.environ.get("MOONSAFE_WEIGHTS_PATH", str(repo_root / "models" / "moonsafe-yolov8n-lunar-100pct-v2.pt"))),
        help="Path to trained YOLO weights .pt file",
    )
    parser.add_argument("--runs", type=int, default=3, help="Benchmark repetitions")
    parser.add_argument("--size", type=int, default=1400, help="Synthetic PNG dimension if --image is omitted")
    parser.add_argument("--api-url", type=str, default=None, help="Optional live FastAPI base URL")
    parser.add_argument("--include-gemini", action="store_true", help="Include Gemini landing call in API benchmark")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="moonsafe_bench_img_") as tmp_dir:
        image_path = args.image if args.image is not None else _create_synthetic_lunar_png(Path(tmp_dir) / "synthetic_nac.png", args.size)
        if args.api_url:
            benchmark_live_server(args.api_url, image_path, args.include_gemini)
        else:
            benchmark_local_stages(image_path, args.weights, max(1, args.runs))
            benchmark_api_flow(image_path, args.weights, max(1, args.runs), args.include_gemini)


if __name__ == "__main__":
    main()
